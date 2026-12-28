package resources

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"maps"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// Content is written here and moves out in one step when it is complete. Nothing in here is a file of a person yet.
const incomingFolder = ".incoming"

const (
	// The last steps of an adoption go on without the person who asked for it, for this long at most.
	adoptTime = time.Minute
	// How long the database may take to enter a file.
	enterTime = 20 * time.Second
)

// Owner is the person a file belongs to.
type Owner struct {
	UserID string `json:"user_id,omitempty"`
	OrgID  string `json:"org_id,omitempty"`
	Role   string `json:"role,omitempty"`
}

func (owner Owner) normalized() Owner {
	owner.UserID = strings.TrimSpace(owner.UserID)
	owner.OrgID = strings.TrimSpace(owner.OrgID)
	owner.Role = strings.TrimSpace(owner.Role)
	if owner.UserID == "" {
		owner.UserID = "local-user"
	}
	if owner.Role == "" {
		owner.Role = "researcher"
	}
	return owner
}

// Upload is what is known about a new file besides its content.
type Upload struct {
	Owner       Owner          `json:"-"` // kept beside the upload in a recovery file
	Name        string         `json:"name"`
	ContentType string         `json:"content_type,omitempty"`
	ProjectID   string         `json:"project_id,omitempty"`
	SourceType  string         `json:"source_type"`
	SourceURI   string         `json:"source_uri,omitempty"`
	RunID       string         `json:"run_id,omitempty"` // the run whose worker brought the file
	Event       string         `json:"event"`
	EventData   domain.JSONMap `json:"event_data,omitempty"`
	// Dedupe answers with a file of the owner that has the same content, if there is one, instead of keeping it twice.
	Dedupe bool `json:"dedupe,omitempty"`
}

// StagedFile is the complete content of a file that is not a resource yet. It can also be a folder that is one
// resource, such as an OME-Zarr image. A folder stands where it belongs, bundles/<id>/<name>, and its digest is the one
// of its manifest.
type StagedFile struct {
	ID        string // of the resource it becomes
	Path      string
	SizeBytes int64
	SHA256    string
}

// Ingest makes a new file of what body gives: it writes and hashes the content once, then adopts it.
func (s *Service) Ingest(ctx context.Context, upload Upload, body io.Reader) (domain.ResourceRecord, error) {
	upload.Name = SafeFilename(upload.Name)
	file, err := s.stage(upload.Name, func(out io.Writer) error {
		_, err := Copy(out, body)
		return err
	})
	if err != nil {
		return domain.ResourceRecord{}, err
	}
	adopted, err := s.Adopt(ctx, upload, file)
	return adopted.Resource, err
}

func (s *Service) stage(name string, write func(io.Writer) error) (StagedFile, error) {
	folder := filepath.Join(s.root, incomingFolder)
	if err := errors.Join(os.MkdirAll(s.root, 0o755), os.MkdirAll(folder, 0o700)); err != nil {
		return StagedFile{}, err
	}
	staged := StagedFile{ID: domain.NewID("file")}
	staged.Path = filepath.Join(folder, staged.ID+"__"+SafeFilename(name))
	file, err := os.Create(staged.Path)
	if err != nil {
		return StagedFile{}, err
	}
	digest := sha256.New()
	err = write(io.MultiWriter(file, digest))
	if err == nil {
		staged.SizeBytes, err = file.Seek(0, io.SeekCurrent)
	}
	if err == nil {
		err = file.Sync() // whatever the content was made from is removed soon
	}
	if err = errors.Join(err, file.Close()); err != nil {
		s.Discard(staged)
		return StagedFile{}, err
	}
	staged.SHA256 = hex.EncodeToString(digest.Sum(nil))
	return staged, nil
}

// Discard removes staged content that is not wanted. What it cannot remove is left to the sweep.
func (s *Service) Discard(file StagedFile) {
	_ = os.Remove(file.Path)
}

// Adopt makes staged content a resource. A file gets into the catalog in no other way. A repeat is harmless.
//
// It writes a recovery file with all that is known and moves the content into place. Then one transaction checks the
// limits, looks for the same content, and writes the row and its event. If that fails, the content is removed; only a
// folder stays, so that its upload can be finished again. If the database does not say whether it failed, the content
// and the recovery file stay, and Recover ends the work.
func (s *Service) Adopt(ctx context.Context, upload Upload, file StagedFile) (domain.AdoptResourceResult, error) {
	place, err := filepath.Rel(s.root, file.Path)
	if err != nil {
		return domain.AdoptResourceResult{}, err
	}
	entry := adoption{
		ResourceID: file.ID,
		Place:      strings.TrimPrefix(place, incomingFolder+"/"),
		Owner:      upload.Owner.normalized(),
		CreatedAt:  domain.Now(),
		SizeBytes:  file.SizeBytes,
		SHA256:     file.SHA256,
		Upload:     &upload,
	}
	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), adoptTime)
	defer cancel()
	adopted, err := s.adopt(ctx, entry)
	if err != nil {
		if !entry.folder() {
			s.Discard(file)
		}
		return domain.AdoptResourceResult{}, fmt.Errorf("adopt %s: %w", file.ID, err)
	}
	return adopted, nil
}

func (s *Service) adopt(ctx context.Context, entry adoption) (domain.AdoptResourceResult, error) {
	root, err := os.OpenRoot(s.root)
	if err != nil {
		return domain.AdoptResourceResult{}, err
	}
	defer root.Close()
	// The lock keeps Recover away from an adoption that is still going on.
	lock, err := AcquireLock(ctx, root, entry.ResourceID, "")
	if err != nil {
		return domain.AdoptResourceResult{}, err
	}
	defer lock.drop()
	var adopted domain.AdoptResourceResult
	if err = writeNote(root, entry.note(), entry); err == nil {
		adopted, err = s.complete(ctx, root, entry)
	}
	if err != nil && !errors.Is(err, store.ErrOutcomeUnknown) {
		s.forget(ctx, root, entry)
	}
	return adopted, err
}

// complete takes an adoption from its recovery file to the end. Steps that were done before are not done twice.
func (s *Service) complete(ctx context.Context, root *os.Root, entry adoption) (domain.AdoptResourceResult, error) {
	if err := s.moveIntoPlace(root, entry); err != nil {
		return domain.AdoptResourceResult{}, err
	}
	limits, err := s.limits(ctx, entry.Owner, entry.Upload.ProjectID)
	if err != nil {
		return domain.AdoptResourceResult{}, err
	}
	input := s.input(entry)
	input.Limits = limits
	if entry.Upload.Dedupe {
		input.DuplicateEvent = &domain.AppendResourceEventInput{
			ActorUserID: entry.Owner.UserID, ActorOrgID: entry.Owner.OrgID,
			EventType: "resource.upload_deduplicated", Metadata: entry.Upload.EventData,
		}
	}
	adopted, err := s.enter(ctx, input)
	if err != nil {
		return domain.AdoptResourceResult{}, err
	}
	if adopted.Resource.ResourceID != entry.ResourceID { // the owner has the same content already
		if err := s.mend(ctx, root, entry, adopted.Resource); err != nil {
			return domain.AdoptResourceResult{}, err
		}
		s.forget(ctx, root, entry)
		return adopted, nil
	}
	if err := root.Remove(entry.note()); err != nil {
		slog.WarnContext(ctx, "the recovery file of a finished upload was not removed", "resource_id", entry.ResourceID, "error", err)
	}
	if s.formats != nil {
		s.formats.Adopted(ctx, filepath.Join(s.root, entry.Place), adopted.Resource)
	}
	return adopted, nil
}

// mend gives a resource its content back if its file is missing or cut off. The new file has the same bytes.
func (s *Service) mend(ctx context.Context, root *os.Root, entry adoption, resource domain.ResourceRecord) error {
	place, err := resourceSourceRelativePath(s.root, resource)
	if err != nil {
		return nil // it is not kept in the upload folder
	}
	if size, found := sizeOnDisk(root, place); found && size == resource.SizeBytes {
		return nil
	}
	lock, err := AcquireLock(ctx, root, resource.ResourceID, "")
	if err != nil {
		return err
	}
	defer lock.drop()
	if err = ValidateSourcePath(root, place, true); err == nil {
		err = root.Rename(entry.Place, place)
	}
	if err != nil {
		return err
	}
	slog.WarnContext(ctx, "the file of a resource was missing or cut off; an upload of the same content has replaced it", "resource_id", resource.ResourceID)
	if s.formats != nil {
		s.formats.Adopted(ctx, filepath.Join(s.root, place), resource)
	}
	return nil
}

func (s *Service) moveIntoPlace(root *os.Root, entry adoption) error {
	if err := writeNote(root, entry.ownerNote(), ownerNote{
		Owner: entry.Owner, SourceURI: entry.Upload.SourceURI, SourceType: entry.Upload.SourceType, ProjectID: entry.Upload.ProjectID,
	}); err != nil {
		return err
	}
	_, err := root.Lstat(entry.Place)
	if errors.Is(err, os.ErrNotExist) {
		return root.Rename(entry.staged(), entry.Place)
	}
	return err
}

// input is what the catalog gets of a new file: its row and its first event.
func (s *Service) input(entry adoption) domain.AdoptResourceInput {
	resource := s.describe(filepath.Join(s.root, entry.Place), entry)
	return domain.AdoptResourceInput{Resource: resource, Event: domain.AppendResourceEventInput{
		ActorUserID: entry.Owner.UserID, ActorOrgID: entry.Owner.OrgID,
		EventType: entry.Upload.Event, Metadata: eventData(resource, entry.Upload.EventData),
	}}
}

func (s *Service) describe(path string, entry adoption) domain.UpsertResourceInput {
	upload := entry.Upload
	resource := domain.UpsertResourceInput{
		ResourceID:   entry.ResourceID,
		OriginalName: upload.Name,
		ContentType:  upload.ContentType,
		SizeBytes:    entry.SizeBytes,
		SHA256:       entry.SHA256,
		StorageURI:   StorageURI(path),
		StoragePath:  filepath.Base(path),
		SourceType:   upload.SourceType,
		ResourceKind: "file",
		SourceURI:    upload.SourceURI,
		ProjectID:    upload.ProjectID,
		OwnerUserID:  entry.Owner.UserID,
		OwnerOrgID:   entry.Owner.OrgID,
		OwnerRole:    entry.Owner.Role,
		Status:       domain.ResourceStatusActive,
		CreatedAt:    entry.CreatedAt,
		UpdatedAt:    domain.Now(),
		Metadata:     domain.JSONMap{"source": "upload_store"},
	}
	if upload.RunID != "" {
		resource.Metadata["source_run_id"] = upload.RunID
		resource.Metadata["source_authority"] = "trusted_worker_run"
	}
	if s.formats != nil {
		s.formats.Describe(path, &resource)
	}
	return resource
}

// eventData is what the event of a new file says about it.
func eventData(resource domain.UpsertResourceInput, extra domain.JSONMap) domain.JSONMap {
	data := domain.JSONMap{
		"source_type":   resource.SourceType,
		"resource_kind": resource.ResourceKind,
		"original_name": resource.OriginalName,
		"size_bytes":    resource.SizeBytes,
		"sha256":        resource.SHA256,
	}
	if resource.SourceURI != "" {
		data["source_uri"] = resource.SourceURI
	}
	if resource.ProjectID != "" {
		data["project_id"] = resource.ProjectID
	}
	maps.Copy(data, extra)
	return data
}

// enter writes the row and its event. If the database does not confirm them, asking again tells what happened.
func (s *Service) enter(ctx context.Context, input domain.AdoptResourceInput) (domain.AdoptResourceResult, error) {
	try := func() (domain.AdoptResourceResult, error) {
		ctx, cancel := context.WithTimeout(ctx, enterTime)
		defer cancel()
		return s.store.AdoptResource(ctx, input)
	}
	result, err := try()
	if !errors.Is(err, store.ErrOutcomeUnknown) {
		return result, err
	}
	if repeated, repeatErr := try(); repeatErr == nil || refused(repeatErr) {
		return repeated, repeatErr
	}
	return result, err
}

// refused reports whether the store decided that a file is not entered.
func refused(err error) bool {
	var quota *domain.ResourceQuotaError
	return errors.As(err, &quota) || errors.Is(err, store.ErrConflict)
}

// Files are copied in large steps, which takes far fewer system calls. The pool keeps the memory bounded.
var copyBuffers = sync.Pool{New: func() any {
	buffer := make([]byte, 512*1024)
	return &buffer
}}

// Copy is io.Copy with a large buffer.
func Copy(out io.Writer, in io.Reader) (int64, error) {
	buffer := copyBuffers.Get().(*[]byte)
	defer copyBuffers.Put(buffer)
	// The wrappers hide shortcuts of files and connections that would bring their own small buffer.
	return io.CopyBuffer(struct{ io.Writer }{out}, struct{ io.Reader }{in}, *buffer)
}
