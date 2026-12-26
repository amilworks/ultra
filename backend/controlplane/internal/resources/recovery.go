package resources

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// An adoption is a file on its way into the catalog. Its recovery file exists from the moment the content is complete
// until the catalog has the file.
type adoption struct {
	ResourceID string    `json:"resource_id"`
	Place      string    `json:"source_relative"` // where the content belongs, below the upload folder
	Owner      Owner     `json:"principal"`
	CreatedAt  time.Time `json:"created_at"`
	SizeBytes  int64     `json:"size_bytes,omitempty"`
	SHA256     string    `json:"sha256,omitempty"`
	// Versions before this one wrote no upload, size and digest.
	Upload *Upload `json:"upload,omitempty"`
}

func (entry adoption) staged() string { return filepath.Join(incomingFolder, entry.Place) }

func (entry adoption) folder() bool { return strings.HasPrefix(entry.Place, BundlesDir+"/") }

func (entry adoption) note() string {
	return filepath.Join(RecoveryDir, RecoveryName(entry.ResourceID))
}

func (entry adoption) ownerNote() string {
	return filepath.Join(MetaDir, entry.ResourceID+".json")
}

// ownerNote lies in the folder .meta for every file, so that the catalog can be made again from the upload folder.
type ownerNote struct {
	Owner      Owner  `json:"principal"`
	SourceURI  string `json:"source_uri,omitempty"`
	SourceType string `json:"source_type,omitempty"`
	ProjectID  string `json:"project_id,omitempty"`
}

// writeNote writes a small file with one JSON value. It appears complete or not at all, and survives a power failure.
func writeNote(root *os.Root, name string, value any) error {
	data, err := json.Marshal(value)
	if err != nil {
		return err
	}
	folder := filepath.Dir(name)
	if err := errors.Join(root.MkdirAll(folder, 0o700), root.MkdirAll(incomingFolder, 0o700)); err != nil {
		return err
	}
	temporary := filepath.Join(incomingFolder, domain.NewID("note"))
	file, err := root.OpenFile(temporary, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	_, err = file.Write(append(data, '\n'))
	if err = errors.Join(err, file.Sync(), file.Close()); err == nil {
		err = root.Rename(temporary, name)
	}
	if err != nil {
		_ = root.Remove(temporary)
		return err
	}
	return syncRootChildDirectory(root, folder)
}

func readNote(root *os.Root, name string, value any) error {
	if err := ValidateSourcePath(root, name, false); err != nil {
		return err
	}
	file, err := root.Open(name)
	if err != nil {
		return err
	}
	defer file.Close()
	if info, err := file.Stat(); err != nil || !info.Mode().IsRegular() {
		return errors.Join(err, fmt.Errorf("%s is not a file", name))
	}
	if err := json.NewDecoder(io.LimitReader(file, 1<<20)).Decode(value); err != nil {
		return fmt.Errorf("read %s: %w", name, err)
	}
	return nil
}

// RunRecovery calls Recover at once and then every interval, until ctx ends.
func (s *Service) RunRecovery(ctx context.Context, interval time.Duration) {
	recoverAll := func() {
		if err := s.Recover(ctx); err != nil && ctx.Err() == nil {
			slog.WarnContext(ctx, "interrupted uploads were not finished; they are tried again", "error", err)
		}
	}
	recoverAll()
	every(ctx, interval, recoverAll)
}

// Recover ends the adoptions that were interrupted, by a crash or by a database that did not answer. It looks only at
// recovery files, never at the rest of the upload folder.
func (s *Service) Recover(ctx context.Context) error {
	root, err := os.OpenRoot(s.root)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	defer root.Close()
	folder, err := root.Open(RecoveryDir)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	names, err := folder.Readdirnames(-1)
	if err = errors.Join(err, folder.Close()); err != nil {
		return err
	}
	var errs []error
	for _, name := range names {
		resourceID := strings.TrimSuffix(name, RecoveryName(""))
		if !SafeID(resourceID) || RecoveryName(resourceID) != name {
			continue
		}
		if err := s.recover(ctx, root, resourceID); err != nil {
			errs = append(errs, fmt.Errorf("%s: %w", resourceID, err))
		}
	}
	return errors.Join(errs...)
}

func (s *Service) recover(ctx context.Context, root *os.Root, resourceID string) error {
	entry := adoption{ResourceID: resourceID}
	wait, cancel := context.WithTimeout(ctx, 100*time.Millisecond)
	lock, err := AcquireLock(wait, root, resourceID, "")
	cancel()
	switch {
	case errors.Is(err, ErrDeleted): // the catalog had the file, and it was deleted since
		return root.Remove(entry.note())
	case errors.Is(err, context.DeadlineExceeded): // its adoption still goes on
		return ctx.Err()
	case err != nil:
		return err
	}
	defer lock.drop()
	if entry, err = readAdoption(root, resourceID); errors.Is(err, os.ErrNotExist) {
		return nil // finished in the meantime
	} else if err != nil {
		return err
	}
	if _, err = s.store.GetResourceForOwner(ctx, resourceID, entry.Owner.UserID, entry.Owner.OrgID); err == nil {
		return root.Remove(entry.note())
	} else if !errors.Is(err, store.ErrNotFound) {
		return err
	}
	if err = findContent(root, &entry); err == nil {
		ctx, cancel := context.WithTimeout(ctx, adoptTime)
		defer cancel()
		_, err = s.complete(ctx, root, entry)
	}
	if errors.Is(err, store.ErrConflict) {
		return errors.Join(err, root.Remove(entry.note()))
	}
	if refused(err) || errors.Is(err, os.ErrNotExist) || errors.Is(err, errDamaged) {
		slog.WarnContext(ctx, "an interrupted upload was given up", "resource_id", resourceID, "owner_user_id", entry.Owner.UserID, "error", err)
		s.forget(ctx, root, entry)
		return nil
	}
	return err
}

func readAdoption(root *os.Root, resourceID string) (adoption, error) {
	entry := adoption{ResourceID: resourceID}
	if err := readNote(root, entry.note(), &entry); err != nil {
		return adoption{}, err
	}
	place, err := CleanRelativePath(entry.Place)
	if err != nil || entry.ResourceID != resourceID ||
		!strings.HasPrefix(place, resourceID+"__") && !strings.HasPrefix(place, BundlesDir+"/"+resourceID+"/") {
		return adoption{}, errors.New("the recovery file does not belong to this file")
	}
	entry.Place = place
	entry.Owner = entry.Owner.normalized()
	if entry.Upload == nil {
		var owner ownerNote
		if err := readNote(root, entry.ownerNote(), &owner); err != nil && !errors.Is(err, os.ErrNotExist) {
			return adoption{}, err
		}
		if owner.SourceType == "" {
			owner.SourceType = "upload"
		}
		entry.Upload = &Upload{
			Name:       strings.TrimPrefix(place, resourceID+"__"),
			SourceType: owner.SourceType, SourceURI: owner.SourceURI, ProjectID: owner.ProjectID,
			Event: "resource.reconciled",
		}
	}
	return entry, nil
}

var errDamaged = errors.New("the content is not what was uploaded")

// findContent looks for the content where it belongs and where it was written, and compares it with the recovery file.
func findContent(root *os.Root, entry *adoption) error {
	name := entry.Place
	if entry.folder() {
		name = filepath.Join(entry.Place, TreeManifestPath)
	} else if _, err := root.Lstat(name); errors.Is(err, os.ErrNotExist) {
		name = entry.staged()
	}
	if err := ValidateSourcePath(root, name, false); err != nil {
		return err
	}
	file, err := root.Open(name)
	if err != nil {
		return err
	}
	defer file.Close()
	hasher := sha256.New()
	size, err := Copy(hasher, file)
	if err != nil {
		return err
	}
	digest := hex.EncodeToString(hasher.Sum(nil))
	if entry.SHA256 == "" {
		entry.SizeBytes, entry.SHA256 = size, digest
	}
	if digest != entry.SHA256 || size != entry.SizeBytes && !entry.folder() {
		return errDamaged
	}
	return nil
}

// forget removes content that did not become a resource, and last its recovery file. A folder stays.
func (s *Service) forget(ctx context.Context, root *os.Root, entry adoption) {
	names := []string{entry.ownerNote(), entry.note()}
	if !entry.folder() {
		names = append([]string{entry.staged(), entry.Place}, names...)
	}
	for _, name := range names {
		if err := root.Remove(name); err != nil && !errors.Is(err, os.ErrNotExist) {
			slog.WarnContext(ctx, "a file that is not needed was not removed", "file", name, "error", err)
			return
		}
	}
}
