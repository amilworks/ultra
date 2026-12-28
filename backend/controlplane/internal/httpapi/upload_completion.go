package httpapi

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// joinedUpload is the file that the chunks of an upload were joined into, still beside them.
type joinedUpload struct {
	path     string
	sha256   string
	modified time.Time
}

// uploadBytesError says that the chunks do not make up the file that was announced.
type uploadBytesError string

func (err uploadBytesError) Error() string {
	return string(err)
}

// joinUploadChunks writes the chunks of a file one after the other into a new file in their
// own folder. In there nobody takes it for a finished file, and what a crash leaves of it goes
// with the chunks.
func joinUploadChunks(root string, sessionID string, file domain.UploadSessionFileRecord, chunks []domain.UploadChunkRecord) (joinedUpload, error) {
	dir := uploadSessionFileStagingDir(root, sessionID, file.FileToken)
	// An empty file has no chunks, and so no folder yet.
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return joinedUpload{}, err
	}
	path := filepath.Join(dir, "joined.tmp-"+domain.NewID("commit"))
	destination, err := os.Create(path)
	if err != nil {
		return joinedUpload{}, err
	}
	joined, err := writeJoinedUpload(destination, root, sessionID, file, chunks)
	if err := errors.Join(err, destination.Close()); err != nil {
		_ = os.Remove(path)
		return joinedUpload{}, err
	}
	joined.path = path
	return joined, nil
}

func writeJoinedUpload(destination *os.File, root string, sessionID string, file domain.UploadSessionFileRecord, chunks []domain.UploadChunkRecord) (joinedUpload, error) {
	hasher := sha256.New()
	var written int64
	for _, chunk := range chunks {
		size, err := copyUploadChunk(io.MultiWriter(destination, hasher), root, sessionID, chunk)
		if err != nil {
			return joinedUpload{}, err
		}
		written += size
	}
	// The chunks are removed after the completion, and then this file is the only copy. It has
	// to be on the disk by that time and not only in memory.
	if err := destination.Sync(); err != nil {
		return joinedUpload{}, err
	}
	computedSHA := hex.EncodeToString(hasher.Sum(nil))
	if file.DeclaredSHA256 != "" && !strings.EqualFold(file.DeclaredSHA256, computedSHA) {
		return joinedUpload{}, uploadBytesError("completed file checksum mismatch")
	}
	if written != file.SizeBytes {
		return joinedUpload{}, uploadBytesError("completed file size mismatch")
	}
	info, err := destination.Stat()
	if err != nil {
		return joinedUpload{}, err
	}
	return joinedUpload{sha256: computedSHA, modified: info.ModTime()}, nil
}

func copyUploadChunk(destination io.Writer, root string, sessionID string, chunk domain.UploadChunkRecord) (int64, error) {
	path, err := uploadSessionChunkLocalPath(root, sessionID, chunk)
	if err != nil {
		return 0, err
	}
	source, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	hasher := sha256.New()
	size, err := copyWithPooledBuffer(io.MultiWriter(destination, hasher), source)
	if err := errors.Join(err, source.Close()); err != nil {
		return 0, err
	}
	if size != chunk.SizeBytes {
		return 0, uploadBytesError("chunk size changed before commit")
	}
	if chunk.SHA256 != "" && !strings.EqualFold(chunk.SHA256, hex.EncodeToString(hasher.Sum(nil))) {
		return 0, uploadBytesError("chunk checksum mismatch before commit")
	}
	return size, nil
}

// uploadResourceID returns the id for the resource of an uploaded file. Every attempt of a
// user to complete the same file gets the same one. So an attempt after one that ended nobody
// knows how, or beside one on another server, writes the same file and the same catalog entry
// again and does not make a second resource. The id of a resource that is gone is not used
// again. The second result reports whether an earlier attempt has got as far as the catalog.
func (deps ServerDeps) uploadResourceID(ctx context.Context, root string, sessionID string, fileToken string, principal requestPrincipal) (string, bool, error) {
	results, ok := deps.Store.(uploadResultStore)
	if !ok {
		return domain.NewID("file"), false, nil
	}
	digest := sha256.Sum256([]byte(strings.Join([]string{sessionID, fileToken, principal.UserID, principal.OrgID}, "\x00")))
	resourceID := "file_" + hex.EncodeToString(digest[:16])
	status, err := uploadResultStatus(ctx, results, root, resourceID)
	if err != nil {
		return "", false, err
	}
	if status != "" && status != domain.ResourceStatusActive {
		return domain.NewID("file"), false, nil
	}
	return resourceID, status != "", nil
}

// respondUploadEndedMeanwhile answers for a completion that was overtaken: another request has
// completed the file, or the upload was canceled. Both take the chunks away, and the lock of the
// completion does not hold them off: another server does not know it, and a cancel does not take
// it. It reports whether it has answered.
func (deps ServerDeps) respondUploadEndedMeanwhile(w http.ResponseWriter, r *http.Request, sessions uploadSessionStore, root string, session domain.UploadSessionRecord, file domain.UploadSessionFileRecord, principal requestPrincipal) (bool, error) {
	session, err := sessions.GetUploadSessionForUser(r.Context(), session.SessionID, session.OwnerUserID, session.OwnerOrgID)
	if err != nil {
		return false, err
	}
	file, err = uploadSessionFileForToken(r.Context(), sessions, session.SessionID, file.FileToken)
	if err != nil {
		return false, err
	}
	if deps.respondUploadFileAlreadyCompleted(w, r, sessions, root, session, file, principal) {
		return true, nil
	}
	if uploadSessionTerminal(session.Status) {
		writeError(w, http.StatusConflict, fmt.Errorf("upload session is %s", session.Status))
		return true, nil
	}
	return false, nil
}

// knownUploadContent returns the resource of the user that holds the same bytes already. The
// caller throws its own copy away for it, so the stored file is read and not taken on trust.
func (deps ServerDeps) knownUploadContent(ctx context.Context, root string, principal requestPrincipal, sha string, size int64) (domain.ResourceRecord, error) {
	dedupe, ok := deps.Store.(resourceDedupeStore)
	if !ok {
		return domain.ResourceRecord{}, store.ErrNotFound
	}
	resource, err := dedupe.FindActiveResourceByShaForUser(ctx, principal.UserID, principal.OrgID, sha, size)
	if err != nil {
		return domain.ResourceRecord{}, err
	}
	if path, err := resolveCatalogResourcePath(root, resource); err == nil && storedFileHasSize(path, size) {
		if stored, err := sha256File(path); err == nil && strings.EqualFold(stored, sha) {
			return resource, nil
		}
	}
	slog.WarnContext(ctx, "the file of a resource is damaged; an upload of the same content is stored on its own", "resource_id", resource.ResourceID)
	return domain.ResourceRecord{}, store.ErrNotFound
}

// bundleMemberRecord answers for a completed member of a bundle. The catalog has no entry to
// answer from before the bundle is finalized.
func bundleMemberRecord(session domain.UploadSessionRecord, bundle bundleInfo, file domain.UploadSessionFileRecord, principal requestPrincipal) uploadedFileRecord {
	return uploadedFileRecord{
		FileID:       bundle.ID,
		OriginalName: bundle.Name,
		ContentType:  "application/octet-stream",
		SizeBytes:    file.SizeBytes,
		SHA256:       file.ComputedSHA256,
		ProjectID:    session.ProjectID,
		Principal:    principal.record(),
	}
}

// bundleAwaitsFinalization reports whether the members of a bundle are still waiting to become
// a resource. That is over when the upload was canceled, and also when the bundle was finalized
// and deleted since then.
func (deps ServerDeps) bundleAwaitsFinalization(ctx context.Context, root string, session domain.UploadSessionRecord, bundleID string) bool {
	results, ok := deps.Store.(uploadResultStore)
	if !ok || session.Status == "canceled" {
		return false
	}
	status, err := uploadResultStatus(ctx, results, root, bundleID)
	return err == nil && status == ""
}

// cancelUpload ends an upload and deletes what it has stored. What has become a resource stays, and
// once that is all of it the cancel is refused.
func (deps ServerDeps) cancelUpload(ctx context.Context, sessions uploadSessionStore, root string, session domain.UploadSessionRecord, principal requestPrincipal) (domain.UploadSessionRecord, error) {
	mayCancel := func(session domain.UploadSessionRecord) bool {
		return !uploadSessionTerminal(session.Status) ||
			session.Status == "completed" && deps.hasUnfinishedBundle(ctx, root, session)
	}
	if !mayCancel(session) {
		return session, store.Conflictf("upload session is %s", session.Status)
	}
	// Once all files have arrived, this folder is gone. The sweep goes by it if the server stops
	// between the lines below, so it has to be there before the session is called canceled.
	if err := os.MkdirAll(uploadSessionStagingRoot(root, session.SessionID), 0o755); err != nil {
		slog.WarnContext(ctx, "a canceled upload has no folder", "session_id", session.SessionID, "error", err)
	}
	unlock, err := lockUploadOutcome(ctx, root, session.SessionID)
	if err != nil {
		// The disk can be so full that the lock has no room, and a cancel makes some. No bundle
		// becomes a resource without the lock either.
		slog.WarnContext(ctx, "an upload is canceled without its lock", "session_id", session.SessionID, "error", err)
		unlock = func() {}
	}
	session, err = changeUploadSessionStatus(ctx, sessions, session, "canceled", "canceled by user", mayCancel)
	unlock()
	if err != nil {
		return session, err
	}
	deps.recordUploadSessionEvent(ctx, session, principal, "upload_session.canceled", nil)
	deps.removeCanceledUpload(ctx, root, session)
	return session, nil
}

// removeCanceledUpload deletes what a canceled upload has stored. The members of its bundles are
// out of the way when it returns. If that fails, the folder of the session stays, because it is
// what brings the sweep back to them.
func (deps ServerDeps) removeCanceledUpload(ctx context.Context, root string, session domain.UploadSessionRecord) {
	err := errors.New("the store cannot tell whether a bundle was finalized")
	if results, ok := deps.Store.(uploadResultStore); ok {
		err = setAsideCanceledBundles(ctx, results, root, session)
	}
	if err != nil {
		slog.WarnContext(ctx, "members of a canceled upload were not removed",
			"session_id", session.SessionID, "error", err)
		return
	}
	// A folder can have tens of thousands of files, and nobody has to wait until they are gone.
	go removeUploadChunks(ctx, session.SessionID, uploadSessionStagingRoot(root, session.SessionID))
}

// setAsideCanceledBundles puts the members that a canceled upload has already moved into its
// bundles back among its chunks, to be deleted with them. If the server stops before that, the
// sweep does it. A finalized bundle is a resource of its own by then and stays.
func setAsideCanceledBundles(ctx context.Context, results uploadResultStore, root string, session domain.UploadSessionRecord) error {
	var failures error
	for _, bundle := range sessionBundles(session) {
		if err := setAsideCanceledBundle(ctx, results, root, session.SessionID, bundle.ID); err != nil {
			failures = errors.Join(failures, fmt.Errorf("bundle %s: %w", bundle.ID, err))
		}
	}
	return failures
}

func setAsideCanceledBundle(ctx context.Context, results uploadResultStore, root string, sessionID string, bundleID string) error {
	relative, err := resourceBundleRelativeRoot(bundleID)
	if err != nil {
		return err
	}
	// Members are moved in and bundles are finalized under this lock.
	unlock := uploadBundleLocks.Lock(sessionID + "\x00" + bundleID)
	defer unlock()
	status, err := uploadResultStatus(ctx, results, root, bundleID)
	if err != nil || status != "" {
		return err
	}
	uploadRoot, err := os.OpenRoot(root)
	if err != nil {
		return err
	}
	defer uploadRoot.Close()
	staging := filepath.Join(uploadSessionsDir, safePathToken(sessionID))
	if err := uploadRoot.MkdirAll(staging, 0o755); err != nil {
		return err
	}
	err = uploadRoot.Rename(relative, filepath.Join(staging, "canceled-"+bundleID))
	if errors.Is(err, os.ErrNotExist) {
		return nil // no member was completed yet
	}
	return err
}

// settleFailedCatalogWrite decides about a stored file whose catalog entry could not be
// written, and returns the error for the client. Without an entry the file goes, because the
// next start would list it as one more resource. When the entry may be there, the file stays
// and a background worker finds out.
func (deps ServerDeps) settleFailedCatalogWrite(ctx context.Context, root string, record uploadedFileRecord, err error) error {
	var unknownOutcome *catalogWriteOutcomeUnknownError
	if errors.As(err, &unknownOutcome) {
		if intentErr := writeUploadCatalogReconciliationIntent(root, record); intentErr != nil {
			err = errors.Join(err, fmt.Errorf("persist catalog reconciliation intent: %w", intentErr))
		} else {
			deps.requestUploadCatalogReconciliation(root)
		}
		slog.ErrorContext(ctx, "upload catalog outcome is ambiguous; retaining owned bytes for reconciliation",
			"resource_id", record.FileID, "error", err)
		return err
	}
	if cleanupErr := rollbackUncatalogedUpload(ctx, root, record); cleanupErr != nil {
		return errors.Join(err, fmt.Errorf("uncataloged upload cleanup failed: %w", cleanupErr))
	}
	return err
}

// unfinishedUploadName matches a file in the upload root that is not whole yet. A crash can
// leave one there for good.
var unfinishedUploadName = regexp.MustCompile(`\.tmp-commit_[0-9a-f]{32}$`)

// storedUpload is a file that was copied into the upload root.
type storedUpload struct {
	size     int64
	sha256   string
	modified time.Time
}

// storeUpload copies a file to its place in the upload root. It gets its name only when it is
// whole and its owner is written down. The first listing after a start takes in every file
// that has one, and gives a file without an owner to the local user.
func storeUpload(root string, fileID string, originalName string, source io.Reader, metadata uploadMetadataRecord) (storedUpload, error) {
	target := filepath.Join(root, fileID+"__"+originalName)
	if !pathIsUnderRoot(root, target) {
		return storedUpload{}, errUnsafeArtifactPath
	}
	path := filepath.Join(root, fileID+".tmp-"+domain.NewID("commit"))
	destination, err := os.Create(path)
	if err != nil {
		return storedUpload{}, err
	}
	// Nothing is left to remove once the file has got its name.
	defer os.Remove(path)
	hasher := sha256.New()
	size, copyErr := io.Copy(io.MultiWriter(destination, hasher), source)
	info, statErr := destination.Stat()
	if err := errors.Join(copyErr, statErr, destination.Close()); err != nil {
		return storedUpload{}, err
	}
	if err := writeUploadMetadataRecord(root, fileID, metadata); err != nil {
		return storedUpload{}, err
	}
	if err := os.Rename(path, target); err != nil {
		return storedUpload{}, err
	}
	return storedUpload{size: size, sha256: hex.EncodeToString(hasher.Sum(nil)), modified: info.ModTime()}, nil
}
