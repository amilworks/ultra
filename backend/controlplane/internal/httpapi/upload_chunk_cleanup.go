package httpapi

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// uploadSessionsDir holds the chunks of uploads below the upload root, in one folder for
// each session and in there one for each file.
const uploadSessionsDir = ".upload_sessions"

// loggedUploadNames limits how many names one log line carries.
const loggedUploadNames = 10

// uploadResultStore tells what has become of the resource of an upload.
type uploadResultStore interface {
	GetResourceForUser(context.Context, string, string, string) (domain.ResourceRecord, error)
	GetResourceLifecycleStatus(context.Context, string) (string, bool, error)
}

// removeCompletedFileChunks deletes the chunks of a file that is recorded as completed.
// They are only a second copy by then: a repeated completion answers from the catalog, and
// a bundle is finalized from its own tree. When the finished file is damaged they are the
// only copy, and stay.
func (deps ServerDeps) removeCompletedFileChunks(ctx context.Context, root string, session domain.UploadSessionRecord, file domain.UploadSessionFileRecord) {
	dir := uploadSessionFileStagingDir(root, session.SessionID, file.FileToken)
	if _, err := os.Lstat(dir); err == nil {
		results, ok := deps.Store.(uploadResultStore)
		if !ok {
			return
		}
		inPlace, err := finishedUploadInPlace(ctx, results, root, session, file)
		if err != nil {
			slog.WarnContext(ctx, "upload chunks were not removed", "session_id", session.SessionID, "error", err)
			return
		}
		if !inPlace {
			slog.WarnContext(ctx, "upload chunks were kept: the finished file is missing or has another size",
				"session_id", session.SessionID, "file_token", file.FileToken, "resource_id", file.ResourceID)
			return
		}
	}
	removeUploadChunks(ctx, session.SessionID, dir)
	if uploadSessionTerminal(session.Status) {
		// This fails while another file still has chunks in there, and is meant to.
		_ = os.Remove(uploadSessionStagingRoot(root, session.SessionID))
	}
}

// removeUploadChunks logs a failure instead of returning it, because the request has done
// its work by now. The sweep tries again once the session has ended.
func removeUploadChunks(ctx context.Context, sessionID string, dir string) {
	if err := os.RemoveAll(dir); err != nil {
		slog.WarnContext(ctx, "upload chunks were not removed", "session_id", sessionID, "error", err)
	}
}

// finishedUploadInPlace reports whether the file that a completed upload was joined into is
// still there with all of its bytes.
func finishedUploadInPlace(ctx context.Context, results uploadResultStore, root string, session domain.UploadSessionRecord, file domain.UploadSessionFileRecord) (bool, error) {
	if _, _, isMember := bundleMemberTarget(root, session, file); isMember {
		_, inPlace := bundleMemberInPlace(root, session, file)
		return inPlace, nil
	}
	if storedFileHasSize(filepath.Join(root, file.ResourceID+"__"+safeOriginalFilename(file.OriginalName)), file.SizeBytes) {
		return true, nil
	}
	// Content that was known already can lie under another name.
	resource, err := results.GetResourceForUser(ctx, file.ResourceID, session.OwnerUserID, session.OwnerOrgID)
	if errors.Is(err, store.ErrNotFound) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	path, err := resolveCatalogResourcePath(root, resource)
	return err == nil && storedFileHasSize(path, file.SizeBytes), nil
}

// bundleMemberInPlace returns the bundle of a completed member, if the member still lies in
// its tree with all of its bytes.
func bundleMemberInPlace(root string, session domain.UploadSessionRecord, file domain.UploadSessionFileRecord) (bundleInfo, bool) {
	path, bundle, isMember := bundleMemberTarget(root, session, file)
	if !isMember {
		return bundleInfo{}, false
	}
	// Finalizing a bundle writes a manifest of its own over an uploaded one.
	if path == filepath.Join(bundleDirPath(root, bundle), treeManifestPath) {
		info, err := os.Lstat(path)
		return bundle, err == nil && info.Mode().IsRegular()
	}
	return bundle, storedFileHasSize(path, file.SizeBytes)
}

func storedFileHasSize(path string, size int64) bool {
	info, err := os.Lstat(path)
	return err == nil && info.Mode().IsRegular() && info.Size() == size
}

// uploadResultStatus returns the status of a resource, whoever owns it. It is empty for one
// that the catalog has never known. A purged resource has left the catalog, but its
// tombstone tells that it was there.
func uploadResultStatus(ctx context.Context, results uploadResultStore, root string, resourceID string) (string, error) {
	status, found, err := results.GetResourceLifecycleStatus(ctx, resourceID)
	if err != nil || found {
		return status, err
	}
	uploadRoot, err := os.OpenRoot(root)
	if err != nil {
		return "", err
	}
	defer uploadRoot.Close()
	purged, err := resourceFilesystemPermanentlyTombstoned(uploadRoot, resourceID)
	if err != nil || !purged {
		return "", err
	}
	return domain.ResourceStatusDeleted, nil
}

// UploadChunkGCStore is what the sweep asks before it removes something. It has to know
// every session, whoever owns it. Sessions that do not exist are missing from the answer.
type UploadChunkGCStore interface {
	UploadSessionsByID(context.Context, []string) (map[string]domain.UploadSessionRecord, error)
	ListUploadSessionFiles(context.Context, string) ([]domain.UploadSessionFileRecord, error)
	GetResourceForUser(context.Context, string, string, string) (domain.ResourceRecord, error)
	GetResourceLifecycleStatus(context.Context, string) (string, bool, error)
}

var (
	_ UploadChunkGCStore = (*store.PostgresStore)(nil)
	_ UploadChunkGCStore = (*store.MemoryStore)(nil)
)

// uploadChunkSweeper removes the chunks that a crash, a failed removal or a late request
// has left on the disk although their upload has ended.
type uploadChunkSweeper struct {
	store UploadChunkGCStore
	root  string
	// batch is how many sessions are looked up in the store at a time.
	batch   int
	unknown reportedNames
	damaged reportedNames
}

// uploadChunkSweepResult names what was left alone. A name is listed by the first pass that
// sees it.
type uploadChunkSweepResult struct {
	removed int
	// unknown are entries that no session of the store owns.
	unknown []string
	// damaged are completed files, as session/file, that are not stored as they should be.
	// Their chunks can be the only whole copy.
	damaged []string
}

// sweep deletes what is left of sessions that the store calls completed or canceled, one
// after the other. An ended session takes no more chunks, so nothing can need them unless
// the finished file is damaged. The sweep works below a root that no link leads out of, and
// everything that is not a folder of a known session stays.
func (s *uploadChunkSweeper) sweep(ctx context.Context) (uploadChunkSweepResult, error) {
	var result uploadChunkSweepResult
	uploadRoot, err := os.OpenRoot(s.root)
	if errors.Is(err, os.ErrNotExist) {
		return result, nil
	}
	if err != nil {
		return result, err
	}
	defer uploadRoot.Close()
	info, err := uploadRoot.Lstat(uploadSessionsDir)
	if errors.Is(err, os.ErrNotExist) {
		return result, nil
	}
	if err != nil {
		return result, err
	}
	if !info.IsDir() {
		result.unknown = s.unknown.fresh([]string{uploadSessionsDir})
		return result, nil
	}
	sessions, err := uploadRoot.OpenRoot(uploadSessionsDir)
	if err != nil {
		return result, err
	}
	defer sessions.Close()
	entries, err := fs.ReadDir(sessions.FS(), ".")
	if err != nil {
		return result, err
	}
	var names, unknown, damaged []string
	for _, entry := range entries {
		// The store is only asked for names that the server could have given. A name with
		// broken characters would make the lookup of a whole batch fail.
		if name := entry.Name(); entry.IsDir() && safePathToken(name) == name {
			names = append(names, name)
		} else {
			unknown = append(unknown, name)
		}
	}

	failed := 0
	var firstFailure error
	for batch := range slices.Chunk(names, s.batch) {
		known, err := s.store.UploadSessionsByID(ctx, batch)
		if err != nil {
			return result, err
		}
		for _, name := range batch {
			session, ok := known[name]
			if !ok {
				unknown = append(unknown, name)
				continue
			}
			if !uploadSessionTerminal(session.Status) {
				continue
			}
			if err := ctx.Err(); err != nil {
				return result, err
			}
			kept, err := s.removeSession(ctx, sessions, name, session)
			damaged = append(damaged, kept...)
			if err != nil {
				failed++
				if firstFailure == nil {
					firstFailure = err
				}
			} else if len(kept) == 0 {
				result.removed++
			}
		}
	}
	result.unknown = s.unknown.fresh(unknown)
	result.damaged = s.damaged.fresh(damaged)
	if failed > 0 {
		return result, fmt.Errorf("%d folders were not removed, the first: %w", failed, firstFailure)
	}
	return result, nil
}

// removeSession deletes the folder of an ended session. It returns the files whose chunks
// it has kept, and leaves the folder with them.
func (s *uploadChunkSweeper) removeSession(ctx context.Context, sessions *os.Root, name string, session domain.UploadSessionRecord) ([]string, error) {
	if session.Status != "completed" {
		// The cancel can have stopped before the members of its bundles were in here.
		if err := setAsideCanceledBundles(ctx, s.store, s.root, session); err != nil {
			return nil, err
		}
		return nil, sessions.RemoveAll(name)
	}
	entries, err := fs.ReadDir(sessions.FS(), name)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	files, err := s.store.ListUploadSessionFiles(ctx, session.SessionID)
	if err != nil {
		return nil, err
	}
	byToken := make(map[string]domain.UploadSessionFileRecord, len(files))
	for _, file := range files {
		byToken[safePathToken(file.FileToken)] = file
	}
	var kept []string
	var failures error
	for _, entry := range entries {
		path := filepath.Join(name, entry.Name())
		if file, ok := byToken[entry.Name()]; ok {
			needed, err := s.chunksAreNeeded(ctx, session, file)
			if err != nil {
				return kept, errors.Join(failures, err)
			}
			if needed {
				kept = append(kept, path)
				continue
			}
		}
		failures = errors.Join(failures, sessions.RemoveAll(path))
	}
	if len(kept) > 0 || failures != nil {
		return kept, failures
	}
	return nil, sessions.RemoveAll(name)
}

// chunksAreNeeded reports whether the chunks of a file in a completed session can be the only
// whole copy of it.
func (s *uploadChunkSweeper) chunksAreNeeded(ctx context.Context, session domain.UploadSessionRecord, file domain.UploadSessionFileRecord) (bool, error) {
	if file.Status != "completed" {
		return file.SizeBytes > 0, nil
	}
	inPlace, err := finishedUploadInPlace(ctx, s.store, s.root, session, file)
	if err != nil || inPlace {
		return false, err
	}
	// Whoever has deleted the resource does not want the chunks either.
	status, err := uploadResultStatus(ctx, s.store, s.root, file.ResourceID)
	return status == "" || status == domain.ResourceStatusActive, err
}

// reportedNames remembers what the log has named, so that it does not name it in every pass.
type reportedNames map[string]bool

// fresh returns the names that no earlier pass has reported. It forgets the ones that are
// gone, so it never remembers more than there is on the disk.
func (reported *reportedNames) fresh(names []string) []string {
	var fresh []string
	present := make(reportedNames, len(names))
	for _, name := range names {
		present[name] = true
		if !(*reported)[name] {
			fresh = append(fresh, name)
		}
	}
	*reported = present
	return fresh
}

// warnUploadNames logs how many names there are and the first of them.
func warnUploadNames(ctx context.Context, message string, names []string) {
	if count := len(names); count > 0 {
		slog.WarnContext(ctx, message, "entries", count, "names", names[:min(count, loggedUploadNames)])
	}
}

// RunUploadChunkGC sweeps once at the start and then at every interval until ctx is
// canceled. It is always on: it removes nothing but second copies of finished uploads and
// what was sent for canceled ones.
func RunUploadChunkGC(ctx context.Context, store UploadChunkGCStore, root string, interval time.Duration, batch int) {
	if interval <= 0 {
		interval = time.Hour
	}
	if batch <= 0 {
		batch = 200
	}
	sweeper := &uploadChunkSweeper{store: store, root: root, batch: batch}
	sweep := func() {
		result, err := sweeper.sweep(ctx)
		if result.removed > 0 {
			slog.InfoContext(ctx, "upload chunk gc run", "removed_sessions", result.removed)
		}
		warnUploadNames(ctx, "upload chunk gc: left alone what belongs to no known session", result.unknown)
		warnUploadNames(ctx, "upload chunk gc: kept the chunks of completed files that are missing or have another size", result.damaged)
		if err != nil && ctx.Err() == nil {
			slog.WarnContext(ctx, "upload chunk gc run failed", "error", err)
		}
	}
	sweep()
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			sweep()
		}
	}
}
