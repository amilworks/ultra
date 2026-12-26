package httpapi

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"syscall"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// The files of a run lie below the artifact root, in one folder for each run. Code that a run executes writes there as
// well, so the server reaches these files only through os.Root: whatever links a folder holds, they lead nowhere
// outside of it.

var (
	errNoArtifactFile     = errors.New("artifact does not reference a downloadable file")
	errUnsafeArtifactPath = errors.New("artifact path escapes artifact root")
	errArtifactFileGone   = fmt.Errorf("the file of this artifact is not available: %w", fs.ErrNotExist)
)

// openArtifactFile opens the file that an artifact names. An artifact has up to three paths, and older ones are not
// always right: the first that leads to a file counts.
func openArtifactFile(artifactRoot string, artifact domain.ArtifactRecord) (*os.File, os.FileInfo, error) {
	root, err := filepath.Abs(artifactRoot)
	if err != nil {
		return nil, nil, err
	}
	problem := errNoArtifactFile
	for _, path := range []string{fileStoragePath(artifact.StorageURI), artifact.SourcePath, artifact.Path} {
		if path = strings.TrimSpace(path); path == "" {
			continue
		}
		file, info, err := openRunFile(root, artifact.RunID, path)
		if err == nil {
			return file, info, nil
		}
		if problem == errNoArtifactFile || problem == errUnsafeArtifactPath {
			problem = err
		}
	}
	return nil, nil, problem
}

// openRunFile opens a regular file for reading.
func openRunFile(root, runID, path string) (*os.File, os.FileInfo, error) {
	folder, name, err := openRunFolder(root, runID, path)
	if err != nil {
		return nil, nil, err
	}
	defer folder.Close()
	// Without O_NONBLOCK, a pipe would keep the request waiting for somebody to write into it.
	file, err := folder.OpenFile(name, os.O_RDONLY|syscall.O_NONBLOCK, 0)
	if err != nil {
		return nil, nil, artifactFileError(path, err)
	}
	info, err := file.Stat()
	if err == nil && !info.Mode().IsRegular() {
		err = fs.ErrNotExist
	}
	if err != nil {
		_ = file.Close()
		return nil, nil, artifactFileError(path, err)
	}
	return file, info, nil
}

// openRunFolder opens the folder below the artifact root that a path leads into, and gives the rest of the path. The
// path is absolute, or relative to the folder of the run.
func openRunFolder(root, runID, path string) (*os.Root, string, error) {
	if !filepath.IsAbs(path) {
		if !filepath.IsLocal(path) {
			return nil, "", errUnsafeArtifactPath
		}
		path = filepath.Join(root, runID, path)
	}
	name, err := filepath.Rel(root, path)
	if err != nil || !filepath.IsLocal(name) {
		return nil, "", errUnsafeArtifactPath
	}
	folder := root
	if first, rest, nested := strings.Cut(name, string(filepath.Separator)); nested {
		folder, name = filepath.Join(root, first), rest
	}
	opened, err := os.OpenRoot(folder)
	if err != nil {
		return nil, "", artifactFileError(path, err)
	}
	return opened, name, nil
}

// artifactFileError keeps the path on the server out of the answer.
func artifactFileError(path string, err error) error {
	if errors.Is(err, fs.ErrNotExist) {
		return errArtifactFileGone
	}
	slog.Warn("artifact file could not be opened", "path", path, "error", err)
	if !errors.As(err, new(syscall.Errno)) {
		return errUnsafeArtifactPath // os.Root says itself that a link leads out of the folder
	}
	return errors.New("the file of this artifact could not be read")
}

func writeArtifactFileError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, errNoArtifactFile), errors.Is(err, errUnsafeArtifactPath):
		writeError(w, http.StatusBadRequest, err)
	case errors.Is(err, fs.ErrNotExist):
		writeError(w, http.StatusNotFound, err)
	default:
		writeError(w, http.StatusInternalServerError, err)
	}
}

func (deps ServerDeps) serveArtifactRecord(w http.ResponseWriter, r *http.Request, artifact domain.ArtifactRecord) {
	file, info, err := openArtifactFile(deps.ArtifactRoot, artifact)
	if err != nil {
		writeArtifactFileError(w, err)
		return
	}
	defer file.Close()
	if artifact.MimeType != "" {
		w.Header().Set("Content-Type", artifact.MimeType)
	}
	http.ServeContent(w, r, info.Name(), info.ModTime(), file)
}

// removeRunFiles deletes everything that the runs of an erased conversation left below the artifact root: the files of
// their artifacts, those that never became one, and the captions of their figures.
//
// The conversation is already gone when this is called. What cannot be deleted costs disk space, and the log names it,
// but it does not make the deletion fail.
func (deps ServerDeps) removeRunFiles(ctx context.Context, erased domain.ErasedThread) {
	if strings.TrimSpace(deps.ArtifactRoot) == "" {
		return
	}
	root, err := filepath.Abs(deps.ArtifactRoot)
	failed := []error{err}
	for _, runID := range erased.RunIDs {
		failed = append(failed, removeRunFolder(root, runID), deps.captioner.forget(runID))
	}
	// Some older artifacts lie in other folders than that of their run.
	for _, address := range erased.ArtifactURIs {
		if path := fileStoragePath(address); path != "" {
			failed = append(failed, removeRunFile(root, path))
		}
	}
	if err := errors.Join(failed...); err != nil {
		slog.WarnContext(ctx, "files of a deleted conversation were not removed", "runs", erased.RunIDs, "error", err)
	}
}

func removeRunFolder(root, runID string) error {
	folder, err := os.OpenRoot(root)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	defer folder.Close()
	return folder.RemoveAll(runID)
}

func removeRunFile(root, path string) error {
	folder, name, err := openRunFolder(root, "", path)
	if err == nil {
		err = folder.Remove(name)
		_ = folder.Close()
	}
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	return err
}

func fileStoragePath(storageURI string) string {
	raw := strings.TrimSpace(storageURI)
	if raw == "" || !strings.HasPrefix(raw, "file://") {
		return ""
	}
	parsed, err := url.Parse(raw)
	if err != nil {
		return ""
	}
	return parsed.Path
}
