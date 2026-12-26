package httpapi

import (
	"archive/zip"
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"github.com/go-chi/chi/v5"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func (deps ServerDeps) handleDownloadResourceCollection(w http.ResponseWriter, r *http.Request) {
	root, err := deps.resolvedUploadRoot()
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	reader := resources.Owner(principalFromRequest(r))
	folder, files, err := deps.resources.Select(r.Context(), reader, chi.URLParam(r, "collection_id"))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	name := cmp.Or(strings.TrimSpace(folder.Name), folder.CollectionID)
	w.Header().Set("Content-Type", "application/zip")
	w.Header().Set("Content-Disposition", fmt.Sprintf("attachment; filename=%q", name+".zip"))
	w.WriteHeader(http.StatusOK)
	if err := deps.writeFolder(r.Context(), w, root, reader, files); err != nil {
		if r.Context().Err() == nil { // a client that left is no failure
			slog.WarnContext(r.Context(), "a folder download was cut off", "collection_id", folder.CollectionID, "error", err)
		}
		// The status is out. Only a broken connection still tells the client that this is not everything.
		panic(http.ErrAbortHandler)
	}
}

// writeFolder writes files as a zip. The table of its entries comes last: an archive that broke off has none, and no
// program takes it for complete.
func (deps ServerDeps) writeFolder(ctx context.Context, w io.Writer, root string, reader resources.Owner, files []domain.ResourceRecord) error {
	archive := folderArchive{zip: zip.NewWriter(w), names: map[string]int{}}
	disk := os.DirFS(root)
	for _, file := range files {
		name := archive.unique(cmp.Or(strings.TrimSpace(file.OriginalName), file.ResourceID))
		path, err := deps.pathInFolder(ctx, root, reader, file)
		if errors.Is(err, store.ErrNotFound) {
			archive.leaveOut(name, fmt.Errorf("resource %s: %w", file.ResourceID, err))
			continue
		}
		if err == nil {
			err = archive.add(name, disk, path)
		}
		if err != nil {
			return err
		}
	}
	return archive.finish(ctx)
}

// pathInFolder returns where a file of a folder is, below root. The file may have been deleted, or be shared no longer,
// since the download began.
func (deps ServerDeps) pathInFolder(ctx context.Context, root string, reader resources.Owner, file domain.ResourceRecord) (string, error) {
	file, err := deps.Store.GetResourceForUser(ctx, file.ResourceID, reader.UserID, reader.OrgID)
	if err != nil {
		return "", err
	}
	path, err := resolveCatalogResourcePath(root, file)
	if err != nil {
		return "", err
	}
	return filepath.Rel(root, path)
}

// folderArchive is a zip that knows which files are missing in it, and why the first of them is.
type folderArchive struct {
	zip     *zip.Writer
	names   map[string]int
	missing []string
	cause   error
}

// unique returns the name for an entry: files of a folder can have the same one.
func (archive *folderArchive) unique(name string) string {
	count := archive.names[name]
	archive.names[name]++
	if count == 0 {
		return name
	}
	extension := filepath.Ext(name)
	return fmt.Sprintf("%s (%d)%s", strings.TrimSuffix(name, extension), count, extension)
}

func (archive *folderArchive) leaveOut(name string, err error) {
	archive.missing = append(archive.missing, name)
	if archive.cause == nil {
		archive.cause = err
	}
}

// add writes the file at path, or each file of a scan that is stored as a folder. One that cannot be opened is left
// out. One that breaks off after its beginning cannot be taken back, and with it the archive ends.
func (archive *folderArchive) add(name string, disk fs.FS, path string) error {
	return fs.WalkDir(disk, path, func(at string, found fs.DirEntry, err error) error {
		if err == nil && !found.Type().IsRegular() {
			return nil
		}
		entryName := name + strings.TrimPrefix(at, path)
		var file fs.File
		if err == nil {
			file, err = disk.Open(at)
		}
		if err != nil {
			archive.leaveOut(entryName, err)
			return nil
		}
		defer file.Close()
		entry, err := archive.zip.Create(entryName)
		if err == nil {
			_, err = io.Copy(entry, file)
		}
		return err
	})
}

// finish says what is missing and ends the archive.
func (archive *folderArchive) finish(ctx context.Context) error {
	if len(archive.missing) > 0 {
		slog.WarnContext(ctx, "files are missing in a folder download", "count", len(archive.missing), "error", archive.cause)
		note, err := archive.zip.Create(archive.unique("SKIPPED.txt"))
		if err == nil {
			_, err = fmt.Fprintf(note, "These files could not be read and are missing here:\n%s\n", strings.Join(archive.missing, "\n"))
		}
		if err != nil {
			return err
		}
	}
	return archive.zip.Close()
}
