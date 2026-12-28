package httpapi

import (
	"archive/zip"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"mime"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/storedzip"
)

// An uploaded store is a folder. It is downloaded as one ZIP file, which is never written anywhere: the
// names and sizes are known from the upload, and so is the length of the ZIP file before anything is read.

// bundleArchivesKept is how many ZIP files the server remembers. With them it keeps the checksums of the
// files in them, which a download needs again if it broke off and goes on.
const bundleArchivesKept = 8

type bundleArchives struct {
	mu sync.Mutex
	// kept has the archives that were used last at the end.
	kept []bundleArchive
}

type bundleArchive struct {
	// tag names the bytes of the archive.
	tag string
	*storedzip.Archive
}

// serveBundleArchive sends a store. Whoever may download the resource was asked before.
func (deps ServerDeps) serveBundleArchive(
	w http.ResponseWriter, r *http.Request, root string, resource domain.ResourceRecord, path string,
) {
	directory, err := openBundleDirectory(root, path)
	if err != nil {
		writeStoreError(w, store.ErrNotFound)
		return
	}
	defer directory.Close()
	folder := bundleFolderName(resource)
	archive, err := deps.bundleArchives.of(directory, resource, folder)
	if err != nil {
		writeError(w, http.StatusInternalServerError, lensPlainError(err))
		return
	}
	reader := archive.Read(r.Context(), func(file storedzip.File) (storedzip.Content, error) {
		content, info, err := openLensFile(directory, strings.TrimPrefix(file.Name, folder+"/"))
		if err != nil {
			return nil, err
		}
		if info.Size() != file.Size {
			_ = content.Close()
			return nil, errLensDamaged
		}
		return content, nil
	})
	defer reader.Close()
	header := w.Header()
	header.Set("Content-Type", "application/zip")
	header.Set("Content-Disposition", mime.FormatMediaType("attachment", map[string]string{
		"filename": bundleArchiveName(resource),
	}))
	header.Set("X-Content-Type-Options", "nosniff")
	header.Set("ETag", archive.tag)
	http.ServeContent(w, r, "", resource.CreatedAt, reader)
	// The answer then ends before its length, so that nobody takes the file for a whole one.
	if err := reader.Err(); err != nil && r.Context().Err() == nil {
		slog.ErrorContext(r.Context(), "a store could not be sent as a whole",
			"resource_id", resource.ResourceID, "error", lensPlainError(err))
	}
}

// addBundle writes a store into the archive of a folder of resources, and says whether all of its files were
// there. An error is one of the archive, or of a file that broke off in it, and spoils the archive.
func addBundle(
	archive *zip.Writer, root string, resource domain.ResourceRecord, path, folder string,
) (isWhole bool, err error) {
	directory, err := openBundleDirectory(root, path)
	if err != nil {
		return false, nil
	}
	defer directory.Close()
	files, _, err := bundleFiles(directory, strings.ToLower(resource.SHA256))
	isWhole = err == nil
	for _, file := range files {
		content, info, err := openLensFile(directory, file.Name)
		if err != nil {
			isWhole = false
			continue
		}
		isWhole = isWhole && info.Size() == file.Size
		entry, err := archive.Create(folder + "/" + file.Name)
		if err == nil {
			_, err = io.Copy(entry, content)
		}
		_ = content.Close()
		if err != nil {
			return false, err
		}
	}
	return isWhole, nil
}

func openBundleDirectory(root, path string) (*os.Root, error) {
	relative, ok := relativePathUnderRoot(root, path)
	if !ok {
		return nil, fs.ErrNotExist
	}
	uploads, err := os.OpenRoot(root)
	if err != nil {
		return nil, err
	}
	defer uploads.Close()
	return openLensDirectory(uploads, filepath.ToSlash(relative))
}

// notInBundleNames are the characters that sanitizeBundleSegment refuses.
var notInBundleNames = regexp.MustCompile(`[^A-Za-z0-9._-]`)

// bundleFolderName is the folder in the ZIP file. It has to be one that can be uploaded again, also if
// somebody has given the store another name.
func bundleFolderName(resource domain.ResourceRecord) string {
	name := notInBundleNames.ReplaceAllString(bundleName(resource), "_")
	if !strings.HasSuffix(strings.ToLower(name), ".zarr") {
		name += ".zarr"
	}
	return name
}

// bundleArchiveName leaves the ending of the store out. Programs that unpack a file often put what is in it
// into a folder with the name of the file, and that folder must not look like a store.
func bundleArchiveName(resource domain.ResourceRecord) string {
	name := bundleName(resource)
	for _, ending := range []string{".zarr", ".ome"} {
		if cut := len(name) - len(ending); cut > 0 && strings.EqualFold(name[cut:], ending) {
			name = name[:cut]
		}
	}
	return name + ".zip"
}

func bundleName(resource domain.ResourceRecord) string {
	if name := strings.TrimSpace(resource.OriginalName); name != "" {
		return name
	}
	return resource.ResourceID
}

// of finds the archive of a store, or lays it out.
func (archives *bundleArchives) of(
	directory *os.Root, resource domain.ResourceRecord, folder string,
) (bundleArchive, error) {
	files, version, err := bundleFiles(directory, strings.ToLower(resource.SHA256))
	if err != nil {
		return bundleArchive{}, err
	}
	// The number changes with the way in which the bytes of an archive follow from its files.
	tag := fmt.Sprintf(`"%.16x"`, sha256.Sum256(fmt.Appendf(nil, "1:%s:%s:%d:%s",
		resource.ResourceID, folder, resource.CreatedAt.Unix(), version)))
	archives.mu.Lock()
	defer archives.mu.Unlock()
	known := slices.IndexFunc(archives.kept, func(kept bundleArchive) bool { return kept.tag == tag })
	if known >= 0 {
		archive := archives.kept[known]
		archives.kept = append(slices.Delete(archives.kept, known, known+1), archive)
		return archive, nil
	}
	for index := range files {
		files[index].Name = folder + "/" + files[index].Name
	}
	laidOut, err := storedzip.New(files, resource.CreatedAt)
	if err != nil {
		return bundleArchive{}, err
	}
	archive := bundleArchive{tag, laidOut}
	if len(archives.kept) == bundleArchivesKept {
		archives.kept = slices.Delete(archives.kept, 0, 1)
	}
	archives.kept = append(archives.kept, archive)
	return archive, nil
}

// bundleFiles says which files a store has, sorted by their paths, and what names the state that they are
// in. The list of the upload knows that. A store that has none, or has lost it, is looked through.
func bundleFiles(directory *os.Root, digest string) (files []storedzip.File, version string, err error) {
	if list, err := readLensList(directory, digest); err == nil {
		var manifest bundleTreeManifest
		if err := json.Unmarshal(list, &manifest); err != nil {
			return nil, "", err
		}
		for _, entry := range manifest.Entries {
			files = append(files, storedzip.File{Name: entry.Path, Size: entry.SizeBytes})
		}
		return files, digest, nil
	}
	state := sha256.New()
	err = fs.WalkDir(directory.FS(), ".", func(path string, entry fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if !entry.Type().IsRegular() || path == treeManifestPath {
			return nil
		}
		// An entry finds its file by a path, which some versions of Go get wrong for a folder in a folder.
		info, err := directory.Lstat(path)
		if err != nil {
			return err
		}
		files = append(files, storedzip.File{Name: path, Size: info.Size()})
		fmt.Fprintf(state, "%s:%d:%d\n", path, info.Size(), info.ModTime().UnixNano())
		return nil
	})
	slices.SortFunc(files, func(a, b storedzip.File) int { return strings.Compare(a.Name, b.Name) })
	return files, fmt.Sprintf("%x", state.Sum(nil)), err
}
