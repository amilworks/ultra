package httpapi

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/go-chi/chi/v5"
)

// lensPresentation is part of every address below the store. It has to grow whenever
// the same file is presented in another way, such as with other chunks: a browser would
// otherwise combine chunks it kept with the new description. With 2 came the computed levels, with 3
// more distances, by which these are made, with 4 some of the distances changed, with 5 some planes
// became depth that had been channels, and it was left to the reader which channels are on at first,
// with 6 and 7 it changed which pages of a TIFF are levels, slices and pictures. With 8 the names and
// colours of the channels went from the metadata into the document, pages that may be smaller copies are
// compared, and PNG files are turned too. With 9 level 0 came in other chunks as well, for slices
// across x and y. With 10 the tiles of flat pictures became as long as the blocks of the reader, or
// twice that.
const lensPresentation = 10

// lensImmutable is safe because another content gets another address.
const lensImmutable = "private, max-age=604800, immutable"

// lensUnproven is for what comes from a file whose checksum has not been compared yet.
const lensUnproven = "no-store"

// lensStateHeader says why there is no such object, or not yet, although nothing is wrong.
const (
	lensStateHeader     = "X-Ultra-Lens"
	lensStateAbsent     = "absent"
	lensStateSuperseded = "superseded"
	lensStatePreparing  = "preparing"
)

var (
	// errLensPath is the error for a path that leaves its store or runs over a link.
	errLensPath = errors.New("the path is not part of the store")
	// errLensSuperseded is the error for an address from before the file or its presentation
	// changed.
	errLensSuperseded = errors.New("the file is not presented at this address any more")
	// errLensBusy asks the client to come back, because too many bytes are in memory.
	errLensBusy = errors.New("too much is in memory at the moment")
	// errLensDamaged means that the platform lost or changed a part of an upload, and
	// errLensChanged the same for an upload that is a single file.
	errLensDamaged = errors.New("the stored upload is damaged")
	errLensChanged = errors.New("the stored file has another size than the upload had")
	// errLensAbsent means that a file does not contain a part that its description counts.
	errLensAbsent = errors.New("the file does not contain this part")
	// errLensPart means that a file was uploaded with a part that cannot be decoded.
	errLensPart = errors.New("this part of the file is damaged")
)

// lensSource is an upload the caller may read.
type lensSource struct {
	record resourceRecord
	format string
	// digest and bytes are what the catalogue holds: of the file, or of a bundle's tree manifest.
	// For a copy that the platform made they come from its description.
	digest string
	bytes  int64
	// uploads is the directory that holds all uploads, uploadRoot its path, and path the
	// place of this upload in it.
	uploads    *os.Root
	uploadRoot string
	path       string
	// hasCopies means that the engine may show copies in place of files that it does not read.
	hasCopies bool
	// isForList means that nothing but its small picture is wanted.
	isForList bool
	// content is the one of the store that the request asks for a part of. A request for the document has none.
	content string
	// opened is the upload if somebody has looked into it, until open hands it out.
	opened *os.File
	info   fs.FileInfo
}

// openLensSource finds the file of an authorised request. The error is a lensRefusal if
// the engine does not open it.
func (deps ServerDeps) openLensSource(authorization uploadServingAuthorization) (*lensSource, error) {
	path, err := authorization.resolveStoragePath()
	if err != nil {
		return nil, err
	}
	return deps.lensSourceOf(authorization.record, path)
}

// lensSourceOf is openLensSource for an upload whose place is known.
func (deps ServerDeps) lensSourceOf(record resourceRecord, path string) (*lensSource, error) {
	if !deps.LensEngineEnabled {
		return nil, lensUnsupported(lensReasonDisabled)
	}
	root, err := deps.resolvedUploadRoot()
	if err != nil {
		return nil, err
	}
	relative, ok := relativePathUnderRoot(root, path)
	if !ok {
		return nil, errLensPath
	}
	uploads, err := os.OpenRoot(root)
	if err != nil {
		return nil, err
	}
	source := &lensSource{
		record:     record,
		digest:     strings.ToLower(strings.TrimSpace(record.SHA256)),
		bytes:      record.SizeBytes,
		uploads:    uploads,
		uploadRoot: root,
		path:       filepath.ToSlash(relative),
		hasCopies:  deps.opensLensFormat(lensFormatConverted),
	}
	if source.format, err = deps.lensFormat(source); err != nil {
		source.close()
		return nil, err
	}
	return source, nil
}

func (source *lensSource) close() {
	if source.opened != nil {
		_ = source.opened.Close()
	}
	_ = source.uploads.Close()
}

// filePath is the place of the upload for the helpers that take a path.
func (source *lensSource) filePath() string {
	return filepath.Join(source.uploadRoot, filepath.FromSlash(source.path))
}

// look returns the format that the first bytes of an upload stand for, or nothing if it is another one. If
// they cannot be read, its name counts, and whoever opens the file finds out what is wrong.
func (source *lensSource) look(named string) string {
	file, info, err := source.open()
	if err != nil {
		return named
	}
	source.opened, source.info = file, info
	var start [8]byte
	if _, err := file.ReadAt(start[:], 0); err != nil {
		return named
	}
	return lensFormatByStart(start[:])
}

// open opens an upload that is a single file, or a copy of it.
func (source *lensSource) open() (*os.File, fs.FileInfo, error) {
	if file := source.opened; file != nil {
		source.opened = nil
		return file, source.info, nil
	}
	file, info, err := openLensFile(source.uploads, source.path)
	if err == nil && source.bytes > 0 && info.Size() != source.bytes {
		_ = file.Close()
		return nil, nil, errLensChanged
	}
	return file, info, err
}

// lensVersion names the bytes that a stored file has now. Nothing changes a file after its upload, but
// a broken disk or a restored backup can. Then what was kept of the old bytes must not be mixed with
// the new ones. The times of an uncompressed copy say when it was used, and count for nothing.
func lensVersion(digest string, info fs.FileInfo, isUnpacked bool) string {
	generation, _ := fileGeneration(info)
	if isUnpacked {
		generation.MtimeNS, generation.CtimeNS = 0, 0
	}
	return generationCacheKey(digest, generation)
}

// shownVersion changes with the upload and with the copy that may be shown in its place. Neither of them is
// opened for that.
func (source *lensSource) shownVersion() (string, error) {
	info, err := source.uploads.Stat(source.path)
	if err != nil {
		return "", err
	}
	version := lensVersion(source.digest, info, false)
	written, err := regularFileInfo(derivedPyramidManifestPath(source.uploadRoot, source.record.FileID))
	if err == nil {
		version = lensVersion(version, written, false)
	}
	return version, nil
}

// lensContent names what the addresses below a store stand for: the bytes with this digest, as
// they are presented now.
func lensContent(digest string) string {
	sum := sha256.Sum256(fmt.Appendf(nil, "%s:%d", digest, lensPresentation))
	return hex.EncodeToString(sum[:])[:16]
}

// lensStoreAddress is relative to the address of the document.
func lensStoreAddress(digest string) string {
	return "lens/store/" + lensContent(digest) + "/"
}

// handleServeUploadLensStore sends one object of the store: a file of a bundle as it was uploaded,
// or a part of any other file as a Zarr chunk.
func (deps ServerDeps) handleServeUploadLensStore(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	authorization, ok := deps.authorizeUploadServingRequest(w, r)
	if !ok {
		return
	}
	source, err := deps.openLensSource(authorization)
	if err != nil {
		writeLensStoreError(w, r, err)
		return
	}
	defer source.close()
	w = lensSender{w, deps.lens.sendPatience}
	content, path := chi.URLParam(r, "content"), chi.URLParam(r, "*")
	switch {
	case !isLensStorePath(path):
		err = errLensPath
	case source.format == lensFormatOMEZarr:
		err = deps.lens.serveBundleFile(w, r, source, content, path)
	case source.format == lensFormatVideo && strings.HasPrefix(path, lensVideoFolder):
		err = deps.lens.serveVideoPart(w, r, source, content, path)
	default:
		err = deps.lens.serveFileObject(w, r, source, content, path)
	}
	if err != nil {
		writeLensStoreError(w, r, err)
	}
}

func writeLensStoreError(w http.ResponseWriter, r *http.Request, err error) {
	if r.Context().Err() != nil {
		writeLensGivenUp(w)
		return
	}
	var refusal lensRefusal
	var preparing lensPreparing
	isRefused := errors.As(err, &refusal)
	switch {
	case errors.Is(err, errLensPart), isRefused && refusal.status == http.StatusUnprocessableEntity:
		// Nobody has an address in a damaged file, except if it was not always damaged.
		writeError(w, http.StatusUnprocessableEntity, errLensPart)
	case errors.Is(err, errLensSuperseded), isRefused:
		// Whoever has an address in a file that is not shown has had it since before a setting was
		// changed. The document leads on from there.
		w.Header().Set(lensStateHeader, lensStateSuperseded)
		writeError(w, http.StatusNotFound, errLensSuperseded)
	case errors.Is(err, errLensPath), errors.Is(err, fs.ErrNotExist), errors.Is(err, store.ErrNotFound):
		writeError(w, http.StatusNotFound, errors.New("the store has no such object"))
	case errors.As(err, &preparing):
		w.Header().Set(lensStateHeader, lensStatePreparing)
		writeLensBusy(w, err)
	case errors.Is(err, errLensBusy):
		writeLensBusy(w, err)
	default:
		writeLensFailure(w, r, err)
	}
}

// isLensStorePath reports whether a path is spelled the way the tree manifest spells it,
// which leaves nothing in it to interpret. The manifest itself is the platform's own file
// and no part of the store.
func isLensStorePath(path string) bool {
	clean, ok := sanitizeBundleRelPath(path)
	return ok && clean == path && path != treeManifestPath
}
