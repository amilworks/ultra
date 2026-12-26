package httpapi

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"strings"
)

// serveBundleFile sends a file of an OME-Zarr store.
func (engine *lensEngine) serveBundleFile(
	w http.ResponseWriter, r *http.Request, source *lensSource, content, path string,
) error {
	if content != lensContent(source.digest) {
		return errLensSuperseded
	}
	bundle, err := engine.openBundle(r.Context(), source)
	if err != nil {
		return err
	}
	defer bundle.close()
	file, info, err := openLensFile(bundle.directory, path)
	if errors.Is(err, fs.ErrNotExist) {
		return answerMissing(w, bundle, path)
	}
	if err != nil {
		return err
	}
	defer file.Close()
	if err := bundle.checkSize(path, info.Size()); err != nil {
		return err
	}
	return serveLensObject(w, r, file, lensImmutable)
}

// answerMissing tells a chunk the store never had, because it holds only the fill value,
// from one that got lost.
func answerMissing(w http.ResponseWriter, bundle *lensBundle, path string) error {
	if err := bundle.checkAbsent(path); err != nil {
		return err
	}
	answerAbsent(w)
	return nil
}

// lensBundle is an OME-Zarr store as it lies on the disk.
type lensBundle struct {
	directory *os.Root
	// list has the names and sizes of all files, written at upload.
	list func() ([]byte, error)
}

// openBundle opens a store. Every part of it is looked up in its list, so that is kept in memory.
func (engine *lensEngine) openBundle(ctx context.Context, source *lensSource) (*lensBundle, error) {
	directory, err := openLensDirectory(source.uploads, source.path)
	if err != nil {
		return nil, err
	}
	key := lensPartKey{version: source.digest, path: treeManifestPath}
	return &lensBundle{directory: directory, list: func() ([]byte, error) {
		return engine.kept(ctx, key, 0, func(context.Context) ([]byte, error) {
			return readLensList(directory, source.digest)
		})
	}}, nil
}

func (bundle *lensBundle) close() {
	_ = bundle.directory.Close()
}

// checkSize fails if a file has another size than it was uploaded with. If the store has lost its list,
// nobody knows that, and what is there is sent.
func (bundle *lensBundle) checkSize(path string, size int64) error {
	list, err := bundle.list()
	if errors.Is(err, errLensDamaged) {
		return nil
	}
	if err != nil {
		return err
	}
	_, entry, _ := bytes.Cut(list, []byte(lensListed(path)))
	if !bytes.HasPrefix(entry[min(hex.EncodedLen(sha256.Size), len(entry)):], fmt.Appendf(nil, `","size_bytes":%d}`, size)) {
		return errLensDamaged
	}
	return nil
}

// checkAbsent fails if one of the paths was uploaded, since then the file got lost.
func (bundle *lensBundle) checkAbsent(paths ...string) error {
	for _, path := range paths {
		uploaded, err := bundle.wasUploaded(path)
		if err != nil {
			return err
		}
		if uploaded {
			return errLensDamaged
		}
	}
	return nil
}

// wasUploaded looks a path up in the list. One that ends in "/" stands for all files below
// it. Without a list that is known to be complete the answer is an error, never "no": a
// lost chunk would otherwise be shown as empty tissue.
func (bundle *lensBundle) wasUploaded(path string) (bool, error) {
	list, err := bundle.list()
	if err != nil {
		return false, err
	}
	return bytes.Contains(list, []byte(lensListed(path))), nil
}

// lensListed is the text with which the entry of a path begins, up to its digest. The list is compact JSON
// with sorted keys, and no path in it needs an escape.
func lensListed(path string) string {
	entry := `{"path":"` + path
	if !strings.HasSuffix(path, "/") {
		entry += `","sha256":"`
	}
	return entry
}

func readLensList(directory *os.Root, digest string) ([]byte, error) {
	file, info, err := openLensFile(directory, treeManifestPath)
	if err != nil {
		return nil, errLensDamaged
	}
	defer file.Close()
	list := make([]byte, info.Size())
	if _, err := io.ReadFull(file, list); err != nil {
		return nil, err
	}
	// The digest proves that nothing was changed.
	sum := sha256.Sum256(list)
	if hex.EncodeToString(sum[:]) != digest ||
		!bytes.HasPrefix(list, []byte(`{"entries":[{"path":"`)) ||
		!bytes.HasSuffix(list, []byte(`],"schema":"`+treeManifestSchema+`"}`)) {
		return nil, errLensDamaged
	}
	return list, nil
}
