package httpapi

import (
	"errors"
	"io/fs"
	"mime"
	"net/http"
	"os"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// openLibraryFile opens a file of the library. A scan that is stored as a folder cannot be sent as a file.
func openLibraryFile(path string) (*os.File, os.FileInfo, error) {
	file, err := os.Open(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil, store.ErrNotFound
	}
	if err != nil {
		return nil, nil, err
	}
	info, err := file.Stat()
	if err == nil && !info.Mode().IsRegular() {
		err = store.ErrNotFound
	}
	if err != nil {
		_ = file.Close()
		return nil, nil, err
	}
	return file, info, nil
}

// serveFile sends a file that a person or the code of a run made. Its type comes from the record or the name, never
// from the content. A page or a drawing that is opened by its own address runs no scripts, and the browser does not
// treat it as part of this application.
func serveFile(w http.ResponseWriter, r *http.Request, file *os.File, info os.FileInfo, name, contentType string) {
	contentType = contentTypeForUpload(name, contentType)
	w.Header().Set("Content-Type", contentType)
	w.Header().Set("X-Content-Type-Options", "nosniff")
	// Browsers show a PDF in a sandbox of their own, and not at all in this one.
	if mediaType, _, _ := mime.ParseMediaType(contentType); mediaType != "application/pdf" {
		w.Header().Set("Content-Security-Policy", "sandbox")
	}
	http.ServeContent(w, r, name, info.ModTime(), file)
}
