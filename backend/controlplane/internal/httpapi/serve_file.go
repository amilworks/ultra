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

// serveUploadFile sends the file itself, or a PNG of it if the browser cannot show it or the request adjusts it.
func serveUploadFile(w http.ResponseWriter, r *http.Request, record resourceRecord, path string) {
	if uploadRequestNeedsBrowserPNG(record.OriginalName, record.ContentType, r) {
		if err := serveUploadAsPNG(w, path, uploadPreviewTransformFromRequest(r), r); err != nil {
			writeImageError(w, r, err)
		}
		return
	}
	file, info, err := openLibraryFile(path)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	defer file.Close()
	serveFile(w, r, file, info, record.OriginalName, record.ContentType)
}
