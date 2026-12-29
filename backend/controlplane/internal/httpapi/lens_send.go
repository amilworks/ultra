package httpapi

import (
	"bytes"
	"compress/gzip"
	"errors"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

// lensRange is the one range a request may ask for: "bytes=a-b" or "bytes=-n".
var lensRange = regexp.MustCompile(`^bytes=(?:(\d{1,18})-(\d{1,18})|-0*[1-9]\d{0,17})$`)

// serveLensObject sends the bytes as they are stored, or the one range that was asked for.
func serveLensObject(w http.ResponseWriter, r *http.Request, content io.ReadSeeker, caching string) error {
	size, err := content.Seek(0, io.SeekEnd)
	if err != nil {
		return err
	}
	if asked := r.Header.Get("Range"); asked != "" && !hasLensRange(asked, size) {
		w.Header().Set("Content-Range", fmt.Sprintf("bytes */%d", size))
		writeError(w, http.StatusRequestedRangeNotSatisfiable,
			errors.New("a range is bytes=a-b or bytes=-n, and begins inside the object"))
		return nil
	}
	setLensObjectHeaders(w, caching)
	// A browser keeps a part of an object only if the answer has a tag. The address names the
	// content, so the same one does for all.
	w.Header().Set("ETag", `"1"`)
	http.ServeContent(w, r, "", time.Time{}, content)
	return nil
}

// hasLensRange reports whether an object of this size has the range that was asked for.
func hasLensRange(asked string, size int64) bool {
	parts := lensRange.FindStringSubmatch(asked)
	if parts == nil || size == 0 {
		return false
	}
	if parts[1] == "" {
		return true // If there are fewer than n bytes, it is all of them.
	}
	first, _ := strconv.ParseInt(parts[1], 10, 64) // So few digits always fit.
	last, _ := strconv.ParseInt(parts[2], 10, 64)
	return first <= last && first < size
}

func setLensObjectHeaders(w http.ResponseWriter, caching string) {
	w.Header().Set("Content-Type", "application/octet-stream")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Cache-Control", caching)
}

// lensPackers are kept, because each of them has large tables.
var lensPackers = sync.Pool{New: func() any {
	packer, _ := gzip.NewWriterLevel(io.Discard, gzip.BestSpeed) // only a wrong level fails
	return packer
}}

// serveSamples sends samples as they come from a file. Scans travel at about half their size, and
// the browser unpacks them itself. Only what is sent counts as memory, so that those who read slowly
// leave room for others.
func (engine *lensEngine) serveSamples(
	w http.ResponseWriter, r *http.Request, samples []byte, caching string,
) error {
	answer, encoding := samples, ""
	if r.Header.Get("Range") == "" && acceptsGzip(r.Header.Get("Accept-Encoding")) {
		if packed := packLensSamples(samples); len(packed) < len(samples) {
			answer, encoding = packed, "gzip"
		}
	}
	held := int64(len(answer))
	if !engine.memory.tryAcquire(held) {
		return errLensBusy
	}
	defer engine.memory.release(held)
	w.Header().Add("Vary", "Accept-Encoding")
	if encoding == "" {
		return serveLensObject(w, r, bytes.NewReader(answer), caching)
	}
	setLensObjectHeaders(w, caching)
	w.Header().Set("Content-Encoding", encoding)
	w.Header().Set("Content-Length", strconv.Itoa(len(answer)))
	_, _ = w.Write(answer)
	return nil
}

func packLensSamples(samples []byte) []byte {
	var packed bytes.Buffer
	packer := lensPackers.Get().(*gzip.Writer)
	defer lensPackers.Put(packer)
	packer.Reset(&packed)
	// Writing to memory does not fail.
	_, _ = packer.Write(samples)
	_ = packer.Close()
	return packed.Bytes()
}

// acceptsGzip reads an Accept-Encoding header, in which "gzip;q=0" is a refusal.
func acceptsGzip(accepted string) bool {
	for entry := range strings.SplitSeq(accepted, ",") {
		name, weight, _ := strings.Cut(entry, ";")
		if strings.EqualFold(strings.TrimSpace(name), "gzip") {
			quality, isWeight := strings.CutPrefix(strings.TrimSpace(weight), "q=")
			value, err := strconv.ParseFloat(quality, 64)
			return !isWeight || (err == nil && value > 0)
		}
	}
	return false
}

// lensPieceBytes is how much of an answer has to be taken within the patience of the engine.
const lensPieceBytes = 64 << 10

// lensSender sends an answer piece by piece, and gives up if the other side does not take one for
// too long. Somebody who asks and never reads would otherwise hold memory for ever.
type lensSender struct {
	http.ResponseWriter
	patience time.Duration
}

func (sender lensSender) Write(content []byte) (written int, err error) {
	control := http.NewResponseController(sender.ResponseWriter)
	for err == nil && written < len(content) {
		// A writer that knows no deadlines sends without them. The server forgets the last one
		// when the answer is complete.
		_ = control.SetWriteDeadline(time.Now().Add(sender.patience))
		var count int
		count, err = sender.ResponseWriter.Write(content[written:min(written+lensPieceBytes, len(content))])
		written += count
	}
	return written, err
}

func answerAbsent(w http.ResponseWriter) {
	w.Header().Set(lensStateHeader, lensStateAbsent)
	w.Header().Set("Cache-Control", lensImmutable)
	writeError(w, http.StatusNotFound, errLensAbsent)
}
