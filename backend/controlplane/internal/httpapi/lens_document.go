package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io/fs"
	"log/slog"
	"net/http"
	"os"
	"slices"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/go-chi/chi/v5"
)

const (
	lensDocumentBytes = 4 << 20
	// lensMaxLevels is the most that the reader takes. lensNoteLevels tells of those above it.
	lensMaxLevels  = 16
	lensNoteLevels = "level:ignored:16"
)

// Reasons why a file cannot be shown although its kind can.
const (
	lensReasonHeader    = "header"    // the header of a NIfTI or FreeSurfer file is not valid
	lensReasonTruncated = "truncated" // the file ends before the samples do
	lensReasonDamaged   = "damaged"   // the content is not valid, such as data that cannot be unpacked
	lensReasonMetadata  = "metadata"  // metadata of a store is missing, not JSON or wrong
	lensReasonTooLarge  = "too_large" // a metadata file or the document is over its limit
	lensReasonPreparing = "preparing" // writing the uncompressed copy failed, or the disk has no room for it
)

// lensRefusal is the error for a file the engine does not show.
type lensRefusal struct {
	status int
	reason string
}

func (refusal lensRefusal) Error() string {
	return "the Lens engine does not show the file: " + refusal.reason
}

func lensUnsupported(reason string) error {
	return lensRefusal{status: http.StatusUnsupportedMediaType, reason: reason}
}

func lensUnreadable(reason string) error {
	return lensRefusal{status: http.StatusUnprocessableEntity, reason: reason}
}

// lensDocument tells the browser what a file means. The bytes come from the store.
type lensDocument struct {
	Format  string `json:"format"`
	Version int    `json:"version"`
	// Store is relative to the address of the document.
	Store string `json:"store"`
	Image string `json:"image"`
	// Metadata has the text of each metadata file, by its path in the store. Those of an uploaded
	// store are unchanged.
	Metadata map[string]string `json:"metadata"`
	Ultra    *lensFacts        `json:"ultra,omitempty"`

	// picture is what a saved threshold has to fit, and savedAs the name that the picture has there.
	picture maskPicture
	savedAs string
}

// lensFacts are those OME-Zarr has no place for. What the file does not say is left out.
type lensFacts struct {
	Name      string        `json:"name,omitempty"`
	Semantics string        `json:"semantics,omitempty"`
	Space     *lensSpace    `json:"space,omitempty"`
	Channels  []lensChannel `json:"channels,omitempty"`
	Time      *lensTime     `json:"time,omitempty"`
	// NoData is the stored code that stands for "no data", not a physical value.
	NoData *float64 `json:"no_data,omitempty"`
	// ComputedFrom is the first level that is not stored. It is computed, and all after it, from
	// level 0 when somebody asks for a part. 0 if all are stored.
	ComputedFrom int `json:"computed_from,omitempty"`
	// Across says for "x" and "y" where level 0 is once more, in chunks for slices across that axis.
	Across map[string]string `json:"across,omitempty"`
	Images []lensImage       `json:"images,omitempty"`
	Plate  *lensPlate        `json:"plate,omitempty"`
	Notes  []string          `json:"notes,omitempty"`
	Masks  *lensMasks        `json:"masks,omitempty"`
	// Preparing is there while the server unpacks a series of which the first time points can be shown.
	Preparing *lensProgress `json:"preparing,omitempty"`
	// Video says how the browser gets the chunks out of the file by itself. The server has none of them.
	Video *lensVideoFacts `json:"video,omitempty"`
}

type lensProgress struct {
	// Progress goes from 0 to 1. Times is how many time points are there.
	Progress float64 `json:"progress"`
	Times    int64   `json:"times"`
}

type lensSpace struct {
	// IndexToWorld carries (x, y, z, 1) of a sample centre to the world, row by row.
	IndexToWorld [12]float64 `json:"index_to_world"`
	Unit         string      `json:"unit,omitempty"`
	Frame        string      `json:"frame"`
}

// lensChannel is what a file says of a channel. None says which channels should be on at first, so that
// is left to the reader.
type lensChannel struct {
	Name  string `json:"name,omitempty"`
	Color string `json:"color,omitempty"`
	// Inverted is for scans in which 0 is white. Their samples stay as they are.
	Inverted  bool        `json:"inverted,omitempty"`
	Window    *[2]float64 `json:"window,omitempty"`
	Slope     *float64    `json:"slope,omitempty"`
	Intercept *float64    `json:"intercept,omitempty"`
	Unit      string      `json:"unit,omitempty"`
}

// lensKnownChannels is the list if the file says anything of one of them, or else nil.
func lensKnownChannels(channels []lensChannel) []lensChannel {
	if slices.ContainsFunc(channels, func(channel lensChannel) bool { return channel != lensChannel{} }) {
		return channels
	}
	return nil
}

type lensTime struct {
	Step float64 `json:"step"`
	Unit string  `json:"unit"`
	// At is when each time point begins, if the steps are not all alike. Step is then what they have on
	// average.
	At []float64 `json:"at,omitempty"`
}

type lensImage struct {
	Path string `json:"path"`
	Name string `json:"name,omitempty"`
}

// handleGetUploadLens describes a file, so that the browser can draw it from the store.
func (deps ServerDeps) handleGetUploadLens(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	authorization, ok := deps.authorizeUploadServingRequest(w, r)
	if !ok {
		return
	}
	query := r.URL.Query()
	semantics := query.Get("semantics")
	if !slices.Contains([]string{"", lensIntensity, lensLabels, lensColour}, semantics) {
		writeError(w, http.StatusBadRequest, errors.New("semantics is intensity, labels or rgb"))
		return
	}
	resource := authorization.catalogResource
	maySave := resource != nil && resourceOwnedByPrincipal(*resource, deps.principalFromRequest(r, ""))
	body, err := deps.lensDocumentBody(r.Context(), authorization, query.Get("image"), semantics, maySave)
	if err != nil {
		writeLensDocumentError(w, r, err)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(body)
}

func (deps ServerDeps) lensDocumentBody(
	ctx context.Context, authorization uploadServingAuthorization, image, semantics string, maySave bool,
) ([]byte, error) {
	source, err := deps.openLensSource(authorization)
	if err != nil {
		return nil, err
	}
	defer source.close()
	document, err := deps.lens.describe(ctx, source, image, semantics)
	if err != nil {
		return nil, err
	}
	document.Format = "ultra-lens"
	document.Version = 1
	document.Ultra.Masks = masksOf(authorization.record, document, maySave)
	body, err := encodeLensDocument(document)
	if err == nil && len(body) > lensDocumentBytes && document.Ultra.Masks != nil {
		// The picture is worth more than what is saved with it.
		document.Ultra.Masks = nil
		body, err = encodeLensDocument(document)
	}
	if err == nil && len(body) > lensDocumentBytes {
		err = lensUnreadable(lensReasonTooLarge)
	}
	return body, err
}

// describe says what a picture of a file is, and what its numbers mean.
func (engine *lensEngine) describe(
	ctx context.Context, source *lensSource, image, semantics string,
) (lensDocument, error) {
	if source.format == lensFormatOMEZarr {
		return engine.describeBundle(ctx, source, image, semantics)
	}
	return engine.describeFile(ctx, source, image, semantics)
}

func encodeLensDocument(document lensDocument) ([]byte, error) {
	var body bytes.Buffer
	encoder := json.NewEncoder(&body)
	encoder.SetEscapeHTML(false)
	err := encoder.Encode(document)
	return body.Bytes(), err
}

func writeLensDocumentError(w http.ResponseWriter, r *http.Request, err error) {
	if r.Context().Err() != nil {
		writeLensGivenUp(w)
		return
	}
	// For the user the file is broken. That the platform lost a part of it is for the log.
	switch {
	case errors.Is(err, errLensDamaged):
		logLensFailure(r, err)
		err = lensUnreadable(lensReasonMetadata)
	case errors.Is(err, errLensChanged):
		logLensFailure(r, err)
		err = lensUnreadable(lensReasonDamaged)
	}
	var refusal lensRefusal
	var preparing lensPreparing
	switch {
	case errors.As(err, &refusal):
		code := "lens_unsupported"
		if refusal.status == http.StatusUnprocessableEntity {
			code = "lens_unreadable"
		}
		writeJSON(w, refusal.status, map[string]string{"error": code, "reason": refusal.reason})
	case errors.As(err, &preparing):
		w.Header().Set("Retry-After", "1")
		writeJSON(w, http.StatusAccepted, preparing.answer())
	case errors.Is(err, errLensPath), errors.Is(err, fs.ErrNotExist), errors.Is(err, store.ErrNotFound):
		writeError(w, http.StatusNotFound, store.ErrNotFound)
	case errors.Is(err, errLensBusy):
		writeLensBusy(w, err)
	default:
		writeLensFailure(w, r, err)
	}
}

// writeLensFailure answers a request the server itself could not fulfil.
func writeLensFailure(w http.ResponseWriter, r *http.Request, err error) {
	logLensFailure(r, err)
	writeError(w, http.StatusInternalServerError, errors.New("the stored file could not be read"))
}

func logLensFailure(r *http.Request, err error) {
	slog.ErrorContext(r.Context(), "lens request failed",
		"resource_id", chi.URLParam(r, "file_id"), "error", lensPlainError(err))
}

// writeLensGivenUp ends the answer to somebody who has given up. A connection of which only one half
// was closed still carries it, and without a status it would be an empty chunk.
func writeLensGivenUp(w http.ResponseWriter) {
	w.Header().Set("Retry-After", "1")
	w.WriteHeader(http.StatusServiceUnavailable)
}

// writeLensBusy asks the client to come back in a moment.
func writeLensBusy(w http.ResponseWriter, err error) {
	w.Header().Set("Retry-After", "1")
	writeError(w, http.StatusServiceUnavailable, err)
}

// lensPlainError leaves the paths out that errors of the file system name. They belong neither into
// the log nor before the user.
func lensPlainError(err error) error {
	var pathError *fs.PathError
	var linkError *os.LinkError
	switch {
	case errors.As(err, &pathError):
		return pathError.Err
	case errors.As(err, &linkError):
		return linkError.Err
	}
	return err
}
