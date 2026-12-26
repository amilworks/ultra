package httpapi

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"image/jpeg"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/go-chi/chi/v5"
)

type trainingReviewStore interface {
	ReviewActivity(context.Context, string, string) (domain.ReviewActivity, error)
	CreateTrainingReviewFrame(context.Context, domain.TrainingReviewFrame) (domain.TrainingReviewFrame, error)
	ListTrainingReviewFrames(context.Context, string, string, int, int) ([]domain.TrainingReviewFrame, error)
	GetTrainingReviewFrame(context.Context, string, string, string) (domain.TrainingReviewFrame, error)
	UpdateTrainingReviewFrame(context.Context, domain.UpdateTrainingReviewInput) (domain.TrainingReviewReceipt, error)
}

var _ trainingReviewStore = (*store.PostgresStore)(nil)
var _ trainingReviewStore = (*store.MemoryStore)(nil)

// Browser progress is an owner-scoped projection. Worker-only inputs, source
// paths and lease authority are deliberately absent from this response.
func (deps ServerDeps) handleGetTrainingJobProgress(w http.ResponseWriter, r *http.Request) {
	_, p, ok := deps.reviewAccess(w, r)
	if !ok {
		return
	}
	s, ok := deps.trainingWriteStore()
	if !ok {
		writeError(w, http.StatusServiceUnavailable, errors.New("training unavailable"))
		return
	}
	job, err := s.GetTrainingJob(r.Context(), chi.URLParam(r, "job_id"))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	if job.OwnerUserID != p.UserID {
		writeStoreError(w, store.ErrNotFound)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"job_id": job.JobID, "model_key": job.ModelKey, "job_type": job.JobType, "status": job.Status, "error": job.Error})
}

func (deps ServerDeps) reviewAccess(w http.ResponseWriter, r *http.Request) (trainingReviewStore, requestPrincipal, bool) {
	if deps.workerRequestAuth(r) != workerAuthAbsent {
		writeError(w, http.StatusUnauthorized, errors.New("review endpoints require a user session"))
		return nil, requestPrincipal{}, false
	}
	s, ok := deps.Store.(trainingReviewStore)
	if !ok {
		writeError(w, http.StatusServiceUnavailable, errors.New("annotation reviews are unavailable"))
		return nil, requestPrincipal{}, false
	}
	return s, deps.principalFromRequest(r, ""), true
}

// writeReviewError answers a deterministic rejection of the request (an invalid
// review, or a status receipt naming an unknown status) with 400.
func writeReviewError(w http.ResponseWriter, err error) {
	if errors.Is(err, store.ErrInvalidTrainingReview) || errors.Is(err, store.ErrInvalidTrainingJobStatus) {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	writeStoreError(w, err)
}

func (deps ServerDeps) handleListTrainingReviewFrames(w http.ResponseWriter, r *http.Request) {
	s, p, ok := deps.reviewAccess(w, r)
	if !ok {
		return
	}
	limit := clampLimit(parseLimit(r, 100), 200)
	offset := parseOffset(r)
	frames, err := s.ListTrainingReviewFrames(r.Context(), chi.URLParam(r, "model_key"), p.UserID, limit+1, offset)
	if err != nil {
		writeReviewError(w, err)
		return
	}
	more := len(frames) > limit
	if more {
		frames = frames[:limit]
	}
	result := map[string]any{"frames": frames, "has_more": more, "offset": offset, "owner_id": p.UserID}
	if offset == 0 {
		model := chi.URLParam(r, "model_key")
		a, e := s.ReviewActivity(r.Context(), model, p.UserID)
		if e != nil {
			writeStoreError(w, e)
			return
		}
		result["scoring_job"] = reviewJobEcho(a.Score)
		if training, ok := deps.trainingStore(); ok {
			if status, e := training.GetTrainingModelStatus(r.Context(), model); e == nil {
				result["active_version"] = status.ActiveModelVersion
			}
		}
	}
	writeJSON(w, http.StatusOK, result)
}

// Open only an owned, active catalog resource through the managed upload root.
func (deps ServerDeps) openReviewSource(ctx context.Context, id string, p requestPrincipal) (*os.File, domain.ResourceRecord, error) {
	catalog, ok := deps.resourceCatalogStore()
	if !ok {
		return nil, domain.ResourceRecord{}, errors.New("resource catalog unavailable")
	}
	r, err := catalog.GetResourceForUser(ctx, id, p.UserID, p.OrgID)
	if err != nil {
		return nil, r, err
	}
	if r.OwnerUserID != p.UserID {
		return nil, r, store.ErrNotFound
	}
	root, err := deps.resolvedUploadRoot()
	if err != nil {
		return nil, r, err
	}
	path, err := resolveCatalogResourcePath(root, r)
	if err != nil {
		return nil, r, err
	}
	rel, err := filepath.Rel(root, path)
	if err != nil {
		return nil, r, err
	}
	owned, err := os.OpenRoot(root)
	if err != nil {
		return nil, r, err
	}
	defer owned.Close()
	if err = resources.ValidateSourcePath(owned, rel, false); err != nil {
		return nil, r, err
	}
	f, err := owned.Open(rel)
	if err != nil {
		return nil, r, err
	}
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() || info.Size() > 64<<20 {
		f.Close()
		return nil, r, fmt.Errorf("%w: use a JPEG source no larger than 64 MB", store.ErrInvalidTrainingReview)
	}
	return f, r, nil
}

func reviewSourceHash(file *os.File) (string, error) {
	if _, err := file.Seek(0, io.SeekStart); err != nil {
		return "", err
	}
	h := sha256.New()
	if _, err := io.Copy(h, io.LimitReader(file, 64<<20+1)); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func (deps ServerDeps) handleCreateTrainingReviewFrame(w http.ResponseWriter, r *http.Request) {
	s, p, ok := deps.reviewAccess(w, r)
	if !ok {
		return
	}
	var req struct {
		ResourceID            string                          `json:"resource_id"`
		Proposals             []domain.TrainingReviewProposal `json:"proposals"`
		AutoSuggest           bool                            `json:"auto_suggest"`
		PredictionsJSON       json.RawMessage                 `json:"predictions_json"`
		PredictionsResourceID string                          `json:"predictions_resource_id"`
	}
	if !decodeJSON(w, r, &req) {
		return
	}
	modes := 0
	for _, flag := range []bool{req.AutoSuggest, req.PredictionsJSON != nil, req.PredictionsResourceID != "", req.Proposals != nil} {
		if flag {
			modes++
		}
	}
	if modes > 1 || len(req.PredictionsJSON) > maxReviewPredictionsBytes {
		writeError(w, http.StatusBadRequest, errors.New("choose one source of suggestions, up to 8 MB"))
		return
	}
	f, resource, err := deps.openReviewSource(r.Context(), req.ResourceID, p)
	if err != nil {
		writeReviewError(w, err)
		return
	}
	defer f.Close()
	config, err := jpeg.DecodeConfig(f)
	if err != nil {
		writeError(w, http.StatusBadRequest, errors.New("review supports JPEG survey frames; add an original JPEG from Resources"))
		return
	}
	hash, err := reviewSourceHash(f)
	if err != nil {
		writeReviewError(w, err)
		return
	}
	if hash != resource.SHA256 {
		writeError(w, http.StatusConflict, errors.New("source bytes changed; re-import this image before reviewing"))
		return
	}
	provenance := "Full-frame annotation"
	if len(req.Proposals) > 0 {
		provenance = "Imported proposals"
	}
	var suggestion *domain.ReviewSuggestion
	if req.AutoSuggest {
		suggestion = &domain.ReviewSuggestion{Revision: 1}
		provenance = "Waiting for RareSpot"
	}
	if req.PredictionsJSON != nil {
		req.Proposals, err = parseReviewPredictionFile(req.PredictionsJSON, resource, config.Width, config.Height, true)
		if err != nil {
			writeReviewError(w, err)
			return
		}
		digest := sha256.Sum256(req.PredictionsJSON)
		provenance = "Imported predictions " + hex.EncodeToString(digest[:])
	}
	var predictionSource *domain.TrainingReviewPredictionSource
	if req.PredictionsResourceID != "" {
		req.Proposals, predictionSource, err = deps.readReviewPredictions(r, p, req.PredictionsResourceID, resource, config.Width, config.Height)
		if err != nil {
			writeReviewError(w, err)
			return
		}
		provenance = "Predictions from " + predictionSource.OriginalName
	}
	frame, err := s.CreateTrainingReviewFrame(r.Context(), domain.TrainingReviewFrame{ModelKey: chi.URLParam(r, "model_key"), ResourceID: resource.ResourceID, OwnerUserID: p.UserID, SourceName: resource.OriginalName, SourceSHA256: hash, Width: config.Width, Height: config.Height, Provenance: provenance, Suggestion: suggestion, PredictionSource: predictionSource, Proposals: req.Proposals})
	if err != nil {
		writeReviewError(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, map[string]any{"frame": frame})
}

func (deps ServerDeps) handleUpdateTrainingReviewFrame(w http.ResponseWriter, r *http.Request) {
	s, p, ok := deps.reviewAccess(w, r)
	if !ok {
		return
	}
	var req domain.UpdateTrainingReviewInput
	if !decodeJSON(w, r, &req) {
		return
	}
	req.FrameID = chi.URLParam(r, "frame_id")
	req.ModelKey = chi.URLParam(r, "model_key")
	req.UserID = p.UserID
	receipt, err := s.UpdateTrainingReviewFrame(r.Context(), req)
	if err != nil {
		writeReviewError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, receipt)
}

// reviewImageDecodes bounds concurrent display derivatives. A frame may be up
// to 100 MP, which decodes to roughly 150 MB before re-encoding, so parallel
// first loads would otherwise grow control-plane memory without limit. A slot
// is released once the derivative is encoded, before the response is written.
var reviewImageDecodes = make(chan struct{}, 4)

// reviewImageETag is a strong validator: a frame is bound to its source bytes
// by SHA-256 and the derivative is deterministic for those bytes. The version
// tag changes if the derivation ever does.
func reviewImageETag(f domain.TrainingReviewFrame) string {
	return `"review-image-v1-` + f.SourceSHA256 + `"`
}

func ifNoneMatch(header, etag string) bool {
	for _, candidate := range strings.Split(header, ",") {
		candidate = strings.TrimSpace(candidate)
		if candidate == "*" || strings.TrimPrefix(candidate, "W/") == etag {
			return true
		}
	}
	return false
}

func (deps ServerDeps) handleTrainingReviewImage(w http.ResponseWriter, r *http.Request) {
	s, p, ok := deps.reviewAccess(w, r)
	if !ok {
		return
	}
	frame, err := s.GetTrainingReviewFrame(r.Context(), chi.URLParam(r, "frame_id"), chi.URLParam(r, "model_key"), p.UserID)
	if err != nil {
		writeReviewError(w, err)
		return
	}
	// The owner-scoped read above already checked access and the source hash
	// binding, so a matching validator needs no hashing or decoding.
	etag := reviewImageETag(frame)
	if ifNoneMatch(r.Header.Get("If-None-Match"), etag) {
		w.Header().Set("ETag", etag)
		w.Header().Set("Cache-Control", "private, max-age=3600")
		w.WriteHeader(http.StatusNotModified)
		return
	}
	f, _, err := deps.openReviewSource(r.Context(), frame.ResourceID, p)
	if err != nil {
		writeReviewError(w, err)
		return
	}
	defer f.Close()
	hash, err := reviewSourceHash(f)
	if err != nil {
		writeReviewError(w, err)
		return
	}
	if hash != frame.SourceSHA256 {
		writeError(w, http.StatusConflict, errors.New("source bytes changed"))
		return
	}
	if _, err = f.Seek(0, io.SeekStart); err != nil {
		writeReviewError(w, err)
		return
	}
	data, err := reviewImageDerivative(r.Context(), f)
	if err != nil {
		// A request that gave up waiting for a decode slot has nobody to answer.
		if r.Context().Err() == nil {
			writeReviewError(w, err)
		}
		return
	}
	w.Header().Set("Content-Type", "image/jpeg")
	w.Header().Set("ETag", etag)
	w.Header().Set("Cache-Control", "private, max-age=3600")
	w.Header().Set("Content-Length", strconv.Itoa(len(data)))
	_, _ = w.Write(data)
}

// reviewImageDerivative decodes the source in source-raster order and encodes
// it again without EXIF orientation; the trainer receives the untouched source
// bytes and coordinates. A decode slot covers only this CPU work, never the
// network write, so a client that reads slowly cannot hold back other images.
func reviewImageDerivative(ctx context.Context, source io.Reader) ([]byte, error) {
	select {
	case reviewImageDecodes <- struct{}{}:
		defer func() { <-reviewImageDecodes }()
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	img, err := jpeg.Decode(source)
	if err != nil {
		return nil, err
	}
	var derivative bytes.Buffer
	if err = jpeg.Encode(&derivative, img, &jpeg.Options{Quality: 95}); err != nil {
		return nil, err
	}
	return derivative.Bytes(), nil
}

func (deps ServerDeps) handleTrainingReviewLabels(w http.ResponseWriter, r *http.Request) {
	s, p, ok := deps.reviewAccess(w, r)
	if !ok {
		return
	}
	f, err := s.GetTrainingReviewFrame(r.Context(), chi.URLParam(r, "frame_id"), chi.URLParam(r, "model_key"), p.UserID)
	if err != nil {
		writeReviewError(w, err)
		return
	}
	if f.Status != "complete" {
		writeError(w, http.StatusConflict, errors.New("complete the frame review before exporting training labels"))
		return
	}
	data, err := trainingReviewXML(f)
	if err != nil {
		writeReviewError(w, err)
		return
	}
	w.Header().Set("Content-Type", "application/xml")
	w.Header().Set("Content-Disposition", `attachment; filename="`+f.FrameID+`.JPG.xml"`)
	w.Header().Set("Cache-Control", "no-store")
	_, _ = w.Write(data)
}
