package httpapi

import (
	"context"
	"errors"
	"hash/fnv"
	"net/http"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/go-chi/chi/v5"
)

// handleRegisterTrainingModelVersion: external checkpoint registration
// (section 3.6) - the route whose absence made benchmark-only onboarding
// depend on hand INSERTs. The version starts life guilty: candidate,
// unbenchmarked. Provenance is REQUIRED.
func (deps ServerDeps) handleRegisterTrainingModelVersion(w http.ResponseWriter, r *http.Request) {
	modelKey := strings.TrimSpace(chi.URLParam(r, "model_key"))
	var request struct {
		VersionID  string         `json:"version_id"`
		WeightsURI string         `json:"weights_uri"`
		Provenance domain.JSONMap `json:"provenance"`
		Metadata   domain.JSONMap `json:"metadata"`
	}
	if !decodeJSON(w, r, &request) {
		return
	}
	if strings.TrimSpace(request.WeightsURI) == "" {
		writeError(w, http.StatusBadRequest, errors.New("weights_uri is required"))
		return
	}
	if len(request.Provenance) == 0 {
		writeError(w, http.StatusBadRequest, errors.New("provenance is required for externally-trained checkpoints"))
		return
	}
	if _, err := deps.Store.GetTrainingModel(r.Context(), modelKey); err != nil {
		writeStoreError(w, err)
		return
	}
	lineage := trainingLineageForModel(r.Context(), deps.Store, modelKey)
	if lineage == "" {
		writeJSON(w, http.StatusConflict, map[string]any{"error": "no lineage exists for model " + modelKey})
		return
	}
	metadata := domain.JSONMap{}
	for key, value := range request.Metadata {
		metadata[key] = value
	}
	metadata["provenance"] = request.Provenance
	version, err := deps.Store.CreateTrainingModelVersion(r.Context(), domain.CreateTrainingModelVersionInput{
		VersionID:  strings.TrimSpace(request.VersionID),
		LineageID:  lineage,
		ModelKey:   modelKey,
		Status:     "candidate",
		WeightsURI: strings.TrimSpace(request.WeightsURI),
		Metadata:   metadata,
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	principal := principalFromRequest(r)
	_, _ = deps.Store.AppendTrainingModelVersionEvent(r.Context(), domain.AppendTrainingModelVersionEventInput{
		VersionID: version.VersionID, EventType: "registered_external",
		ActorUserID: principal.UserID, ToStatus: "candidate",
	})
	writeJSON(w, http.StatusCreated, version)
}

func trainingLineageForModel(ctx context.Context, training trainingStore, modelKey string) string {
	lineage, ok := trainingSharedLineageForModel(ctx, training, modelKey)
	if !ok {
		return ""
	}
	return lineage.LineageID
}

// trainingSharedLineageForModel is the shared-scope lineage walk every serving
// read shares (status, register, resolve) - the single active pointer lives on
// this row.
func trainingSharedLineageForModel(ctx context.Context, training trainingStore, modelKey string) (domain.TrainingLineageRecord, bool) {
	domains, err := training.ListTrainingDomains(ctx, 500, 0)
	if err != nil {
		return domain.TrainingLineageRecord{}, false
	}
	for _, trainingDomain := range domains {
		lineages, err := training.ListTrainingLineages(ctx, trainingDomain.DomainID, 500, 0)
		if err != nil {
			continue
		}
		for _, lineage := range lineages {
			if lineage.ModelKey == modelKey && lineage.Scope == "shared" {
				return lineage, true
			}
		}
	}
	return domain.TrainingLineageRecord{}, false
}

func (deps ServerDeps) handleRejectTrainingModelVersion(w http.ResponseWriter, r *http.Request) {
	versionID := strings.TrimSpace(chi.URLParam(r, "version_id"))
	var request struct {
		Reason string `json:"reason"`
	}
	if !decodeOptionalJSON(w, r, &request) {
		return
	}
	version, err := deps.Store.GetTrainingModelVersion(r.Context(), versionID)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	principal := principalFromRequest(r)
	// Setting a canary aside ends its live trial.
	if version.Status == "canary" && !deps.isAdmin(principal) {
		writeError(w, http.StatusForbidden, errors.New("admin role required"))
		return
	}
	rejected, err := deps.Store.RejectTrainingModelVersion(r.Context(), domain.RejectTrainingModelVersionInput{
		VersionID: versionID, FromStatus: version.Status, ActorUserID: principal.UserID, Reason: strings.TrimSpace(request.Reason),
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, rejected)
}

// handlePromoteTrainingModelVersionReal replaces the 501 stub: candidate ->
// canary and canary -> active, each re-validated INSIDE the store transaction
// (section 8.1/8.2). A client bypassing the disabled button still cannot
// promote a regressed weight.
func (deps ServerDeps) handlePromoteTrainingModelVersionReal(w http.ResponseWriter, r *http.Request) {
	versionID := strings.TrimSpace(chi.URLParam(r, "version_id"))
	var request struct {
		OverrideReason string `json:"override_reason"`
	}
	if !decodeOptionalJSON(w, r, &request) {
		return
	}
	principal := principalFromRequest(r)
	version, err := deps.Store.PromoteTrainingModelVersion(r.Context(), domain.PromoteTrainingModelVersionInput{
		VersionID:      versionID,
		ActorUserID:    principal.UserID,
		OverrideReason: strings.TrimSpace(request.OverrideReason),
		Now:            time.Now().UTC(),
		MinTrialRuns:   trainingMinSoakRuns(),
		MinTrialHours:  trainingMinSoakHours(),
		RequiredMetricKeysCheck: func(metrics domain.JSONMap) error {
			return trainingRequiredMetricKeysCheck(metrics)
		},
	})
	if err != nil {
		var gateErr *domain.TrainingGateFailedError
		if errors.As(err, &gateErr) {
			writeTrainingGateClosed(w, "gate_failed", gateErr.Reasons)
			return
		}
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, version)
}

// writeTrainingGateClosed refuses a step for these reasons. The page shows the
// message.
func writeTrainingGateClosed(w http.ResponseWriter, code string, reasons []string) {
	writeJSON(w, http.StatusConflict, map[string]any{"error": code, "reasons": reasons, "message": strings.Join(reasons, "\n")})
}

// trainingRequiredMetricKeysCheck is the cheap Go half of the two-layer
// enforcement (section 7.4): the veto never trusts a hand-inserted or
// corrupted metrics blob even if guardrails_passed says true.
func trainingRequiredMetricKeysCheck(metrics domain.JSONMap) error {
	if metrics == nil {
		return errors.New("metrics blob is empty")
	}
	perSlice, ok := metrics["per_slice"].(map[string]any)
	if !ok || len(perSlice) == 0 {
		return errors.New("metrics blob missing per_slice")
	}
	perClass, ok := metrics["per_class"].(map[string]any)
	if !ok || len(perClass) == 0 {
		return errors.New("metrics blob missing per_class")
	}
	for name, raw := range perClass {
		entry, ok := raw.(map[string]any)
		if !ok {
			return errors.New("metrics per_class entry malformed for " + name)
		}
		if _, ok := entry["predicted_count"]; !ok {
			return errors.New("metrics per_class." + name + " missing predicted_count")
		}
		if _, ok := entry["label_count"]; !ok {
			return errors.New("metrics per_class." + name + " missing label_count")
		}
	}
	return nil
}

func (deps ServerDeps) handleRollbackTrainingModelVersionReal(w http.ResponseWriter, r *http.Request) {
	versionID := strings.TrimSpace(chi.URLParam(r, "version_id"))
	var request struct {
		TargetVersionID string `json:"target_version_id"`
	}
	if !decodeOptionalJSON(w, r, &request) {
		return
	}
	principal := principalFromRequest(r)
	version, err := deps.Store.RollbackTrainingModelVersion(r.Context(), domain.RollbackTrainingModelVersionInput{
		VersionID:       versionID,
		TargetVersionID: strings.TrimSpace(request.TargetVersionID),
		ActorUserID:     principal.UserID,
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, version)
}

// --- Serving-weights resolver + canary observations (section 8.1) -----------

// trainingRunServesCanary is the ONE canary split policy: deterministic
// fnv1a-32(run_id) % 10 == 0 -> 10% canary, 90% active. An empty run_id can
// never land in the canary bucket (anonymous reads always serve active).
func trainingRunServesCanary(runID string) bool {
	if runID == "" {
		return false
	}
	hash := fnv.New32a()
	_, _ = hash.Write([]byte(runID))
	return hash.Sum32()%10 == 0
}

// handleResolveTrainingServingWeights is THE shared serving-weights resolver
// (section 8.1): agent workers read the lineage active pointer + the canary
// policy from here before a run's first sandbox container - promote, canary,
// and rollback drive serving with no redeploy. is_baked marks the version whose
// weights are in the sandbox image; any other file is used only when its bytes
// match weights_sha256. No active version is a 404 by design: consumers fail
// open to their baked weights.
func (deps ServerDeps) handleResolveTrainingServingWeights(w http.ResponseWriter, r *http.Request) {
	modelKey := strings.TrimSpace(chi.URLParam(r, "model_key"))
	if _, err := deps.Store.GetTrainingModel(r.Context(), modelKey); err != nil {
		writeStoreError(w, err)
		return
	}
	lineage, ok := trainingSharedLineageForModel(r.Context(), deps.Store, modelKey)
	if !ok || strings.TrimSpace(lineage.ActiveVersionID) == "" {
		writeJSON(w, http.StatusNotFound, map[string]any{
			"error": "no active version for model " + modelKey + " - serve the baked default weights",
		})
		return
	}
	serve, err := deps.Store.GetTrainingModelVersion(r.Context(), lineage.ActiveVersionID)
	if err != nil {
		if errors.Is(err, store.ErrNotFound) {
			writeJSON(w, http.StatusNotFound, map[string]any{
				"error": "active version " + lineage.ActiveVersionID + " has no version row - serve the baked default weights",
			})
			return
		}
		writeStoreError(w, err)
		return
	}
	isCanary := false
	if trainingRunServesCanary(strings.TrimSpace(r.URL.Query().Get("run_id"))) {
		if canary, ok := newestTrainingCanaryVersion(r.Context(), deps.Store, lineage.LineageID); ok {
			serve = canary
			isCanary = true
		}
	}
	provenance, _ := jsonObject(serve.Metadata["provenance"])
	writeJSON(w, http.StatusOK, map[string]any{
		"model_key":      modelKey,
		"weights_uri":    serve.WeightsURI,
		"weights_sha256": jsonMapString(provenance, "weights_sha256"),
		"version_id":     serve.VersionID,
		"is_canary":      isCanary,
		"is_baked":       serve.Metadata["is_baked"] == true,
	})
}

func newestTrainingCanaryVersion(ctx context.Context, training trainingStore, lineageID string) (domain.TrainingModelVersionRecord, bool) {
	versions, err := training.ListTrainingModelVersions(ctx, lineageID, 500, 0)
	if err != nil {
		return domain.TrainingModelVersionRecord{}, false
	}
	// Newest-first by the store's ordering contract.
	for _, version := range versions {
		if version.Status == "canary" {
			return version, true
		}
	}
	return domain.TrainingModelVersionRecord{}, false
}

// handleInsertTrainingCanaryObservation (worker contract): shadow-serving
// telemetry, adapter-defined JSONB metrics. active_version_id defaults to the
// lineage pointer at insert time so the observation pins WHICH active the
// canary shadowed.
func (deps ServerDeps) handleInsertTrainingCanaryObservation(w http.ResponseWriter, r *http.Request) {
	modelKey := strings.TrimSpace(chi.URLParam(r, "model_key"))
	if _, err := deps.Store.GetTrainingModel(r.Context(), modelKey); err != nil {
		writeStoreError(w, err)
		return
	}
	var request struct {
		RunID           string         `json:"run_id"`
		CanaryVersionID string         `json:"canary_version_id"`
		ActiveVersionID string         `json:"active_version_id"`
		CanaryMetrics   domain.JSONMap `json:"canary_metrics"`
		ActiveMetrics   domain.JSONMap `json:"active_metrics"`
	}
	if !decodeJSON(w, r, &request) {
		return
	}
	if strings.TrimSpace(request.RunID) == "" {
		writeError(w, http.StatusBadRequest, errors.New("run_id is required"))
		return
	}
	if strings.TrimSpace(request.CanaryVersionID) == "" {
		writeError(w, http.StatusBadRequest, errors.New("canary_version_id is required"))
		return
	}
	activeVersionID := strings.TrimSpace(request.ActiveVersionID)
	if activeVersionID == "" {
		if lineage, ok := trainingSharedLineageForModel(r.Context(), deps.Store, modelKey); ok {
			activeVersionID = strings.TrimSpace(lineage.ActiveVersionID)
		}
	}
	record, err := deps.Store.InsertTrainingCanaryObservation(r.Context(), domain.InsertTrainingCanaryObservationInput{
		ModelKey:        modelKey,
		CanaryVersionID: strings.TrimSpace(request.CanaryVersionID),
		ActiveVersionID: activeVersionID,
		RunID:           strings.TrimSpace(request.RunID),
		CanaryMetrics:   request.CanaryMetrics,
		ActiveMetrics:   request.ActiveMetrics,
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, record)
}

func (deps ServerDeps) handleListTrainingCanaryObservations(w http.ResponseWriter, r *http.Request) {
	modelKey := strings.TrimSpace(chi.URLParam(r, "model_key"))
	if _, err := deps.Store.GetTrainingModel(r.Context(), modelKey); err != nil {
		writeStoreError(w, err)
		return
	}
	canaryVersionID := strings.TrimSpace(r.URL.Query().Get("canary_version_id"))
	observations, err := deps.Store.ListTrainingCanaryObservations(r.Context(), modelKey, canaryVersionID, clampLimit(parseLimit(r, 200), 1000))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"count": len(observations), "observations": observations})
}
