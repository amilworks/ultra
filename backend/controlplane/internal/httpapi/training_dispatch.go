package httpapi

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/go-chi/chi/v5"
)

// GoldGate training WRITE surface (M1 dispatch + M2 stamping + M4 lifecycle).
// Every route is generic and model-scoped; the capability->phase table gates
// dispatch BEFORE publish (409 unsupported_capability); the promote/graduate
// transactions re-validate server-side - the UI gate is convenience, the
// transaction is the law.

// capabilityAllowedPhases mirrors ultra_deepagents.training.manifests
// CAPABILITY_ALLOWED_PHASES exactly (the cross-language contract): a
// benchmark-only model materializes and freezes gold through the gold_freeze
// job - no hand INSERT.
var capabilityAllowedPhases = map[string][]string{
	"SYNC":      {"training.sync"},
	"ASSEMBLE":  {"training.assemble"},
	"FINETUNE":  {"training.finetune"},
	"BENCHMARK": {"training.benchmark", "training.gold_freeze"},
}

func modelAllowsPhase(model domain.TrainingModelRecord, phase string) bool {
	for _, capability := range model.Capabilities {
		for _, allowed := range capabilityAllowedPhases[capability] {
			if allowed == phase {
				return true
			}
		}
	}
	return false
}

// dispatchTrainingJob validates the capability->phase table, persists the job
// row with the retrain request it answers (nil: none), publishes the envelope,
// and 202s. Unknown model_key -> 404; phase outside the manifest's capabilities
// -> 409 unsupported_capability (BEFORE publish); no publisher configured -> 503.
func (deps ServerDeps) dispatchTrainingJob(w http.ResponseWriter, r *http.Request, modelKey string, phase string, params domain.JSONMap, request *domain.TrainingRetrainRequestInput) (_ domain.TrainingJobRecord, dispatched bool) {
	// A review snapshot belongs to its job. A dispatch that certainly did not
	// publish (validation, store failure, no publisher, or a publish error
	// followed by a durable failed status) removes the copy. An uncertain
	// publish keeps it for the job's terminal receipt to remove.
	keepSnapshot := false
	defer func() {
		if !dispatched && !keepSnapshot && params["review_pool_digest"] != nil {
			deps.removeReviewSnapshot(jsonMapString(params, "frame_source_dir"))
		}
	}()
	if !domain.IsTrainingJobPhase(phase) {
		writeError(w, http.StatusBadRequest, errors.New("unknown training job phase "+phase))
		return domain.TrainingJobRecord{}, false
	}
	model, err := deps.Store.GetTrainingModel(r.Context(), modelKey)
	if err != nil {
		writeStoreError(w, err)
		return domain.TrainingJobRecord{}, false
	}
	if !modelAllowsPhase(model, phase) {
		writeJSON(w, http.StatusConflict, map[string]any{
			"error":  "unsupported_capability",
			"detail": "model " + model.ModelKey + " does not declare a capability for " + phase,
		})
		return domain.TrainingJobRecord{}, false
	}
	if deps.TrainingJobs == nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training job dispatch is not configured (no NATS publisher)"})
		return domain.TrainingJobRecord{}, false
	}
	principal := principalFromRequest(r)
	gpuPool, _ := model.Executor["gpu_pool"].(string)
	metadata := domain.JSONMap{}
	if inventory, ok := params["_review_inventory"]; ok {
		metadata["review_inventory"] = inventory
		delete(params, "_review_inventory")
	}
	job, err := deps.Store.CreateTrainingJob(r.Context(), domain.CreateTrainingJobInput{
		Metadata:        metadata,
		ModelKey:        model.ModelKey,
		JobType:         phase,
		GPUPool:         gpuPool,
		Params:          params,
		OwnerUserID:     principal.UserID,
		OwnerOrgID:      principal.OrgID,
		CreatedByUserID: principal.UserID,
		RetrainRequest:  request,
	})
	if err != nil {
		writeStoreError(w, err)
		return domain.TrainingJobRecord{}, false
	}
	if err := deps.TrainingJobs.PublishTrainingJob(r.Context(), trainingJobMessage(job, "")); err != nil {
		// A publish error does not prove the message was not stored: the
		// PubAck can be lost, or the request canceled, after JetStream stored
		// it, and a worker may already hold the job. Fail the job on a context
		// the request cannot cancel. Only a durable failed status (a worker
		// can no longer lease the job) makes the snapshot safe to remove.
		failCtx, cancel := context.WithTimeout(context.WithoutCancel(r.Context()), 10*time.Second)
		defer cancel()
		if _, failErr := deps.Store.UpdateTrainingJobStatus(failCtx, domain.UpdateTrainingJobStatusInput{
			JobID: job.JobID, Status: "failed", Error: "publish failed: " + err.Error(),
		}); failErr != nil {
			keepSnapshot = true
		}
		writeError(w, http.StatusServiceUnavailable, err)
		return domain.TrainingJobRecord{}, false
	}
	return job, true
}

// trainingJobMessage is what a worker gets to know about a job. NATS drops a
// second message for a job unless it has a dispatch id of its own.
func trainingJobMessage(job domain.TrainingJobRecord, dispatchID string) eventbus.TrainingJob {
	return eventbus.TrainingJob{
		JobID:       job.JobID,
		DispatchID:  dispatchID,
		ModelKey:    job.ModelKey,
		JobType:     job.JobType,
		GPUPool:     job.GPUPool,
		OwnerUserID: job.OwnerUserID,
		OwnerOrgID:  job.OwnerOrgID,
		Params:      job.Params,
	}
}

func trainingJobTerminal(status string) bool {
	return status == "succeeded" || status == "failed" || status == "canceled"
}

// removeReviewSnapshot deletes a job-owned review copy: on a dispatch that
// certainly did not publish, and once the job's terminal receipt is durable.
// Only a direct training-review-* child of the upload root qualifies, so a
// corrupted params value can never remove anything else.
func (deps ServerDeps) removeReviewSnapshot(dir string) {
	root, err := deps.resolvedUploadRoot()
	if err != nil || dir == "" || !filepath.IsAbs(dir) {
		return
	}
	clean := filepath.Clean(dir)
	if filepath.Dir(clean) != filepath.Clean(root) || !strings.HasPrefix(filepath.Base(clean), reviewSnapshotPrefix) {
		return
	}
	_ = os.RemoveAll(clean)
}

// removeSnapshotOfEndedJob: the review snapshot is only the job's input. Once
// the job's terminal receipt is durable, remove the copied images (they would
// otherwise outlive the user's resources on the shared uploads volume).
func (deps ServerDeps) removeSnapshotOfEndedJob(job domain.TrainingJobRecord) {
	if trainingJobTerminal(job.Status) && job.Params["review_pool_digest"] != nil {
		deps.removeReviewSnapshot(jsonMapString(job.Params, "frame_source_dir"))
	}
}

func trainingDispatchResponse(w http.ResponseWriter, job domain.TrainingJobRecord) {
	writeJSON(w, http.StatusAccepted, map[string]any{
		"job_id":    job.JobID,
		"job_type":  job.JobType,
		"model_key": job.ModelKey,
		"status":    job.Status,
	})
}

func (deps ServerDeps) handleDispatchTrainingSync(w http.ResponseWriter, r *http.Request) {
	modelKey := strings.TrimSpace(chi.URLParam(r, "model_key"))
	var request struct {
		ReviewPool bool `json:"review_pool"`
	}
	if !decodeOptionalJSON(w, r, &request) {
		return
	}
	params := domain.JSONMap{"purpose": "sync"}
	if request.ReviewPool {
		// Copying a snapshot reads every completed source twice and can write
		// up to 2 GB, so refuse a busy pool before preparing one. The store's
		// per-owner check stays the authority for races.
		activity, err := deps.Store.ReviewActivity(r.Context(), modelKey, principalFromRequest(r).UserID)
		if err != nil {
			writeReviewError(w, err)
			return
		}
		if activity.Latest.Status == "queued" || activity.Latest.Status == "running" {
			writeError(w, http.StatusConflict, errors.New("a review job is already running; wait for it to finish"))
			return
		}
		snapshot, err := deps.prepareTrainingReviewSnapshot(r, modelKey, false)
		if err != nil {
			writeReviewError(w, err)
			return
		}
		for key, value := range snapshot {
			params[key] = value
		}
	}
	job, ok := deps.dispatchTrainingJob(w, r, modelKey, "training.sync", params, nil)
	if !ok {
		return
	}
	trainingDispatchResponse(w, job)
}

func (deps ServerDeps) handleCreateTrainingGoldSetDraft(w http.ResponseWriter, r *http.Request) {
	modelKey := strings.TrimSpace(chi.URLParam(r, "model_key"))
	if _, err := deps.Store.GetTrainingModel(r.Context(), modelKey); err != nil {
		writeStoreError(w, err)
		return
	}
	principal := principalFromRequest(r)
	draft, err := deps.Store.CreateTrainingGoldSetDraft(r.Context(), domain.CreateTrainingGoldSetInput{
		ModelKey:        modelKey,
		CreatedByUserID: principal.UserID,
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, draft)
}

// handleFreezeTrainingGoldSet: the async worker-executed freeze (section 4.6).
// The store takes the training.gold_freeze job only for a draft or a failed set
// and moves the set to 'freezing' with it; the worker runs the Python leakage
// hooks fail-closed and reports back; Go finalizes. A job that ends any other way
// leaves the set 'failed', and it can be frozen again.
func (deps ServerDeps) handleFreezeTrainingGoldSet(w http.ResponseWriter, r *http.Request) {
	modelKey := strings.TrimSpace(chi.URLParam(r, "model_key"))
	goldSetID := strings.TrimSpace(chi.URLParam(r, "gold_set_id"))
	goldSet, err := deps.Store.GetTrainingGoldSet(r.Context(), goldSetID)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	if goldSet.ModelKey != modelKey {
		writeError(w, http.StatusBadRequest, errors.New("gold set does not belong to this model"))
		return
	}
	if modelKey == store.TrainingSeedModelKey && deps.WorkerToken != "" && !goldSourceConfigured() {
		writeError(w, http.StatusConflict, errors.New("Connect an independent test survey and a verified training inventory first."))
		return
	}
	job, ok := deps.dispatchTrainingJob(w, r, modelKey, "training.gold_freeze", domain.JSONMap{
		"gold_set_id": goldSetID,
	}, nil)
	if !ok {
		return
	}
	trainingDispatchResponse(w, job)
}

func (deps ServerDeps) handleDispatchTrainingBenchmark(w http.ResponseWriter, r *http.Request) {
	modelKey := strings.TrimSpace(chi.URLParam(r, "model_key"))
	var request struct {
		VersionID string `json:"version_id"`
	}
	if !decodeOptionalJSON(w, r, &request) {
		return
	}
	gold, err := deps.Store.GetCurrentTrainingGoldSet(r.Context(), modelKey)
	if err != nil {
		if errors.Is(err, store.ErrNotFound) {
			writeJSON(w, http.StatusConflict, map[string]any{"error": "no frozen gold set - freeze gold before benchmarking"})
			return
		}
		writeStoreError(w, err)
		return
	}
	// Default target: the active version (baseline pinning, section 7.5).
	versionID := strings.TrimSpace(request.VersionID)
	if versionID == "" {
		status, statusErr := deps.Store.GetTrainingModelStatus(r.Context(), modelKey)
		if statusErr != nil {
			writeStoreError(w, statusErr)
			return
		}
		versionID = strings.TrimSpace(status.ActiveModelVersion)
		if versionID == "" {
			writeJSON(w, http.StatusConflict, map[string]any{"error": "no active version to baseline"})
			return
		}
	}
	// The worker contract (worker.py _benchmark) requires weights_uri +
	// gold_manifest_uri + model_version_id — resolve them HERE so the worker
	// never needs store reads. A version row without weights cannot be
	// benchmarked; surfacing that now beats a cryptic worker failure.
	version, err := deps.Store.GetTrainingModelVersion(r.Context(), versionID)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	if version.ModelKey != modelKey {
		writeError(w, http.StatusBadRequest, errors.New("version does not belong to this model"))
		return
	}
	if strings.TrimSpace(version.WeightsURI) == "" {
		writeJSON(w, http.StatusConflict, map[string]any{
			"error": "version " + versionID + " has no weights_uri to benchmark",
		})
		return
	}
	job, ok := deps.dispatchTrainingJob(w, r, modelKey, "training.benchmark", domain.JSONMap{
		"version_id":            versionID,
		"model_version_id":      versionID,
		"weights_uri":           version.WeightsURI,
		"gold_set_id":           gold.GoldSetID,
		"gold_set_content_hash": gold.ContentHash,
		"split_manifest_uri":    gold.SplitManifestURI,
		"gold_manifest_uri":     gold.SplitManifestURI,
	}, nil)
	if !ok {
		return
	}
	trainingDispatchResponse(w, job)
}

// handleDispatchTrainingRetrain validates Gate A server-side (the trigger
// gate, section 7.1) and dispatches training.assemble; the worker chains to
// training.finetune and the benchmark auto-runs on completion (M3).
func (deps ServerDeps) handleDispatchTrainingRetrain(w http.ResponseWriter, r *http.Request) {
	modelKey := strings.TrimSpace(chi.URLParam(r, "model_key"))
	status, err := deps.Store.GetTrainingModelStatus(r.Context(), modelKey)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	var request struct {
		Note       string `json:"note"`
		ReviewPool bool   `json:"review_pool"`
	}
	if !decodeOptionalJSON(w, r, &request) {
		return
	}
	if request.ReviewPool {
		if _, err = deps.projectReviewStatus(r, &status); err != nil {
			writeReviewError(w, err)
			return
		}
	} else if status.RetrainGateCounts["review_pool_digest"] != nil || trainedSinceSync(status) {
		status.RetrainGate = false
		status.RetrainGateReasons = []string{"Check the selected data source first."}
	}
	if !status.RetrainGate {
		writeTrainingGateClosed(w, "gate_blocked", status.RetrainGateReasons)
		return
	}
	// Warm-start provenance rides the envelope (same worker-contract rule as
	// the benchmark dispatch): finetune NEVER trains from scratch, and the
	// worker has no store access to look the active weights up itself.
	params := domain.JSONMap{
		"purpose": "finetune_mix",
		"note":    strings.TrimSpace(request.Note),
	}
	if activeID := strings.TrimSpace(status.ActiveModelVersion); activeID != "" {
		active, activeErr := deps.Store.GetTrainingModelVersion(r.Context(), activeID)
		if activeErr == nil && strings.TrimSpace(active.WeightsURI) != "" {
			params["weights_uri"] = active.WeightsURI
			params["warm_start_version_id"] = activeID
		}
	}
	// Checked before a review snapshot exists, so this refusal leaves no copy.
	if params["weights_uri"] == nil {
		writeError(w, http.StatusConflict, errors.New("the active model has no registered weights to warm-start from"))
		return
	}
	if request.ReviewPool {
		snapshot, snapshotErr := deps.prepareTrainingReviewSnapshot(r, modelKey, false)
		if snapshotErr != nil {
			writeReviewError(w, snapshotErr)
			return
		}
		if status.RetrainGateCounts["review_pool_digest"] != snapshot["review_pool_digest"] || status.ActiveModelVersion != snapshot["review_active_version"] || status.RetrainGateCounts["gold_content_hash"] != snapshot["gold_content_hash"] {
			deps.removeReviewSnapshot(jsonMapString(snapshot, "frame_source_dir"))
			writeError(w, http.StatusConflict, errors.New("sync this completed review pool before requesting training"))
			return
		}
		for key, value := range snapshot {
			params[key] = value
		}
	}
	// The training uses the whole data set, and the next sync counts from there.
	source, counts := "bisque", domain.JSONMap{"reviewed_images": status.ReviewedImages, "per_class": status.ClassCounts}
	if request.ReviewPool {
		source, counts = "review", status.RetrainGateCounts
	}
	job, ok := deps.dispatchTrainingJob(w, r, modelKey, "training.assemble", params, &domain.TrainingRetrainRequestInput{
		Note:          request.Note,
		GatingSummary: domain.JSONMap{"source": source, "counts": counts, "thresholds": status.RetrainGateThresholds},
	})
	if !ok {
		return
	}
	trainingDispatchResponse(w, job)
}

// trainedSinceSync says that the last sync, and the gate that was judged with
// it, are older than the last training.
func trainedSinceSync(status domain.TrainingModelStatusRecord) bool {
	return status.LastRetrainAt != nil && (status.LastSyncAt == nil || status.LastSyncAt.Before(*status.LastRetrainAt))
}

// trainedCounts is what the data set held when a training was requested.
type trainedCounts struct {
	ReviewedImages int64            `json:"reviewed_images"`
	PerClass       map[string]int64 `json:"per_class"`
}

// lastTrainedCounts are those of the last training with the data set that went
// well. The list also has the trainings with people's own reviews.
func lastTrainedCounts(ctx context.Context, training trainingStore, modelKey string) (trainedCounts, error) {
	var counts trainedCounts
	requests, err := training.ListTrainingRetrainRequests(ctx, modelKey, 1000)
	if err != nil {
		return counts, err
	}
	for _, request := range requests {
		if request.Status == "completed" && request.GatingSummary["source"] != "review" {
			raw, _ := json.Marshal(request.GatingSummary["counts"])
			err = json.Unmarshal(raw, &counts)
			break
		}
	}
	return counts, err
}
