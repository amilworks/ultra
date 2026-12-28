package httpapi

import (
	"context"
	"errors"
	"hash/fnv"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/go-chi/chi/v5"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/gateengine"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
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

type trainingWriteStore interface {
	ListTrainingGoldItems(context.Context, string, int, int) ([]domain.TrainingGoldItemRecord, error)
	trainingStore
	CreateTrainingJob(ctx context.Context, input domain.CreateTrainingJobInput) (domain.TrainingJobRecord, error)
	GetTrainingJob(ctx context.Context, jobID string) (domain.TrainingJobRecord, error)
	GetHeldTrainingJob(ctx context.Context, jobID string, leaseToken string) (domain.TrainingJobRecord, error)
	UpdateTrainingJobStatus(ctx context.Context, input domain.UpdateTrainingJobStatusInput) (domain.TrainingJobRecord, error)
	AppendTrainingJobEvent(ctx context.Context, input domain.AppendTrainingJobEventInput) (domain.TrainingJobEventRecord, error)
	ListTrainingJobEvents(ctx context.Context, jobID string, limit int) ([]domain.TrainingJobEventRecord, error)
	AcquireTrainingJobLease(ctx context.Context, input domain.AcquireTrainingJobLeaseInput) (domain.TrainingJobLeaseRecord, domain.TrainingJobRecord, error)
	RenewTrainingJobLease(ctx context.Context, input domain.RenewTrainingJobLeaseInput) (domain.TrainingJobLeaseRecord, error)
	ReleaseTrainingJobLease(ctx context.Context, input domain.ReleaseTrainingJobLeaseInput) error
	CreateTrainingGoldSetDraft(ctx context.Context, input domain.CreateTrainingGoldSetInput) (domain.TrainingGoldSetRecord, error)
	GetTrainingGoldSet(ctx context.Context, goldSetID string) (domain.TrainingGoldSetRecord, error)
	GetCurrentTrainingGoldSet(ctx context.Context, modelKey string) (domain.TrainingGoldSetRecord, error)
	ListTrainingGoldSets(ctx context.Context, modelKey string, limit int) ([]domain.TrainingGoldSetRecord, error)
	ListTrainingJobs(ctx context.Context, modelKey string, status string, limit int) ([]domain.TrainingJobRecord, error)
	UpdateTrainingGoldSetState(ctx context.Context, input domain.UpdateTrainingGoldSetStateInput) (domain.TrainingGoldSetRecord, error)
	InsertTrainingGoldItems(ctx context.Context, goldSetID string, items []domain.TrainingGoldItemInput) (int, error)
	CreateTrainingModelVersion(ctx context.Context, input domain.CreateTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error)
	UpdateTrainingModelVersion(ctx context.Context, input domain.UpdateTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error)
	AppendTrainingModelVersionEvent(ctx context.Context, input domain.AppendTrainingModelVersionEventInput) (domain.TrainingModelVersionEventRecord, error)
	InsertTrainingBenchmarkRun(ctx context.Context, input domain.InsertTrainingBenchmarkRunInput) (domain.TrainingBenchmarkRunRecord, error)
	GetLatestTrainingBenchmarkRun(ctx context.Context, modelVersionID string, goldSetContentHash string) (domain.TrainingBenchmarkRunRecord, error)
	InsertTrainingCanaryObservation(ctx context.Context, input domain.InsertTrainingCanaryObservationInput) (domain.TrainingCanaryObservationRecord, error)
	ListTrainingCanaryObservations(ctx context.Context, modelKey string, canaryVersionID string, limit int) ([]domain.TrainingCanaryObservationRecord, error)
	UpsertTrainingModelStatus(ctx context.Context, record domain.TrainingModelStatusRecord) (domain.TrainingModelStatusRecord, error)
	ListTrainingGuardrailClauses(ctx context.Context, modelKey string) ([]domain.TrainingGuardrailClauseRecord, error)
	GetTrainingGatePolicy(ctx context.Context, modelKey string) (domain.TrainingGatePolicyRecord, error)
	PromoteTrainingModelVersion(ctx context.Context, input domain.PromoteTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error)
	RollbackTrainingModelVersion(ctx context.Context, input domain.RollbackTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error)
}

func (deps ServerDeps) trainingWriteStore() (trainingWriteStore, bool) {
	if deps.Store == nil {
		return nil, false
	}
	training, ok := deps.Store.(trainingWriteStore)
	return training, ok
}

var (
	_ trainingWriteStore = (*store.PostgresStore)(nil)
	_ trainingWriteStore = (*store.MemoryStore)(nil)
)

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
	training, ok := deps.trainingWriteStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training writes are not configured"})
		return domain.TrainingJobRecord{}, false
	}
	if !domain.IsTrainingJobPhase(phase) {
		writeError(w, http.StatusBadRequest, errors.New("unknown training job phase "+phase))
		return domain.TrainingJobRecord{}, false
	}
	model, err := training.GetTrainingModel(r.Context(), modelKey)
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
	principal := deps.principalFromRequest(r, "")
	gpuPool, _ := model.Executor["gpu_pool"].(string)
	metadata := domain.JSONMap{}
	if inventory, ok := params["_review_inventory"]; ok {
		metadata["review_inventory"] = inventory
		delete(params, "_review_inventory")
	}
	job, err := training.CreateTrainingJob(r.Context(), domain.CreateTrainingJobInput{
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
		if _, failErr := training.UpdateTrainingJobStatus(failCtx, domain.UpdateTrainingJobStatusInput{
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
		if deps.workerRequestAuth(r) != workerAuthAbsent {
			writeError(w, http.StatusUnauthorized, errors.New("review pool dispatch requires a user session"))
			return
		}
		// Copying a snapshot reads every completed source twice and can write
		// up to 2 GB, so refuse a busy pool before preparing one. The store's
		// per-owner check stays the authority for races.
		if reviews, ok := deps.Store.(trainingReviewStore); ok {
			activity, err := reviews.ReviewActivity(r.Context(), modelKey, deps.principalFromRequest(r, "").UserID)
			if err != nil {
				writeReviewError(w, err)
				return
			}
			if activity.Latest.Status == "queued" || activity.Latest.Status == "running" {
				writeError(w, http.StatusConflict, errors.New("a review job is already running; wait for it to finish"))
				return
			}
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
	training, ok := deps.trainingWriteStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training writes are not configured"})
		return
	}
	modelKey := strings.TrimSpace(chi.URLParam(r, "model_key"))
	if _, err := training.GetTrainingModel(r.Context(), modelKey); err != nil {
		writeStoreError(w, err)
		return
	}
	principal := deps.principalFromRequest(r, "")
	draft, err := training.CreateTrainingGoldSetDraft(r.Context(), domain.CreateTrainingGoldSetInput{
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
// Go validates (draft status, BENCHMARK capability, operator confirm), flips
// to 'freezing', and dispatches training.gold_freeze; the worker runs the
// Python leakage hooks fail-closed and reports back; Go finalizes.
func (deps ServerDeps) handleFreezeTrainingGoldSet(w http.ResponseWriter, r *http.Request) {
	training, ok := deps.trainingWriteStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training writes are not configured"})
		return
	}
	modelKey := strings.TrimSpace(chi.URLParam(r, "model_key"))
	goldSetID := strings.TrimSpace(chi.URLParam(r, "gold_set_id"))
	goldSet, err := training.GetTrainingGoldSet(r.Context(), goldSetID)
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
	if goldSet.Status != "draft" && goldSet.Status != "failed" {
		writeJSON(w, http.StatusConflict, map[string]any{"error": "gold set is not freezable from status " + goldSet.Status})
		return
	}
	if _, err := training.UpdateTrainingGoldSetState(r.Context(), domain.UpdateTrainingGoldSetStateInput{
		GoldSetID: goldSetID, Status: "freezing",
	}); err != nil {
		writeStoreError(w, err)
		return
	}
	job, ok := deps.dispatchTrainingJob(w, r, modelKey, "training.gold_freeze", domain.JSONMap{
		"gold_set_id": goldSetID,
	}, nil)
	if !ok {
		// Roll the state back so the operator can retry.
		_, _ = training.UpdateTrainingGoldSetState(r.Context(), domain.UpdateTrainingGoldSetStateInput{
			GoldSetID: goldSetID, Status: "failed",
		})
		return
	}
	trainingDispatchResponse(w, job)
}

func (deps ServerDeps) handleDispatchTrainingBenchmark(w http.ResponseWriter, r *http.Request) {
	training, ok := deps.trainingWriteStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training writes are not configured"})
		return
	}
	modelKey := strings.TrimSpace(chi.URLParam(r, "model_key"))
	var request struct {
		VersionID string `json:"version_id"`
	}
	if !decodeOptionalJSON(w, r, &request) {
		return
	}
	gold, err := training.GetCurrentTrainingGoldSet(r.Context(), modelKey)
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
		status, statusErr := training.GetTrainingModelStatus(r.Context(), modelKey)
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
	version, err := training.GetTrainingModelVersion(r.Context(), versionID)
	if err != nil {
		writeStoreError(w, err)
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
	training, ok := deps.trainingWriteStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training writes are not configured"})
		return
	}
	modelKey := strings.TrimSpace(chi.URLParam(r, "model_key"))
	status, err := training.GetTrainingModelStatus(r.Context(), modelKey)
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
		if deps.workerRequestAuth(r) != workerAuthAbsent {
			writeStoreError(w, store.ErrNotFound)
			return
		}
		if _, err = deps.projectReviewStatus(r, &status); err != nil {
			writeReviewError(w, err)
			return
		}
	} else if status.RetrainGateCounts["review_pool_digest"] != nil {
		status.RetrainGate = false
		status.RetrainGateReasons = []string{"Check the selected data source first."}
	}
	if !status.RetrainGate {
		writeJSON(w, http.StatusConflict, map[string]any{
			"error":   "gate_blocked",
			"reasons": status.RetrainGateReasons,
		})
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
		active, activeErr := training.GetTrainingModelVersion(r.Context(), activeID)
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
	job, ok := deps.dispatchTrainingJob(w, r, modelKey, "training.assemble", params, &domain.TrainingRetrainRequestInput{
		Note:          request.Note,
		GatingSummary: domain.JSONMap{"source": map[bool]string{true: "review", false: "bisque"}[request.ReviewPool], "counts": status.RetrainGateCounts, "thresholds": status.RetrainGateThresholds},
	})
	if !ok {
		return
	}
	trainingDispatchResponse(w, job)
}

// mayDecideOnVersions reports whether the caller may decide which versions of a
// model there are and which one answers everybody's runs. As on the admin pages,
// that takes an admin once WorkOS signs people in.
func (deps ServerDeps) mayDecideOnVersions(r *http.Request) bool {
	return !deps.WorkOS.Enabled() || isWorkOSAdmin(r)
}

// requireModelAdmin guards the routes that decide it. The training worker passes
// on the one it calls: it registers the versions it trained.
func (deps ServerDeps) requireModelAdmin(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		worker := isWorkerScopedEndpoint(r) && deps.workerRequestAuth(r) == workerAuthValid
		if !worker && !deps.mayDecideOnVersions(r) {
			writeError(w, http.StatusForbidden, errors.New("admin role required"))
			return
		}
		next.ServeHTTP(w, r)
	})
}

// handleRegisterTrainingModelVersion: external checkpoint registration
// (section 3.6) - the route whose absence made benchmark-only onboarding
// depend on hand INSERTs. The version starts life guilty: candidate,
// unbenchmarked. Provenance is REQUIRED.
func (deps ServerDeps) handleRegisterTrainingModelVersion(w http.ResponseWriter, r *http.Request) {
	training, ok := deps.trainingWriteStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training writes are not configured"})
		return
	}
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
	if _, err := training.GetTrainingModel(r.Context(), modelKey); err != nil {
		writeStoreError(w, err)
		return
	}
	lineage := trainingLineageForModel(r.Context(), training, modelKey)
	if lineage == "" {
		writeJSON(w, http.StatusConflict, map[string]any{"error": "no lineage exists for model " + modelKey})
		return
	}
	metadata := domain.JSONMap{}
	for key, value := range request.Metadata {
		metadata[key] = value
	}
	metadata["provenance"] = request.Provenance
	version, err := training.CreateTrainingModelVersion(r.Context(), domain.CreateTrainingModelVersionInput{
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
	principal := deps.principalFromRequest(r, "")
	_, _ = training.AppendTrainingModelVersionEvent(r.Context(), domain.AppendTrainingModelVersionEventInput{
		VersionID: version.VersionID, EventType: "registered_external",
		ActorUserID: principal.UserID, ToStatus: "candidate",
	})
	writeJSON(w, http.StatusCreated, version)
}

func trainingLineageForModel(ctx context.Context, training trainingWriteStore, modelKey string) string {
	lineage, ok := trainingSharedLineageForModel(ctx, training, modelKey)
	if !ok {
		return ""
	}
	return lineage.LineageID
}

// trainingSharedLineageForModel is the shared-scope lineage walk every serving
// read shares (status, register, resolve) - the single active pointer lives on
// this row.
func trainingSharedLineageForModel(ctx context.Context, training trainingWriteStore, modelKey string) (domain.TrainingLineageRecord, bool) {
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
	training, ok := deps.trainingWriteStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training writes are not configured"})
		return
	}
	versionID := strings.TrimSpace(chi.URLParam(r, "version_id"))
	var request struct {
		Reason string `json:"reason"`
	}
	if !decodeOptionalJSON(w, r, &request) {
		return
	}
	version, err := training.GetTrainingModelVersion(r.Context(), versionID)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	if version.Status != "candidate" && version.Status != "canary" {
		writeJSON(w, http.StatusConflict, map[string]any{"error": "only candidate or canary versions can be dismissed (status " + version.Status + ")"})
		return
	}
	// Setting a canary aside ends its live trial.
	if version.Status == "canary" && !deps.mayDecideOnVersions(r) {
		writeError(w, http.StatusForbidden, errors.New("admin role required"))
		return
	}
	updated, err := training.UpdateTrainingModelVersion(r.Context(), domain.UpdateTrainingModelVersionInput{
		VersionID: versionID, Status: "rejected",
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	principal := deps.principalFromRequest(r, "")
	_, _ = training.AppendTrainingModelVersionEvent(r.Context(), domain.AppendTrainingModelVersionEventInput{
		VersionID: versionID, EventType: "rejected", ActorUserID: principal.UserID,
		FromStatus: version.Status, ToStatus: "rejected", Reason: strings.TrimSpace(request.Reason),
	})
	writeJSON(w, http.StatusOK, updated)
}

// handlePromoteTrainingModelVersionReal replaces the 501 stub: candidate ->
// canary and canary -> active, each re-validated INSIDE the store transaction
// (section 8.1/8.2). A client bypassing the disabled button still cannot
// promote a regressed weight.
func (deps ServerDeps) handlePromoteTrainingModelVersionReal(w http.ResponseWriter, r *http.Request) {
	training, ok := deps.trainingWriteStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training writes are not configured"})
		return
	}
	versionID := strings.TrimSpace(chi.URLParam(r, "version_id"))
	var request struct {
		Note           string `json:"note"`
		OverrideReason string `json:"override_reason"`
	}
	if !decodeOptionalJSON(w, r, &request) {
		return
	}
	principal := deps.principalFromRequest(r, "")
	version, err := training.PromoteTrainingModelVersion(r.Context(), domain.PromoteTrainingModelVersionInput{
		VersionID:      versionID,
		ActorUserID:    principal.UserID,
		OverrideReason: strings.TrimSpace(request.OverrideReason),
		Now:            time.Now().UTC(),
		RequiredMetricKeysCheck: func(metrics domain.JSONMap) error {
			return trainingRequiredMetricKeysCheck(metrics)
		},
	})
	if err != nil {
		var gateErr *domain.TrainingGateFailedError
		if errors.As(err, &gateErr) {
			writeJSON(w, http.StatusConflict, map[string]any{"error": "gate_failed", "reasons": gateErr.Reasons})
			return
		}
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, version)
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
	training, ok := deps.trainingWriteStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training writes are not configured"})
		return
	}
	versionID := strings.TrimSpace(chi.URLParam(r, "version_id"))
	var request struct {
		TargetVersionID string `json:"target_version_id"`
		Note            string `json:"note"`
	}
	if !decodeOptionalJSON(w, r, &request) {
		return
	}
	principal := deps.principalFromRequest(r, "")
	version, err := training.RollbackTrainingModelVersion(r.Context(), domain.RollbackTrainingModelVersionInput{
		VersionID:       versionID,
		TargetVersionID: strings.TrimSpace(request.TargetVersionID),
		ActorUserID:     principal.UserID,
		Reason:          strings.TrimSpace(request.Note),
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
	training, ok := deps.trainingWriteStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training reads are not configured"})
		return
	}
	modelKey := strings.TrimSpace(chi.URLParam(r, "model_key"))
	if _, err := training.GetTrainingModel(r.Context(), modelKey); err != nil {
		writeStoreError(w, err)
		return
	}
	lineage, ok := trainingSharedLineageForModel(r.Context(), training, modelKey)
	if !ok || strings.TrimSpace(lineage.ActiveVersionID) == "" {
		writeJSON(w, http.StatusNotFound, map[string]any{
			"error": "no active version for model " + modelKey + " - serve the baked default weights",
		})
		return
	}
	serve, err := training.GetTrainingModelVersion(r.Context(), lineage.ActiveVersionID)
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
		if canary, ok := newestTrainingCanaryVersion(r.Context(), training, lineage.LineageID); ok {
			serve = canary
			isCanary = true
		}
	}
	provenance, _ := jsonMapValue(serve.Metadata["provenance"])
	writeJSON(w, http.StatusOK, map[string]any{
		"model_key":      modelKey,
		"weights_uri":    serve.WeightsURI,
		"weights_sha256": jsonMapString(provenance, "weights_sha256"),
		"version_id":     serve.VersionID,
		"is_canary":      isCanary,
		"is_baked":       serve.Metadata["is_baked"] == true,
	})
}

func newestTrainingCanaryVersion(ctx context.Context, training trainingWriteStore, lineageID string) (domain.TrainingModelVersionRecord, bool) {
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
	training, ok := deps.trainingWriteStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training writes are not configured"})
		return
	}
	modelKey := strings.TrimSpace(chi.URLParam(r, "model_key"))
	if _, err := training.GetTrainingModel(r.Context(), modelKey); err != nil {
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
		if lineage, ok := trainingSharedLineageForModel(r.Context(), training, modelKey); ok {
			activeVersionID = strings.TrimSpace(lineage.ActiveVersionID)
		}
	}
	record, err := training.InsertTrainingCanaryObservation(r.Context(), domain.InsertTrainingCanaryObservationInput{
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
	training, ok := deps.trainingWriteStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training reads are not configured"})
		return
	}
	modelKey := strings.TrimSpace(chi.URLParam(r, "model_key"))
	if _, err := training.GetTrainingModel(r.Context(), modelKey); err != nil {
		writeStoreError(w, err)
		return
	}
	canaryVersionID := strings.TrimSpace(r.URL.Query().Get("canary_version_id"))
	observations, err := training.ListTrainingCanaryObservations(r.Context(), modelKey, canaryVersionID, clampLimit(parseLimit(r, 200), 1000))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"count": len(observations), "observations": observations})
}

// --- Worker endpoints (the Python training worker's HTTP contract) ----------

// trainingLeaseHeader carries the token of the lease under which a worker
// reports.
const trainingLeaseHeader = "X-Ultra-Training-Lease"

func (deps ServerDeps) handleAcquireTrainingJobLease(w http.ResponseWriter, r *http.Request) {
	training, ok := deps.trainingWriteStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training writes are not configured"})
		return
	}
	jobID := strings.TrimSpace(chi.URLParam(r, "job_id"))
	// ttl_seconds is float64: the Python worker serializes its float settings
	// as "3600.0", which encoding/json refuses to unmarshal into an int (the
	// 400 wedged the whole training queue on first live contact).
	var request struct {
		WorkerID   string  `json:"worker_id"`
		TTLSeconds float64 `json:"ttl_seconds"`
	}
	if !decodeJSON(w, r, &request) {
		return
	}
	lease, job, err := training.AcquireTrainingJobLease(r.Context(), domain.AcquireTrainingJobLeaseInput{
		JobID: jobID, WorkerID: strings.TrimSpace(request.WorkerID), TTL: trainingLeaseTTL(request.TTLSeconds),
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	// Flat lease fields at the top level - the worker's contract - with the
	// job nested for context.
	writeJSON(w, http.StatusOK, map[string]any{
		"job_id":           lease.JobID,
		"worker_id":        lease.WorkerID,
		"lease_token":      lease.LeaseToken,
		"lease_expires_at": lease.LeaseExpiresAt,
		"job":              job,
	})
}

func (deps ServerDeps) handleRenewTrainingJobLease(w http.ResponseWriter, r *http.Request) {
	training, ok := deps.trainingWriteStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training writes are not configured"})
		return
	}
	jobID := strings.TrimSpace(chi.URLParam(r, "job_id"))
	var request struct {
		LeaseToken string  `json:"lease_token"`
		TTLSeconds float64 `json:"ttl_seconds"`
	}
	if !decodeJSON(w, r, &request) {
		return
	}
	lease, err := training.RenewTrainingJobLease(r.Context(), domain.RenewTrainingJobLeaseInput{
		JobID: jobID, LeaseToken: strings.TrimSpace(request.LeaseToken), TTL: trainingLeaseTTL(request.TTLSeconds),
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, lease)
}

func (deps ServerDeps) handleReleaseTrainingJobLease(w http.ResponseWriter, r *http.Request) {
	training, ok := deps.trainingWriteStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training writes are not configured"})
		return
	}
	jobID := strings.TrimSpace(chi.URLParam(r, "job_id"))
	var request struct {
		LeaseToken string `json:"lease_token"`
	}
	if !decodeJSON(w, r, &request) {
		return
	}
	if err := training.ReleaseTrainingJobLease(r.Context(), domain.ReleaseTrainingJobLeaseInput{
		JobID: jobID, LeaseToken: strings.TrimSpace(request.LeaseToken),
	}); err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "released"})
}

func trainingLeaseTTL(seconds float64) time.Duration {
	if seconds <= 0 {
		// Training runs are HOURS long; the OS-thread keepalive renews at TTL/3.
		return 30 * time.Minute
	}
	return time.Duration(seconds * float64(time.Second))
}

func (deps ServerDeps) handleAppendTrainingJobEventHTTP(w http.ResponseWriter, r *http.Request) {
	training, ok := deps.trainingWriteStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training writes are not configured"})
		return
	}
	jobID := strings.TrimSpace(chi.URLParam(r, "job_id"))
	var request struct {
		EventType string         `json:"event_type"`
		Message   string         `json:"message"`
		Metadata  domain.JSONMap `json:"metadata"`
	}
	if !decodeJSON(w, r, &request) {
		return
	}
	event, err := training.AppendTrainingJobEvent(r.Context(), domain.AppendTrainingJobEventInput{
		JobID: jobID, LeaseToken: r.Header.Get(trainingLeaseHeader), EventType: strings.TrimSpace(request.EventType),
		Message: request.Message, Metadata: request.Metadata, TS: time.Now().UTC(),
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, event)
}

func (deps ServerDeps) handleUpdateTrainingJobStatusHTTP(w http.ResponseWriter, r *http.Request) {
	training, ok := deps.trainingWriteStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training writes are not configured"})
		return
	}
	jobID := strings.TrimSpace(chi.URLParam(r, "job_id"))
	var request struct {
		Status        string         `json:"status"`
		Error         string         `json:"error"`
		OutputSummary domain.JSONMap `json:"output_summary"`
	}
	if !decodeJSON(w, r, &request) {
		return
	}
	job, err := training.UpdateTrainingJobStatus(r.Context(), domain.UpdateTrainingJobStatusInput{
		JobID: jobID, Status: strings.TrimSpace(request.Status), LeaseToken: r.Header.Get(trainingLeaseHeader),
		Error: request.Error, OutputSummary: request.OutputSummary,
	})
	if err != nil {
		// A malformed worker receipt is a deterministic 400, not a 500.
		writeReviewError(w, err)
		return
	}
	deps.removeSnapshotOfEndedJob(job)
	writeJSON(w, http.StatusOK, job)
}

// handleTrainingBenchmarkResult is where the M2 engine meets the wire: the
// worker posts raw metrics; the CONTROL PLANE evaluates Gate B against the
// pinned baseline and stamps guardrails + promotion_benchmark_ready onto the
// version - the worker never self-grades.
func (deps ServerDeps) handleTrainingBenchmarkResult(w http.ResponseWriter, r *http.Request) {
	training, ok := deps.trainingWriteStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training writes are not configured"})
		return
	}
	jobID := strings.TrimSpace(chi.URLParam(r, "job_id"))
	job, err := training.GetHeldTrainingJob(r.Context(), jobID, r.Header.Get(trainingLeaseHeader))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	var request struct {
		ModelVersionID     string         `json:"model_version_id"`
		GoldSetID          string         `json:"gold_set_id"`
		GoldSetContentHash string         `json:"gold_set_content_hash"`
		MetricSchema       string         `json:"metric_schema"`
		KernelVersion      string         `json:"kernel_version"`
		Metrics            domain.JSONMap `json:"metrics"`
		ReportURI          string         `json:"report_uri"`
	}
	if !decodeJSON(w, r, &request) {
		return
	}
	if job.JobType != "training.benchmark" ||
		request.ModelVersionID != jsonMapString(job.Params, "model_version_id") ||
		request.GoldSetID != jsonMapString(job.Params, "gold_set_id") ||
		request.GoldSetContentHash != jsonMapString(job.Params, "gold_set_content_hash") {
		writeError(w, http.StatusConflict, errors.New("benchmark results are accepted only from the running benchmark job for this version and gold set"))
		return
	}
	result, evalErr := deps.evaluateAndStampBenchmark(r.Context(), training, job.ModelKey, request.ModelVersionID,
		request.GoldSetID, request.GoldSetContentHash, request.MetricSchema, request.KernelVersion,
		request.Metrics, request.ReportURI)
	if evalErr != nil {
		writeStoreError(w, evalErr)
		return
	}
	writeJSON(w, http.StatusOK, result)
}

func (deps ServerDeps) evaluateAndStampBenchmark(
	ctx context.Context,
	training trainingWriteStore,
	modelKey string,
	versionID string,
	goldSetID string,
	goldHash string,
	metricSchema string,
	kernelVersion string,
	metrics domain.JSONMap,
	reportURI string,
) (map[string]any, error) {
	model, err := training.GetTrainingModel(ctx, modelKey)
	if err != nil {
		return nil, err
	}
	clauseRecords, err := training.ListTrainingGuardrailClauses(ctx, modelKey)
	if err != nil {
		return nil, err
	}
	clauses := make([]gateengine.Clause, 0, len(clauseRecords))
	for _, record := range clauseRecords {
		clauses = append(clauses, gateengine.Clause{
			ClauseKey: record.ClauseKey, MetricPath: record.MetricPath, Comparator: record.Comparator,
			Value: record.Value, Slice: record.Slice, Params: record.Params,
			Enabled: record.Enabled, Required: record.Required,
		})
	}
	classNames := make([]string, 0, len(model.Classes))
	for _, name := range model.Classes {
		if text, ok := name.(string); ok {
			classNames = append(classNames, text)
		}
	}
	candidate := gateengine.Run{Metrics: metrics, MetricSchema: metricSchema, KernelVersion: kernelVersion, GoldHash: goldHash}

	// The pinned baseline: the ACTIVE version's latest run on this hash. A
	// baseline benchmarking ITSELF compares against itself (must pass).
	status, err := training.GetTrainingModelStatus(ctx, modelKey)
	if err != nil {
		return nil, err
	}
	baselineVersionID := strings.TrimSpace(status.ActiveModelVersion)
	baseline := candidate
	isBaselineRun := versionID == baselineVersionID
	if !isBaselineRun && baselineVersionID != "" {
		baselineRun, baselineErr := training.GetLatestTrainingBenchmarkRun(ctx, baselineVersionID, goldHash)
		if baselineErr != nil {
			if errors.Is(baselineErr, store.ErrNotFound) {
				// Fail closed toward re-baselining (section 7.5).
				baseline = gateengine.Run{MetricSchema: "missing", KernelVersion: "missing", GoldHash: goldHash}
			} else {
				return nil, baselineErr
			}
		} else {
			baseline = gateengine.Run{
				Metrics: baselineRun.Metrics, MetricSchema: baselineRun.MetricSchema,
				KernelVersion: baselineRun.KernelVersion, GoldHash: baselineRun.GoldSetContentHash,
			}
		}
	}

	verdict := gateengine.Evaluate(clauses, candidate, baseline, classNames)
	run, err := training.InsertTrainingBenchmarkRun(ctx, domain.InsertTrainingBenchmarkRunInput{
		ModelVersionID: versionID, GoldSetID: goldSetID, GoldSetContentHash: goldHash,
		MetricSchema: metricSchema, KernelVersion: kernelVersion, Metrics: metrics,
		GuardrailsPassed: verdict.Passed, GuardrailsReasons: verdict.Reasons, ReportURI: reportURI,
	})
	if err != nil {
		return nil, err
	}

	// Stamp the version: metrics summary + the pinned guardrails wire shape.
	version, err := training.GetTrainingModelVersion(ctx, versionID)
	if err != nil {
		return nil, err
	}
	gold, goldErr := training.GetTrainingGoldSet(ctx, goldSetID)
	goldVersion := int64(0)
	if goldErr == nil {
		goldVersion = gold.Version
	}
	stampedMetrics := domain.JSONMap{}
	for key, value := range metrics {
		stampedMetrics[key] = value
	}
	if aggregate, ok := metrics["aggregate"].(map[string]any); ok {
		if map50, ok := aggregate["map50"]; ok {
			stampedMetrics["map50"] = map50
		}
	}
	stampedMetrics["promotion_benchmark_ready"] = verdict.Passed
	metadata := domain.JSONMap{}
	for key, value := range version.Metadata {
		metadata[key] = value
	}
	metadata["guardrails"] = map[string]any{
		"passed":                verdict.Passed,
		"reasons":               verdict.Reasons,
		"clauses":               verdict.Clauses,
		"benchmarked_at":        time.Now().UTC().Format(time.RFC3339),
		"gold_set_version":      goldVersion,
		"gold_set_content_hash": goldHash,
		"report_uri":            reportURI,
	}
	if _, err := training.UpdateTrainingModelVersion(ctx, domain.UpdateTrainingModelVersionInput{
		VersionID: versionID, Metrics: stampedMetrics, Metadata: metadata,
	}); err != nil {
		return nil, err
	}
	return map[string]any{
		"run_id":            run.RunID,
		"guardrails_passed": verdict.Passed,
		"reasons":           verdict.Reasons,
		"baseline_run":      isBaselineRun,
	}, nil
}

// handleTrainingGoldResult finalizes the async freeze (section 4.6 step 3):
// frozen on success (with the sealed manifest facts), failed with recorded
// reasons on any violation. The job can only fail the draft, never expand it.
func (deps ServerDeps) handleTrainingGoldResult(w http.ResponseWriter, r *http.Request) {
	training, ok := deps.trainingWriteStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training writes are not configured"})
		return
	}
	jobID := strings.TrimSpace(chi.URLParam(r, "job_id"))
	job, err := training.GetHeldTrainingJob(r.Context(), jobID, r.Header.Get(trainingLeaseHeader))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	var request struct {
		GoldSetID        string         `json:"gold_set_id"`
		Status           string         `json:"status"` // frozen | failed
		ContentHash      string         `json:"content_hash"`
		LabelStats       domain.JSONMap `json:"label_stats"`
		StrataSummary    domain.JSONMap `json:"strata_summary"`
		Provenance       domain.JSONMap `json:"provenance"`
		SplitManifestURI string         `json:"split_manifest_uri"`
		// The worker reports structured violations: [{check, item_id, reason, defense?}].
		FailureReasons []domain.JSONMap `json:"failure_reasons"`
		Items          []goldItemWire   `json:"items"`
	}
	if !decodeJSON(w, r, &request) {
		return
	}
	if strings.TrimSpace(request.GoldSetID) == "" {
		// The dispatch pinned the gold set on the job envelope; the worker's
		// result payload may omit it (found live: an empty id fell through to
		// a store lookup 404 with no hint of the cause).
		request.GoldSetID = jsonMapString(job.Params, "gold_set_id")
	}
	if job.JobType != "training.gold_freeze" || request.GoldSetID != jsonMapString(job.Params, "gold_set_id") {
		writeError(w, http.StatusConflict, errors.New("gold results are accepted only from the running freeze job for this gold set"))
		return
	}
	if request.Status != "frozen" && request.Status != "failed" {
		writeError(w, http.StatusBadRequest, errors.New("gold result status must be frozen or failed"))
		return
	}
	itemCount := 0
	if request.Status == "frozen" && len(request.Items) > 0 {
		inputs := make([]domain.TrainingGoldItemInput, 0, len(request.Items))
		for _, item := range request.Items {
			inputs = append(inputs, item.toInput())
		}
		inserted, err := training.InsertTrainingGoldItems(r.Context(), request.GoldSetID, inputs)
		if err != nil {
			writeStoreError(w, err)
			return
		}
		itemCount = inserted
	}
	provenance := request.Provenance
	if request.Status == "failed" {
		if provenance == nil {
			provenance = domain.JSONMap{}
		}
		provenance["freeze_failure_reasons"] = request.FailureReasons
	}
	now := time.Now().UTC()
	var frozenAt *time.Time
	if request.Status == "frozen" {
		frozenAt = &now
	}
	goldSet, err := training.UpdateTrainingGoldSetState(r.Context(), domain.UpdateTrainingGoldSetStateInput{
		GoldSetID: request.GoldSetID, Status: request.Status, ContentHash: request.ContentHash,
		ItemCount: int64(itemCount), LabelStats: request.LabelStats, StrataSummary: request.StrataSummary,
		Provenance: provenance, SplitManifestURI: request.SplitManifestURI, FrozenAt: frozenAt,
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, goldSet)
}

// trainingSyncResult is the worker's flat contract: status fields at the top
// level plus the Gate A counts under retrain_gate_counts.
type trainingSyncResult struct {
	DatasetName            string         `json:"dataset_name"`
	DatasetID              string         `json:"dataset_id"`
	ModelHealth            string         `json:"model_health"`
	ReviewedImages         int64          `json:"reviewed_images"`
	UnreviewedImages       int64          `json:"unreviewed_images"`
	ClassCounts            domain.JSONMap `json:"class_counts"`
	PerClassNewObjects     domain.JSONMap `json:"per_class_new_objects"`
	UnsupportedClassCounts domain.JSONMap `json:"unsupported_class_counts"`
	RetrainGateCounts      struct {
		ReviewedImages int64            `json:"reviewed_images"`
		TotalObjects   int64            `json:"total_objects"`
		PerClass       map[string]int64 `json:"per_class"`
	} `json:"retrain_gate_counts"`
}

func (deps ServerDeps) handleTrainingStatusResult(w http.ResponseWriter, r *http.Request) {
	training, ok := deps.trainingWriteStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training writes are not configured"})
		return
	}
	jobID := strings.TrimSpace(chi.URLParam(r, "job_id"))
	job, err := training.GetHeldTrainingJob(r.Context(), jobID, r.Header.Get(trainingLeaseHeader))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	var result trainingSyncResult
	if !decodeJSON(w, r, &result) {
		return
	}
	// A private review check reports through its leased status receipt; only
	// a BisQue sync may write the shared model status.
	if job.Params["review_pool_digest"] != nil || job.JobType != "training.sync" {
		writeError(w, http.StatusConflict, errors.New("status results are accepted only from a BisQue sync job"))
		return
	}
	// A promotion or rollback that lands in between makes the store refuse the
	// write; the gate is then evaluated again, for the new active version.
	var updated domain.TrainingModelStatusRecord
	for range 3 {
		updated, err = storeTrainingSyncResult(r.Context(), training, job.ModelKey, result)
		if !errors.Is(err, store.ErrConflict) {
			break
		}
	}
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, updated)
}

// storeTrainingSyncResult writes the model status with the server-side Gate A
// evaluation (the trigger gate is computed HERE, from the policy row + the
// fixed active-passes-gold precondition, never by the worker).
func storeTrainingSyncResult(ctx context.Context, training trainingWriteStore, modelKey string, result trainingSyncResult) (domain.TrainingModelStatusRecord, error) {
	record, err := training.GetTrainingModelStatus(ctx, modelKey)
	if err != nil && !errors.Is(err, store.ErrNotFound) {
		return domain.TrainingModelStatusRecord{}, err
	}
	record.ModelKey = modelKey
	record.DatasetName = result.DatasetName
	if strings.TrimSpace(result.DatasetID) != "" {
		record.DatasetID = result.DatasetID
	}
	if strings.TrimSpace(result.ModelHealth) != "" {
		record.ModelHealth = result.ModelHealth
	}
	record.ReviewedImages = result.ReviewedImages
	record.UnreviewedImages = result.UnreviewedImages
	record.ClassCounts = result.ClassCounts
	record.PerClassNewObjects = result.PerClassNewObjects
	record.UnsupportedClassCounts = result.UnsupportedClassCounts
	now := time.Now().UTC()
	record.LastSyncAt = &now
	record.RetrainGateCounts = domain.JSONMap{
		"reviewed_images": result.RetrainGateCounts.ReviewedImages,
		"total_objects":   result.RetrainGateCounts.TotalObjects,
		"per_class":       result.RetrainGateCounts.PerClass,
	}

	daysSinceLastTrain := float64(-1)
	if record.LastRetrainAt != nil {
		daysSinceLastTrain = now.Sub(*record.LastRetrainAt).Hours() / 24
	}

	policyRecord, policyErr := training.GetTrainingGatePolicy(ctx, modelKey)
	if policyErr == nil {
		var activePassesGold *bool
		if gold, goldErr := training.GetCurrentTrainingGoldSet(ctx, modelKey); goldErr == nil {
			passes := false
			if record.ActiveModelVersion != "" {
				if run, runErr := training.GetLatestTrainingBenchmarkRun(ctx, record.ActiveModelVersion, gold.ContentHash); runErr == nil {
					passes = run.GuardrailsPassed
				}
			}
			activePassesGold = &passes
		}
		perClassPolicy := map[string]int64{}
		for name, raw := range policyRecord.MinPerClassObjects {
			if value, ok := raw.(float64); ok {
				perClassPolicy[name] = int64(value)
			}
		}
		gateA := gateengine.EvaluateGateA(gateengine.Policy{
			MinReviewed: policyRecord.MinReviewed, MinNewObjects: policyRecord.MinNewObjects,
			MinPerClassObjects: perClassPolicy, MinDays: policyRecord.MinDays,
		}, gateengine.GateACounts{
			ReviewedImagesSinceActive: result.RetrainGateCounts.ReviewedImages,
			NewTotalObjects:           result.RetrainGateCounts.TotalObjects,
			NewPerClassObjects:        result.RetrainGateCounts.PerClass,
			DaysSinceLastTrain:        daysSinceLastTrain,
			ActivePassesGold:          activePassesGold,
		})
		record.RetrainGate = gateA.Ready
		record.RetrainGateReasons = gateA.Reasons
		record.RetrainGateThresholds = domain.JSONMap{
			"min_reviewed": policyRecord.MinReviewed, "min_new_objects": policyRecord.MinNewObjects,
			"min_per_class_objects": policyRecord.MinPerClassObjects, "min_days": policyRecord.MinDays,
		}
	}
	return training.UpsertTrainingModelStatus(ctx, record)
}

// goldItemWire is the training worker's gold-item wire shape; label_uri,
// exif_present, and per-item label_stats ride into the stored input.
type goldItemWire struct {
	ItemID        string         `json:"item_id"`
	SourceRef     domain.JSONMap `json:"source_ref"`
	Slice         string         `json:"slice"`
	LabelKind     string         `json:"label_kind"`
	ContentSHA256 string         `json:"content_sha256"`
	Phash         *string        `json:"phash"`
	GTLabelSHA256 string         `json:"gt_label_sha256"`
	LabelURI      string         `json:"label_uri"`
	GTLabelURI    string         `json:"gt_label_uri"`
	Width         *int64         `json:"width"`
	Height        *int64         `json:"height"`
	ExifPresent   *bool          `json:"exif_present"`
	LabelStats    domain.JSONMap `json:"label_stats"`
	Metadata      domain.JSONMap `json:"metadata"`
	FootprintGeom domain.JSONMap `json:"footprint_geom"`
	StrataTags    domain.JSONMap `json:"strata_tags"`
}

func (w goldItemWire) toInput() domain.TrainingGoldItemInput {
	labelURI := w.GTLabelURI
	if strings.TrimSpace(labelURI) == "" {
		labelURI = w.LabelURI
	}
	metadata := domain.JSONMap{}
	for key, value := range w.Metadata {
		metadata[key] = value
	}
	if w.ExifPresent != nil {
		metadata["exif_present"] = *w.ExifPresent
	}
	if len(w.LabelStats) > 0 {
		metadata["label_stats"] = w.LabelStats
	}
	return domain.TrainingGoldItemInput{
		ItemID:        w.ItemID,
		SourceRef:     w.SourceRef,
		Slice:         w.Slice,
		LabelKind:     w.LabelKind,
		ContentSHA256: w.ContentSHA256,
		Phash:         w.Phash,
		GTLabelSHA256: w.GTLabelSHA256,
		GTLabelURI:    labelURI,
		Width:         w.Width,
		Height:        w.Height,
		Metadata:      metadata,
		FootprintGeom: w.FootprintGeom,
		StrataTags:    w.StrataTags,
	}
}
