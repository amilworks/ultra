package httpapi

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/go-chi/chi/v5"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// GoldGate training reads (M0). These replace the static/empty stubs: every
// value now comes from control_training_* rows, so the dashboard reports the
// truthful state (real zeros until the M1 sync, a real registry row, a real
// version 0). Write routes stay 501 until their milestones land.

type trainingStore interface {
	ListTrainingModels(ctx context.Context) ([]domain.TrainingModelRecord, error)
	GetTrainingModel(ctx context.Context, modelKey string) (domain.TrainingModelRecord, error)
	GetTrainingModelStatus(ctx context.Context, modelKey string) (domain.TrainingModelStatusRecord, error)
	ListTrainingDomains(ctx context.Context, limit int, offset int) ([]domain.TrainingDomainRecord, error)
	ListTrainingLineages(ctx context.Context, domainID string, limit int, offset int) ([]domain.TrainingLineageRecord, error)
	ListTrainingModelVersions(ctx context.Context, lineageID string, limit int, offset int) ([]domain.TrainingModelVersionRecord, error)
	GetTrainingModelVersion(ctx context.Context, versionID string) (domain.TrainingModelVersionRecord, error)
	ListTrainingRetrainRequests(ctx context.Context, modelKey string, limit int) ([]domain.TrainingRetrainRequestRecord, error)
}

// Both stores must satisfy the capability interface at compile time — a silent
// type-assertion failure would degrade every training read to empty/503 (the
// facade failure mode this milestone exists to kill).
var (
	_ trainingStore = (*store.PostgresStore)(nil)
	_ trainingStore = (*store.MemoryStore)(nil)
)

func (deps ServerDeps) trainingStore() (trainingStore, bool) {
	if deps.Store == nil {
		return nil, false
	}
	training, ok := deps.Store.(trainingStore)
	return training, ok
}

func (deps ServerDeps) handleTrainingModels(w http.ResponseWriter, r *http.Request) {
	training, ok := deps.trainingStore()
	if !ok {
		writeJSON(w, http.StatusOK, trainingModelsResponse{Count: 0, Models: []trainingModelRecord{}})
		return
	}
	models, err := training.ListTrainingModels(r.Context())
	if err != nil {
		writeStoreError(w, err)
		return
	}
	records := make([]trainingModelRecord, 0, len(models))
	for _, model := range models {
		records = append(records, trainingModelRecordFromDomain(model))
	}
	writeJSON(w, http.StatusOK, trainingModelsResponse{Count: len(records), Models: records})
}

func trainingModelRecordFromDomain(model domain.TrainingModelRecord) trainingModelRecord {
	// Exact-match capability semantics, mirroring the Python manifests
	// (CAPABILITY_ALLOWED_PHASES): a malformed registry row should fail
	// visibly, not be forgiven into a capability the worker won't honor.
	capabilities := map[string]bool{}
	for _, capability := range model.Capabilities {
		capabilities[capability] = true
	}
	dimensions := metadataStringSlice(model.Metadata["dimensions"])
	if len(dimensions) == 0 {
		dimensions = []string{"2d"}
	}
	return trainingModelRecord{
		Key:               model.ModelKey,
		Name:              model.DisplayName,
		Framework:         jsonMapString(model.Metadata, "framework"),
		TaskType:          model.TaskType,
		Description:       jsonMapString(model.Metadata, "description"),
		SupportsTraining:  capabilities["FINETUNE"],
		SupportsFinetune:  capabilities["FINETUNE"],
		SupportsInference: true,
		Dimensions:        dimensions,
		DefaultConfig: domain.JSONMap{
			"workflow": jsonMapString(model.Metadata, "workflow"),
			// The M0 "not_configured" honesty flag retired with the M1 job
			// spine: dispatch routes + the worker exist, so a registered model
			// IS configured. The UI's not-configured overlay now keys only on
			// deployments that truly lack the training tables (503 reads).
			"training_state": "configured",
			"capabilities":   model.Capabilities,
			"metric_schema":  model.MetricSchema,
			"dataset_format": model.DatasetFormat,
			"requires_phash": model.RequiresPhash,
			"classes":        model.Classes,
		},
	}
}

// handleTrainingModelStatus serves the generic model-scoped status read.
func (deps ServerDeps) handleTrainingModelStatus(w http.ResponseWriter, r *http.Request) {
	deps.writeTrainingModelStatus(w, r, strings.TrimSpace(chi.URLParam(r, "model_key")))
}

// servingTorch is the PyTorch release in the sandbox image, where users run the model.
// A benchmark runs in the compute service's image and names its own release in
// metrics.eval.runtime, so the two can be compared before a version is promoted.
var servingTorch = map[string]string{store.TrainingSeedModelKey: "2.12.1"}

// servesPromotedVersions reads the switch of the agent workers: only with it do
// detection runs ask for the promoted version, and only then can a live trial
// count its runs.
func servesPromotedVersions(modelKey string) bool {
	if modelKey != store.TrainingSeedModelKey {
		return false
	}
	switch strings.ToLower(strings.TrimSpace(os.Getenv("ULTRA_RARESPOT_SERVING_RESOLVER"))) {
	case "1", "true", "yes", "y", "on":
		return true
	}
	return false
}

// The benchmark readiness fields derive from the ACTIVE version's pinned
// benchmark provenance (metadata.guardrails.benchmarked_at, the plan-pinned
// location the M2 engine stamps) — schema-agnostic, so a segmentation model's
// benchmark lights them up identically. promotion_benchmark_ready is the flat
// metrics key the plan pins for the promote gate. They can never report a
// readiness no benchmark produced.
func (deps ServerDeps) writeTrainingModelStatus(w http.ResponseWriter, r *http.Request, modelKey string) {
	training, ok := deps.trainingStore()
	if !ok {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "training reads are not configured"})
		return
	}
	status, err := training.GetTrainingModelStatus(r.Context(), modelKey)
	if errors.Is(err, store.ErrNotFound) {
		// A registered model without a status row (a freshly onboarded model
		// before its first sync) reads as honest zeros, not a 404 — the M5
		// onboarding walk depends on this. Unknown model keys still 404.
		model, modelErr := training.GetTrainingModel(r.Context(), modelKey)
		if modelErr != nil {
			writeStoreError(w, modelErr)
			return
		}
		status = domain.TrainingModelStatusRecord{
			ModelKey:               model.ModelKey,
			ClassCounts:            domain.JSONMap{},
			PerClassNewObjects:     domain.JSONMap{},
			UnsupportedClassCounts: domain.JSONMap{},
			RetrainGateReasons:     []string{"No data has been synced for this model yet."},
			RetrainGateCounts:      domain.JSONMap{},
			RetrainGateThresholds:  domain.JSONMap{},
		}
	} else if err != nil {
		writeStoreError(w, err)
		return
	}
	var reviewJob any
	if r.URL.Query().Get("review_pool") == "true" {
		a, e := deps.projectReviewStatus(r, &status)
		if e != nil {
			writeReviewError(w, e)
			return
		}
		reviewJob = reviewJobEcho(a.Latest)
	} else if status.RetrainGateCounts["review_pool_digest"] != nil {
		status.DatasetName = "BisQue"
		status.ReviewedImages = 0
		status.UnreviewedImages = 0
		status.ClassCounts = domain.JSONMap{}
		status.PerClassNewObjects = domain.JSONMap{}
		status.RetrainGate = false
		status.LastSyncAt = nil
		status.RetrainGateCounts = domain.JSONMap{}
		status.RetrainGateReasons = []string{"Check the BisQue dataset first."}
	}
	activeMetrics := domain.JSONMap{}
	activeGuardrails := domain.JSONMap{}
	var activatedAt any
	if strings.TrimSpace(status.ActiveModelVersion) != "" {
		active, activeErr := training.GetTrainingModelVersion(r.Context(), status.ActiveModelVersion)
		switch {
		case activeErr == nil:
			activeMetrics = active.Metrics
			if guardrails, ok := active.Metadata["guardrails"].(map[string]any); ok {
				activeGuardrails = guardrails
			}
			if active.ActivatedAt != nil {
				activatedAt = active.ActivatedAt
			}
		case errors.Is(activeErr, store.ErrNotFound):
			// Dangling pointer: degrade to unbenchmarked rather than 500, but
			// this is the silent-null class — surface it in the reasons.
			status.RetrainGateReasons = append(status.RetrainGateReasons,
				"active_model_version "+status.ActiveModelVersion+" has no version row - the lineage needs repair.")
		default:
			// A transient store error must not masquerade as "unbenchmarked".
			writeStoreError(w, activeErr)
			return
		}
	}
	lastBenchmarkAt := activeGuardrails["benchmarked_at"]
	canonicalReady := lastBenchmarkAt != nil
	promotionReady := false
	if value, ok := activeMetrics["promotion_benchmark_ready"].(bool); ok {
		promotionReady = value
	}
	goldEcho, canaryEcho, runningBenchmark, runningFinetune := deps.trainingStatusEchoes(r, status)
	writeJSON(w, http.StatusOK, map[string]any{
		"gold":                        goldEcho,
		"review_job":                  reviewJob,
		"canary":                      canaryEcho,
		"running_benchmark":           runningBenchmark,
		"running_finetune":            runningFinetune,
		"model_key":                   status.ModelKey,
		"dataset_name":                status.DatasetName,
		"dataset_id":                  nullableString(status.DatasetID),
		"last_sync_at":                status.LastSyncAt,
		"next_sync_at":                nil,
		"last_retrain_at":             status.LastRetrainAt,
		"active_model_version":        nullableString(status.ActiveModelVersion),
		"active_version_activated_at": activatedAt,
		"model_health":                status.ModelHealth,
		"reviewed_images":             status.ReviewedImages,
		"unreviewed_images":           status.UnreviewedImages,
		"class_counts":                status.ClassCounts,
		"per_class_new_objects":       status.PerClassNewObjects,
		"unsupported_class_counts":    status.UnsupportedClassCounts,
		"detection_counts":            domain.JSONMap{},
		"latest_metrics":              activeMetrics,
		"benchmark_baseline":          activeMetrics,
		"benchmark_latest_candidate":  domain.JSONMap{},
		"last_benchmark_at":           lastBenchmarkAt,
		"benchmark_ready":             canonicalReady,
		"canonical_benchmark_ready":   canonicalReady,
		"promotion_benchmark_ready":   promotionReady,
		"serving_torch":               nullableString(servingTorch[status.ModelKey]),
		"serves_promoted_versions":    servesPromotedVersions(status.ModelKey),
		"retrain_gate":                status.RetrainGate,
		"retrain_gate_reasons":        status.RetrainGateReasons,
		"retrain_gate_counts":         status.RetrainGateCounts,
		"retrain_gate_thresholds":     status.RetrainGateThresholds,
	})
}

func (deps ServerDeps) handleTrainingDomains(w http.ResponseWriter, r *http.Request) {
	training, ok := deps.trainingStore()
	if !ok {
		writeJSON(w, http.StatusOK, map[string]any{"count": 0, "domains": []any{}})
		return
	}
	domains, err := training.ListTrainingDomains(r.Context(), clampLimit(parseLimit(r, 200), 1000), parseOffset(r))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"count": len(domains), "domains": domains})
}

func (deps ServerDeps) handleTrainingLineages(w http.ResponseWriter, r *http.Request) {
	training, ok := deps.trainingStore()
	if !ok {
		writeJSON(w, http.StatusOK, map[string]any{"count": 0, "lineages": []any{}})
		return
	}
	domainID := strings.TrimSpace(chi.URLParam(r, "domain_id"))
	lineages, err := training.ListTrainingLineages(r.Context(), domainID, clampLimit(parseLimit(r, 200), 1000), parseOffset(r))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"count": len(lineages), "lineages": lineages})
}

func (deps ServerDeps) handleTrainingVersions(w http.ResponseWriter, r *http.Request) {
	training, ok := deps.trainingStore()
	if !ok {
		writeJSON(w, http.StatusOK, map[string]any{"count": 0, "versions": []any{}})
		return
	}
	lineageID := strings.TrimSpace(chi.URLParam(r, "lineage_id"))
	versions, err := training.ListTrainingModelVersions(r.Context(), lineageID, clampLimit(parseLimit(r, 200), 1000), parseOffset(r))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"count": len(versions), "versions": versions})
}

func (deps ServerDeps) handleTrainingRetrainRequests(w http.ResponseWriter, r *http.Request) {
	training, ok := deps.trainingStore()
	if !ok {
		writeJSON(w, http.StatusOK, map[string]any{"count": 0, "requests": []any{}})
		return
	}
	modelKey := strings.TrimSpace(chi.URLParam(r, "model_key"))
	requests, err := training.ListTrainingRetrainRequests(r.Context(), modelKey, clampLimit(parseLimit(r, 200), 1000))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	user := deps.principalFromRequest(r, "").UserID
	visible := requests[:0]
	for _, request := range requests {
		if request.GatingSummary["source"] == "review" && request.RequestedByUserID != user {
			continue
		}
		visible = append(visible, request)
	}
	writeJSON(w, http.StatusOK, map[string]any{"count": len(visible), "requests": visible})
}

func nullableString(value string) any {
	if strings.TrimSpace(value) == "" {
		return nil
	}
	return value
}

// trainingStatusEchoes assembles the v1.3 status-read echoes (plan 3.6/14.5:
// gold.freeze_state, canary soak, running_benchmark) at READ time — zero new
// tables, each individually optional so the UI degrades cleanly when this
// deployment lacks the write store.
func (deps ServerDeps) trainingStatusEchoes(
	r *http.Request, status domain.TrainingModelStatusRecord,
) (any, any, any, any) {
	training, ok := deps.trainingWriteStore()
	if !ok {
		return nil, nil, nil, nil
	}
	ctx := r.Context()

	var goldEcho any
	if goldSets, err := training.ListTrainingGoldSets(ctx, status.ModelKey, 1); err == nil && len(goldSets) > 0 {
		newest := goldSets[0]
		state := "ready" // a draft exists and is freezable
		switch newest.Status {
		case "frozen", "freezing", "failed":
			state = newest.Status
		}
		echo := map[string]any{
			"gold_set_id":      newest.GoldSetID,
			"gold_set_version": newest.Version,
			"freeze_state":     state,
		}
		if newest.ContentHash != "" {
			echo["content_hash"] = newest.ContentHash
		}
		if heldOut, ok := newest.Provenance["held_out_state"].(string); ok && heldOut != "" {
			echo["held_out_state"] = heldOut
		}
		if raw, ok := newest.Provenance["freeze_failure_reasons"].([]any); ok && len(raw) > 0 {
			reasons := make([]string, 0, len(raw))
			for _, entry := range raw {
				if violation, ok := entry.(map[string]any); ok {
					reasons = append(reasons, jsonMapString(violation, "check")+": "+jsonMapString(violation, "reason"))
				}
			}
			echo["freeze_failure_reasons"] = reasons
		}
		if reason := jsonMapString(newest.Provenance, "worker_failure"); state == "failed" && reason != "" {
			echo["freeze_failure_reasons"] = []string{reason}
		}
		if (state == "ready" || state == "failed") && !goldSourceConfigured() {
			echo["freeze_state"] = "blocked"
		}
		goldEcho = echo
	} else if err == nil {
		// Only independent survey configuration can enable a first freeze.
		state := "blocked"
		if goldSourceConfigured() {
			state = "ready"
		}
		goldEcho = map[string]any{"freeze_state": state}
	}

	var runningBenchmark any
	var runningFinetune any
	for _, jobStatus := range []string{"running", "queued"} {
		jobs, err := training.ListTrainingJobs(ctx, status.ModelKey, jobStatus, 10)
		if err != nil {
			break
		}
		for _, job := range jobs {
			startedAt := job.CreatedAt
			if !job.StartedAt.IsZero() {
				startedAt = job.StartedAt
			}
			switch {
			case job.JobType == "training.benchmark" && runningBenchmark == nil:
				versionID := jsonMapString(job.Params, "model_version_id")
				if versionID == "" || versionID == status.ActiveModelVersion {
					versionID = "baseline"
				}
				runningBenchmark = map[string]any{
					"version_id": versionID,
					"started_at": startedAt.UTC().Format(time.RFC3339),
				}
			case (job.JobType == "training.finetune" || job.JobType == "training.assemble") && runningFinetune == nil && (job.Params["review_pool_digest"] == nil || job.OwnerUserID == deps.principalFromRequest(r, "").UserID):
				runningFinetune = deps.runningFinetuneEcho(ctx, training, job, startedAt)
			}
		}
		if runningBenchmark != nil && runningFinetune != nil {
			break
		}
	}

	var canaryEcho any
	if lineage, ok := trainingSharedLineageForModel(ctx, training, status.ModelKey); ok {
		versions, err := training.ListTrainingModelVersions(ctx, lineage.LineageID, 50, 0)
		if err == nil {
			for _, version := range versions {
				if version.Status != "canary" {
					continue
				}
				observations, _ := training.ListTrainingCanaryObservations(ctx, status.ModelKey, version.VersionID, 1000)
				// A run that a worker reports twice is still one run.
				runs := map[string]bool{}
				for _, observation := range observations {
					runs[observation.RunID] = true
				}
				canaryEcho = map[string]any{
					"canary_version_id": version.VersionID,
					"soak_started_at":   version.UpdatedAt.UTC().Format(time.RFC3339),
					"runs_observed":     len(runs),
					"min_soak_runs":     envIntDefault("ULTRA_CONTROL_TRAINING_MIN_SOAK_RUNS", 20),
					"min_soak_hours":    envIntDefault("ULTRA_CONTROL_TRAINING_MIN_SOAK_HOURS", 24),
					// The resolver's fnv1a32(run_id)%10 split.
					"traffic_fraction": 0.1,
				}
				break
			}
		}
	}

	return goldEcho, canaryEcho, runningBenchmark, runningFinetune
}

// runningFinetuneEcho surfaces live finetune progress on the status read: the
// in-flight job plus the completed/total (and best mAP) from its latest
// training.progress event. Read-time, best-effort — a missing event store or no
// progress yet simply omits the fields, never fails the status read.
func (deps ServerDeps) runningFinetuneEcho(
	ctx context.Context, training trainingWriteStore, job domain.TrainingJobRecord, startedAt time.Time,
) map[string]any {
	echo := map[string]any{
		"job_id":     job.JobID,
		"job_type":   job.JobType,
		"status":     job.Status,
		"started_at": startedAt.UTC().Format(time.RFC3339),
	}
	events, err := training.ListTrainingJobEvents(ctx, job.JobID, 200)
	if err != nil {
		return echo
	}
	var latest *domain.TrainingJobEventRecord
	for i := range events {
		if events[i].EventType == "training.progress" {
			if latest == nil || events[i].Sequence > latest.Sequence {
				latest = &events[i]
			}
		}
	}
	if latest != nil {
		if latest.Message != "" {
			echo["message"] = latest.Message
		}
		for _, key := range []string{"completed", "total", "map50", "map50_95"} {
			if value, ok := latest.Metadata[key]; ok {
				echo[key] = value
			}
		}
	}
	return echo
}

func envIntDefault(name string, fallback int) int {
	value := strings.TrimSpace(os.Getenv(name))
	if value == "" {
		return fallback
	}
	parsed, err := strconv.Atoi(value)
	if err != nil {
		return fallback
	}
	return parsed
}

func jsonMapString(m domain.JSONMap, key string) string {
	if m == nil {
		return ""
	}
	value, ok := m[key]
	if !ok {
		return ""
	}
	text := strings.TrimSpace(fmt.Sprint(value))
	if text == "<nil>" {
		return ""
	}
	return text
}
