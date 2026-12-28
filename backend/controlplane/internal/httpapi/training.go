package httpapi

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/config"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/go-chi/chi/v5"
)

// GoldGate training reads (M0). These replace the static/empty stubs: every
// value now comes from control_training_* rows, so the dashboard reports the
// truthful state (real zeros until the M1 sync, a real registry row, a real
// version 0). Write routes stay 501 until their milestones land.

func (deps ServerDeps) handleTrainingModels(w http.ResponseWriter, r *http.Request) {
	models, err := deps.Store.ListTrainingModels(r.Context())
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
	return modelKey == store.TrainingSeedModelKey && rareSpotServingResolver()
}

var rareSpotServingResolver = config.Setting("ULTRA_RARESPOT_SERVING_RESOLVER", false, config.Switch)

// The benchmark readiness fields derive from the ACTIVE version's pinned
// benchmark provenance (metadata.guardrails.benchmarked_at, the plan-pinned
// location the M2 engine stamps) — schema-agnostic, so a segmentation model's
// benchmark lights them up identically. promotion_benchmark_ready is the flat
// metrics key the plan pins for the promote gate. They can never report a
// readiness no benchmark produced.
func (deps ServerDeps) writeTrainingModelStatus(w http.ResponseWriter, r *http.Request, modelKey string) {
	status, err := deps.Store.GetTrainingModelStatus(r.Context(), modelKey)
	if errors.Is(err, store.ErrNotFound) {
		// A registered model without a status row (a freshly onboarded model
		// before its first sync) reads as honest zeros, not a 404 — the M5
		// onboarding walk depends on this. Unknown model keys still 404.
		model, modelErr := deps.Store.GetTrainingModel(r.Context(), modelKey)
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
	} else if trainedSinceSync(status) {
		// Nothing is known to be new before the next sync.
		status.PerClassNewObjects = domain.JSONMap{}
		status.RetrainGateCounts = domain.JSONMap{}
		status.RetrainGate = false
		status.RetrainGateReasons = []string{"Check the BisQue dataset again first. The model has been trained since the last check."}
	}
	activeMetrics := domain.JSONMap{}
	activeGuardrails := domain.JSONMap{}
	var activatedAt any
	if strings.TrimSpace(status.ActiveModelVersion) != "" {
		active, activeErr := deps.Store.GetTrainingModelVersion(r.Context(), status.ActiveModelVersion)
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
	events, err := deps.Store.ListTrainingModelEvents(r.Context(), status.ModelKey, 20)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	recentEvents := make([]trainingRecentEvent, len(events))
	for i, event := range events {
		recentEvents[i] = newTrainingRecentEvent(event)
	}
	goldEcho, canaryEcho, runningBenchmark, runningFinetune := deps.trainingStatusEchoes(r, status)
	writeJSON(w, http.StatusOK, map[string]any{
		"gold":                        goldEcho,
		"review_job":                  reviewJob,
		"canary":                      canaryEcho,
		"running_benchmark":           runningBenchmark,
		"running_finetune":            runningFinetune,
		"recent_events":               recentEvents,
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

// trainingEventWords say what happened to a model as the training page does.
var trainingEventWords = map[string]string{
	"added":                         "{version} added",
	"benchmark_passed":              "{version} passed the checks on the test images",
	"benchmark_failed":              "{version} failed the checks on the test images",
	"promoted_canary":               "{version} started its live trial",
	"promoted_active":               "{version} became the current version",
	"promote_with_pending_held_out": "{version} became the current version without a check on a new survey",
	"restored_active":               "Rolled back to {version}",
	"rejected":                      "{version} set aside",
	"training.sync.failed":          "Ultra couldn’t finish checking the images",
	"training.assemble.failed":      "Ultra couldn’t finish the training",
	"training.finetune.failed":      "Ultra couldn’t finish the training",
	"training.benchmark.failed":     "Ultra couldn’t test {version}",
	"training.gold_freeze.failed":   "Ultra couldn’t prepare the test images",
}

type trainingRecentEvent struct {
	At            time.Time `json:"ts"`
	Kind          string    `json:"kind"`
	VersionID     string    `json:"version_id,omitempty"`
	GoldHashShort string    `json:"gold_hash_short,omitempty"`
	ReportURI     string    `json:"report_uri,omitempty"`
	Summary       string    `json:"summary"`
}

func newTrainingRecentEvent(event domain.TrainingModelEvent) trainingRecentEvent {
	recent := trainingRecentEvent{
		At: event.At.UTC(), Kind: event.Kind, VersionID: event.VersionID,
		GoldHashShort: event.GoldSetContentHash[:min(6, len(event.GoldSetContentHash))],
		Summary:       strings.ReplaceAll(trainingEventWords[event.Kind], "{version}", event.VersionID),
	}
	// Other reports are files of the server, which a browser cannot open.
	if strings.HasPrefix(event.ReportURI, "https://") || strings.HasPrefix(event.ReportURI, "http://") {
		recent.ReportURI = event.ReportURI
	}
	return recent
}

func (deps ServerDeps) handleTrainingDomains(w http.ResponseWriter, r *http.Request) {
	domains, err := deps.Store.ListTrainingDomains(r.Context(), clampLimit(parseLimit(r, 200), 1000), parseOffset(r))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"count": len(domains), "domains": domains})
}

func (deps ServerDeps) handleTrainingLineages(w http.ResponseWriter, r *http.Request) {
	domainID := strings.TrimSpace(chi.URLParam(r, "domain_id"))
	lineages, err := deps.Store.ListTrainingLineages(r.Context(), domainID, clampLimit(parseLimit(r, 200), 1000), parseOffset(r))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"count": len(lineages), "lineages": lineages})
}

func (deps ServerDeps) handleTrainingVersions(w http.ResponseWriter, r *http.Request) {
	lineageID := strings.TrimSpace(chi.URLParam(r, "lineage_id"))
	versions, err := deps.Store.ListTrainingModelVersions(r.Context(), lineageID, clampLimit(parseLimit(r, 200), 1000), parseOffset(r))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"count": len(versions), "versions": versions})
}

func (deps ServerDeps) handleTrainingRetrainRequests(w http.ResponseWriter, r *http.Request) {
	modelKey := strings.TrimSpace(chi.URLParam(r, "model_key"))
	requests, err := deps.Store.ListTrainingRetrainRequests(r.Context(), modelKey, clampLimit(parseLimit(r, 200), 1000))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	user := principalFromRequest(r).UserID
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
// tables, each individually optional.
func (deps ServerDeps) trainingStatusEchoes(
	r *http.Request, status domain.TrainingModelStatusRecord,
) (any, any, any, any) {
	ctx := r.Context()

	var goldEcho any
	if goldSets, err := deps.Store.ListTrainingGoldSets(ctx, status.ModelKey, 1); err == nil && len(goldSets) > 0 {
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
		jobs, err := deps.Store.ListTrainingJobs(ctx, status.ModelKey, jobStatus, 10)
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
			case (job.JobType == "training.finetune" || job.JobType == "training.assemble") && runningFinetune == nil && (job.Params["review_pool_digest"] == nil || job.OwnerUserID == principalFromRequest(r).UserID):
				runningFinetune = deps.runningFinetuneEcho(ctx, job, startedAt)
			}
		}
		if runningBenchmark != nil && runningFinetune != nil {
			break
		}
	}

	var canaryEcho any
	if lineage, ok := trainingSharedLineageForModel(ctx, deps.Store, status.ModelKey); ok {
		versions, err := deps.Store.ListTrainingModelVersions(ctx, lineage.LineageID, 50, 0)
		if err == nil {
			for _, version := range versions {
				if version.Status != "canary" {
					continue
				}
				runs, err := deps.Store.CountTrainingTrialRuns(ctx, version.VersionID)
				if err != nil {
					break
				}
				canaryEcho = map[string]any{
					"canary_version_id": version.VersionID,
					"soak_started_at":   version.UpdatedAt.UTC().Format(time.RFC3339),
					"runs_observed":     runs,
					"min_soak_runs":     trainingMinSoakRuns(),
					"min_soak_hours":    trainingMinSoakHours(),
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
// in-flight job plus the completed/total (and best mAP) from the newest
// training.progress event of the worker that has it now. Read-time, best-effort
// — no progress yet simply omits the fields, never fails the status read.
func (deps ServerDeps) runningFinetuneEcho(
	ctx context.Context, job domain.TrainingJobRecord, startedAt time.Time,
) map[string]any {
	echo := map[string]any{
		"job_id":     job.JobID,
		"job_type":   job.JobType,
		"status":     job.Status,
		"started_at": startedAt.UTC().Format(time.RFC3339),
	}
	events, err := deps.Store.ListTrainingJobEvents(ctx, job.JobID, 10)
	if err != nil {
		return echo
	}
	for _, event := range events {
		switch event.EventType {
		case "training.progress":
			if event.Message != "" {
				echo["message"] = event.Message
			}
			for _, key := range []string{"completed", "total", "map50", "map50_95"} {
				if value, ok := event.Metadata[key]; ok {
					echo[key] = value
				}
			}
			return echo
		case "training.job.leased", "training.job.requeued":
			// What comes before belongs to an earlier worker, and is lost.
			return echo
		}
	}
	return echo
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

var (
	trainingMinSoakRuns  = config.Setting("ULTRA_CONTROL_TRAINING_MIN_SOAK_RUNS", 20, config.AtLeast(0))
	trainingMinSoakHours = config.Setting("ULTRA_CONTROL_TRAINING_MIN_SOAK_HOURS", 24, config.AtLeast(0))
)

type trainingModelRecord struct {
	Key               string         `json:"key"`
	Name              string         `json:"name"`
	Framework         string         `json:"framework"`
	TaskType          string         `json:"task_type"`
	Description       string         `json:"description"`
	SupportsTraining  bool           `json:"supports_training"`
	SupportsFinetune  bool           `json:"supports_finetune"`
	SupportsInference bool           `json:"supports_inference"`
	Dimensions        []string       `json:"dimensions"`
	DefaultConfig     domain.JSONMap `json:"default_config"`
}

type trainingModelsResponse struct {
	Count  int                   `json:"count"`
	Models []trainingModelRecord `json:"models"`
}
