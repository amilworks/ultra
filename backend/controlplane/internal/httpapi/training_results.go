package httpapi

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/gateengine"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/go-chi/chi/v5"
)

func (deps ServerDeps) handleAppendTrainingJobEventHTTP(w http.ResponseWriter, r *http.Request) {
	jobID := strings.TrimSpace(chi.URLParam(r, "job_id"))
	var request struct {
		EventType string         `json:"event_type"`
		Message   string         `json:"message"`
		Metadata  domain.JSONMap `json:"metadata"`
	}
	if !decodeJSON(w, r, &request) {
		return
	}
	event, err := deps.Store.AppendTrainingJobEvent(r.Context(), domain.AppendTrainingJobEventInput{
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
	jobID := strings.TrimSpace(chi.URLParam(r, "job_id"))
	var request struct {
		Status        string         `json:"status"`
		Error         string         `json:"error"`
		OutputSummary domain.JSONMap `json:"output_summary"`
	}
	if !decodeJSON(w, r, &request) {
		return
	}
	job, err := deps.Store.UpdateTrainingJobStatus(r.Context(), domain.UpdateTrainingJobStatusInput{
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
	job, err := deps.Store.GetTrainingJob(r.Context(), chi.URLParam(r, "job_id"))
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
	result, err := deps.judgeTrainingBenchmark(r.Context(), job.ModelKey, domain.TrainingBenchmarkRunInput{
		ModelVersionID: request.ModelVersionID, GoldSetID: request.GoldSetID, GoldSetContentHash: request.GoldSetContentHash,
		MetricSchema: request.MetricSchema, KernelVersion: request.KernelVersion, Metrics: request.Metrics, ReportURI: request.ReportURI,
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	receipt, err := deps.Store.StoreTrainingResult(r.Context(), domain.StoreTrainingResultInput{
		JobID: job.JobID, LeaseToken: r.Header.Get(trainingLeaseHeader), Benchmark: &result,
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, receipt)
}

// judgeTrainingBenchmark evaluates Gate B for a run and says what the version
// shows of it.
func (deps ServerDeps) judgeTrainingBenchmark(ctx context.Context, modelKey string, run domain.TrainingBenchmarkRunInput) (domain.TrainingBenchmarkResult, error) {
	model, err := deps.Store.GetTrainingModel(ctx, modelKey)
	if err != nil {
		return domain.TrainingBenchmarkResult{}, err
	}
	clauseRecords, err := deps.Store.ListTrainingGuardrailClauses(ctx, modelKey)
	if err != nil {
		return domain.TrainingBenchmarkResult{}, err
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
	candidate := gateengine.Run{Metrics: run.Metrics, MetricSchema: run.MetricSchema, KernelVersion: run.KernelVersion, GoldHash: run.GoldSetContentHash}

	// The pinned baseline: the ACTIVE version's latest run on this hash. A
	// baseline benchmarking ITSELF compares against itself (must pass).
	status, err := deps.Store.GetTrainingModelStatus(ctx, modelKey)
	if err != nil {
		return domain.TrainingBenchmarkResult{}, err
	}
	baselineVersionID := strings.TrimSpace(status.ActiveModelVersion)
	baseline := candidate
	isBaselineRun := run.ModelVersionID == baselineVersionID
	if !isBaselineRun && baselineVersionID != "" {
		baselineRun, baselineErr := deps.Store.GetLatestTrainingBenchmarkRun(ctx, baselineVersionID, run.GoldSetContentHash)
		if baselineErr != nil {
			if errors.Is(baselineErr, store.ErrNotFound) {
				// Fail closed toward re-baselining (section 7.5).
				baseline = gateengine.Run{MetricSchema: "missing", KernelVersion: "missing", GoldHash: run.GoldSetContentHash}
			} else {
				return domain.TrainingBenchmarkResult{}, baselineErr
			}
		} else {
			baseline = gateengine.Run{
				Metrics: baselineRun.Metrics, MetricSchema: baselineRun.MetricSchema,
				KernelVersion: baselineRun.KernelVersion, GoldHash: baselineRun.GoldSetContentHash,
			}
		}
	}

	verdict := gateengine.Evaluate(clauses, candidate, baseline, classNames)
	run.GuardrailsPassed, run.GuardrailsReasons = verdict.Passed, verdict.Reasons

	// The version gets a metrics summary and the pinned guardrails wire shape.
	gold, goldErr := deps.Store.GetTrainingGoldSet(ctx, run.GoldSetID)
	goldVersion := int64(0)
	if goldErr == nil {
		goldVersion = gold.Version
	}
	versionMetrics := domain.JSONMap{}
	for key, value := range run.Metrics {
		versionMetrics[key] = value
	}
	if aggregate, ok := run.Metrics["aggregate"].(map[string]any); ok {
		if map50, ok := aggregate["map50"]; ok {
			versionMetrics["map50"] = map50
		}
	}
	versionMetrics["promotion_benchmark_ready"] = verdict.Passed
	return domain.TrainingBenchmarkResult{
		Run:            run,
		BaselineRun:    isBaselineRun,
		VersionMetrics: versionMetrics,
		Guardrails: domain.JSONMap{
			"passed":                verdict.Passed,
			"reasons":               verdict.Reasons,
			"clauses":               verdict.Clauses,
			"benchmarked_at":        time.Now().UTC().Format(time.RFC3339),
			"baseline_version_id":   baselineVersionID,
			"gold_set_version":      goldVersion,
			"gold_set_content_hash": run.GoldSetContentHash,
			"report_uri":            run.ReportURI,
		},
	}, nil
}

// handleTrainingGoldResult finalizes the async freeze (section 4.6 step 3):
// frozen on success (with the sealed manifest facts), failed with recorded
// reasons on any violation. The job can only fail the draft, never expand it.
func (deps ServerDeps) handleTrainingGoldResult(w http.ResponseWriter, r *http.Request) {
	job, err := deps.Store.GetTrainingJob(r.Context(), chi.URLParam(r, "job_id"))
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
	var items []domain.TrainingGoldItemInput
	if request.Status == "frozen" {
		for _, item := range request.Items {
			items = append(items, item.toInput())
		}
	}
	provenance := request.Provenance
	if request.Status == "failed" {
		if provenance == nil {
			provenance = domain.JSONMap{}
		}
		provenance["freeze_failure_reasons"] = request.FailureReasons
	}
	receipt, err := deps.Store.StoreTrainingResult(r.Context(), domain.StoreTrainingResultInput{
		JobID: job.JobID, LeaseToken: r.Header.Get(trainingLeaseHeader),
		GoldFreeze: &domain.TrainingGoldFreezeResult{Items: items, State: domain.UpdateTrainingGoldSetStateInput{
			GoldSetID: request.GoldSetID, Status: request.Status, ContentHash: request.ContentHash,
			ItemCount: int64(len(items)), LabelStats: request.LabelStats, StrataSummary: request.StrataSummary,
			Provenance: provenance, SplitManifestURI: request.SplitManifestURI,
		}},
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	// An earlier worker of this job may have ended the freeze the other way.
	var goldSet domain.TrainingGoldSetRecord
	if err := json.Unmarshal(receipt, &goldSet); err != nil || goldSet.Status != request.Status {
		writeStoreError(w, store.Conflictf("the freeze has already ended: the gold set is %s", goldSet.Status))
		return
	}
	writeJSON(w, http.StatusOK, receipt)
}

// trainingSyncResult is what the worker found in the whole data set. What is new
// in it follows from what the last training used.
type trainingSyncResult struct {
	DatasetName            string           `json:"dataset_name"`
	DatasetID              string           `json:"dataset_id"`
	ModelHealth            string           `json:"model_health"`
	ReviewedImages         int64            `json:"reviewed_images"`
	UnreviewedImages       int64            `json:"unreviewed_images"`
	ClassCounts            map[string]int64 `json:"class_counts"`
	UnsupportedClassCounts domain.JSONMap   `json:"unsupported_class_counts"`
}

func (deps ServerDeps) handleTrainingStatusResult(w http.ResponseWriter, r *http.Request) {
	job, err := deps.Store.GetTrainingJob(r.Context(), chi.URLParam(r, "job_id"))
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
	var receipt json.RawMessage
	for range 3 {
		var status domain.TrainingModelStatusRecord
		if status, err = judgeTrainingSync(r.Context(), deps.Store, job.ModelKey, result); err != nil {
			break
		}
		receipt, err = deps.Store.StoreTrainingResult(r.Context(), domain.StoreTrainingResultInput{
			JobID: job.JobID, LeaseToken: r.Header.Get(trainingLeaseHeader), ModelStatus: &status,
		})
		if !errors.Is(err, store.ErrActiveVersionChanged) {
			break
		}
	}
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, receipt)
}

// judgeTrainingSync returns the model status with the server-side Gate A
// evaluation (the trigger gate is computed HERE, from the policy row + the
// fixed active-passes-gold precondition, never by the worker).
func judgeTrainingSync(ctx context.Context, training trainingStore, modelKey string, result trainingSyncResult) (domain.TrainingModelStatusRecord, error) {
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
	record.UnsupportedClassCounts = result.UnsupportedClassCounts
	now := time.Now().UTC()
	record.LastSyncAt = &now

	trained, err := lastTrainedCounts(ctx, training, modelKey)
	if err != nil {
		return domain.TrainingModelStatusRecord{}, err
	}
	newImages := max(0, result.ReviewedImages-trained.ReviewedImages)
	newObjects, newPerClass := int64(0), map[string]int64{}
	record.ClassCounts, record.PerClassNewObjects = domain.JSONMap{}, domain.JSONMap{}
	for name, count := range result.ClassCounts {
		newPerClass[name] = max(0, count-trained.PerClass[name])
		newObjects += newPerClass[name]
		record.ClassCounts[name] = count
		record.PerClassNewObjects[name] = newPerClass[name]
	}
	record.RetrainGateCounts = domain.JSONMap{
		"reviewed_images": newImages,
		"total_objects":   newObjects,
		"per_class":       newPerClass,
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
			ReviewedImagesSinceActive: newImages,
			NewTotalObjects:           newObjects,
			NewPerClassObjects:        newPerClass,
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
	return record, nil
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
