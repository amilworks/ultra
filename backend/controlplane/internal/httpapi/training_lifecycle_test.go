package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// The GoldGate lifecycle, end to end over the real router + MemoryStore +
// MemoryBus: dispatch (capability-gated), the async gold freeze, benchmark
// stamping through the gate engine (the worker never self-grades), the
// server-vetoed promote, the held-out override, and the ungated rollback.

func newTrainingTestRouter(t *testing.T) (http.Handler, *store.MemoryStore, *eventbus.MemoryBus) {
	t.Helper()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Version: "test", Runs: service, Store: mem, TrainingJobs: bus})
	return router, mem, bus
}

func doJSON(t *testing.T, router http.Handler, method, path string, body any) (*httptest.ResponseRecorder, map[string]any) {
	t.Helper()
	var reader *bytes.Reader
	if body != nil {
		payload, err := json.Marshal(body)
		if err != nil {
			t.Fatalf("marshal request: %v", err)
		}
		reader = bytes.NewReader(payload)
	} else {
		reader = bytes.NewReader(nil)
	}
	req := httptest.NewRequest(method, path, reader)
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	decoded := map[string]any{}
	if len(rec.Body.Bytes()) > 0 {
		_ = json.Unmarshal(rec.Body.Bytes(), &decoded)
	}
	return rec, decoded
}

// asTrainingWorker takes the lease of the job and sends every request with it.
func asTrainingWorker(t *testing.T, router http.Handler, jobID string) http.Handler {
	t.Helper()
	rec, lease := doJSON(t, router, http.MethodPost, "/v2/training/jobs/"+jobID+"/lease", map[string]any{"worker_id": "trainer"})
	if rec.Code != http.StatusOK {
		t.Fatalf("lease = %d body=%s", rec.Code, rec.Body)
	}
	return withTrainingLease(router, lease["lease_token"].(string))
}

func withTrainingLease(router http.Handler, token string) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		r.Header.Set("X-Ultra-Training-Lease", token)
		router.ServeHTTP(w, r)
	})
}

func passingDetectionMetrics(map50 float64) domain.JSONMap {
	return domain.JSONMap{
		"aggregate": map[string]any{"map50": map50, "map50_95": map50 - 0.2, "fp_per_empty_frame": 0.28, "precision_at_op": 0.8, "recall_at_op": 0.65},
		"per_class": map[string]any{
			"prairie_dog": map[string]any{"recall_at_op": 0.62, "ap50": map50 - 0.05, "predicted_count": float64(40), "label_count": float64(60)},
			"burrow":      map[string]any{"recall_at_op": 0.71, "ap50": map50, "predicted_count": float64(220), "label_count": float64(240)},
		},
		"per_slice": map[string]any{
			"prior_train":   map[string]any{"map50": map50 - 0.01, "label_count": float64(300)},
			"held_out_test": map[string]any{"map50": nil, "label_count": float64(0)},
		},
	}
}

func postBenchmarkResult(t *testing.T, router http.Handler, modelKey, versionID, goldSetID, goldHash string, metrics domain.JSONMap) map[string]any {
	t.Helper()
	// Dispatch a benchmark job first (the worker reports against its job id).
	rec, dispatch := doJSON(t, router, http.MethodPost, "/v2/training/models/"+modelKey+"/benchmark/run",
		map[string]any{"version_id": versionID})
	if rec.Code != http.StatusAccepted {
		t.Fatalf("benchmark dispatch = %d body=%s", rec.Code, rec.Body.String())
	}
	jobID, _ := dispatch["job_id"].(string)
	rec, result := doJSON(t, asTrainingWorker(t, router, jobID), http.MethodPost, "/v2/training/jobs/"+jobID+"/benchmark-result", map[string]any{
		"model_version_id":      versionID,
		"gold_set_id":           goldSetID,
		"gold_set_content_hash": goldHash,
		"metric_schema":         "detection.v1",
		"kernel_version":        "yolov5_two_pass/v1",
		"metrics":               metrics,
		"report_uri":            "file:///tmp/report-" + versionID + ".json",
	})
	if rec.Code != http.StatusOK {
		t.Fatalf("benchmark-result = %d body=%s", rec.Code, rec.Body.String())
	}
	return result
}

// freezeGoldViaAPI walks draft -> freeze dispatch -> worker gold-result, the
// full async freeze (section 4.6), and returns (goldSetID, contentHash).
func freezeGoldViaAPI(t *testing.T, router http.Handler, modelKey string, heldOutState string) (string, string) {
	t.Helper()
	rec, draft := doJSON(t, router, http.MethodPost, "/v2/training/models/"+modelKey+"/gold-sets", map[string]any{})
	if rec.Code != http.StatusCreated {
		t.Fatalf("gold draft = %d body=%s", rec.Code, rec.Body.String())
	}
	goldSetID, _ := draft["gold_set_id"].(string)
	rec, dispatch := doJSON(t, router, http.MethodPost, "/v2/training/models/"+modelKey+"/gold-sets/"+goldSetID+"/freeze", map[string]any{"confirm": true})
	if rec.Code != http.StatusAccepted {
		t.Fatalf("freeze dispatch = %d body=%s", rec.Code, rec.Body.String())
	}
	jobID, _ := dispatch["job_id"].(string)
	contentHash := "hash-" + goldSetID
	items := []map[string]any{}
	for index := 0; index < 3; index++ {
		items = append(items, map[string]any{
			"item_id":         fmt.Sprintf("%s-frame-%d", goldSetID, index),
			"source_ref":      map[string]any{"bisque_image_id": fmt.Sprintf("00-%s-%d", modelKey, index)},
			"slice":           "prior_train",
			"label_kind":      "boxes",
			"content_sha256":  fmt.Sprintf("sha-%s-%d", goldSetID, index),
			"phash":           "00000000000000aa",
			"gt_label_sha256": fmt.Sprintf("label-sha-%d", index),
			"gt_label_uri":    "file:///tmp/labels.txt",
			"strata_tags":     map[string]any{"class_presence": "both"},
		})
	}
	rec, _ = doJSON(t, asTrainingWorker(t, router, jobID), http.MethodPost, "/v2/training/jobs/"+jobID+"/gold-result", map[string]any{
		"gold_set_id":        goldSetID,
		"status":             "frozen",
		"content_hash":       contentHash,
		"label_stats":        map[string]any{"box_count": 42},
		"strata_summary":     map[string]any{"prior_train": 3},
		"provenance":         map[string]any{"held_out_state": heldOutState, "prior_slice_provenance": "recovered_train_v0"},
		"split_manifest_uri": "file:///tmp/gold-manifest.json",
		"items":              items,
	})
	if rec.Code != http.StatusOK {
		t.Fatalf("gold-result = %d body=%s", rec.Code, rec.Body.String())
	}
	return goldSetID, contentHash
}

// syncEnoughLabels walks a sync whose counts are above every threshold of the
// seeded policy.
func syncEnoughLabels(t *testing.T, router http.Handler) {
	t.Helper()
	syncLabels(t, router, 80, 60, 340)
}

// syncLabels walks a sync of a data set that holds this much.
func syncLabels(t *testing.T, router http.Handler, images, dogs, burrows int) {
	t.Helper()
	rec, dispatch := doJSON(t, router, http.MethodPost, "/v2/training/models/yolov5_rarespot/sync", nil)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("sync dispatch = %d body=%s", rec.Code, rec.Body)
	}
	jobID, _ := dispatch["job_id"].(string)
	rec, _ = doJSON(t, asTrainingWorker(t, router, jobID), http.MethodPost, "/v2/training/jobs/"+jobID+"/status-result", map[string]any{
		"reviewed_images": images,
		"class_counts":    map[string]any{"prairie_dog": dogs, "burrow": burrows},
	})
	if rec.Code != http.StatusOK {
		t.Fatalf("status-result = %d body=%s", rec.Code, rec.Body)
	}
}

func TestTrainingDispatchCapabilityGateAndPublish(t *testing.T) {
	t.Parallel()
	router, _, bus := newTrainingTestRouter(t)

	rec, body := doJSON(t, router, http.MethodPost, "/v2/training/models/yolov5_rarespot/sync", nil)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("sync dispatch = %d body=%s", rec.Code, rec.Body.String())
	}
	if body["job_type"] != "training.sync" || body["model_key"] != "yolov5_rarespot" {
		t.Fatalf("dispatch envelope wrong: %#v", body)
	}
	jobs := bus.TrainingJobs()
	if len(jobs) != 1 || jobs[0].JobType != "training.sync" {
		t.Fatalf("published jobs = %#v", jobs)
	}

	// Unknown model 404s BEFORE publish; a capability the manifest does not
	// declare 409s BEFORE publish.
	rec, _ = doJSON(t, router, http.MethodPost, "/v2/training/models/nope/sync", nil)
	if rec.Code != http.StatusNotFound {
		t.Fatalf("unknown model = %d", rec.Code)
	}
	if len(bus.TrainingJobs()) != 1 {
		t.Fatal("nothing may publish for an unknown model")
	}
}

func TestTrainingGoldFreezeLifecycleAndBaseline(t *testing.T) {
	t.Parallel()
	router, mem, _ := newTrainingTestRouter(t)
	goldSetID, goldHash := freezeGoldViaAPI(t, router, "yolov5_rarespot", "pending_new_survey")

	gold, err := mem.GetCurrentTrainingGoldSet(t.Context(), "yolov5_rarespot")
	if err != nil || gold.GoldSetID != goldSetID || gold.ContentHash != goldHash {
		t.Fatalf("frozen gold not current: %+v err=%v", gold, err)
	}
	if gold.ItemCount != 3 || gold.FrozenAt == nil {
		t.Fatalf("gold facts not sealed: %+v", gold)
	}

	// Baseline pin (section 7.5): benchmark the ACTIVE v0 - it compares
	// against itself and must pass; readiness lights up on the status read.
	result := postBenchmarkResult(t, router, "yolov5_rarespot", "yolov5_rarespot-v0", goldSetID, goldHash, passingDetectionMetrics(0.83))
	if passed, _ := result["guardrails_passed"].(bool); !passed {
		t.Fatalf("baseline must pass vs itself: %#v", result)
	}
	rec, status := doJSON(t, router, http.MethodGet, "/v2/training/models/yolov5_rarespot/status", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
	if ready, _ := status["canonical_benchmark_ready"].(bool); !ready {
		t.Fatalf("benchmark readiness must derive from the stamped guardrails: %#v", status["canonical_benchmark_ready"])
	}
	if status["last_benchmark_at"] == nil {
		t.Fatal("last_benchmark_at must come from guardrails.benchmarked_at")
	}
}

// endTrialsAtOnce lets a version leave its live trial without a run or a wait.
func endTrialsAtOnce(t *testing.T) {
	t.Setenv("ULTRA_CONTROL_TRAINING_MIN_SOAK_RUNS", "0")
	t.Setenv("ULTRA_CONTROL_TRAINING_MIN_SOAK_HOURS", "0")
}

func TestTrainingPromoteVetoOverrideAndRollback(t *testing.T) {
	endTrialsAtOnce(t)
	router, mem, _ := newTrainingTestRouter(t)
	goldSetID, goldHash := freezeGoldViaAPI(t, router, "yolov5_rarespot", "pending_new_survey")
	// Pin the baseline.
	postBenchmarkResult(t, router, "yolov5_rarespot", "yolov5_rarespot-v0", goldSetID, goldHash, passingDetectionMetrics(0.83))

	// Register an externally-trained candidate (section 3.6) - guilty until
	// benchmarked: promote must 409 gate_failed.
	rec, _ := doJSON(t, router, http.MethodPost, "/v2/training/models/yolov5_rarespot/versions", map[string]any{
		"version_id":  "yolov5_rarespot-v1",
		"weights_uri": "store:/training/weights/yolov5_rarespot/v1/weights.pt",
		"provenance":  map[string]any{"trained_by": "offline run", "hyp_sha256": "abc"},
	})
	if rec.Code != http.StatusCreated {
		t.Fatalf("register version = %d body=%s", rec.Code, rec.Body.String())
	}
	rec, veto := doJSON(t, router, http.MethodPost, "/v2/training/model-versions/yolov5_rarespot-v1/promote", nil)
	if rec.Code != http.StatusConflict || veto["error"] != "gate_failed" {
		t.Fatalf("unbenchmarked promote must 409 gate_failed, got %d %#v", rec.Code, veto)
	}

	// A FAILING benchmark stamps a failed verdict; promote still 409s.
	failing := passingDetectionMetrics(0.60)
	postBenchmarkResult(t, router, "yolov5_rarespot", "yolov5_rarespot-v1", goldSetID, goldHash, failing)
	rec, _ = doJSON(t, router, http.MethodPost, "/v2/training/model-versions/yolov5_rarespot-v1/promote", nil)
	if rec.Code != http.StatusConflict {
		t.Fatalf("failed-gate promote must 409, got %d", rec.Code)
	}

	// A PASSING benchmark promotes to canary; the second promote (canary ->
	// active) hits the held-out override guard (section 8.2), succeeds with an
	// audited override, and stamps activated_at + the audit event.
	postBenchmarkResult(t, router, "yolov5_rarespot", "yolov5_rarespot-v1", goldSetID, goldHash, passingDetectionMetrics(0.84))
	rec, promoted := doJSON(t, router, http.MethodPost, "/v2/training/model-versions/yolov5_rarespot-v1/promote", nil)
	if rec.Code != http.StatusOK || promoted["status"] != "canary" {
		t.Fatalf("promote to canary = %d %#v", rec.Code, promoted)
	}
	rec, veto = doJSON(t, router, http.MethodPost, "/v2/training/model-versions/yolov5_rarespot-v1/promote", nil)
	if rec.Code != http.StatusConflict {
		t.Fatalf("canary->active while held-out pending must 409 without override, got %d", rec.Code)
	}
	if !strings.Contains(fmt.Sprint(veto["reasons"]), "override_reason") {
		t.Fatalf("override reason missing from veto: %#v", veto)
	}
	rec, promoted = doJSON(t, router, http.MethodPost, "/v2/training/model-versions/yolov5_rarespot-v1/promote",
		map[string]any{"override_reason": "field season deadline - drift watched manually"})
	if rec.Code != http.StatusOK || promoted["status"] != "active" {
		t.Fatalf("override promote = %d %#v", rec.Code, promoted)
	}
	if promoted["activated_at"] == nil {
		t.Fatal("activated_at must be stamped in the graduation transaction")
	}
	events, err := mem.ListTrainingModelVersionEvents(t.Context(), "yolov5_rarespot-v1", 10)
	if err != nil {
		t.Fatalf("events: %v", err)
	}
	foundOverride := false
	for _, event := range events {
		if event.EventType == "promote_with_pending_held_out" {
			foundOverride = true
		}
	}
	if !foundOverride {
		t.Fatalf("override must write the distinct audit event; got %#v", events)
	}
	// The lineage pointer + status row moved with the promotion.
	rec, status := doJSON(t, router, http.MethodGet, "/v2/training/models/yolov5_rarespot/status", nil)
	if rec.Code != http.StatusOK || status["active_model_version"] != "yolov5_rarespot-v1" {
		t.Fatalf("status active pointer = %#v", status["active_model_version"])
	}

	// Rollback: instant, UNGATED, back to v0.
	rec, restored := doJSON(t, router, http.MethodPost, "/v2/training/model-versions/yolov5_rarespot-v1/rollback", nil)
	if rec.Code != http.StatusOK || restored["version_id"] != "yolov5_rarespot-v0" || restored["status"] != "active" {
		t.Fatalf("rollback = %d %#v", rec.Code, restored)
	}
	rec, status = doJSON(t, router, http.MethodGet, "/v2/training/models/yolov5_rarespot/status", nil)
	if status["active_model_version"] != "yolov5_rarespot-v0" {
		t.Fatalf("rollback did not repoint status: %#v", status["active_model_version"])
	}
}

func TestAVersionIsComparedAgainWhenAnotherOneIsInUse(t *testing.T) {
	endTrialsAtOnce(t)
	router, _, _ := newTrainingTestRouter(t)
	goldSetID, goldHash := freezeGoldViaAPI(t, router, "yolov5_rarespot", "populated")
	compare := func(version string) {
		t.Helper()
		postBenchmarkResult(t, router, "yolov5_rarespot", version, goldSetID, goldHash, passingDetectionMetrics(0.84))
	}
	promote := func(version string, want int) map[string]any {
		t.Helper()
		rec, answer := doJSON(t, router, http.MethodPost, "/v2/training/model-versions/"+version+"/promote", nil)
		if rec.Code != want {
			t.Fatalf("promote %s = %d body=%s, want %d", version, rec.Code, rec.Body, want)
		}
		return answer
	}
	compare("yolov5_rarespot-v0")
	for _, version := range []string{"yolov5_rarespot-v1", "yolov5_rarespot-v2"} {
		if rec, _ := doJSON(t, router, http.MethodPost, "/v2/training/models/yolov5_rarespot/versions", map[string]any{
			"version_id": version, "weights_uri": "store:/x.pt", "provenance": map[string]any{"src": "test"},
		}); rec.Code != http.StatusCreated {
			t.Fatalf("register = %d body=%s", rec.Code, rec.Body)
		}
		compare(version)
	}
	promote("yolov5_rarespot-v1", http.StatusOK)
	promote("yolov5_rarespot-v1", http.StatusOK)
	const want = "yolov5_rarespot-v2 was compared with yolov5_rarespot-v0, and yolov5_rarespot-v1 is in use now: compare it again"
	if refusal := promote("yolov5_rarespot-v2", http.StatusConflict); refusal["message"] != want {
		t.Fatalf("message = %v, want %s", refusal["message"], want)
	}
	compare("yolov5_rarespot-v2")
	promote("yolov5_rarespot-v2", http.StatusOK)
}

// TestTrainingStaleGoldHashCannotPromote: re-checking the HASH inside the
// transaction defends against a stale-passing candidate after gold changed.
func TestTrainingStaleGoldHashCannotPromote(t *testing.T) {
	t.Parallel()
	router, _, _ := newTrainingTestRouter(t)
	goldSetID, goldHash := freezeGoldViaAPI(t, router, "yolov5_rarespot", "populated")
	postBenchmarkResult(t, router, "yolov5_rarespot", "yolov5_rarespot-v0", goldSetID, goldHash, passingDetectionMetrics(0.83))
	rec, _ := doJSON(t, router, http.MethodPost, "/v2/training/models/yolov5_rarespot/versions", map[string]any{
		"version_id": "yolov5_rarespot-v1", "weights_uri": "store:/x.pt", "provenance": map[string]any{"src": "test"},
	})
	if rec.Code != http.StatusCreated {
		t.Fatalf("register = %d", rec.Code)
	}
	postBenchmarkResult(t, router, "yolov5_rarespot", "yolov5_rarespot-v1", goldSetID, goldHash, passingDetectionMetrics(0.84))

	// Gold v2, with a different hash, freezes AFTER the candidate's passing
	// benchmark.
	_, _ = freezeGoldViaAPI(t, router, "yolov5_rarespot", "populated")

	rec, veto := doJSON(t, router, http.MethodPost, "/v2/training/model-versions/yolov5_rarespot-v1/promote", nil)
	if rec.Code != http.StatusConflict {
		t.Fatalf("stale-hash promote must 409, got %d %#v", rec.Code, veto)
	}
	if !strings.Contains(fmt.Sprint(veto["reasons"]), "current gold content hash") {
		t.Fatalf("wrong veto reasons: %#v", veto)
	}
}

// TestTrainingSeedReproducesV1Clauses is M2 proof 4: the seeded clause rows
// reproduce the five v1 clauses to the number (values, comparators, required).
func TestTrainingSeedReproducesV1Clauses(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	clauses, err := mem.ListTrainingGuardrailClauses(t.Context(), "yolov5_rarespot")
	if err != nil {
		t.Fatalf("clauses: %v", err)
	}
	expected := map[string]struct {
		path       string
		comparator string
		value      float64
	}{
		"agg_map50":           {"aggregate.map50", "max_drop_vs_active", 0.005},
		"agg_map50_95":        {"aggregate.map50_95", "max_drop_vs_active", 0.005},
		"class_recall_delta":  {"per_class.*.recall_at_op", "max_drop_vs_active", 0.02},
		"class_recall_abs":    {"per_class.*.recall_at_op", "abs_floor", 0.50},
		"slice_prior_map50":   {"per_slice.prior_train.map50", "max_drop_vs_active", 0.02},
		"slice_held_map50":    {"per_slice.held_out_test.map50", "max_drop_vs_active", 0.005},
		"class_ap50_collapse": {"per_class.*.ap50", "max_drop_vs_active", 0.05},
		"class_ap50_abs":      {"per_class.*.ap50", "abs_floor", 0.10},
		"fp_empty_ceiling":    {"aggregate.fp_per_empty_frame", "max_rise_vs_active", 0.10},
		"precision_delta":     {"aggregate.precision_at_op", "max_drop_vs_active", 0.03},
	}
	if len(clauses) != len(expected) {
		t.Fatalf("clause count = %d, want %d", len(clauses), len(expected))
	}
	for _, clause := range clauses {
		want, ok := expected[clause.ClauseKey]
		if !ok {
			t.Fatalf("unexpected clause %q", clause.ClauseKey)
		}
		if clause.MetricPath != want.path || clause.Comparator != want.comparator || clause.Value != want.value {
			t.Fatalf("clause %s = {%s %s %v}, want {%s %s %v}",
				clause.ClauseKey, clause.MetricPath, clause.Comparator, clause.Value, want.path, want.comparator, want.value)
		}
		if !clause.Required || !clause.Enabled {
			t.Fatalf("clause %s must be required+enabled (v1's 'PASS requires ALL FIVE')", clause.ClauseKey)
		}
	}
}

// TestMegaSegAcceptanceWalk is the M5 acceptance test (plan section 13): a
// SECOND model onboards with the documented seed only - zero ALTERs, zero
// route additions, zero enum edits, zero out-of-band inserts - and walks
// gold-freeze -> external registration -> benchmark -> canary -> active ->
// rollback through the SAME generic surface, with segmentation clause rows.
func TestMegaSegAcceptanceWalk(t *testing.T) {
	endTrialsAtOnce(t)
	router, mem, _ := newTrainingTestRouter(t)
	now := time.Now().UTC()

	// The documented seed migration (the only permitted direct writes).
	mem.SeedTrainingModel(
		domain.TrainingModelRecord{
			ModelKey: "megaseg", TaskType: "segmentation", DisplayName: "MegaSeg",
			DatasetFormat: "volume_mask_pairs", MetricSchema: "segmentation.v1",
			Capabilities: []string{"BENCHMARK"},
			Executor:     domain.JSONMap{"gpu_pool": "titan"},
			Classes:      domain.JSONMap{"0": "nucleus"},
			Metadata:     domain.JSONMap{"framework": "PyTorch"},
			CreatedAt:    now,
		},
		domain.TrainingDomainRecord{DomainID: "cellbio", Name: "Cell biology", Metadata: domain.JSONMap{}, CreatedAt: now, UpdatedAt: now},
		domain.TrainingLineageRecord{LineageID: "megaseg-shared", DomainID: "cellbio", ModelKey: "megaseg", Scope: "shared", ActiveVersionID: "megaseg-v0", Metadata: domain.JSONMap{}, CreatedAt: now, UpdatedAt: now},
		// weights_uri is mandatory version data: the benchmark dispatch resolves
		// it into the worker envelope and 409s on versions without weights.
		domain.TrainingModelVersionRecord{VersionID: "megaseg-v0", LineageID: "megaseg-shared", ModelKey: "megaseg", Status: "active", IsFrozen: true, WeightsURI: "store:/training/weights/megaseg/v0.pt", Metrics: domain.JSONMap{}, Metadata: domain.JSONMap{}, CreatedAt: now, UpdatedAt: now},
		domain.TrainingModelStatusRecord{ModelKey: "megaseg", DatasetName: "curated volumes", ActiveModelVersion: "megaseg-v0", ClassCounts: domain.JSONMap{}, PerClassNewObjects: domain.JSONMap{}, UnsupportedClassCounts: domain.JSONMap{}, RetrainGateReasons: []string{}, RetrainGateCounts: domain.JSONMap{}, RetrainGateThresholds: domain.JSONMap{}},
		domain.TrainingGatePolicyRecord{ModelKey: "megaseg", MinReviewed: 1, MinNewObjects: 1, MinPerClassObjects: domain.JSONMap{}, MinDays: 0},
		[]domain.TrainingGuardrailClauseRecord{
			{ModelKey: "megaseg", ClauseKey: "agg_miou", MetricPath: "aggregate.miou", Comparator: "max_drop_vs_active", Value: 0.01, Enabled: true, Required: true},
			{ModelKey: "megaseg", ClauseKey: "class_dice_abs", MetricPath: "per_class.*.dice", Comparator: "abs_floor", Value: 0.60, Enabled: true, Required: true},
		},
	)

	// FINETUNE is not declared: retrain/sync dispatch must 409 BEFORE publish.
	rec, _ := doJSON(t, router, http.MethodPost, "/v2/training/models/megaseg/sync", nil)
	if rec.Code != http.StatusConflict {
		t.Fatalf("benchmark-only sync must 409 unsupported_capability, got %d", rec.Code)
	}

	// Gold materializes THROUGH the gold_freeze job (BENCHMARK capability).
	goldSetID, goldHash := freezeGoldViaAPI(t, router, "megaseg", "populated")

	segMetrics := func(miou float64, dice float64) domain.JSONMap {
		return domain.JSONMap{
			"aggregate": map[string]any{"miou": miou},
			"per_class": map[string]any{"nucleus": map[string]any{"dice": dice, "predicted_count": float64(9_000_000), "label_count": float64(10_000_000)}},
			"per_slice": map[string]any{"prior_train": map[string]any{"miou": miou - 0.005, "label_count": float64(12)}},
		}
	}
	// Baseline pin for megaseg-v0.
	baseline := postBenchmarkResult(t, router, "megaseg", "megaseg-v0", goldSetID, goldHash, segMetrics(0.80, 0.70))
	if passed, _ := baseline["guardrails_passed"].(bool); !passed {
		t.Fatalf("megaseg baseline must pass vs itself: %#v", baseline)
	}

	// Externally-trained candidate via the SAME generic route.
	rec, _ = doJSON(t, router, http.MethodPost, "/v2/training/models/megaseg/versions", map[string]any{
		"version_id": "megaseg-v1", "weights_uri": "store:/training/weights/megaseg/v1.pt",
		"provenance": map[string]any{"trained_by": "external lab run"},
	})
	if rec.Code != http.StatusCreated {
		t.Fatalf("register megaseg candidate = %d body=%s", rec.Code, rec.Body.String())
	}
	postBenchmarkResult(t, router, "megaseg", "megaseg-v1", goldSetID, goldHash, segMetrics(0.81, 0.72))

	// candidate -> canary -> active (held-out populated: no override needed).
	rec, promoted := doJSON(t, router, http.MethodPost, "/v2/training/model-versions/megaseg-v1/promote", nil)
	if rec.Code != http.StatusOK || promoted["status"] != "canary" {
		t.Fatalf("megaseg promote canary = %d %#v", rec.Code, promoted)
	}
	rec, promoted = doJSON(t, router, http.MethodPost, "/v2/training/model-versions/megaseg-v1/promote", nil)
	if rec.Code != http.StatusOK || promoted["status"] != "active" {
		t.Fatalf("megaseg promote active = %d %#v", rec.Code, promoted)
	}
	// Rollback closes the walk.
	rec, restored := doJSON(t, router, http.MethodPost, "/v2/training/model-versions/megaseg-v1/rollback", nil)
	if rec.Code != http.StatusOK || restored["version_id"] != "megaseg-v0" {
		t.Fatalf("megaseg rollback = %d %#v", rec.Code, restored)
	}
	// And the registry lists both models - the switcher's multi-model seam.
	models, err := mem.ListTrainingModels(t.Context())
	if err != nil || len(models) != 2 {
		t.Fatalf("registry should list 2 models, got %d err=%v", len(models), err)
	}
}

// trainingCanarySplitRunIDs computes concrete run ids on each side of the
// fnv1a-32 %10 split so the test pins the POLICY, not an accident of hashing.
func trainingCanarySplitRunIDs(t *testing.T) (canaryRun string, activeRun string) {
	t.Helper()
	for i := 0; canaryRun == "" || activeRun == ""; i++ {
		id := fmt.Sprintf("run-%d", i)
		hash := fnv.New32a()
		_, _ = hash.Write([]byte(id))
		if hash.Sum32()%10 == 0 {
			if canaryRun == "" {
				canaryRun = id
			}
		} else if activeRun == "" {
			activeRun = id
		}
	}
	return canaryRun, activeRun
}

// TestTrainingServingResolverAndCanaryObservations: the ONE shared resolver
// (section 8.1) - active for the seeded model, the deterministic 10% canary
// split once a canary exists via the real promote path, and the observation
// round-trip (worker POST -> UI drift-echo GET).
func TestTrainingServingResolverAndCanaryObservations(t *testing.T) {
	t.Parallel()
	router, _, _ := newTrainingTestRouter(t)

	// (a) The seeded model resolves to the active v0; no canary exists, so any
	// run_id serves active with is_canary=false.
	rec, resolved := doJSON(t, router, http.MethodGet, "/v2/training/models/yolov5_rarespot/resolve?run_id=any-run", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("resolve = %d body=%s", rec.Code, rec.Body.String())
	}
	if resolved["version_id"] != "yolov5_rarespot-v0" || resolved["is_canary"] != false {
		t.Fatalf("seeded resolve must serve active v0: %#v", resolved)
	}
	if uri, _ := resolved["weights_uri"].(string); uri == "" {
		t.Fatalf("resolve must carry the version's weights_uri: %#v", resolved)
	}
	if resolved["is_baked"] != true || resolved["weights_sha256"] != "" {
		t.Fatalf("v0 is the version built into the sandbox image: %#v", resolved)
	}

	// Unknown model 404s (consumers fail open to their baked weights).
	rec, _ = doJSON(t, router, http.MethodGet, "/v2/training/models/nope/resolve?run_id=x", nil)
	if rec.Code != http.StatusNotFound {
		t.Fatalf("unknown model resolve = %d", rec.Code)
	}

	// (b) A candidate becomes canary via the real promote path (benchmark on
	// the frozen gold, server veto) - the resolver splits on run_id.
	goldSetID, goldHash := freezeGoldViaAPI(t, router, "yolov5_rarespot", "pending_new_survey")
	postBenchmarkResult(t, router, "yolov5_rarespot", "yolov5_rarespot-v0", goldSetID, goldHash, passingDetectionMetrics(0.83))
	rec, _ = doJSON(t, router, http.MethodPost, "/v2/training/models/yolov5_rarespot/versions", map[string]any{
		"version_id":  "yolov5_rarespot-v1",
		"weights_uri": "store:/training/weights/yolov5_rarespot/v1/weights.pt",
		"provenance":  map[string]any{"trained_by": "resolver test", "weights_sha256": strings.Repeat("a", 64)},
	})
	if rec.Code != http.StatusCreated {
		t.Fatalf("register version = %d body=%s", rec.Code, rec.Body.String())
	}
	postBenchmarkResult(t, router, "yolov5_rarespot", "yolov5_rarespot-v1", goldSetID, goldHash, passingDetectionMetrics(0.84))
	rec, promoted := doJSON(t, router, http.MethodPost, "/v2/training/model-versions/yolov5_rarespot-v1/promote", nil)
	if rec.Code != http.StatusOK || promoted["status"] != "canary" {
		t.Fatalf("promote to canary = %d %#v", rec.Code, promoted)
	}

	canaryRun, activeRun := trainingCanarySplitRunIDs(t)
	rec, resolved = doJSON(t, router, http.MethodGet, "/v2/training/models/yolov5_rarespot/resolve?run_id="+canaryRun, nil)
	if rec.Code != http.StatusOK || resolved["version_id"] != "yolov5_rarespot-v1" || resolved["is_canary"] != true {
		t.Fatalf("canary-bucket run must serve the canary: %d %#v", rec.Code, resolved)
	}
	if resolved["is_baked"] != false || resolved["weights_sha256"] != strings.Repeat("a", 64) {
		t.Fatalf("a worker needs the recorded SHA-256 to check the file: %#v", resolved)
	}
	rec, resolved = doJSON(t, router, http.MethodGet, "/v2/training/models/yolov5_rarespot/resolve?run_id="+activeRun, nil)
	if rec.Code != http.StatusOK || resolved["version_id"] != "yolov5_rarespot-v0" || resolved["is_canary"] != false {
		t.Fatalf("active-bucket run must serve active: %d %#v", rec.Code, resolved)
	}
	// An empty run_id can never land in the canary bucket.
	rec, resolved = doJSON(t, router, http.MethodGet, "/v2/training/models/yolov5_rarespot/resolve", nil)
	if rec.Code != http.StatusOK || resolved["version_id"] != "yolov5_rarespot-v0" || resolved["is_canary"] != false {
		t.Fatalf("empty run_id must serve active: %d %#v", rec.Code, resolved)
	}

	// (c) Observation POST -> GET round-trips canary_metrics; active_version_id
	// defaults to the lineage pointer at insert time.
	rec, posted := doJSON(t, router, http.MethodPost, "/v2/training/models/yolov5_rarespot/canary-observations", map[string]any{
		"run_id":            canaryRun,
		"canary_version_id": "yolov5_rarespot-v1",
		"canary_metrics":    map[string]any{"detection_count": 12, "stability_dist": map[string]any{"high": 9, "low": 3}},
	})
	if rec.Code != http.StatusOK {
		t.Fatalf("observation post = %d body=%s", rec.Code, rec.Body.String())
	}
	if posted["active_version_id"] != "yolov5_rarespot-v0" || posted["run_id"] != canaryRun {
		t.Fatalf("observation record wrong: %#v", posted)
	}
	rec, listed := doJSON(t, router, http.MethodGet, "/v2/training/models/yolov5_rarespot/canary-observations?limit=10", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("observation list = %d body=%s", rec.Code, rec.Body.String())
	}
	if count, _ := listed["count"].(float64); count != 1 {
		t.Fatalf("observation count = %#v", listed["count"])
	}
	observations, _ := listed["observations"].([]any)
	if len(observations) != 1 {
		t.Fatalf("observations = %#v", listed["observations"])
	}
	first, _ := observations[0].(map[string]any)
	metrics, _ := first["canary_metrics"].(map[string]any)
	if metrics["detection_count"] != float64(12) {
		t.Fatalf("canary_metrics did not round-trip: %#v", first)
	}
	stability, _ := metrics["stability_dist"].(map[string]any)
	if stability["high"] != float64(9) || stability["low"] != float64(3) {
		t.Fatalf("nested canary_metrics did not round-trip: %#v", metrics)
	}

	// The trial counts runs: the same run reported again changes nothing. A
	// promotion that comes too early is refused with the numbers of the status.
	for _, step := range []struct {
		run  string
		want int
	}{{canaryRun, 1}, {"another-run", 2}} {
		rec, _ = doJSON(t, router, http.MethodPost, "/v2/training/models/yolov5_rarespot/canary-observations", map[string]any{
			"run_id": step.run, "canary_version_id": "yolov5_rarespot-v1",
		})
		_, status := doJSON(t, router, http.MethodGet, "/v2/training/models/yolov5_rarespot/status", nil)
		canary, _ := status["canary"].(map[string]any)
		if rec.Code != http.StatusOK || canary["runs_observed"] != float64(step.want) || canary["min_soak_runs"] != 20.0 || canary["min_soak_hours"] != 24.0 {
			t.Fatalf("after a report of %s (%d) the status says %v, want %d of 20 runs and 24 hours", step.run, rec.Code, canary, step.want)
		}
		rec, refusal := doJSON(t, router, http.MethodPost, "/v2/training/model-versions/yolov5_rarespot-v1/promote", map[string]any{"override_reason": "no new survey yet"})
		reason := fmt.Sprintf("the live trial is not over: %d of 20 runs and 0 of 24 hours so far", step.want)
		if rec.Code != http.StatusConflict || refusal["message"] != reason {
			t.Fatalf("an early promotion = %d %v, want 409: %s", rec.Code, refusal, reason)
		}
	}

	// Required fields are enforced (worker contract).
	rec, _ = doJSON(t, router, http.MethodPost, "/v2/training/models/yolov5_rarespot/canary-observations", map[string]any{
		"run_id": "run-without-canary-version",
	})
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("missing canary_version_id must 400, got %d", rec.Code)
	}
}

func TestTrainingStatusSaysWhetherRunsUseThePromotedVersion(t *testing.T) {
	router, _, _ := newTrainingTestRouter(t)
	for value, want := range map[string]bool{"": false, "false": false, "true": true, "1": true, " Yes ": true} {
		t.Setenv("ULTRA_RARESPOT_SERVING_RESOLVER", value)
		_, status := doJSON(t, router, http.MethodGet, "/v2/training/models/yolov5_rarespot/status", nil)
		if status["serves_promoted_versions"] != want {
			t.Fatalf("with the switch at %q the status says %v, want %v", value, status["serves_promoted_versions"], want)
		}
	}
}

func TestTrainingLeaseAcceptsPythonWireFloats(t *testing.T) {
	t.Parallel()
	router, _, _ := newTrainingTestRouter(t)

	rec, dispatch := doJSON(t, router, http.MethodPost, "/v2/training/models/yolov5_rarespot/sync", nil)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("sync dispatch = %d body=%s", rec.Code, rec.Body.String())
	}
	jobID, _ := dispatch["job_id"].(string)

	// EXACT wire bytes: the Python client json.dumps()-es its float settings,
	// so ttl_seconds arrives as "3600.0". An int-typed request struct 400s on
	// that and silently wedges the whole training queue (observed live) - the
	// raw string literals here are the contract, do not switch to doJSON.
	post := func(method, body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(method, "/v2/training/jobs/"+jobID+"/lease", strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}

	acquire := post(http.MethodPost, `{"worker_id": "ultra-training-worker@test:1", "ttl_seconds": 3600.0}`)
	if acquire.Code != http.StatusOK {
		t.Fatalf("acquire with float ttl = %d body=%s", acquire.Code, acquire.Body.String())
	}
	var lease struct {
		LeaseToken string `json:"lease_token"`
	}
	if err := json.Unmarshal(acquire.Body.Bytes(), &lease); err != nil || lease.LeaseToken == "" {
		t.Fatalf("acquire response lease_token missing: %s", acquire.Body.String())
	}

	renew := post(http.MethodPatch, fmt.Sprintf(`{"lease_token": %q, "ttl_seconds": 3600.0}`, lease.LeaseToken))
	if renew.Code != http.StatusOK {
		t.Fatalf("renew with float ttl = %d body=%s", renew.Code, renew.Body.String())
	}

	release := post(http.MethodDelete, fmt.Sprintf(`{"lease_token": %q}`, lease.LeaseToken))
	if release.Code != http.StatusOK {
		t.Fatalf("release = %d body=%s", release.Code, release.Body.String())
	}
}

func TestTrainingBenchmarkDispatchCarriesWorkerContractParams(t *testing.T) {
	t.Parallel()
	router, _, bus := newTrainingTestRouter(t)
	goldSetID, goldHash := freezeGoldViaAPI(t, router, "yolov5_rarespot", "pending_new_survey")

	rec, _ := doJSON(t, router, http.MethodPost, "/v2/training/models/yolov5_rarespot/benchmark/run", nil)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("benchmark dispatch = %d body=%s", rec.Code, rec.Body.String())
	}
	jobs := bus.TrainingJobs()
	if len(jobs) == 0 {
		t.Fatal("benchmark dispatch published nothing")
	}
	params := jobs[len(jobs)-1].Params
	// The worker's _benchmark hard-requires these three; a dispatch without
	// them queues a job that can only fail (found live, invisible to the
	// per-side suites - the Go tests posted results directly and the Python
	// tests fed params by hand).
	if got, _ := params["weights_uri"].(string); got != "data/models/yolo/RareSpotWeights.pt" {
		t.Fatalf("weights_uri = %q", got)
	}
	if got, _ := params["model_version_id"].(string); got != "yolov5_rarespot-v0" {
		t.Fatalf("model_version_id = %q", got)
	}
	manifestURI, _ := params["gold_manifest_uri"].(string)
	if manifestURI == "" || manifestURI != params["split_manifest_uri"] {
		t.Fatalf("gold_manifest_uri = %q (split_manifest_uri = %v)", manifestURI, params["split_manifest_uri"])
	}
	if got, _ := params["gold_set_id"].(string); got != goldSetID {
		t.Fatalf("gold_set_id = %q want %q", got, goldSetID)
	}
	if got, _ := params["gold_set_content_hash"].(string); got != goldHash {
		t.Fatalf("gold_set_content_hash = %q want %q", got, goldHash)
	}
}

func TestABenchmarkTakesOnlyAVersionOfItsModel(t *testing.T) {
	t.Parallel()
	router, mem, bus := newTrainingTestRouter(t)
	freezeGoldViaAPI(t, router, "yolov5_rarespot", "populated")
	mem.SeedTrainingModel(
		domain.TrainingModelRecord{ModelKey: "megaseg"},
		domain.TrainingDomainRecord{},
		domain.TrainingLineageRecord{},
		domain.TrainingModelVersionRecord{VersionID: "megaseg-v0", ModelKey: "megaseg", Status: "active", WeightsURI: "store:/megaseg/v0.pt"},
		domain.TrainingModelStatusRecord{}, domain.TrainingGatePolicyRecord{}, nil,
	)
	sent := len(bus.TrainingJobs())
	rec, answer := doJSON(t, router, http.MethodPost, "/v2/training/models/yolov5_rarespot/benchmark/run", map[string]any{"version_id": "megaseg-v0"})
	if rec.Code != http.StatusBadRequest || answer["error"] != "version does not belong to this model" {
		t.Fatalf("benchmark of another model's version = %d body=%s", rec.Code, rec.Body)
	}
	if jobs := bus.TrainingJobs(); len(jobs) != sent {
		t.Fatalf("a benchmark was sent: %+v", jobs[sent:])
	}
}

func TestTrainingRetrainDispatchCarriesWarmStartWeights(t *testing.T) {
	t.Parallel()
	router, _, bus := newTrainingTestRouter(t)
	goldSetID, goldHash := freezeGoldViaAPI(t, router, "yolov5_rarespot", "pending_new_survey")
	// Active v0 must pass on the current gold (the fixed Gate A precondition).
	postBenchmarkResult(t, router, "yolov5_rarespot", "yolov5_rarespot-v0", goldSetID, goldHash, passingDetectionMetrics(0.83))

	syncEnoughLabels(t, router)
	rec, _ := doJSON(t, router, http.MethodPost, "/v2/training/models/yolov5_rarespot/retrain-request", map[string]any{"note": "e2e"})
	if rec.Code != http.StatusAccepted {
		t.Fatalf("retrain dispatch = %d body=%s", rec.Code, rec.Body.String())
	}
	jobs := bus.TrainingJobs()
	assemble := jobs[len(jobs)-1]
	if assemble.JobType != "training.assemble" {
		t.Fatalf("expected assemble job, got %s", assemble.JobType)
	}
	// Warm-start provenance rides the envelope: finetune never trains from
	// scratch and the worker has no store access to look the weights up.
	if got, _ := assemble.Params["weights_uri"].(string); got != "data/models/yolo/RareSpotWeights.pt" {
		t.Fatalf("weights_uri = %q", got)
	}
	if got, _ := assemble.Params["warm_start_version_id"].(string); got != "yolov5_rarespot-v0" {
		t.Fatalf("warm_start_version_id = %q", got)
	}
}

// A finished assemble/finetune job must close its retrain request, or the UI
// reports "retraining in progress" forever (found live in the full UI walk).
func TestTrainingRetrainRequestClosesOnJobCompletion(t *testing.T) {
	t.Parallel()
	router, _, bus := newTrainingTestRouter(t)
	goldSetID, goldHash := freezeGoldViaAPI(t, router, "yolov5_rarespot", "pending_new_survey")
	postBenchmarkResult(t, router, "yolov5_rarespot", "yolov5_rarespot-v0", goldSetID, goldHash, passingDetectionMetrics(0.83))

	syncEnoughLabels(t, router)
	rec, _ := doJSON(t, router, http.MethodPost, "/v2/training/models/yolov5_rarespot/retrain-request", map[string]any{"note": "e2e"})
	if rec.Code != http.StatusAccepted {
		t.Fatalf("retrain dispatch = %d", rec.Code)
	}
	assembleJobID := bus.TrainingJobs()[len(bus.TrainingJobs())-1].JobID

	// The request starts open.
	_, list := doJSON(t, router, http.MethodGet, "/v2/training/models/yolov5_rarespot/retrain-requests", nil)
	requests, _ := list["requests"].([]any)
	if len(requests) != 1 {
		t.Fatalf("expected 1 retrain request, got %d", len(requests))
	}
	if status, _ := requests[0].(map[string]any)["status"].(string); status == "completed" || status == "failed" {
		t.Fatalf("request should be open before the job finishes, got %q", status)
	}

	// The worker reports the assemble job succeeded -> the request closes.
	rec, _ = doJSON(t, asTrainingWorker(t, router, assembleJobID), http.MethodPatch, "/v2/training/jobs/"+assembleJobID+"/status", map[string]any{"status": "succeeded"})
	if rec.Code != http.StatusOK {
		t.Fatalf("job status patch = %d body=%s", rec.Code, rec.Body.String())
	}
	_, list = doJSON(t, router, http.MethodGet, "/v2/training/models/yolov5_rarespot/retrain-requests", nil)
	requests, _ = list["requests"].([]any)
	if status, _ := requests[0].(map[string]any)["status"].(string); status != "completed" {
		t.Fatalf("request must close to completed when its job succeeds, got %q", status)
	}
}

// The policy of the seeded model asks for three days between two trainings.
func TestTheNextTrainingWaits(t *testing.T) {
	t.Parallel()
	router, _, bus := newTrainingTestRouter(t)
	model := "/v2/training/models/yolov5_rarespot"
	goldSetID, goldHash := freezeGoldViaAPI(t, router, "yolov5_rarespot", "populated")
	postBenchmarkResult(t, router, "yolov5_rarespot", "yolov5_rarespot-v0", goldSetID, goldHash, passingDetectionMetrics(0.83))
	syncEnoughLabels(t, router)
	if _, status := doJSON(t, router, http.MethodGet, model+"/status", nil); status["retrain_gate"] != true || status["last_retrain_at"] != nil {
		t.Fatalf("status = %+v, want a model that is ready for its first training", status)
	}
	if rec, _ := doJSON(t, router, http.MethodPost, model+"/retrain-request", nil); rec.Code != http.StatusAccepted {
		t.Fatalf("retrain dispatch = %d body=%s", rec.Code, rec.Body)
	}
	jobID := bus.TrainingJobs()[len(bus.TrainingJobs())-1].JobID
	if rec, _ := doJSON(t, asTrainingWorker(t, router, jobID), http.MethodPatch, "/v2/training/jobs/"+jobID+"/status", map[string]any{"status": "succeeded"}); rec.Code != http.StatusOK {
		t.Fatalf("job status = %d body=%s", rec.Code, rec.Body)
	}
	refused := func(reason string) {
		t.Helper()
		_, status := doJSON(t, router, http.MethodGet, model+"/status", nil)
		if reasons := fmt.Sprint(status["retrain_gate_reasons"]); status["retrain_gate"] != false || !strings.Contains(reasons, reason) || status["last_retrain_at"] == nil {
			t.Fatalf("gate = %v, reasons = %s, last training = %v, want it closed: %s", status["retrain_gate"], reasons, status["last_retrain_at"], reason)
		}
		if rec, _ := doJSON(t, router, http.MethodPost, model+"/retrain-request", nil); rec.Code != http.StatusConflict {
			t.Fatalf("retrain dispatch = %d body=%s, want 409", rec.Code, rec.Body)
		}
	}
	refused("Check the BisQue dataset again first.")
	syncEnoughLabels(t, router)
	refused("the debounce requires 3")
}

// noDebounce lets a training follow the last one without a wait.
type noDebounce struct{ *store.MemoryStore }

func (s noDebounce) GetTrainingGatePolicy(ctx context.Context, modelKey string) (domain.TrainingGatePolicyRecord, error) {
	policy, err := s.MemoryStore.GetTrainingGatePolicy(ctx, modelKey)
	policy.MinDays = 0
	return policy, err
}

func TestTheRetrainGateCountsWhatTheLastTrainingHasNotUsed(t *testing.T) {
	t.Parallel()
	mem, bus := store.NewMemoryStore(), eventbus.NewMemoryBus()
	router := NewRouter(ServerDeps{Store: noDebounce{mem}, Runs: runcontrol.NewService(mem, bus), TrainingJobs: bus})
	goldSetID, goldHash := freezeGoldViaAPI(t, router, store.TrainingSeedModelKey, "populated")
	postBenchmarkResult(t, router, store.TrainingSeedModelKey, store.TrainingSeedVersionID, goldSetID, goldHash, passingDetectionMetrics(0.83))
	model := "/v2/training/models/" + store.TrainingSeedModelKey

	type counts struct{ images, dogs, burrows int }
	synced := func(when string, held, fresh counts, ready bool) {
		t.Helper()
		syncLabels(t, router, held.images, held.dogs, held.burrows)
		_, status := doJSON(t, router, http.MethodGet, model+"/status", nil)
		perClass := map[string]any{"prairie_dog": float64(fresh.dogs), "burrow": float64(fresh.burrows)}
		for key, want := range map[string]any{
			"retrain_gate":          ready,
			"retrain_gate_counts":   map[string]any{"reviewed_images": float64(fresh.images), "total_objects": float64(fresh.dogs + fresh.burrows), "per_class": perClass},
			"per_class_new_objects": perClass,
			"reviewed_images":       float64(held.images),
			"class_counts":          map[string]any{"prairie_dog": float64(held.dogs), "burrow": float64(held.burrows)},
		} {
			if !reflect.DeepEqual(status[key], want) {
				t.Errorf("%s %s = %v, want %v", when, key, status[key], want)
			}
		}
	}
	finish := func(jobID, status string) {
		t.Helper()
		if rec, _ := doJSON(t, asTrainingWorker(t, router, jobID), http.MethodPatch, "/v2/training/jobs/"+jobID+"/status", map[string]any{"status": status}); rec.Code != http.StatusOK {
			t.Fatalf("job status = %d body=%s", rec.Code, rec.Body)
		}
	}
	train := func(end string) {
		t.Helper()
		rec, job := doJSON(t, router, http.MethodPost, model+"/retrain-request", nil)
		if rec.Code != http.StatusAccepted {
			t.Fatalf("retrain dispatch = %d body=%s", rec.Code, rec.Body)
		}
		finish(job["job_id"].(string), end)
	}

	synced("before the first training", counts{80, 60, 340}, counts{80, 60, 340}, true)
	train("failed")
	synced("after one that failed", counts{80, 60, 340}, counts{80, 60, 340}, true)
	train("succeeded")
	if _, status := doJSON(t, router, http.MethodGet, model+"/status", nil); fmt.Sprint(status["retrain_gate_counts"], status["per_class_new_objects"]) != "map[] map[]" {
		t.Errorf("before the next sync %v and %v are new, want nothing", status["retrain_gate_counts"], status["per_class_new_objects"])
	}
	synced("with the images of the last training", counts{80, 60, 340}, counts{0, 0, 0}, false)
	own, err := mem.CreateTrainingJob(t.Context(), domain.CreateTrainingJobInput{
		ModelKey: store.TrainingSeedModelKey, JobType: "training.sync",
		RetrainRequest: &domain.TrainingRetrainRequestInput{GatingSummary: domain.JSONMap{"source": "review", "counts": domain.JSONMap{"reviewed_images": 129}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	finish(own.JobID, "succeeded")
	synced("one image short, and after a training with somebody's own reviews", counts{129, 80, 520}, counts{49, 20, 180}, false)
	synced("with enough new images", counts{130, 80, 520}, counts{50, 20, 180}, true)
	train("succeeded")
	synced("with fewer images and more burrows", counts{120, 70, 530}, counts{0, 0, 10}, false)
}

// quickTrainingWorker ends a job before the request for it is answered.
type quickTrainingWorker struct{ mem *store.MemoryStore }

func (q quickTrainingWorker) PublishTrainingJob(ctx context.Context, job eventbus.TrainingJob) error {
	lease, _, err := q.mem.AcquireTrainingJobLease(ctx, domain.AcquireTrainingJobLeaseInput{JobID: job.JobID, WorkerID: "worker"})
	if err != nil {
		return err
	}
	_, err = q.mem.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: job.JobID, LeaseToken: lease.LeaseToken, Status: "failed", Error: "no labels"})
	return err
}

func TestARetrainRequestIsStoredBeforeItsJobIsSent(t *testing.T) {
	t.Parallel()
	for name, test := range map[string]struct {
		publisher func(*store.MemoryStore) eventbus.TrainingJobPublisher
		code      int
		reason    string
	}{
		"the job ends at once":   {func(mem *store.MemoryStore) eventbus.TrainingJobPublisher { return quickTrainingWorker{mem} }, http.StatusAccepted, "no labels"},
		"the job cannot be sent": {func(*store.MemoryStore) eventbus.TrainingJobPublisher { return failingTrainingPublisher{} }, http.StatusServiceUnavailable, "publish failed: nats unavailable"},
	} {
		t.Run(name, func(t *testing.T) {
			mem, model := store.NewMemoryStore(), "/v2/training/models/"+store.TrainingSeedModelKey
			router := NewRouter(ServerDeps{Store: mem, Runs: runcontrol.NewService(mem, eventbus.NewMemoryBus()), TrainingJobs: test.publisher(mem)})
			status, err := mem.GetTrainingModelStatus(t.Context(), store.TrainingSeedModelKey)
			if err != nil {
				t.Fatal(err)
			}
			status.RetrainGate = true
			setModelStatus(t, mem, status)
			if rec, _ := doJSON(t, router, http.MethodPost, model+"/retrain-request", map[string]any{"note": "more labels"}); rec.Code != test.code {
				t.Fatalf("retrain dispatch = %d body=%s", rec.Code, rec.Body.String())
			}
			_, list := doJSON(t, router, http.MethodGet, model+"/retrain-requests", nil)
			requests, _ := list["requests"].([]any)
			if len(requests) != 1 {
				t.Fatalf("listed %d requests, want one", len(requests))
			}
			if got := requests[0].(map[string]any); got["status"] != "failed" || got["error"] != test.reason || got["note"] != "more labels" {
				t.Fatalf("request = %+v, want it closed with the reason", got)
			}
		})
	}
}

// The status read assembles the v1.3 echoes (gold freeze_state, running
// benchmark) at read time so the answer page can derive its phase.
func TestTrainingStatusEchoesGoldAndRunningBenchmark(t *testing.T) {
	t.Parallel()
	router, _, _ := newTrainingTestRouter(t)

	// No gold yet: a bare "blocked" echo (or "ready" once data exists).
	_, status := doJSON(t, router, http.MethodGet, "/v2/training/models/yolov5_rarespot/status", nil)
	gold, _ := status["gold"].(map[string]any)
	if gold == nil {
		t.Fatal("gold echo must be present even before any gold set exists")
	}

	goldSetID, _ := freezeGoldViaAPI(t, router, "yolov5_rarespot", "pending_new_survey")
	_, status = doJSON(t, router, http.MethodGet, "/v2/training/models/yolov5_rarespot/status", nil)
	gold, _ = status["gold"].(map[string]any)
	if state, _ := gold["freeze_state"].(string); state != "frozen" {
		t.Fatalf("frozen gold must echo freeze_state=frozen, got %q", state)
	}
	if id, _ := gold["gold_set_id"].(string); id != goldSetID {
		t.Fatalf("gold echo id = %q want %q", id, goldSetID)
	}

	// A dispatched (unfinished) benchmark surfaces as running_benchmark.
	doJSON(t, router, http.MethodPost, "/v2/training/models/yolov5_rarespot/benchmark/run", map[string]any{"version_id": "yolov5_rarespot-v0"})
	_, status = doJSON(t, router, http.MethodGet, "/v2/training/models/yolov5_rarespot/status", nil)
	if status["running_benchmark"] == nil {
		t.Fatal("an in-flight benchmark must echo running_benchmark")
	}
}

func TestTrainingStatusTellsWhatHappenedToTheModel(t *testing.T) {
	endTrialsAtOnce(t)
	router, mem, _ := newTrainingTestRouter(t)
	goldSetID, goldHash := freezeGoldViaAPI(t, router, "yolov5_rarespot", "populated")
	post := func(path string, body map[string]any) {
		t.Helper()
		if rec, _ := doJSON(t, router, http.MethodPost, "/v2/training/"+path, body); rec.Code >= http.StatusBadRequest {
			t.Fatalf("%s = %d body=%s", path, rec.Code, rec.Body)
		}
	}
	compare := func(version string, map50 float64) {
		t.Helper()
		postBenchmarkResult(t, router, "yolov5_rarespot", version, goldSetID, goldHash, passingDetectionMetrics(map50))
	}
	compare("yolov5_rarespot-v0", 0.83)
	post("models/yolov5_rarespot/versions", map[string]any{"version_id": "yolov5_rarespot-v1", "weights_uri": "store:/x.pt", "provenance": map[string]any{"src": "test"}})
	compare("yolov5_rarespot-v1", 0.60)
	compare("yolov5_rarespot-v1", 0.84)
	post("model-versions/yolov5_rarespot-v1/promote", nil)
	post("model-versions/yolov5_rarespot-v1/promote", nil)
	post("model-versions/yolov5_rarespot-v1/rollback", nil)
	job, err := mem.CreateTrainingJob(t.Context(), domain.CreateTrainingJobInput{ModelKey: "yolov5_rarespot", JobType: "training.sync"})
	if err != nil {
		t.Fatal(err)
	}
	if rec, _ := doJSON(t, asTrainingWorker(t, router, job.JobID), http.MethodPatch, "/v2/training/jobs/"+job.JobID+"/status", map[string]any{"status": "failed"}); rec.Code != http.StatusOK {
		t.Fatalf("job status = %d body=%s", rec.Code, rec.Body)
	}

	_, status := doJSON(t, router, http.MethodGet, "/v2/training/models/yolov5_rarespot/status", nil)
	events, _ := status["recent_events"].([]any)
	var told []string
	for _, event := range events {
		told = append(told, fmt.Sprint(event.(map[string]any)["summary"]))
	}
	if want := []string{
		"Ultra couldn’t finish checking the images",
		"Rolled back to yolov5_rarespot-v0",
		"yolov5_rarespot-v1 became the current version",
		"yolov5_rarespot-v1 started its live trial",
		"yolov5_rarespot-v1 passed the checks on the test images",
		"yolov5_rarespot-v1 failed the checks on the test images",
		"yolov5_rarespot-v1 added",
		"yolov5_rarespot-v0 passed the checks on the test images",
		"yolov5_rarespot-v0 added",
	}; !slices.Equal(told, want) {
		t.Fatalf("recent events = %q, want %q", told, want)
	}
	passed := events[4].(map[string]any)
	delete(passed, "ts")
	delete(passed, "summary")
	if want := map[string]any{"kind": "benchmark_passed", "version_id": "yolov5_rarespot-v1", "gold_hash_short": goldHash[:6]}; !reflect.DeepEqual(passed, want) {
		t.Fatalf("a verdict = %v, want %v and no file of the server", passed, want)
	}
}

func TestATrainingEventHasWordsAndLinksOnlyToAPage(t *testing.T) {
	t.Parallel()
	kinds := []string{"promote_with_pending_held_out", "rejected"}
	for _, phase := range domain.TrainingJobPhases {
		kinds = append(kinds, phase+".failed")
	}
	for _, kind := range kinds {
		if event := newTrainingRecentEvent(domain.TrainingModelEvent{Kind: kind, VersionID: "v3"}); event.Summary == "" {
			t.Errorf("%s has no words", kind)
		}
	}
	for uri, want := range map[string]string{
		"https://reports.example.org/1": "https://reports.example.org/1",
		"http://reports.example.org/1":  "http://reports.example.org/1",
		"file:///srv/training/1.json":   "",
		"/srv/training/1.json":          "",
	} {
		if event := newTrainingRecentEvent(domain.TrainingModelEvent{Kind: "benchmark_passed", ReportURI: uri}); event.ReportURI != want {
			t.Errorf("the report %s is sent as %q, want %q", uri, event.ReportURI, want)
		}
	}
}

func TestTrainingStatusNamesThePyTorchOfTheSandboxImage(t *testing.T) {
	t.Parallel()
	path := filepath.Join("..", "..", "..", "..", "deploy", "docker", "deepagents-sandbox.Dockerfile")
	image, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	pin := regexp.MustCompile(`"torch==([0-9.]+)`).FindSubmatch(image)
	if pin == nil {
		t.Fatal("the sandbox image pins no PyTorch")
	}
	router, _, _ := newTrainingTestRouter(t)
	_, status := doJSON(t, router, http.MethodGet, "/v2/training/models/yolov5_rarespot/status", nil)
	if status["serving_torch"] != string(pin[1]) {
		t.Fatalf("serving_torch = %v, the sandbox image has %s", status["serving_torch"], pin[1])
	}
}

// An in-flight finetune surfaces live progress (completed/total + best mAP from
// the newest training.progress event) on the status read.
func TestTrainingStatusEchoesRunningFinetuneProgress(t *testing.T) {
	t.Parallel()
	router, mem, _ := newTrainingTestRouter(t)
	job, err := mem.CreateTrainingJob(t.Context(), domain.CreateTrainingJobInput{
		ModelKey: store.TrainingSeedModelKey, JobType: "training.finetune", OwnerUserID: "u1",
	})
	if err != nil {
		t.Fatal(err)
	}
	report := func(worker http.Handler, epoch int) {
		t.Helper()
		rec, _ := doJSON(t, worker, http.MethodPost, "/v2/training/jobs/"+job.JobID+"/events", map[string]any{
			"event_type": "training.progress", "message": fmt.Sprintf("epoch %d/300", epoch),
			"metadata": map[string]any{"completed": epoch, "total": 300, "map50": 0.78},
		})
		if rec.Code != http.StatusOK {
			t.Fatalf("event = %d body=%s", rec.Code, rec.Body)
		}
	}
	expect := func(when string, epoch int) {
		t.Helper()
		_, status := doJSON(t, router, http.MethodGet, "/v2/training/models/"+store.TrainingSeedModelKey+"/status", nil)
		echo, _ := status["running_finetune"].(map[string]any)
		if echo["job_id"] != job.JobID {
			t.Fatalf("%s: running_finetune = %v", when, status["running_finetune"])
		}
		want := []any{nil, nil, nil, nil}
		if epoch > 0 {
			want = []any{fmt.Sprintf("epoch %d/300", epoch), float64(epoch), 300.0, 0.78}
		}
		if got := []any{echo["message"], echo["completed"], echo["total"], echo["map50"]}; !slices.Equal(got, want) {
			t.Fatalf("%s: progress = %v, want %v", when, got, want)
		}
	}

	first := asTrainingWorker(t, router, job.JobID)
	expect("before the first epoch", 0)
	for epoch := range 250 {
		report(first, epoch+1)
	}
	expect("after 250 epochs", 250)

	// The first worker is lost, and the job starts from the beginning.
	if _, changed, err := mem.RecoverTrainingJob(t.Context(), domain.RecoverTrainingJobInput{
		JobID: job.JobID, DispatchID: "again", Now: domain.Now().Add(time.Hour),
	}); err != nil || !changed {
		t.Fatalf("recovery: changed %t, err %v", changed, err)
	}
	expect("queued again", 0)
	second := asTrainingWorker(t, router, job.JobID)
	expect("taken again", 0)
	report(second, 1)
	expect("after the first epoch of the second worker", 1)
}

func TestTrainingBenchmarkResultComesFromItsRunningJob(t *testing.T) {
	t.Parallel()
	router, mem, _ := newTrainingTestRouter(t)
	goldSetID, goldHash := freezeGoldViaAPI(t, router, "yolov5_rarespot", "populated")
	other, err := mem.CreateTrainingModelVersion(t.Context(), domain.CreateTrainingModelVersionInput{
		LineageID: store.TrainingSeedLineageID, ModelKey: store.TrainingSeedModelKey, Status: "candidate",
	})
	if err != nil {
		t.Fatal(err)
	}
	dispatch := func(path string) string {
		rec, job := doJSON(t, router, http.MethodPost, "/v2/training/models/yolov5_rarespot"+path, nil)
		if rec.Code != http.StatusAccepted {
			t.Fatalf("dispatch %s = %d body=%s", path, rec.Code, rec.Body)
		}
		return job["job_id"].(string)
	}
	benchmark, over, sync := dispatch("/benchmark/run"), dispatch("/benchmark/run"), dispatch("/sync")
	workers := map[string]http.Handler{}
	for _, jobID := range []string{benchmark, over, sync} {
		workers[jobID] = asTrainingWorker(t, router, jobID)
	}
	if rec, _ := doJSON(t, workers[over], http.MethodPatch, "/v2/training/jobs/"+over+"/status", map[string]any{"status": "failed"}); rec.Code != http.StatusOK {
		t.Fatalf("status = %d body=%s", rec.Code, rec.Body)
	}
	post := func(jobID, key, value string) int {
		body := map[string]any{
			"model_version_id": store.TrainingSeedVersionID, "gold_set_id": goldSetID, "gold_set_content_hash": goldHash,
			"metric_schema": "detection.v1", "kernel_version": "yolov5_two_pass/v1", "metrics": passingDetectionMetrics(0.83),
		}
		if key != "" {
			body[key] = value
		}
		rec, _ := doJSON(t, workers[jobID], http.MethodPost, "/v2/training/jobs/"+jobID+"/benchmark-result", body)
		return rec.Code
	}
	for name, code := range map[string]int{
		"a sync job":          post(sync, "", ""),
		"a job that is over":  post(over, "", ""),
		"another version":     post(benchmark, "model_version_id", other.VersionID),
		"another gold set":    post(benchmark, "gold_set_id", "another"),
		"another gold digest": post(benchmark, "gold_set_content_hash", "another"),
	} {
		if code != http.StatusConflict {
			t.Errorf("result for %s = %d, want 409", name, code)
		}
	}
	if code := post(benchmark, "", ""); code != http.StatusOK {
		t.Fatalf("result of the running benchmark = %d", code)
	}
}

// A worker sends its result until it gets an answer, so an answer that was lost
// must not cost the job its good end.
func TestATrainingResultThatIsSentAgainGetsTheFirstAnswer(t *testing.T) {
	t.Parallel()
	router, _, _ := newTrainingTestRouter(t)
	model := "/v2/training/models/" + store.TrainingSeedModelKey
	goldSetID, goldHash := freezeGoldViaAPI(t, router, store.TrainingSeedModelKey, "populated")
	_, draft := doJSON(t, router, http.MethodPost, model+"/gold-sets", nil)
	for _, result := range []struct {
		dispatch, route string
		body            map[string]any
	}{
		{model + "/sync", "/status-result", map[string]any{"reviewed_images": 64}},
		{model + "/benchmark/run", "/benchmark-result", map[string]any{
			"model_version_id": store.TrainingSeedVersionID, "gold_set_id": goldSetID, "gold_set_content_hash": goldHash,
			"metric_schema": "detection.v1", "kernel_version": "yolov5_two_pass/v1", "metrics": passingDetectionMetrics(0.83),
		}},
		{fmt.Sprintf("%s/gold-sets/%s/freeze", model, draft["gold_set_id"]), "/gold-result", map[string]any{
			"status": "frozen", "content_hash": "next", "items": []any{map[string]any{"item_id": "tile"}},
		}},
	} {
		rec, dispatched := doJSON(t, router, http.MethodPost, result.dispatch, nil)
		if rec.Code != http.StatusAccepted {
			t.Fatalf("dispatch %s = %d body=%s", result.dispatch, rec.Code, rec.Body)
		}
		job := "/v2/training/jobs/" + dispatched["job_id"].(string)
		worker := asTrainingWorker(t, router, dispatched["job_id"].(string))
		var first string
		for _, when := range []string{"first", "again", "after the end"} {
			if when == "after the end" {
				if rec, _ := doJSON(t, worker, http.MethodPatch, job+"/status", map[string]any{"status": "succeeded"}); rec.Code != http.StatusOK {
					t.Fatalf("status = %d body=%s", rec.Code, rec.Body)
				}
			}
			rec, _ := doJSON(t, worker, http.MethodPost, job+result.route, result.body)
			if first == "" {
				first = rec.Body.String()
			}
			if rec.Code != http.StatusOK || rec.Body.String() != first {
				t.Errorf("%s %s = %d body=%s, want the answer %s", result.route, when, rec.Code, rec.Body, first)
			}
		}
		if _, ended := doJSON(t, router, http.MethodGet, job, nil); ended["status"] != "succeeded" {
			t.Errorf("the job of %s is %v, want it succeeded", result.route, ended["status"])
		}
	}
}

// The next worker of a job may find out the opposite of what the one before it
// has reported. Its job must not end as if that had counted.
func TestAGoldFreezeEndsOnce(t *testing.T) {
	t.Parallel()
	router, mem, _ := newTrainingTestRouter(t)
	sets := "/v2/training/models/" + store.TrainingSeedModelKey + "/gold-sets"
	_, draft := doJSON(t, router, http.MethodPost, sets, nil)
	goldSetID := draft["gold_set_id"].(string)
	_, dispatched := doJSON(t, router, http.MethodPost, sets+"/"+goldSetID+"/freeze", nil)
	jobID := dispatched["job_id"].(string)
	worker := asTrainingWorker(t, router, jobID)
	for _, report := range []struct {
		status string
		want   int
	}{{"failed", http.StatusOK}, {"frozen", http.StatusConflict}, {"failed", http.StatusOK}} {
		if rec, _ := doJSON(t, worker, http.MethodPost, "/v2/training/jobs/"+jobID+"/gold-result", map[string]any{"status": report.status}); rec.Code != report.want {
			t.Errorf("%s = %d body=%s, want %d", report.status, rec.Code, rec.Body, report.want)
		}
	}
	if gold, err := mem.GetTrainingGoldSet(t.Context(), goldSetID); err != nil || gold.Status != "failed" {
		t.Fatalf("the gold set is %+v (err %v), want it failed", gold, err)
	}
}

// setModelStatus puts the outcome of a sync in place.
func setModelStatus(t *testing.T, mem *store.MemoryStore, status domain.TrainingModelStatusRecord) {
	t.Helper()
	model, err := mem.GetTrainingModel(t.Context(), status.ModelKey)
	if err != nil {
		t.Fatal(err)
	}
	mem.SeedTrainingModel(model, domain.TrainingDomainRecord{}, domain.TrainingLineageRecord{}, domain.TrainingModelVersionRecord{}, status, domain.TrainingGatePolicyRecord{}, nil)
}

// A worker can lose its job while it works on it. What it sends after that must
// not count, whichever way it takes.
func TestTrainingWorkerRoutesTakeReportsOnlyFromTheHolderOfTheJob(t *testing.T) {
	t.Parallel()
	router, mem, bus := newTrainingTestRouter(t)
	model := "/v2/training/models/" + store.TrainingSeedModelKey
	goldSetID, goldHash := freezeGoldViaAPI(t, router, store.TrainingSeedModelKey, "populated")
	_, draft := doJSON(t, router, http.MethodPost, model+"/gold-sets", nil)
	freeze := fmt.Sprintf("%s/gold-sets/%s/freeze", model, draft["gold_set_id"])
	for _, report := range []struct {
		dispatch, method, route string
		body                    map[string]any
	}{
		{model + "/sync", http.MethodPost, "/events", map[string]any{"event_type": "training.progress"}},
		{model + "/sync", http.MethodPost, "/status-result", map[string]any{"reviewed_images": 64}},
		{model + "/sync", http.MethodPatch, "/status", map[string]any{"status": "succeeded"}},
		{freeze, http.MethodPost, "/gold-result", map[string]any{"status": "failed"}},
		{model + "/benchmark/run", http.MethodPost, "/benchmark-result", map[string]any{
			"model_version_id": store.TrainingSeedVersionID, "gold_set_id": goldSetID, "gold_set_content_hash": goldHash,
			"metric_schema": "detection.v1", "kernel_version": "yolov5_two_pass/v1", "metrics": passingDetectionMetrics(0.83),
		}},
	} {
		if rec, _ := doJSON(t, router, http.MethodPost, report.dispatch, nil); rec.Code != http.StatusAccepted {
			t.Fatalf("dispatch %s = %d body=%s", report.dispatch, rec.Code, rec.Body)
		}
		sent := bus.TrainingJobs()
		jobID := sent[len(sent)-1].JobID
		take := func(worker string, ago time.Duration) string {
			lease, _, err := mem.AcquireTrainingJobLease(t.Context(), domain.AcquireTrainingJobLeaseInput{
				JobID: jobID, WorkerID: worker, TTL: time.Minute, Now: domain.Now().Add(-ago),
			})
			if err != nil {
				t.Fatal(err)
			}
			return lease.LeaseToken
		}
		replaced := take("replaced", time.Hour)
		// This lease has run out as well, but nobody has taken the job since.
		holder := take("holder", 30*time.Minute)
		for _, sender := range []struct {
			who, token string
			want       int
		}{
			{"nobody", "", http.StatusConflict},
			{"a stranger", "made-up", http.StatusConflict},
			{"the worker before", replaced, http.StatusConflict},
			{"the holder", holder, http.StatusOK},
		} {
			rec, _ := doJSON(t, withTrainingLease(router, sender.token), report.method, "/v2/training/jobs/"+jobID+report.route, report.body)
			if rec.Code != sender.want {
				t.Errorf("%s %s from %s = %d body=%s, want %d", report.method, report.route, sender.who, rec.Code, rec.Body, sender.want)
			}
		}
	}
}

// rollbackDuringSync restores another version while a sync result is evaluated:
// after the model status was read, before it is written.
type rollbackDuringSync struct {
	*store.MemoryStore
	rollback func()
}

func (s rollbackDuringSync) GetTrainingGatePolicy(ctx context.Context, modelKey string) (domain.TrainingGatePolicyRecord, error) {
	s.rollback()
	return s.MemoryStore.GetTrainingGatePolicy(ctx, modelKey)
}

func TestTrainingSyncKeepsAVersionRestoredMeanwhile(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	previous, err := mem.CreateTrainingModelVersion(t.Context(), domain.CreateTrainingModelVersionInput{
		VersionID: "previous", LineageID: store.TrainingSeedLineageID, ModelKey: store.TrainingSeedModelKey, Status: "retired",
	})
	if err != nil {
		t.Fatal(err)
	}
	bus := eventbus.NewMemoryBus()
	router := NewRouter(ServerDeps{Version: "test", Runs: runcontrol.NewService(mem, bus), TrainingJobs: bus, Store: rollbackDuringSync{
		MemoryStore: mem,
		rollback: sync.OnceFunc(func() {
			if _, err := mem.RollbackTrainingModelVersion(t.Context(), domain.RollbackTrainingModelVersionInput{
				VersionID: store.TrainingSeedVersionID, TargetVersionID: previous.VersionID, ActorUserID: "admin",
			}); err != nil {
				t.Error(err)
			}
		}),
	}})
	rec, dispatched := doJSON(t, router, http.MethodPost, "/v2/training/models/yolov5_rarespot/sync", nil)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("sync dispatch = %d body=%s", rec.Code, rec.Body)
	}
	jobID, _ := dispatched["job_id"].(string)
	rec, stored := doJSON(t, asTrainingWorker(t, router, jobID), http.MethodPost, "/v2/training/jobs/"+jobID+"/status-result", map[string]any{"reviewed_images": 64})
	if rec.Code != http.StatusOK || stored["active_model_version"] != previous.VersionID || stored["reviewed_images"] != float64(64) {
		t.Fatalf("status-result = %d body=%s, want the counts with active version %q", rec.Code, rec.Body, previous.VersionID)
	}
}

// The worker's gold-result may omit gold_set_id (it's pinned on the job
// envelope); the handler must fall back to the job param, not 404.
func TestTrainingGoldResultFallsBackToJobGoldSetID(t *testing.T) {
	t.Parallel()
	router, _, bus := newTrainingTestRouter(t)
	rec, draft := doJSON(t, router, http.MethodPost, "/v2/training/models/yolov5_rarespot/gold-sets", map[string]any{})
	goldSetID, _ := draft["gold_set_id"].(string)
	rec, _ = doJSON(t, router, http.MethodPost, "/v2/training/models/yolov5_rarespot/gold-sets/"+goldSetID+"/freeze", map[string]any{"confirm": true})
	if rec.Code != http.StatusAccepted {
		t.Fatalf("freeze dispatch = %d", rec.Code)
	}
	jobID := bus.TrainingJobs()[len(bus.TrainingJobs())-1].JobID

	// Result payload deliberately omits gold_set_id.
	rec, _ = doJSON(t, asTrainingWorker(t, router, jobID), http.MethodPost, "/v2/training/jobs/"+jobID+"/gold-result", map[string]any{
		"status":       "frozen",
		"content_hash": "hash-fallback",
		"items":        []any{},
	})
	if rec.Code != http.StatusOK {
		t.Fatalf("gold-result with omitted gold_set_id = %d body=%s", rec.Code, rec.Body.String())
	}
}
