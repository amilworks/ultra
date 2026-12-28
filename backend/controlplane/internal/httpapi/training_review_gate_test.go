package httpapi

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestReviewTrainingRequiresMatchingReceiptAndResetsDelta(t *testing.T) {
	// Use the real seed policy. Source copies are byte fixtures here, pixel
	// decoding and detector behavior are covered by the adapter tests.
	t.Setenv("ULTRA_TRAINING_COMPUTE_CONFIGURED", "true")
	mem, bus, root := store.NewMemoryStore(), eventbus.NewMemoryBus(), t.TempDir()
	router := NewRouter(ServerDeps{Store: mem, Runs: runcontrol.NewService(mem, bus), TrainingJobs: bus, UploadRoot: root})
	model := store.TrainingSeedModelKey
	base := "/v2/training/models/" + model
	gold, hash := freezeGoldViaAPI(t, router, model, "populated")
	postBenchmarkResult(t, router, model, "yolov5_rarespot-v0", gold, hash, passingDetectionMetrics(.85))
	ctx := context.Background()
	var first domain.TrainingReviewFrame
	for i := range 50 {
		id := fmt.Sprintf("survey_%d", i)
		digest := sha256.Sum256([]byte(id))
		sha := hex.EncodeToString(digest[:])
		if err := os.WriteFile(filepath.Join(root, id), []byte(id), 0600); err != nil {
			t.Fatal(err)
		}
		if _, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{ResourceID: id, StoragePath: id, OriginalName: id, OwnerUserID: "local-user", Status: "active", SHA256: sha, SizeBytes: int64(len(id))}); err != nil {
			t.Fatal(err)
		}
		frame, err := mem.CreateTrainingReviewFrame(ctx, domain.TrainingReviewFrame{ModelKey: model, ResourceID: id, OwnerUserID: "local-user", SourceSHA256: sha, Width: 512, Height: 512, SourceName: id + ".jpg"})
		if err != nil {
			t.Fatal(err)
		}
		labels := []domain.TrainingReviewAnnotation{}
		for j := range 4 {
			labels = append(labels, domain.TrainingReviewAnnotation{ID: fmt.Sprintf("label_%d", j), Decision: "accepted", ClassName: []string{"prairie_dog", "burrow"}[j%2], Box: domain.TrainingReviewBox{X: float64(j * 40), Y: 10, Width: 20, Height: 18}})
		}
		result, e := mem.UpdateTrainingReviewFrame(ctx, domain.UpdateTrainingReviewInput{FrameID: frame.FrameID, ModelKey: model, UserID: "local-user", ExpectedRevision: 1, MutationID: "finish", Status: "complete", FullFrameReviewed: true, Annotations: labels})
		if e != nil {
			t.Fatal(e)
		}
		if i == 0 {
			first = result.Frame
		}
	}
	pool := domain.JSONMap{"review_pool": true}
	check := func() {
		t.Helper()
		rec, res := doJSON(t, router, "POST", base+"/sync", pool)
		if rec.Code != 202 {
			t.Fatalf("check %d: %s", rec.Code, rec.Body)
		}
		id := res["job_id"].(string)
		l, j, e := mem.AcquireTrainingJobLease(ctx, domain.AcquireTrainingJobLeaseInput{JobID: id, WorkerID: "check"})
		if e != nil {
			t.Fatal(e)
		}
		if _, e = mem.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: id, Status: "succeeded", LeaseToken: l.LeaseToken, OutputSummary: domain.JSONMap{"review_pool_digest": j.Params["review_pool_digest"], "item_count": 50, "total_objects": 200, "per_class": domain.JSONMap{"prairie_dog": 100, "burrow": 100}, "independent_groups": 2}}); e != nil {
			t.Fatal(e)
		}
	}
	blocked := func(source bool) {
		rec, _ := doJSON(t, router, "POST", base+"/retrain-request", domain.JSONMap{"review_pool": source})
		if rec.Code != 409 {
			t.Fatalf("expected training blocked, got %d %s", rec.Code, rec.Body)
		}
	}
	blocked(true)
	check()
	blocked(false)
	for i, state := range []string{"draft", "complete"} {
		_, e := mem.UpdateTrainingReviewFrame(ctx, domain.UpdateTrainingReviewInput{FrameID: first.FrameID, ModelKey: model, UserID: "local-user", ExpectedRevision: int64(2 + i), MutationID: state, Status: state, FullFrameReviewed: state == "complete", Annotations: first.Annotations})
		if e != nil {
			t.Fatal(e)
		}
	}
	blocked(true)
	check()
	rec, dispatch := doJSON(t, router, "POST", base+"/retrain-request", pool)
	if rec.Code != 202 {
		t.Fatalf("training %d: %s", rec.Code, rec.Body)
	}
	id := dispatch["job_id"].(string)
	l, j, e := mem.AcquireTrainingJobLease(ctx, domain.AcquireTrainingJobLeaseInput{JobID: id, WorkerID: "trainer"})
	if e != nil {
		t.Fatal(e)
	}
	if j.Params["weights_uri"] == nil || j.Params["review_active_version"] != "yolov5_rarespot-v0" || j.Params["gold_content_hash"] != hash {
		t.Fatalf("incomplete launch: %+v", j.Params)
	}
	if _, e = mem.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: id, Status: "succeeded", LeaseToken: l.LeaseToken, OutputSummary: domain.JSONMap{"review_pool_digest": j.Params["review_pool_digest"], "weights_uri": "model.pt", "weights_sha256": strings.Repeat("c", 64), "data_manifest_sha256": strings.Repeat("a", 64), "hyp_sha256": strings.Repeat("b", 64)}}); e != nil {
		t.Fatal(e)
	}
	check()
	rec, result := doJSON(t, router, "GET", base+"/status?review_pool=true", nil)
	counts := result["retrain_gate_counts"].(map[string]any)
	if counts["total_objects"] != float64(0) || counts["reviewed_images"] != float64(0) || result["reviewed_images"] != float64(50) || result["retrain_gate"] != false {
		t.Fatalf("repeated check counted old work: %s", rec.Body)
	}
	blocked(true)
}

func TestOnlyTheComputeServiceCountsAsConfiguredCompute(t *testing.T) {
	for _, tc := range []struct {
		name, value string
		want        bool
	}{
		{"ULTRA_TRAINING_COMPUTE_CONFIGURED", "", false},
		{"ULTRA_TRAINING_COMPUTE_CONFIGURED", "true", true},
		{"ULTRA_COMPUTE_SERVICE_URL", "http://gpu.example:8030", true},
		{"ULTRA_TRAINING_GPU_SSH_HOST", "user@gpu.example", false},
	} {
		t.Run(tc.name+"="+tc.value, func(t *testing.T) {
			t.Setenv("ULTRA_TRAINING_COMPUTE_CONFIGURED", "")
			t.Setenv("ULTRA_COMPUTE_SERVICE_URL", "")
			t.Setenv(tc.name, tc.value)
			if got := trainingComputeConfigured(); got != tc.want {
				t.Fatalf("trainingComputeConfigured() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestReviewFileRejectsContradictoryIdentity(t *testing.T) {
	src := domain.ResourceRecord{ResourceID: "r", OwnerUserID: "owner", OriginalName: "s.jpg", StoragePath: "a__s.jpg", SHA256: strings.Repeat("a", 64)}
	for _, bad := range []string{
		`{"input_path":"b__s.jpg","boxes":[]}`,
		`{"source_resource_id":"r","input_path":"b__s.jpg","boxes":[]}`,
		`{"input_path":"a__s.jpg","source_resource_id":"other","boxes":[]}`,
		`{"source_sha256":"wrong","boxes":[]}`,
		`{"height":511,"boxes":[]}`,
		`{"boxes":[{"class_name":"burrow","xyxy":[1,1,2,19]}]}`,
	} {
		if _, e := parseReviewPredictionFile([]byte(bad), src, 512, 512, true); !errors.Is(e, store.ErrInvalidTrainingReview) {
			t.Fatalf("accepted %s", bad)
		}
	}
	if _, e := parseReviewPredictionFile([]byte(`{"boxes":[]}`), src, 512, 512, true); e != nil {
		t.Fatal(e)
	}
}

func TestEarlyFreezeFailureIsRetryable(t *testing.T) {
	router, mem, _ := newTrainingTestRouter(t)
	ctx := context.Background()
	base := "/v2/training/models/yolov5_rarespot/gold-sets"
	_, draft := doJSON(t, router, "POST", base, domain.JSONMap{})
	id := draft["gold_set_id"].(string)
	launch := base + "/" + id + "/freeze"
	_, dispatch := doJSON(t, router, "POST", launch, nil)
	jobID := dispatch["job_id"].(string)
	if _, err := mem.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: jobID, Status: "failed", Error: "survey labels missing"}); err != nil {
		t.Fatal(err)
	}
	g, err := mem.GetTrainingGoldSet(ctx, id)
	if err != nil || g.Status != "failed" || g.Provenance["worker_failure"] != "survey labels missing" {
		t.Fatal(g, err)
	}
	if rec, _ := doJSON(t, router, "POST", launch, nil); rec.Code != 202 {
		t.Fatal(rec.Body)
	}
	if _, err := mem.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: jobID, Status: "failed"}); err != nil {
		t.Fatal(err)
	}
	g, err = mem.GetTrainingGoldSet(ctx, id)
	if err != nil || g.Status != "freezing" {
		t.Fatal("stale receipt interrupted the retry")
	}
}

func TestAFreezeThatWasNotSentCanBeAskedForAgain(t *testing.T) {
	for name, test := range map[string]struct {
		publisher eventbus.TrainingJobPublisher
		status    string
	}{
		"no publisher":   {nil, "draft"},
		"publish failed": {failingTrainingPublisher{}, "failed"},
	} {
		t.Run(name, func(t *testing.T) {
			mem, bus := store.NewMemoryStore(), eventbus.NewMemoryBus()
			gold, err := mem.CreateTrainingGoldSetDraft(t.Context(), domain.CreateTrainingGoldSetInput{ModelKey: store.TrainingSeedModelKey})
			if err != nil {
				t.Fatal(err)
			}
			freeze := func(publisher eventbus.TrainingJobPublisher, code int, status string) {
				t.Helper()
				router := NewRouter(ServerDeps{Store: mem, Runs: runcontrol.NewService(mem, bus), TrainingJobs: publisher})
				rec, _ := doJSON(t, router, http.MethodPost, "/v2/training/models/"+gold.ModelKey+"/gold-sets/"+gold.GoldSetID+"/freeze", nil)
				if set, err := mem.GetTrainingGoldSet(t.Context(), gold.GoldSetID); err != nil || rec.Code != code || set.Status != status {
					t.Fatalf("freeze = %d %s, and the set is %q (err %v), want %d and %q", rec.Code, rec.Body, set.Status, err, code, status)
				}
			}
			freeze(test.publisher, http.StatusServiceUnavailable, test.status)
			freeze(bus, http.StatusAccepted, "freezing")
			freeze(bus, http.StatusConflict, "freezing")
			if sent := bus.TrainingJobs(); len(sent) != 1 {
				t.Fatalf("%d freeze jobs were sent, want one", len(sent))
			}
		})
	}
}

func TestReviewDeltaUsesSourceAndLabelIdentity(t *testing.T) {
	original := domain.TrainingReviewAnnotation{ID: "a", ClassName: "burrow", Decision: "accepted", Box: domain.TrainingReviewBox{X: 10, Y: 15, Width: 20, Height: 25}}
	f := domain.TrainingReviewFrame{SourceSHA256: "same", Annotations: []domain.TrainingReviewAnnotation{original}}
	previous := reviewInventory([]domain.TrainingReviewFrame{f})
	f.Annotations[0].ID = "reopened"
	f.Revision = 9
	if images, n, _, _ := reviewDelta(reviewInventory([]domain.TrainingReviewFrame{f}), previous); images != 0 || n != 0 {
		t.Fatal("unchanged labels counted")
	}
	f.Annotations[0].Box.X++
	f.Annotations = append(f.Annotations, domain.TrainingReviewAnnotation{Decision: "rejected"})
	if images, n, per, _ := reviewDelta(reviewInventory([]domain.TrainingReviewFrame{f}), previous); images != 1 || n != 1 || per["burrow"] != 1 {
		t.Fatal("correction not counted exactly once")
	}
}
