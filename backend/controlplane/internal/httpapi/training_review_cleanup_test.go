package httpapi

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// Review snapshots copy user images onto the shared uploads volume. They are
// owned by their job: removed when a dispatch certainly did not publish, and
// once the job's terminal receipt is durable. An uncertain publish keeps them.

type failingTrainingPublisher struct{}

func (failingTrainingPublisher) PublishTrainingJob(context.Context, eventbus.TrainingJob) error {
	return errors.New("nats unavailable")
}

func seedCompletedReviewFrame(t *testing.T, mem *store.MemoryStore, root, id string) domain.TrainingReviewFrame {
	t.Helper()
	ctx := context.Background()
	digest := sha256.Sum256([]byte(id))
	sha := hex.EncodeToString(digest[:])
	if err := os.WriteFile(filepath.Join(root, id), []byte(id), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{ResourceID: id, StoragePath: id, OriginalName: id + ".JPG", OwnerUserID: "local-user", Status: "active", SHA256: sha, SizeBytes: int64(len(id))}); err != nil {
		t.Fatal(err)
	}
	frame, err := mem.CreateTrainingReviewFrame(ctx, domain.TrainingReviewFrame{ModelKey: store.TrainingSeedModelKey, ResourceID: id, OwnerUserID: "local-user", SourceSHA256: sha, Width: 64, Height: 64, SourceName: id + ".JPG"})
	if err != nil {
		t.Fatal(err)
	}
	labels := []domain.TrainingReviewAnnotation{{ID: "dog", Decision: "accepted", ClassName: "prairie_dog", Box: domain.TrainingReviewBox{X: 4, Y: 4, Width: 8, Height: 8}}}
	receipt, err := mem.UpdateTrainingReviewFrame(ctx, domain.UpdateTrainingReviewInput{FrameID: frame.FrameID, ModelKey: frame.ModelKey, UserID: "local-user", MutationID: "finish", ExpectedRevision: 1, Status: "complete", FullFrameReviewed: true, Annotations: labels})
	if err != nil {
		t.Fatal(err)
	}
	return receipt.Frame
}

func reviewSnapshotDirs(t *testing.T, root string) []string {
	t.Helper()
	matches, err := filepath.Glob(filepath.Join(root, reviewSnapshotPrefix+"*"))
	if err != nil {
		t.Fatal(err)
	}
	return matches
}

func TestReviewSnapshotIsRemovedWhenDispatchDoesNotPublish(t *testing.T) {
	for name, publisher := range map[string]eventbus.TrainingJobPublisher{
		"no publisher":   nil,
		"publish failed": failingTrainingPublisher{},
	} {
		t.Run(name, func(t *testing.T) {
			mem, bus, root := store.NewMemoryStore(), eventbus.NewMemoryBus(), t.TempDir()
			router := NewRouter(ServerDeps{Store: mem, Runs: runcontrol.NewService(mem, bus), TrainingJobs: publisher, UploadRoot: root})
			seedCompletedReviewFrame(t, mem, root, "survey_a")
			rec, _ := doJSON(t, router, http.MethodPost, "/v2/training/models/"+store.TrainingSeedModelKey+"/sync", domain.JSONMap{"review_pool": true})
			if rec.Code != http.StatusServiceUnavailable {
				t.Fatalf("sync without a working publisher = %d %s", rec.Code, rec.Body)
			}
			if dirs := reviewSnapshotDirs(t, root); len(dirs) != 0 {
				t.Fatalf("snapshot leaked after a failed dispatch: %v", dirs)
			}
		})
	}
}

// leasingTrainingPublisher models a publish that JetStream stored, and a
// worker leased, but whose PubAck never reached the control plane.
type leasingTrainingPublisher struct {
	mem   *store.MemoryStore
	lease *domain.TrainingJobLeaseRecord
}

func (p leasingTrainingPublisher) PublishTrainingJob(ctx context.Context, job eventbus.TrainingJob) error {
	lease, _, err := p.mem.AcquireTrainingJobLease(ctx, domain.AcquireTrainingJobLeaseInput{JobID: job.JobID, WorkerID: "worker"})
	if err != nil {
		return err
	}
	*p.lease = lease
	return errors.New("nats: timeout")
}

// A publish error does not prove the job was not delivered. A worker that
// already leased the job keeps its snapshot until the job's terminal receipt.
func TestReviewSnapshotSurvivesAnUncertainPublish(t *testing.T) {
	mem, bus, root := store.NewMemoryStore(), eventbus.NewMemoryBus(), t.TempDir()
	var lease domain.TrainingJobLeaseRecord
	router := NewRouter(ServerDeps{Store: mem, Runs: runcontrol.NewService(mem, bus), TrainingJobs: leasingTrainingPublisher{mem, &lease}, UploadRoot: root, WorkerToken: "w"})
	seedCompletedReviewFrame(t, mem, root, "survey_a")
	rec, _ := doJSON(t, router, http.MethodPost, "/v2/training/models/"+store.TrainingSeedModelKey+"/sync", domain.JSONMap{"review_pool": true})
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("sync with a lost PubAck = %d %s", rec.Code, rec.Body)
	}
	job, err := mem.GetTrainingJob(context.Background(), lease.JobID)
	if err != nil || job.Status != "running" {
		t.Fatalf("leased job %+v %v", job, err)
	}
	dir := jsonMapString(job.Params, "frame_source_dir")
	if _, err = os.Stat(dir); err != nil {
		t.Fatalf("the running job lost its snapshot: %v", err)
	}
	data, _ := json.Marshal(domain.JSONMap{"status": "failed", "error": "boom"})
	req := httptest.NewRequest(http.MethodPatch, "/v2/training/jobs/"+job.JobID+"/status", bytes.NewReader(data))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Ultra-Worker-Token", "w")
	req.Header.Set("X-Ultra-Training-Lease", lease.LeaseToken)
	receipt := httptest.NewRecorder()
	router.ServeHTTP(receipt, req)
	if receipt.Code != http.StatusOK {
		t.Fatalf("terminal receipt = %d %s", receipt.Code, receipt.Body)
	}
	if _, err = os.Stat(dir); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("the terminal receipt kept the snapshot: %v", err)
	}
}

// cancelAwareStore fails status writes on a canceled context, as the Postgres
// store does. The memory store alone ignores cancellation.
type cancelAwareStore struct{ *store.MemoryStore }

func (s cancelAwareStore) UpdateTrainingJobStatus(ctx context.Context, input domain.UpdateTrainingJobStatusInput) (domain.TrainingJobRecord, error) {
	if err := ctx.Err(); err != nil {
		return domain.TrainingJobRecord{}, err
	}
	return s.MemoryStore.UpdateTrainingJobStatus(ctx, input)
}

// cancelingTrainingPublisher models a client that disconnects while the
// publish waits for its PubAck.
type cancelingTrainingPublisher struct{ cancel context.CancelFunc }

func (p cancelingTrainingPublisher) PublishTrainingJob(ctx context.Context, _ eventbus.TrainingJob) error {
	p.cancel()
	<-ctx.Done()
	return ctx.Err()
}

// A canceled request still fails its job durably, so the pool is not left
// behind a queued job that nothing will run, and a retry dispatches.
func TestReviewDispatchFailsItsJobWhenTheRequestIsCanceled(t *testing.T) {
	mem, bus, root := store.NewMemoryStore(), eventbus.NewMemoryBus(), t.TempDir()
	seedCompletedReviewFrame(t, mem, root, "survey_a")
	path := "/v2/training/models/" + store.TrainingSeedModelKey + "/sync"
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	aborted := NewRouter(ServerDeps{Store: cancelAwareStore{mem}, Runs: runcontrol.NewService(mem, bus), TrainingJobs: cancelingTrainingPublisher{cancel}, UploadRoot: root})
	req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(`{"review_pool":true}`)).WithContext(ctx)
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	aborted.ServeHTTP(rec, req)
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("canceled dispatch = %d %s", rec.Code, rec.Body)
	}
	activity, err := mem.ReviewActivity(context.Background(), store.TrainingSeedModelKey, "local-user")
	if err != nil || activity.Latest.Status != "failed" {
		t.Fatalf("a canceled dispatch left its job %q: %v", activity.Latest.Status, err)
	}
	if dirs := reviewSnapshotDirs(t, root); len(dirs) != 0 {
		t.Fatalf("a durably failed job kept its snapshot: %v", dirs)
	}
	router := NewRouter(ServerDeps{Store: mem, Runs: runcontrol.NewService(mem, bus), TrainingJobs: bus, UploadRoot: root})
	if rec, _ := doJSON(t, router, http.MethodPost, path, domain.JSONMap{"review_pool": true}); rec.Code != http.StatusAccepted {
		t.Fatalf("retry after a canceled dispatch = %d %s", rec.Code, rec.Body)
	}
}

func TestReviewSyncRefusesABusyPoolBeforeCopying(t *testing.T) {
	mem, bus, root := store.NewMemoryStore(), eventbus.NewMemoryBus(), t.TempDir()
	router := NewRouter(ServerDeps{Store: mem, Runs: runcontrol.NewService(mem, bus), TrainingJobs: bus, UploadRoot: root})
	seedCompletedReviewFrame(t, mem, root, "survey_a")
	path := "/v2/training/models/" + store.TrainingSeedModelKey + "/sync"
	if rec, _ := doJSON(t, router, http.MethodPost, path, domain.JSONMap{"review_pool": true}); rec.Code != http.StatusAccepted {
		t.Fatalf("first check = %d %s", rec.Code, rec.Body)
	}
	if dirs := reviewSnapshotDirs(t, root); len(dirs) != 1 {
		t.Fatalf("first check snapshots: %v", dirs)
	}
	// Change the source so a check that copied anyway would fail differently.
	if err := os.WriteFile(filepath.Join(root, "survey_a"), []byte("changed"), 0o600); err != nil {
		t.Fatal(err)
	}
	rec, body := doJSON(t, router, http.MethodPost, path, domain.JSONMap{"review_pool": true})
	if rec.Code != http.StatusConflict || body["error"] != "a review job is already running; wait for it to finish" {
		t.Fatalf("second check while the first is queued = %d %s", rec.Code, rec.Body)
	}
	if dirs := reviewSnapshotDirs(t, root); len(dirs) != 1 {
		t.Fatalf("a refused check copied another snapshot: %v", dirs)
	}
}

func TestReviewTerminalReceiptRemovesOnlyItsOwnSnapshot(t *testing.T) {
	mem, bus, root := store.NewMemoryStore(), eventbus.NewMemoryBus(), t.TempDir()
	router := NewRouter(ServerDeps{Store: mem, Runs: runcontrol.NewService(mem, bus), TrainingJobs: bus, UploadRoot: root, WorkerToken: "w"})
	ctx := context.Background()
	outside, err := os.MkdirTemp(t.TempDir(), reviewSnapshotPrefix)
	if err != nil {
		t.Fatal(err)
	}
	unprefixed := filepath.Join(root, "survey-uploads")
	if err = os.Mkdir(unprefixed, 0o700); err != nil {
		t.Fatal(err)
	}
	inside, err := os.MkdirTemp(root, reviewSnapshotPrefix)
	if err != nil {
		t.Fatal(err)
	}
	patch := func(jobID, lease string, body any) *httptest.ResponseRecorder {
		data, _ := json.Marshal(body)
		req := httptest.NewRequest(http.MethodPatch, "/v2/training/jobs/"+jobID+"/status", bytes.NewReader(data))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Ultra-Worker-Token", "w")
		req.Header.Set("X-Ultra-Training-Lease", lease)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}
	for i, dir := range []string{outside, unprefixed, inside} {
		owner := "owner-" + string(rune('a'+i))
		job, err := mem.CreateTrainingJob(ctx, domain.CreateTrainingJobInput{OwnerUserID: owner, ModelKey: store.TrainingSeedModelKey, JobType: "training.sync", Params: domain.JSONMap{"purpose": "sync", "review_pool_digest": "digest", "frame_source_dir": dir}})
		if err != nil {
			t.Fatal(err)
		}
		lease, _, err := mem.AcquireTrainingJobLease(ctx, domain.AcquireTrainingJobLeaseInput{JobID: job.JobID, WorkerID: "worker"})
		if err != nil {
			t.Fatal(err)
		}
		if rec := patch(job.JobID, lease.LeaseToken, domain.JSONMap{"status": "running"}); rec.Code != http.StatusOK {
			t.Fatalf("running = %d %s", rec.Code, rec.Body)
		}
		if _, err = os.Stat(dir); err != nil {
			t.Fatalf("a non-terminal receipt removed the snapshot: %v", err)
		}
		if rec := patch(job.JobID, lease.LeaseToken, domain.JSONMap{"status": "failed", "error": "boom"}); rec.Code != http.StatusOK {
			t.Fatalf("failed = %d %s", rec.Code, rec.Body)
		}
	}
	for _, kept := range []string{outside, unprefixed} {
		if _, err := os.Stat(kept); err != nil {
			t.Fatalf("removed a directory that is not a job snapshot under the upload root: %s %v", kept, err)
		}
	}
	if _, err := os.Stat(inside); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("terminal receipt kept its snapshot: %v", err)
	}
}

// A deterministic rejection of a worker receipt is a 400, not a 500.
func TestReviewScoreReceiptValidationIsABadRequest(t *testing.T) {
	mem, bus := store.NewMemoryStore(), eventbus.NewMemoryBus()
	router := NewRouter(ServerDeps{Store: mem, Runs: runcontrol.NewService(mem, bus), TrainingJobs: bus, UploadRoot: t.TempDir(), WorkerToken: "w"})
	ctx := context.Background()
	job, err := mem.CreateTrainingJob(ctx, domain.CreateTrainingJobInput{OwnerUserID: "owner", ModelKey: store.TrainingSeedModelKey, JobType: "training.sync", Params: domain.JSONMap{"purpose": "review_score", "review_active_version": "yolov5_rarespot-v0", "review_sources": domain.JSONMap{"frame": strings.Repeat("a", 64) + "/1"}, "review_pool_digest": "digest"}})
	if err != nil {
		t.Fatal(err)
	}
	lease, _, err := mem.AcquireTrainingJobLease(ctx, domain.AcquireTrainingJobLeaseInput{JobID: job.JobID, WorkerID: "scorer"})
	if err != nil {
		t.Fatal(err)
	}
	patch := func(body domain.JSONMap) *httptest.ResponseRecorder {
		data, _ := json.Marshal(body)
		req := httptest.NewRequest(http.MethodPatch, "/v2/training/jobs/"+job.JobID+"/status", bytes.NewReader(data))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Ultra-Worker-Token", "w")
		req.Header.Set("X-Ultra-Training-Lease", lease.LeaseToken)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}
	if rec := patch(domain.JSONMap{"status": "succeeded", "output_summary": domain.JSONMap{"weights_sha256": "not-hex", "suggestions": []any{}}}); rec.Code != http.StatusBadRequest {
		t.Fatalf("malformed score receipt = %d %s", rec.Code, rec.Body)
	}
	if rec := patch(domain.JSONMap{"status": "finished"}); rec.Code != http.StatusBadRequest {
		t.Fatalf("unknown status = %d %s", rec.Code, rec.Body)
	}
}

func writeGoldSurvey(t *testing.T) {
	t.Helper()
	dir := t.TempDir()
	for _, stem := range []string{"prior_a", "held_b"} {
		for _, name := range []string{stem + ".JPG", stem + ".JPG.xml"} {
			if err := os.WriteFile(filepath.Join(dir, name), []byte(name), 0o600); err != nil {
				t.Fatal(err)
			}
		}
	}
	assignments := filepath.Join(t.TempDir(), "assignments.json")
	if err := os.WriteFile(assignments, []byte(`{"prior_a":"prior_train","held_b":"held_out_test"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	inventory := filepath.Join(t.TempDir(), "inventory.txt")
	if err := os.WriteFile(inventory, []byte("train_a.JPG\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	digest := sha256.Sum256([]byte("train_a.JPG\n"))
	t.Setenv("ULTRA_TRAINING_GOLD_FRAME_SOURCE_DIR", dir)
	t.Setenv("ULTRA_TRAINING_SLICE_ASSIGNMENTS_URI", assignments)
	t.Setenv("ULTRA_TRAINING_EXCLUSION_INVENTORY_URI", inventory)
	t.Setenv("ULTRA_TRAINING_EXCLUSION_INVENTORY_SHA256", hex.EncodeToString(digest[:]))
}

// With a worker token configured, a RareSpot gold freeze needs an independent
// survey (frames, slice assignments and a verified training inventory).
func TestRareSpotGoldFreezeGate(t *testing.T) {
	mem, bus := store.NewMemoryStore(), eventbus.NewMemoryBus()
	router := NewRouter(ServerDeps{Version: "test", Runs: runcontrol.NewService(mem, bus), Store: mem, TrainingJobs: bus, WorkerToken: "w"})
	base := "/v2/training/models/" + store.TrainingSeedModelKey
	freezeState := func() any {
		t.Helper()
		rec, status := doJSON(t, router, http.MethodGet, base+"/status", nil)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d %s", rec.Code, rec.Body)
		}
		gold, _ := status["gold"].(map[string]any)
		return gold["freeze_state"]
	}
	for _, name := range []string{"ULTRA_TRAINING_GOLD_FRAME_SOURCE_DIR", "ULTRA_TRAINING_SLICE_ASSIGNMENTS_URI", "ULTRA_TRAINING_EXCLUSION_INVENTORY_URI", "ULTRA_TRAINING_EXCLUSION_INVENTORY_SHA256"} {
		t.Setenv(name, "")
	}
	if state := freezeState(); state != "blocked" {
		t.Fatalf("unconfigured freeze_state = %v", state)
	}
	rec, draft := doJSON(t, router, http.MethodPost, base+"/gold-sets", domain.JSONMap{})
	if rec.Code != http.StatusCreated {
		t.Fatalf("gold draft = %d %s", rec.Code, rec.Body)
	}
	freeze := base + "/gold-sets/" + draft["gold_set_id"].(string) + "/freeze"
	if rec, _ := doJSON(t, router, http.MethodPost, freeze, nil); rec.Code != http.StatusConflict {
		t.Fatalf("freeze without an independent survey = %d %s", rec.Code, rec.Body)
	}
	writeGoldSurvey(t)
	if state := freezeState(); state != "ready" {
		t.Fatalf("configured freeze_state = %v", state)
	}
	if rec, _ := doJSON(t, router, http.MethodPost, freeze, nil); rec.Code != http.StatusAccepted {
		t.Fatalf("freeze with an independent survey = %d %s", rec.Code, rec.Body)
	}
	// A wrong inventory digest is not a verified training inventory.
	t.Setenv("ULTRA_TRAINING_EXCLUSION_INVENTORY_SHA256", strings.Repeat("0", 64))
	if goldSourceConfigured() {
		t.Fatal("a mismatched exclusion inventory digest counts as configured")
	}
}
