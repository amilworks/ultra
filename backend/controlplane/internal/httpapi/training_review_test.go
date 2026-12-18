package httpapi

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"encoding/xml"
	"image"
	"image/jpeg"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestTrainingReviewHTTPAndSnapshot(t *testing.T) {
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	root := t.TempDir()
	deps := ServerDeps{Version: "test", Store: mem, Runs: runcontrol.NewService(mem, bus), TrainingJobs: bus, UploadRoot: root, WorkerToken: "test-worker"}
	router := NewRouter(deps)
	var original bytes.Buffer
	if err := jpeg.Encode(&original, image.NewRGBA(image.Rect(0, 0, 320, 180)), nil); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(original.Bytes())
	sourceHash := hex.EncodeToString(sum[:])
	if err := os.WriteFile(filepath.Join(root, "survey.JPG"), original.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	_, err := mem.UpsertResource(context.Background(), domain.UpsertResourceInput{ResourceID: "survey", OriginalName: "survey.JPG", ContentType: "image/jpeg", StoragePath: "survey.JPG", SizeBytes: int64(original.Len()), SHA256: sourceHash, OwnerUserID: "reviewer", OwnerOrgID: "org", Status: "active"})
	if err != nil {
		t.Fatal(err)
	}
	call := func(method, path, user, worker string, body any) *httptest.ResponseRecorder {
		data, _ := json.Marshal(body)
		r := httptest.NewRequest(method, path, bytes.NewReader(data))
		r.Header.Set("Content-Type", "application/json")
		r.Header.Set("X-Ultra-User-Id", user)
		r.Header.Set("X-Ultra-Org-Id", "org")
		if worker != "" {
			r.Header.Set("X-Ultra-Worker-Token", worker)
		}
		w := httptest.NewRecorder()
		router.ServeHTTP(w, r)
		return w
	}
	base := "/v2/training/models/yolov5_rarespot/review/frames"
	box := domain.TrainingReviewBox{X: 12.25, Y: 24.5, Width: 40.5, Height: 30.25}
	proposals := []domain.TrainingReviewProposal{{ID: "dog", ClassName: "prairie_dog", Box: box}, {ID: "burrow", ClassName: "burrow", Box: box}}
	body := map[string]any{"resource_id": "survey", "proposals": proposals}
	if w := call("POST", base, "outsider", "", body); w.Code != 404 {
		t.Fatalf("foreign import %d: %s", w.Code, w.Body)
	}
	if w := call("GET", base, "reviewer", "bad-worker", nil); w.Code != 401 {
		t.Fatalf("worker fallback %d: %s", w.Code, w.Body)
	}
	w := call("POST", base, "reviewer", "", body)
	if w.Code != 201 {
		t.Fatalf("create %d: %s", w.Code, w.Body)
	}
	var created struct {
		Frame domain.TrainingReviewFrame `json:"frame"`
	}
	if err = json.Unmarshal(w.Body.Bytes(), &created); err != nil {
		t.Fatal(err)
	}
	f := created.Frame
	if f.Width != 320 || f.Height != 180 || f.SourceSHA256 != sourceHash {
		t.Fatalf("source identity %+v", f)
	}
	path := base + "/" + f.FrameID
	if w := call("GET", path+"/image", "outsider", "", nil); w.Code != 404 {
		t.Fatalf("foreign image %d", w.Code)
	}
	w = call("GET", path+"/image", "reviewer", "", nil)
	etag := w.Header().Get("ETag")
	config, err := jpeg.DecodeConfig(w.Body)
	if err != nil || config.Width != 320 || config.Height != 180 {
		t.Fatalf("raster mismatch: %+v %v", config, err)
	}
	// The derivative is bound to the source digest: a revalidation skips the decode.
	if etag != `"review-image-v1-`+sourceHash+`"` {
		t.Fatalf("image ETag %q", etag)
	}
	revalidate := func(user string) *httptest.ResponseRecorder {
		r := httptest.NewRequest("GET", path+"/image", nil)
		r.Header.Set("X-Ultra-User-Id", user)
		r.Header.Set("X-Ultra-Org-Id", "org")
		r.Header.Set("If-None-Match", `W/"other", `+etag)
		w := httptest.NewRecorder()
		router.ServeHTTP(w, r)
		return w
	}
	if w := revalidate("reviewer"); w.Code != 304 || w.Body.Len() != 0 || w.Header().Get("ETag") != etag {
		t.Fatalf("revalidation %d %q", w.Code, w.Body)
	}
	if w := revalidate("outsider"); w.Code != 404 {
		t.Fatalf("foreign revalidation %d", w.Code)
	}
	if w := call("GET", path+"/labels", "reviewer", "", nil); w.Code != 409 {
		t.Fatalf("draft labels %d", w.Code)
	}
	req := domain.UpdateTrainingReviewInput{MutationID: "complete", ExpectedRevision: 1, Status: "complete", FullFrameReviewed: true, Annotations: []domain.TrainingReviewAnnotation{{ID: "dog", ClassName: "prairie_dog", Decision: "accepted", Box: box}, {ID: "burrow", ClassName: "burrow", Decision: "rejected", Box: box}, {ID: "missed", ClassName: "burrow", Decision: "accepted", Box: domain.TrainingReviewBox{X: 100, Y: 80, Width: 20, Height: 15}}}}
	w = call("PATCH", path, "reviewer", "", req)
	if w.Code != 200 {
		t.Fatalf("save %d: %s", w.Code, w.Body)
	}
	w = call("GET", path+"/labels", "reviewer", "", nil)
	var labels reviewXMLImage
	if err = xml.Unmarshal(w.Body.Bytes(), &labels); err != nil {
		t.Fatal(err)
	}
	if len(labels.Layer.Classes) != 2 || len(labels.Layer.Classes[0].Rectangles) != 1 || len(labels.Layer.Classes[1].Rectangles) != 1 {
		t.Fatalf("accepted only export: %s", w.Body)
	}
	vertices := labels.Layer.Classes[0].Rectangles[0].Vertices
	if vertices[0].X != 12.25 || vertices[0].Y != 24.5 || vertices[1].X != 52.75 || vertices[1].Y != 54.75 {
		t.Fatalf("pixel coordinate drift: %+v", vertices)
	}
	// Dispatch through the actual HTTP boundary, then inspect the immutable worker input.
	w = call("POST", "/v2/training/models/yolov5_rarespot/sync", "reviewer", "", map[string]bool{"review_pool": true})
	if w.Code != 202 {
		t.Fatalf("sync %d: %s", w.Code, w.Body)
	}
	var dispatched struct {
		JobID string `json:"job_id"`
	}
	_ = json.Unmarshal(w.Body.Bytes(), &dispatched)
	job, err := mem.GetTrainingJob(context.Background(), dispatched.JobID)
	if err != nil {
		t.Fatal(err)
	}
	progressPath := "/v2/training/jobs/" + job.JobID
	w = call("GET", progressPath, "reviewer", "", nil)
	if w.Code != 200 || bytes.Contains(w.Body.Bytes(), []byte("frame_source_dir")) {
		t.Fatalf("progress projection: %d %s", w.Code, w.Body)
	}
	if w = call("GET", progressPath, "outsider", "", nil); w.Code != 404 {
		t.Fatalf("foreign progress: %d %s", w.Code, w.Body)
	}
	dir, _ := job.Params["frame_source_dir"].(string)
	digest, _ := job.Params["review_pool_digest"].(string)
	data, err := os.ReadFile(filepath.Join(dir, f.FrameID+".JPG"))
	if err != nil || !bytes.Equal(data, original.Bytes()) || len(digest) != 64 {
		t.Fatalf("snapshot source mismatch: %v digest=%s", err, digest)
	}
	data, err = os.ReadFile(filepath.Join(dir, f.FrameID+".JPG.xml"))
	if err != nil || xml.Unmarshal(data, &labels) != nil {
		t.Fatalf("snapshot XML %v", err)
	}
	if w := call("POST", "/v2/training/models/yolov5_rarespot/sync", "outsider", "", map[string]bool{"review_pool": true}); w.Code != 400 {
		t.Fatalf("foreign snapshot %d: %s", w.Code, w.Body)
	}
	// Source bytes changing under the catalog must fail closed before another snapshot.
	status, err := mem.GetTrainingModelStatus(context.Background(), f.ModelKey)
	if err != nil {
		t.Fatal(err)
	}
	status.RetrainGate = true
	status.RetrainGateCounts = domain.JSONMap{"review_pool_digest": "another-pool"}
	if _, err = mem.UpsertTrainingModelStatus(context.Background(), status); err != nil {
		t.Fatal(err)
	}
	retrainPath := "/v2/training/models/yolov5_rarespot/retrain-request"
	w = call("POST", retrainPath, "reviewer", "", map[string]bool{"review_pool": true})
	if w.Code != 409 {
		t.Fatalf("wrong synced pool: %d %s", w.Code, w.Body)
	}
	status.RetrainGateCounts["review_pool_digest"] = digest
	if _, err = mem.UpsertTrainingModelStatus(context.Background(), status); err != nil {
		t.Fatal(err)
	}
	w = call("POST", retrainPath, "reviewer", "", map[string]bool{"review_pool": true})
	if w.Code != 409 {
		t.Fatalf("a legacy digest cannot replace a successful private check: %d %s", w.Code, w.Body)
	}
	if w = call("POST", retrainPath, "reviewer", "", map[string]bool{"review_pool": false}); w.Code != 409 {
		t.Fatalf("review receipt reused for BisQue: %d", w.Code)
	}
	lease, _, e := mem.AcquireTrainingJobLease(context.Background(), domain.AcquireTrainingJobLeaseInput{JobID: job.JobID, WorkerID: "worker"})
	if e != nil {
		t.Fatal(e)
	}
	if _, e = mem.UpdateTrainingJobStatus(context.Background(), domain.UpdateTrainingJobStatusInput{JobID: job.JobID, LeaseToken: lease.LeaseToken, Status: "succeeded", OutputSummary: domain.JSONMap{"review_pool_digest": digest, "item_count": 1, "total_objects": 2, "independent_groups": 1, "per_class": domain.JSONMap{"prairie_dog": 1, "burrow": 1}}}); e != nil {
		t.Fatal(e)
	}
	for _, user := range []string{"reviewer", "outsider"} {
		w = call("GET", "/v2/training/models/yolov5_rarespot/status?review_pool=true", user, "", nil)
		var result domain.TrainingModelStatusRecord
		if err = json.Unmarshal(w.Body.Bytes(), &result); err != nil || result.RetrainGate || result.RetrainGateCounts["synced"] != (user == "reviewer") || (result.ReviewedImages == 1) != (user == "reviewer") {
			t.Fatalf("owner check %s: %s", user, w.Body)
		}
	}
	// Source bytes changing under the catalog must fail closed before another snapshot.
	if err = os.WriteFile(filepath.Join(root, "survey.JPG"), []byte("changed"), 0600); err != nil {
		t.Fatal(err)
	}
	w = call("POST", "/v2/training/models/yolov5_rarespot/sync", "reviewer", "", map[string]bool{"review_pool": true})
	var refused struct {
		Error string `json:"error"`
	}
	if w.Code != 409 || json.Unmarshal(w.Body.Bytes(), &refused) != nil || refused.Error != "the bytes of survey.JPG changed since it was reviewed; re-import it" {
		t.Fatalf("changed source %d: %s", w.Code, w.Body)
	}
}
