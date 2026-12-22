package httpapi

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"image"
	"image/jpeg"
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

func TestReviewPredictionsSourceIdentityAndPixels(t *testing.T) {
	source := domain.ResourceRecord{ResourceID: "image-a", OwnerUserID: "reviewer", OriginalName: "survey.JPG", StoragePath: "uploads/a__survey.JPG", SHA256: strings.Repeat("a", 64)}
	boxes := `[{"class_name":"prairie_dog","xyxy":[10.25,20.5,40.75,50.25],"confidence":0.48}]`
	for _, tc := range []struct {
		name, payload string
		valid         bool
		count         int
	}{
		{"stored filename", `{"predictions":[{"input_path":"/worker/a__survey.JPG","boxes":` + boxes + `}]}`, true, 1},
		{"resource identity wins over rename", `{"predictions":[{"input_path":"old.JPG","source_resource_id":"image-a","boxes":` + boxes + `},{"input_path":"/worker/a__survey.JPG","boxes":[]}]}`, true, 1},
		{"single identified empty frame", `{"source_resource_id":"image-a","boxes":[]}`, true, 0},
		{"windows path", `{"input_path":"C:\\images\\a__survey.JPG","boxes":` + boxes + `}`, true, 1},
		{"bare display name is ambiguous", `{"predictions":[{"input_path":"survey.JPG","boxes":` + boxes + `}]}`, false, 0},
		{"duplicate source", `{"predictions":[{"source_resource_id":"image-a","boxes":[]},{"source_resource_id":"image-a","boxes":[]}]}`, false, 0},
		{"foreign ID cannot fall back to filename", `{"predictions":[{"source_resource_id":"image-b","input_path":"a__survey.JPG","boxes":[]}]}`, false, 0},
		{"missing source", `{"boxes":` + boxes + `}`, false, 0},
		{"wrong digest", `{"source_resource_id":"image-a","source_sha256":"other","boxes":[]}`, false, 0},
		{"resized raster", `{"source_resource_id":"image-a","width":256,"boxes":[]}`, false, 0},
		{"missing boxes", `{"source_resource_id":"image-a"}`, false, 0},
		{"null boxes", `{"source_resource_id":"image-a","boxes":null}`, false, 0},
		{"out of bounds", `{"source_resource_id":"image-a","boxes":[{"class_name":"burrow","xyxy":[1,2,900,10]}]}`, false, 0},
		{"unsupported class", `{"source_resource_id":"image-a","boxes":[{"class_name":"cat","xyxy":[1,2,9,10]}]}`, false, 0},
		{"invalid confidence", `{"source_resource_id":"image-a","boxes":[{"class_name":"burrow","xyxy":[1,2,9,10],"confidence":2}]}`, false, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := parseReviewPredictions([]byte(tc.payload), source, 512, 320)
			if !tc.valid {
				if !errors.Is(err, store.ErrInvalidTrainingReview) {
					t.Fatalf("expected invalid review, got %+v %v", got, err)
				}
				return
			}
			if err != nil || len(got) != tc.count {
				t.Fatalf("got %+v %v", got, err)
			}
			if tc.count > 0 && (got[0].Box != (domain.TrainingReviewBox{X: 10.25, Y: 20.5, Width: 30.5, Height: 29.75}) || got[0].Confidence == nil || *got[0].Confidence != .48) {
				t.Fatalf("source pixel drift: %+v", got)
			}
		})
	}
}

func TestTrainingReviewImportsOwnedPredictionArtifact(t *testing.T) {
	mem, bus, root := store.NewMemoryStore(), eventbus.NewMemoryBus(), t.TempDir()
	router := NewRouter(ServerDeps{Version: "test", Store: mem, Runs: runcontrol.NewService(mem, bus), TrainingJobs: bus, UploadRoot: root})
	register := func(id, name, owner string, data []byte) domain.ResourceRecord {
		t.Helper()
		sum := sha256.Sum256(data)
		if err := os.WriteFile(filepath.Join(root, name), data, 0600); err != nil {
			t.Fatal(err)
		}
		record, err := mem.UpsertResource(context.Background(), domain.UpsertResourceInput{ResourceID: id, OriginalName: name, StoragePath: name, SizeBytes: int64(len(data)), SHA256: hex.EncodeToString(sum[:]), OwnerUserID: owner, OwnerOrgID: "org", Status: "active"})
		if err != nil {
			t.Fatal(err)
		}
		return record
	}
	var raster bytes.Buffer
	if err := jpeg.Encode(&raster, image.NewRGBA(image.Rect(0, 0, 320, 180)), nil); err != nil {
		t.Fatal(err)
	}
	source := register("survey", "source__survey.JPG", "reviewer", raster.Bytes())
	data := []byte(`{"predictions":[{"input_path":"/worker/source__survey.JPG","boxes":[{"class_name":"burrow","xyxy":[12.25,24.5,52.75,54.75],"confidence":0.4}]}]}`)
	origin := register("predictions", "predictions.json", "reviewer", data)
	register("foreign-predictions", "foreign.json", "outsider", data)
	call := func(method, path string, body any) *httptest.ResponseRecorder {
		raw, _ := json.Marshal(body)
		req := httptest.NewRequest(method, path, bytes.NewReader(raw))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Ultra-User-Id", "reviewer")
		req.Header.Set("X-Ultra-Org-Id", "org")
		w := httptest.NewRecorder()
		router.ServeHTTP(w, req)
		return w
	}
	base := "/v2/training/models/yolov5_rarespot/review/frames"
	if w := call("POST", base, map[string]any{"resource_id": source.ResourceID, "predictions_resource_id": "foreign-predictions"}); w.Code != 404 {
		t.Fatalf("foreign artifact %d: %s", w.Code, w.Body)
	}
	if w := call("POST", base, map[string]any{"resource_id": source.ResourceID, "predictions_resource_id": origin.ResourceID, "proposals": []any{}}); w.Code != 400 {
		t.Fatalf("ambiguous source %d: %s", w.Code, w.Body)
	}
	body := map[string]string{"resource_id": source.ResourceID, "predictions_resource_id": origin.ResourceID}
	w := call("POST", base, body)
	if w.Code != 201 {
		t.Fatalf("import %d: %s", w.Code, w.Body)
	}
	var created struct {
		Frame domain.TrainingReviewFrame `json:"frame"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &created); err != nil {
		t.Fatal(err)
	}
	frame := created.Frame
	if frame.PredictionSource == nil || frame.PredictionSource.ResourceID != origin.ResourceID || frame.PredictionSource.SHA256 != origin.SHA256 || len(frame.Proposals) != 1 || frame.Proposals[0].Box.Width != 40.5 {
		t.Fatalf("import provenance and pixels: %+v", frame)
	}
	req := domain.UpdateTrainingReviewInput{MutationID: "accept", ExpectedRevision: 1, Status: "draft", Annotations: []domain.TrainingReviewAnnotation{{ID: frame.Proposals[0].ID, ClassName: "burrow", Box: frame.Proposals[0].Box, Decision: "accepted"}}}
	if w = call("PATCH", base+"/"+frame.FrameID, req); w.Code != 200 {
		t.Fatalf("review %d: %s", w.Code, w.Body)
	}
	w = call("POST", base, body)
	if w.Code != 201 {
		t.Fatalf("retry %d: %s", w.Code, w.Body)
	}
	if err := json.Unmarshal(w.Body.Bytes(), &created); err != nil {
		t.Fatal(err)
	}
	if created.Frame.FrameID != frame.FrameID || created.Frame.Revision != 2 || len(created.Frame.Annotations) != 1 {
		t.Fatalf("retry lost saved review: %+v", created.Frame)
	}
	if err := os.WriteFile(filepath.Join(root, "predictions.json"), []byte(`{"boxes":[]}`), 0600); err != nil {
		t.Fatal(err)
	}
	w = call("POST", base, body)
	var refused struct {
		Error string `json:"error"`
	}
	if w.Code != 409 || json.Unmarshal(w.Body.Bytes(), &refused) != nil || refused.Error != "the bytes of predictions.json changed since it was uploaded; re-import it" {
		t.Fatalf("changed artifact %d: %s", w.Code, w.Body)
	}
}
