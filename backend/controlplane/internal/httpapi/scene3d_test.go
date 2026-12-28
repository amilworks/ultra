package httpapi

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/imagingtest"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func scene3dFixtureSHA(payload []byte) string {
	return fmt.Sprintf("%x", sha256.Sum256(payload))
}

func seedColmapDirectoryResource(t *testing.T, mem *store.MemoryStore, root, fileID, name string, relatives ...string) {
	t.Helper()
	// Staged in a subdirectory for the same reason seedTextResource does it: the
	// upload-catalog migration re-catalogs top-level upload-root entries and would
	// otherwise clobber the seeded ownership.
	storageRelative := filepath.Join("staged", fileID+"__"+resources.SafeFilename(name))
	imagingtest.WriteColmapModel(t, filepath.Join(root, storageRelative), relatives...)
	if _, err := mem.UpsertResource(context.Background(), domain.UpsertResourceInput{
		ResourceID:   fileID,
		OriginalName: name,
		ContentType:  "application/octet-stream",
		SizeBytes:    4096,
		StoragePath:  storageRelative,
		SourceType:   "upload",
		ResourceKind: "dataset",
		OwnerUserID:  "field-researcher",
		OwnerOrgID:   "smithsonian",
		Status:       "active",
	}); err != nil {
		t.Fatalf("seed COLMAP resource: %v", err)
	}
}

func newScene3dTestRouter(t *testing.T, imageServiceURL string) (http.Handler, *store.MemoryStore, string, *recordingImageJobPublisher) {
	t.Helper()
	mem := store.NewMemoryStore()
	root := t.TempDir()
	publisher := &recordingImageJobPublisher{}
	router := NewRouter(ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:           mem,
		UploadRoot:      root,
		ImageServiceURL: imageServiceURL,
		ImageJobs:       publisher,
	})
	return router, mem, root, publisher
}

func getAsOwner(t *testing.T, router http.Handler, target string, header func(*http.Request)) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(http.MethodGet, target, nil)
	setProxyOwnerHeaders(req)
	if header != nil {
		header(req)
	}
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	return rec
}

func decodeScene3dJSON(t *testing.T, rec *httptest.ResponseRecorder) map[string]any {
	t.Helper()
	var payload map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatalf("decode response %q: %v", rec.Body.String(), err)
	}
	return payload
}

// The control plane describes a scene itself, so it must do so with and without an image service.
func TestScene3dViewerDescriptorFromBothDispatchArms(t *testing.T) {
	var imageServiceCalls atomic.Int64
	imageService := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		imageServiceCalls.Add(1)
		http.Error(w, "a 3D scene must never reach the image service", http.StatusInternalServerError)
	}))
	defer imageService.Close()

	for _, arm := range []struct {
		name            string
		imageServiceURL string
	}{
		{name: "image_service_configured", imageServiceURL: imageService.URL},
		{name: "image_service_unconfigured", imageServiceURL: ""},
	} {
		arm := arm
		t.Run(arm.name, func(t *testing.T) {
			router, _, _, publisher := newScene3dTestRouter(t, arm.imageServiceURL)
			fixture := imagingtest.Splat(6)
			sourceSHA256 := scene3dFixtureSHA(fixture)
			fileID := uploadNamedFileForProxyTest(t, router, "drone.ply", fixture)

			rec := getAsOwner(t, router, "/v2/uploads/"+fileID+"/viewer", nil)
			if rec.Code != http.StatusOK {
				t.Fatalf("viewer status = %d body=%s", rec.Code, rec.Body.String())
			}
			payload := decodeScene3dJSON(t, rec)
			if payload["kind"] != "scene3d" || payload["scene_kind"] != "splat" {
				t.Fatalf("viewer kind/scene_kind = %v/%v, want scene3d/splat", payload["kind"], payload["scene_kind"])
			}
			if payload["status"] != "deriving" {
				t.Fatalf("status = %v, want deriving (nothing derived yet)", payload["status"])
			}
			source, sourceOK := payload["source"].(map[string]any)
			if !sourceOK {
				t.Fatalf("descriptor has no source object: %v", payload)
			}
			if source["stride_bytes"] != float64(imagingtest.SplatStride) {
				t.Fatalf("source.stride_bytes = %v, want %d", source["stride_bytes"], imagingtest.SplatStride)
			}
			if source["declared_sh_degree"] != float64(3) || source["vertex_count"] != float64(6) {
				t.Fatalf("source = %v, want declared_sh_degree 3 and vertex_count 6", source)
			}
			if source["writer"] != "postshot" {
				t.Fatalf("source.writer = %v, want postshot", source["writer"])
			}
			// The control plane must not claim a measured degree; only the derive job
			// scans the data (the reference file declares 3 and measures 0).
			if _, present := source["measured_sh_degree"]; present {
				t.Fatal("descriptor reported a measured SH degree the control plane never measured")
			}
			urls, urlsOK := payload["service_urls"].(map[string]any)
			if !urlsOK ||
				urls["manifest"] != "/v2/uploads/"+fileID+"/scene3d/manifest" ||
				urls["chunk"] != "/v2/uploads/"+fileID+"/scene3d/chunk/{index}" ||
				urls["lod"] != "/v2/uploads/"+fileID+"/scene3d/lod/{artifact}" ||
				urls["download"] != "/v2/resources/"+fileID+"/download" {
				t.Fatalf("service_urls = %v", payload["service_urls"])
			}
			if limitations, ok := payload["limitations"].([]any); !ok || len(limitations) == 0 {
				t.Fatalf("limitations = %v, want the honesty field to be populated", payload["limitations"])
			}

			// A .ply must never be queued for an imgcnv pyramid transcode.
			sceneJobs := 0
			for _, job := range publisher.jobs {
				if job.JobType == "image.derive_pyramid" {
					t.Fatalf("a 3D scene enqueued a pyramid transcode: %+v", job.Metadata)
				}
				if job.JobType == "scene.derive" {
					sceneJobs++
					if job.Metadata["max_splats_per_chunk"] != scene3dMaxSplatsPerChunk ||
						job.Metadata["tier_count"] != scene3dTierCount ||
						job.Metadata["preview_points"] != scene3dPreviewPoints ||
						job.Metadata["splat_delivery"] != "spark-rad-v1" ||
						job.Metadata["source_sha256"] != sourceSHA256 ||
						job.Metadata["source_size_bytes"] != int64(len(fixture)) ||
						job.Metadata["resource_id"] != fileID {
						t.Fatalf("scene.derive metadata = %+v", job.Metadata)
					}
					if !strings.HasSuffix(
						fmt.Sprint(job.Metadata["dst_dir"]),
						fileID+"__scene3d.v5.sha256-"+sourceSHA256,
					) {
						t.Fatalf("scene.derive dst_dir = %v", job.Metadata["dst_dir"])
					}
				}
			}
			if sceneJobs != 1 {
				t.Fatalf("scene.derive jobs = %d, want exactly 1", sceneJobs)
			}
			if imageServiceCalls.Load() != 0 {
				t.Fatalf("image service calls = %d, want zero for a 3D scene", imageServiceCalls.Load())
			}
		})
	}
}

func TestScene3dCalibrationIsSourceBoundRevisionedAndReturnedByViewer(t *testing.T) {
	router, mem, _, _ := newScene3dTestRouter(t, "")
	fixture := imagingtest.Splat(6)
	fileID := uploadNamedFileForProxyTest(t, router, "calibrated-scene.ply", fixture)
	resource, err := mem.GetResourceForUser(
		context.Background(), fileID, "field-researcher", "smithsonian",
	)
	if err != nil {
		t.Fatal(err)
	}

	patch := func(expectedRevision int, scale float64) *httptest.ResponseRecorder {
		body, marshalErr := json.Marshal(map[string]any{
			"metadata": map[string]any{
				"ultra_scene3d_calibration_v1": map[string]any{
					"version":               1,
					"source_sha256":         resource.SHA256,
					"expected_revision":     expectedRevision,
					"signed_up_axis":        "+z",
					"handedness":            "right",
					"units":                 "mm",
					"units_per_source_unit": scale,
				},
			},
		})
		if marshalErr != nil {
			t.Fatal(marshalErr)
		}
		req := httptest.NewRequest(
			http.MethodPatch, "/v2/resources/"+fileID, bytes.NewReader(body),
		)
		req.Header.Set("Content-Type", "application/json")
		setProxyOwnerHeaders(req)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}

	first := patch(0, 0.5)
	if first.Code != http.StatusOK {
		t.Fatalf("calibration PATCH status=%d body=%s", first.Code, first.Body.String())
	}
	var patched resourceResponse
	if err := json.Unmarshal(first.Body.Bytes(), &patched); err != nil {
		t.Fatal(err)
	}
	saved, ok := jsonObject(patched.Resource.Metadata["ultra_scene3d_calibration_v1"])
	if !ok || saved["revision"] != float64(1) || saved["units_per_source_unit"] != 0.5 {
		t.Fatalf("saved calibration = %#v", saved)
	}
	if _, exists := saved["expected_revision"]; exists {
		t.Fatalf("write-only expected revision leaked: %#v", saved)
	}

	viewer := getAsOwner(t, router, "/v2/uploads/"+fileID+"/viewer", nil)
	if viewer.Code != http.StatusOK {
		t.Fatalf("viewer status=%d body=%s", viewer.Code, viewer.Body.String())
	}
	payload := decodeScene3dJSON(t, viewer)
	calibration, ok := payload["calibration"].(map[string]any)
	if !ok || calibration["source_sha256"] != resource.SHA256 ||
		calibration["signed_up_axis"] != "+z" || calibration["units"] != "mm" {
		t.Fatalf("viewer calibration = %#v", payload["calibration"])
	}

	stale := patch(0, 2)
	if stale.Code != http.StatusConflict {
		t.Fatalf("stale calibration status=%d body=%s", stale.Code, stale.Body.String())
	}
}

func TestScene3dViewerHidesCalibrationBoundToAnotherSource(t *testing.T) {
	record := resourceRecord{
		SHA256: strings.Repeat("a", 64),
		Metadata: domain.JSONMap{
			"ultra_scene3d_calibration_v1": domain.JSONMap{
				"version":               1,
				"source_sha256":         strings.Repeat("b", 64),
				"revision":              3,
				"signed_up_axis":        "+z",
				"handedness":            "right",
				"units":                 "mm",
				"units_per_source_unit": 0.5,
			},
		},
	}

	if calibration, ok := scene3dCalibrationForViewer(record); ok {
		t.Fatalf("stale source calibration reached viewer: %#v", calibration)
	}
}

func TestScene3dCalibrationNeedsEveryKeyAndNoOther(t *testing.T) {
	t.Parallel()

	sourceSHA := strings.Repeat("a", 64)
	stored := domain.JSONMap{
		"version":               1.0,
		"source_sha256":         sourceSHA,
		"revision":              3.0,
		"signed_up_axis":        "-y",
		"handedness":            "left",
		"units":                 "um",
		"units_per_source_unit": 2.5,
	}
	shown := func(calibration domain.JSONMap) bool {
		_, ok := scene3dCalibrationForViewer(resourceRecord{
			SHA256:   sourceSHA,
			Metadata: domain.JSONMap{"ultra_scene3d_calibration_v1": calibration},
		})
		return ok
	}
	accepted := func(calibration domain.JSONMap) bool {
		_, _, err := validateScene3dCalibrationMetadata(calibration, sourceSHA)
		return err == nil
	}
	sent := maps.Clone(stored)
	delete(sent, "revision")
	sent["expected_revision"] = 3.0

	for _, side := range []struct {
		name     string
		complete domain.JSONMap
		reads    func(domain.JSONMap) bool
	}{{"stored", stored, shown}, {"sent", sent, accepted}} {
		if !side.reads(side.complete) {
			t.Errorf("%s: the complete calibration is refused", side.name)
		}
		for key := range side.complete {
			incomplete := maps.Clone(side.complete)
			delete(incomplete, key)
			if side.reads(incomplete) {
				t.Errorf("%s: accepted without %s", side.name, key)
			}
		}
		more := maps.Clone(side.complete)
		more["camera"] = "front"
		if side.reads(more) {
			t.Errorf("%s: accepted with an unknown key", side.name)
		}
	}
	if shown(sent) || accepted(stored) {
		t.Error("a calibration to store and a stored one are taken for each other")
	}
}

func TestScene3dViewerRejectsUnsupportedPlyBeforeImageOrWorkerDispatch(t *testing.T) {
	t.Parallel()

	var imageServiceCalls atomic.Int64
	imageService := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		imageServiceCalls.Add(1)
		http.Error(w, "unsupported PLY must not reach the image service", http.StatusInternalServerError)
	}))
	defer imageService.Close()
	router, _, _, publisher := newScene3dTestRouter(t, imageService.URL)
	ascii := []byte("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n")
	fileID := uploadNamedFileForProxyTest(t, router, "ascii-cloud.ply", ascii)

	rec := getAsOwner(t, router, "/v2/uploads/"+fileID+"/viewer", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("viewer status = %d body=%s", rec.Code, rec.Body.String())
	}
	payload := decodeScene3dJSON(t, rec)
	if payload["kind"] != "scene3d" || payload["status"] != "failed" || payload["decodable"] != false {
		t.Fatalf("unsupported PLY descriptor = %v", payload)
	}
	message := fmt.Sprint(payload["message"])
	if !strings.Contains(message, "ASCII PLY") || !strings.Contains(message, "binary") {
		t.Fatalf("unsupported PLY message = %q", message)
	}
	if len(publisher.jobs) != 0 {
		t.Fatalf("unsupported PLY queued jobs: %+v", publisher.jobs)
	}
	if imageServiceCalls.Load() != 0 {
		t.Fatalf("image service calls = %d, want zero", imageServiceCalls.Load())
	}
}

// A COLMAP DIRECTORY is recognized from both dispatch arms so it never reaches
// libbioimage or imgcnv, but it is not derivable: a mutable directory has no
// cataloged byte stream the worker can bind to one immutable source digest. The
// descriptor tells the scientist to upload a zip rather than pretending a job is
// running forever.
func TestScene3dColmapDirectoryDescriptorFromBothDispatchArms(t *testing.T) {
	var imageServiceCalls atomic.Int64
	imageService := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		imageServiceCalls.Add(1)
		http.Error(w, "a COLMAP model must never reach the image service", http.StatusInternalServerError)
	}))
	defer imageService.Close()

	for _, arm := range []struct {
		name            string
		imageServiceURL string
	}{
		{name: "image_service_configured", imageServiceURL: imageService.URL},
		{name: "image_service_unconfigured", imageServiceURL: ""},
	} {
		arm := arm
		t.Run(arm.name, func(t *testing.T) {
			router, mem, root, publisher := newScene3dTestRouter(t, arm.imageServiceURL)
			fileID := "file_colmap_" + arm.name
			seedColmapDirectoryResource(t, mem, root, fileID, "office-scan",
				"sparse/0/cameras.bin", "sparse/0/images.bin", "sparse/0/points3D.bin",
				"sparse/0/rigs.bin", "sparse/0/frames.bin", "database.db",
			)

			rec := getAsOwner(t, router, "/v2/uploads/"+fileID+"/viewer", nil)
			if rec.Code != http.StatusOK {
				t.Fatalf("viewer status = %d body=%s", rec.Code, rec.Body.String())
			}
			payload := decodeScene3dJSON(t, rec)
			if payload["kind"] != "scene3d" || payload["scene_kind"] != "colmap" || payload["format"] != "colmap" {
				t.Fatalf("kind/scene_kind/format = %v/%v/%v, want scene3d/colmap/colmap",
					payload["kind"], payload["scene_kind"], payload["format"])
			}
			if payload["status"] != "failed" || payload["decodable"] != false {
				t.Fatalf("status/decodable = %v/%v, want failed/false", payload["status"], payload["decodable"])
			}
			source, sourceOK := payload["source"].(map[string]any)
			if !sourceOK {
				t.Fatalf("descriptor has no source object: %v", payload)
			}
			if source["variant"] != "directory" || source["model_path"] != "sparse/0" || source["record_format"] != "bin" {
				t.Fatalf("source layout = %v, want a directory model at sparse/0 with bin records", source)
			}
			if source["cameras_file"] != "cameras.bin" || source["images_file"] != "images.bin" ||
				source["has_points3d"] != true || source["points3d_file"] != "points3D.bin" {
				t.Fatalf("source members = %v", source)
			}
			if source["has_rigs"] != true || source["has_frames"] != true {
				t.Fatalf("source rigs/frames = %v/%v, want both true", source["has_rigs"], source["has_frames"])
			}
			// Counts require walking a variable-stride images.bin; the control plane
			// must not claim numbers it never measured.
			for _, invented := range []string{"vertex_count", "camera_count", "point_count", "measured_sh_degree"} {
				if _, present := source[invented]; present {
					t.Fatalf("descriptor reported %q, which this path never measures: %v", invented, source)
				}
			}
			// service_urls are advertised exactly as they are for the PLY path.
			urls, urlsOK := payload["service_urls"].(map[string]any)
			if !urlsOK ||
				urls["manifest"] != "/v2/uploads/"+fileID+"/scene3d/manifest" ||
				urls["chunk"] != "/v2/uploads/"+fileID+"/scene3d/chunk/{index}" ||
				urls["lod"] != "/v2/uploads/"+fileID+"/scene3d/lod/{artifact}" ||
				urls["download"] != "/v2/resources/"+fileID+"/download" {
				t.Fatalf("service_urls = %v", payload["service_urls"])
			}
			limitations := scene3dLimitationsFromPayload(t, payload)
			if !containsSubstring(limitations, "recognized from its layout alone") ||
				!containsSubstring(limitations, "archive this model as a zip") ||
				!containsSubstring(limitations, "2D feature observations are skipped") ||
				!containsSubstring(limitations, "source world frame") {
				t.Fatalf("limitations = %v", limitations)
			}
			if containsSubstring(limitations, "classified by file extension alone") {
				t.Fatalf("a structurally-recognized model claimed extension-only classification: %v", limitations)
			}

			for _, job := range publisher.jobs {
				if job.JobType == "image.derive_pyramid" {
					t.Fatalf("a COLMAP model enqueued a pyramid transcode: %+v", job.Metadata)
				}
				if job.JobType == "scene.derive" {
					t.Fatalf("a mutable COLMAP directory enqueued a source-bound derive: %+v", job.Metadata)
				}
			}
			if imageServiceCalls.Load() != 0 {
				t.Fatalf("image service calls = %d, want zero for a COLMAP model", imageServiceCalls.Load())
			}
			// The record itself is not pyramid-eligible either, so the upload-time
			// prewarm cannot queue a transcode behind the viewer's back.
			record := resourceRecord{FileID: fileID, OriginalName: "office-scan", ContentType: "application/octet-stream", SizeBytes: 4096}
			if shouldDerivePyramid(record) {
				t.Fatal("shouldDerivePyramid accepted a COLMAP model record")
			}
		})
	}
}

func TestScene3dColmapArchiveRefusesAmbiguousModelSelection(t *testing.T) {
	t.Parallel()

	router, _, _, publisher := newScene3dTestRouter(t, "")
	raw := imagingtest.ColmapZip(t,
		"sparse/0/cameras.bin", "sparse/0/images.bin", "sparse/0/points3D.bin",
		"sparse/1/cameras.bin", "sparse/1/images.bin", "sparse/1/points3D.bin",
	)
	fileID := uploadNamedFileForProxyTest(t, router, "reconstruction.zip", raw)

	rec := getAsOwner(t, router, "/v2/uploads/"+fileID+"/viewer", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("viewer status = %d body=%s", rec.Code, rec.Body.String())
	}
	payload := decodeScene3dJSON(t, rec)
	if payload["kind"] != "scene3d" || payload["scene_kind"] != "colmap" ||
		payload["status"] != "failed" || payload["decodable"] != false {
		t.Fatalf("ambiguous descriptor = %v", payload)
	}
	source, ok := payload["source"].(map[string]any)
	if !ok || source["model_count"] != float64(2) {
		t.Fatalf("ambiguous source inventory = %v", payload["source"])
	}
	if _, selected := source["model_path"]; selected {
		t.Fatalf("ambiguous source selected a model path: %v", source)
	}
	if !strings.Contains(fmt.Sprint(payload["message"]), "multiple COLMAP models") {
		t.Fatalf("ambiguous message = %v", payload["message"])
	}
	if !containsSubstring(scene3dLimitationsFromPayload(t, payload), "does not choose one") {
		t.Fatalf("ambiguous limitations = %v", payload["limitations"])
	}
	for _, queued := range publisher.jobs {
		if queued.JobType == "scene.derive" || queued.JobType == "image.derive_pyramid" {
			t.Fatalf("ambiguous COLMAP archive queued %q: %+v", queued.JobType, queued.Metadata)
		}
	}

	manifest := getAsOwner(t, router, "/v2/uploads/"+fileID+"/scene3d/manifest", nil)
	if manifest.Code != http.StatusAccepted {
		t.Fatalf("manifest status = %d body=%s", manifest.Code, manifest.Body.String())
	}
	manifestPayload := decodeScene3dJSON(t, manifest)
	if manifestPayload["status"] != "failed" ||
		!strings.Contains(fmt.Sprint(manifestPayload["error"]), "multiple COLMAP models") {
		t.Fatalf("manifest ambiguity response = %v", manifestPayload)
	}
}

// A pose-only model states the missing geometry instead of rendering an empty
// canvas, and the scene3d routes accept it like any other scene.
func TestScene3dColmapWithoutPoints3DIsHonestAndServed(t *testing.T) {
	router, mem, root, _ := newScene3dTestRouter(t, "")
	fileID := "file_colmap_poses"
	seedColmapDirectoryResource(t, mem, root, fileID, "poses-only", "cameras.txt", "images.txt")

	payload := decodeScene3dJSON(t, getAsOwner(t, router, "/v2/uploads/"+fileID+"/viewer", nil))
	source := payload["source"].(map[string]any)
	if source["has_points3d"] != false || source["record_format"] != "txt" || source["model_path"] != "" {
		t.Fatalf("source = %v, want a txt model at the root with no points3D", source)
	}
	if _, present := source["points3d_file"]; present {
		t.Fatalf("descriptor named a points3D file that does not exist: %v", source)
	}
	limitations := scene3dLimitationsFromPayload(t, payload)
	if !containsSubstring(limitations, "no points3D file") {
		t.Fatalf("limitations = %v, want the missing geometry stated", limitations)
	}
	if message, _ := payload["message"].(string); !strings.Contains(message, "COLMAP reconstruction") {
		t.Fatalf("message = %q, want it to name a COLMAP reconstruction", message)
	}

	// The derived-stream route recognizes the resource but reports that preparation
	// is unavailable, rather than polling forever for a job that cannot be source-bound.
	rec := getAsOwner(t, router, "/v2/uploads/"+fileID+"/scene3d/manifest", nil)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("manifest status = %d body=%s, want 202", rec.Code, rec.Body.String())
	}
	if response := decodeScene3dJSON(t, rec); response["status"] != "failed" {
		t.Fatalf("manifest body = %v, want status failed", response)
	}
	if chunk := getAsOwner(t, router, "/v2/uploads/"+fileID+"/scene3d/chunk/0", nil); chunk.Code != http.StatusNotFound {
		t.Fatalf("undelivered chunk status = %d, want 404", chunk.Code)
	}
}

// A zipped model reports the archive variant and says plainly that nothing inside
// it has been decompressed.
func TestScene3dColmapZipDescriptorReportsTheArchiveVariant(t *testing.T) {
	router, mem, root, publisher := newScene3dTestRouter(t, "")
	fileID := "file_colmap_zip"
	storageRelative := filepath.Join("staged", fileID+"__office.zip")
	archive := filepath.Join(root, storageRelative)
	if err := os.MkdirAll(filepath.Dir(archive), 0o755); err != nil {
		t.Fatal(err)
	}
	raw := imagingtest.ColmapZip(t, "office/sparse/0/cameras.bin", "office/sparse/0/images.bin", "office/sparse/0/points3D.bin")
	if err := os.WriteFile(archive, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := mem.UpsertResource(context.Background(), domain.UpsertResourceInput{
		ResourceID: fileID, OriginalName: "office.zip", ContentType: "application/zip",
		SizeBytes: int64(len(raw)), SHA256: scene3dFixtureSHA(raw), StoragePath: storageRelative, SourceType: "upload",
		ResourceKind: "dataset", OwnerUserID: "field-researcher", OwnerOrgID: "smithsonian", Status: "active",
	}); err != nil {
		t.Fatal(err)
	}

	payload := decodeScene3dJSON(t, getAsOwner(t, router, "/v2/uploads/"+fileID+"/viewer", nil))
	if payload["scene_kind"] != "colmap" {
		t.Fatalf("scene_kind = %v, want colmap", payload["scene_kind"])
	}
	if payload["status"] != "deriving" {
		t.Fatalf("status = %v, want deriving", payload["status"])
	}
	source := payload["source"].(map[string]any)
	if source["variant"] != "zip" || source["model_path"] != "office/sparse/0" {
		t.Fatalf("source = %v, want a zip model at office/sparse/0", source)
	}
	if source["bytes"] != float64(len(raw)) {
		t.Fatalf("source.bytes = %v, want the archive's size on disk (%d)", source["bytes"], len(raw))
	}
	if limitations := scene3dLimitationsFromPayload(t, payload); !containsSubstring(limitations, "central directory") {
		t.Fatalf("limitations = %v, want the archive statement", limitations)
	}
	jobs := 0
	for _, job := range publisher.jobs {
		if job.JobType == "scene.derive" {
			jobs++
			if job.Metadata["source_sha256"] != scene3dFixtureSHA(raw) ||
				job.Metadata["source_size_bytes"] != int64(len(raw)) {
				t.Fatalf("scene.derive source identity = %+v", job.Metadata)
			}
		}
	}
	if jobs != 1 {
		t.Fatalf("scene.derive jobs = %d, want exactly 1", jobs)
	}
}

func TestScene3dReconstructionBundleDescriptorAndCameraPreviewDelivery(t *testing.T) {
	router, _, root, publisher := newScene3dTestRouter(t, "")
	raw := imagingtest.ColmapZip(t,
		"capture/sparse/0/cameras.bin",
		"capture/sparse/0/images.bin",
		"capture/sparse/0/points3D.bin",
		"capture/geometry.ply",
		"capture/images/frame.jpg",
	)
	fileID := uploadNamedFileForProxyTest(t, router, "capture.zip", raw)
	payload := decodeScene3dJSON(t, getAsOwner(t, router, "/v2/uploads/"+fileID+"/viewer", nil))
	if payload["scene_kind"] != "reconstruction" || payload["format"] != "reconstruction_bundle" ||
		payload["status"] != "deriving" || payload["decodable"] != true {
		t.Fatalf("bundle descriptor = %v", payload)
	}
	source, ok := payload["source"].(map[string]any)
	if !ok || source["variant"] != "bundle" ||
		source["model_path"] != "capture/sparse/0" ||
		source["geometry_member"] != "capture/geometry.ply" ||
		source["geometry_member_count"] != float64(1) ||
		source["image_member_count"] != float64(1) {
		t.Fatalf("bundle source inventory = %v", payload["source"])
	}
	urls, ok := payload["service_urls"].(map[string]any)
	if !ok || urls["camera_image"] != "/v2/uploads/"+fileID+"/scene3d/image/{index}" {
		t.Fatalf("bundle camera URL = %v", payload["service_urls"])
	}
	queued := 0
	for _, job := range publisher.jobs {
		if job.JobType == "scene.derive" {
			queued++
		}
	}
	if queued != 1 {
		t.Fatalf("bundle scene.derive jobs = %d, want 1", queued)
	}

	directory := derivedScene3dDir(root, fileID, scene3dFixtureSHA(raw))
	if err := os.MkdirAll(directory, 0o755); err != nil {
		t.Fatal(err)
	}
	preview := []byte{0xff, 0xd8, 0xff, 0xdb, 0x00, 0x43, 0xff, 0xd9}
	if err := os.WriteFile(filepath.Join(directory, fmt.Sprintf(scene3dCameraImageName, 0)), preview, 0o600); err != nil {
		t.Fatal(err)
	}
	rec := getAsOwner(t, router, "/v2/uploads/"+fileID+"/scene3d/image/0", nil)
	if rec.Code != http.StatusOK || !bytes.Equal(rec.Body.Bytes(), preview) ||
		rec.Header().Get("Content-Type") != "image/jpeg" || rec.Header().Get("ETag") == "" {
		t.Fatalf("camera preview status=%d type=%q etag=%q body=%x",
			rec.Code, rec.Header().Get("Content-Type"), rec.Header().Get("ETag"), rec.Body.Bytes())
	}
	if invalid := getAsOwner(t, router, "/v2/uploads/"+fileID+"/scene3d/image/64", nil); invalid.Code != http.StatusBadRequest {
		t.Fatalf("camera preview index 64 status=%d, want 400", invalid.Code)
	}
}

func TestScene3dReconstructionBundleRefusesAmbiguousPrimaryGeometry(t *testing.T) {
	router, _, _, publisher := newScene3dTestRouter(t, "")
	raw := imagingtest.ColmapZip(t,
		"sparse/0/cameras.bin", "sparse/0/images.bin",
		"geometry-a.ply", "geometry-b.ply",
	)
	fileID := uploadNamedFileForProxyTest(t, router, "ambiguous-bundle.zip", raw)
	payload := decodeScene3dJSON(t, getAsOwner(t, router, "/v2/uploads/"+fileID+"/viewer", nil))
	if payload["scene_kind"] != "reconstruction" || payload["status"] != "failed" || payload["decodable"] != false {
		t.Fatalf("ambiguous bundle descriptor = %v", payload)
	}
	if !strings.Contains(fmt.Sprint(payload["message"]), "exactly one primary PLY") {
		t.Fatalf("ambiguous bundle message = %v", payload["message"])
	}
	for _, job := range publisher.jobs {
		if job.JobType == "scene.derive" || job.JobType == "image.derive_pyramid" {
			t.Fatalf("ambiguous bundle queued %q: %+v", job.JobType, job.Metadata)
		}
	}
}

func scene3dLimitationsFromPayload(t *testing.T, payload map[string]any) []string {
	t.Helper()
	raw, ok := payload["limitations"].([]any)
	if !ok || len(raw) == 0 {
		t.Fatalf("limitations = %v, want the honesty field to be populated", payload["limitations"])
	}
	limitations := make([]string, 0, len(raw))
	for _, item := range raw {
		text, isText := item.(string)
		if !isText {
			t.Fatalf("limitation %v is not a sentence", item)
		}
		limitations = append(limitations, text)
	}
	return limitations
}

func containsSubstring(values []string, needle string) bool {
	for _, value := range values {
		if strings.Contains(value, needle) {
			return true
		}
	}
	return false
}

func TestScene3dPointCloudDescriptorReportsItsOwnSpecies(t *testing.T) {
	router, _, _, _ := newScene3dTestRouter(t, "")
	fileID := uploadNamedFileForProxyTest(t, router, "fused_model1_superpoint.ply", imagingtest.PointCloud(5))
	payload := decodeScene3dJSON(t, getAsOwner(t, router, "/v2/uploads/"+fileID+"/viewer", nil))
	if payload["scene_kind"] != "pointcloud" {
		t.Fatalf("scene_kind = %v, want pointcloud", payload["scene_kind"])
	}
	source := payload["source"].(map[string]any)
	if source["stride_bytes"] != float64(imagingtest.PointCloudStride) {
		t.Fatalf("source.stride_bytes = %v, want %d", source["stride_bytes"], imagingtest.PointCloudStride)
	}
	if _, present := source["writer"]; present {
		t.Fatal("descriptor invented a writer for a file whose comments name none")
	}
}

func TestScene3dManifestServesDerivedBytesWithStrongETag(t *testing.T) {
	router, _, root, _ := newScene3dTestRouter(t, "")
	fixture := imagingtest.Splat(6)
	sourceSHA256 := scene3dFixtureSHA(fixture)
	fileID := uploadNamedFileForProxyTest(t, router, "drone.ply", fixture)
	manifest := []byte(`{"schema":"ultra.scene3d.v1","scene_kind":"splat"}`)
	if err := os.MkdirAll(derivedScene3dDir(root, fileID, sourceSHA256), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(scene3dManifestPath(root, fileID, sourceSHA256), manifest, 0o600); err != nil {
		t.Fatal(err)
	}

	rec := getAsOwner(t, router, "/v2/uploads/"+fileID+"/scene3d/manifest", nil)
	if rec.Code != http.StatusOK || rec.Body.String() != string(manifest) {
		t.Fatalf("manifest status = %d body=%q", rec.Code, rec.Body.String())
	}
	etag := rec.Header().Get("ETag")
	if !strings.HasPrefix(etag, `"`) || strings.HasPrefix(etag, `W/`) {
		t.Fatalf("manifest ETag = %q, want a strong validator", etag)
	}
	if cache := rec.Header().Get("Cache-Control"); !strings.Contains(cache, "private") {
		t.Fatalf("manifest Cache-Control = %q", cache)
	}
	if contentType := rec.Header().Get("Content-Type"); !strings.HasPrefix(contentType, "application/json") {
		t.Fatalf("manifest Content-Type = %q", contentType)
	}

	conditional := getAsOwner(t, router, "/v2/uploads/"+fileID+"/scene3d/manifest", func(req *http.Request) {
		req.Header.Set("If-None-Match", etag)
	})
	if conditional.Code != http.StatusNotModified {
		t.Fatalf("conditional manifest status = %d, want 304", conditional.Code)
	}

	// Once the manifest exists the viewer descriptor reports the scene as ready.
	payload := decodeScene3dJSON(t, getAsOwner(t, router, "/v2/uploads/"+fileID+"/viewer", nil))
	if payload["status"] != "ready" {
		t.Fatalf("viewer status = %v, want ready", payload["status"])
	}
}

func TestScene3dManifestAcceptsMissingDeriveAndHonoursTheFailureMarker(t *testing.T) {
	router, _, root, publisher := newScene3dTestRouter(t, "")
	fixture := imagingtest.Splat(6)
	fileID := uploadNamedFileForProxyTest(t, router, "drone.ply", fixture)

	rec := getAsOwner(t, router, "/v2/uploads/"+fileID+"/scene3d/manifest", nil)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("missing-manifest status = %d body=%s, want 202", rec.Code, rec.Body.String())
	}
	if payload := decodeScene3dJSON(t, rec); payload["status"] != "deriving" {
		t.Fatalf("missing-manifest body = %v, want status deriving", payload)
	}
	enqueued := 0
	for _, job := range publisher.jobs {
		if job.JobType == "scene.derive" {
			enqueued++
		}
	}
	if enqueued != 1 {
		t.Fatalf("scene.derive jobs after the first poll = %d, want 1", enqueued)
	}

	// A permanent-failure marker suppresses re-enqueueing and is reported honestly.
	failedFixture := imagingtest.Splat(7)
	failedSHA256 := scene3dFixtureSHA(failedFixture)
	failed := uploadNamedFileForProxyTest(t, router, "broken.ply", failedFixture)
	if err := os.MkdirAll(filepath.Join(root, "derived"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(derivedScene3dFailedMarkerPath(root, failed, failedSHA256), []byte("permanent"), 0o600); err != nil {
		t.Fatal(err)
	}
	before := len(publisher.jobs)
	failedRec := getAsOwner(t, router, "/v2/uploads/"+failed+"/scene3d/manifest", nil)
	if failedRec.Code != http.StatusAccepted {
		t.Fatalf("failed-derive status = %d, want 202", failedRec.Code)
	}
	if payload := decodeScene3dJSON(t, failedRec); payload["status"] != "failed" {
		t.Fatalf("failed-derive body = %v, want status failed", payload)
	}
	if len(publisher.jobs) != before {
		t.Fatalf("a fresh .failed marker still enqueued %d job(s)", len(publisher.jobs)-before)
	}
	// The viewer descriptor agrees.
	payload := decodeScene3dJSON(t, getAsOwner(t, router, "/v2/uploads/"+failed+"/viewer", nil))
	if payload["status"] != "failed" {
		t.Fatalf("viewer status = %v, want failed", payload["status"])
	}

	// An expired marker stops suppressing.
	stale := time.Now().Add(-2 * scene3dFailureBackoff)
	if err := os.Chtimes(derivedScene3dFailedMarkerPath(root, failed, failedSHA256), stale, stale); err != nil {
		t.Fatal(err)
	}
	if recentScene3dFailure(root, failed, failedSHA256, time.Now()) {
		t.Fatal("an expired .failed marker still suppresses re-derivation")
	}
}

func TestScene3dChunkIndexValidationRejectsTraversalAndJunk(t *testing.T) {
	router, _, root, _ := newScene3dTestRouter(t, "")
	fixture := imagingtest.Splat(6)
	sourceSHA256 := scene3dFixtureSHA(fixture)
	fileID := uploadNamedFileForProxyTest(t, router, "drone.ply", fixture)
	if err := os.MkdirAll(derivedScene3dDir(root, fileID, sourceSHA256), 0o755); err != nil {
		t.Fatal(err)
	}
	secret := "SUPER-SECRET-DERIVED-BYTES"
	if err := os.WriteFile(filepath.Join(root, "derived", "secret.txt"), []byte(secret), 0o600); err != nil {
		t.Fatal(err)
	}

	for _, raw := range []string{
		"..", "..%2F..%2Fsecret.txt", "%2Fetc%2Fpasswd", "-1", "+1", "abc", "1e3", "0x10",
		"007", "1000000", "99999999999999999999", "1%20", "1.0",
	} {
		rec := getAsOwner(t, router, "/v2/uploads/"+fileID+"/scene3d/chunk/"+raw, nil)
		// Every one of these is refused, by the index parser or for the slash in
		// it — not merely missed by the router.
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("chunk index %q status = %d, want 400: %q", raw, rec.Code, rec.Body.String())
		}
		if strings.Contains(rec.Body.String(), secret) {
			t.Fatalf("chunk index %q leaked a file outside the derive directory", raw)
		}
	}

	// Syntactically valid but not derived yet -> an honest 404, not a 200 of nothing.
	if rec := getAsOwner(t, router, "/v2/uploads/"+fileID+"/scene3d/chunk/0", nil); rec.Code != http.StatusNotFound {
		t.Fatalf("undelivered chunk status = %d, want 404", rec.Code)
	}

	// Unit-level: "0" is the only accepted spelling of zero.
	if index, err := parseScene3dChunkIndex("0"); err != nil || index != 0 {
		t.Fatalf("parseScene3dChunkIndex(\"0\") = %d, %v", index, err)
	}
	if index, err := parseScene3dChunkIndex(strconv.Itoa(scene3dMaxChunkIndex)); err != nil || index != scene3dMaxChunkIndex {
		t.Fatalf("parseScene3dChunkIndex(max) = %d, %v", index, err)
	}
}

func TestScene3dChunkStreamsRangesWithRevalidatedCaching(t *testing.T) {
	router, _, root, _ := newScene3dTestRouter(t, "")
	fixture := imagingtest.Splat(6)
	sourceSHA256 := scene3dFixtureSHA(fixture)
	fileID := uploadNamedFileForProxyTest(t, router, "drone.ply", fixture)
	directory := derivedScene3dDir(root, fileID, sourceSHA256)
	if err := os.MkdirAll(directory, 0o755); err != nil {
		t.Fatal(err)
	}
	chunk := append([]byte("USX1"), make([]byte, 124)...)
	chunkPath := filepath.Join(directory, fmt.Sprintf(scene3dChunkNameFormat, 0))
	if err := os.WriteFile(chunkPath, chunk, 0o600); err != nil {
		t.Fatal(err)
	}

	rec := getAsOwner(t, router, "/v2/uploads/"+fileID+"/scene3d/chunk/0", nil)
	if rec.Code != http.StatusOK || rec.Body.Len() != len(chunk) {
		t.Fatalf("chunk status = %d length = %d, want 200 and %d bytes", rec.Code, rec.Body.Len(), len(chunk))
	}
	if cache := rec.Header().Get("Cache-Control"); !strings.Contains(cache, "private") || strings.Contains(cache, "immutable") {
		t.Fatalf("chunk Cache-Control = %q, want a private revalidated policy", cache)
	}
	etag := rec.Header().Get("ETag")
	if etag == "" || rec.Header().Get("Content-Type") != "application/octet-stream" {
		t.Fatalf("chunk ETag = %q content-type = %q", etag, rec.Header().Get("Content-Type"))
	}

	partial := getAsOwner(t, router, "/v2/uploads/"+fileID+"/scene3d/chunk/0", func(req *http.Request) {
		req.Header.Set("Range", "bytes=0-3")
	})
	if partial.Code != http.StatusPartialContent || partial.Body.String() != "USX1" {
		t.Fatalf("range status = %d body = %q, want 206 USX1", partial.Code, partial.Body.String())
	}

	conditional := getAsOwner(t, router, "/v2/uploads/"+fileID+"/scene3d/chunk/0", func(req *http.Request) {
		req.Header.Set("If-None-Match", etag)
	})
	if conditional.Code != http.StatusNotModified {
		t.Fatalf("conditional chunk status = %d, want 304", conditional.Code)
	}
}

func TestScene3dLodArtifactValidationAndRangeDelivery(t *testing.T) {
	router, _, root, _ := newScene3dTestRouter(t, "")
	fixture := imagingtest.Splat(6)
	sourceSHA256 := scene3dFixtureSHA(fixture)
	fileID := uploadNamedFileForProxyTest(t, router, "drone.ply", fixture)
	directory := derivedScene3dDir(root, fileID, sourceSHA256)
	if err := os.MkdirAll(directory, 0o755); err != nil {
		t.Fatal(err)
	}
	header := []byte("RAD-HEADER-BYTES")
	page := []byte("RAD-PAGE-ZERO")
	if err := os.WriteFile(filepath.Join(directory, scene3dLodHeaderName), header, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(directory, "scene-lod-0.radc"), page, 0o600); err != nil {
		t.Fatal(err)
	}

	rec := getAsOwner(t, router, "/v2/uploads/"+fileID+"/scene3d/lod/scene-lod.rad", nil)
	if rec.Code != http.StatusOK || !bytes.Equal(rec.Body.Bytes(), header) {
		t.Fatalf("RAD header status = %d body=%q", rec.Code, rec.Body.String())
	}
	if rec.Header().Get("Content-Type") != "application/octet-stream" || rec.Header().Get("ETag") == "" {
		t.Fatalf("RAD headers content-type=%q etag=%q", rec.Header().Get("Content-Type"), rec.Header().Get("ETag"))
	}

	partial := getAsOwner(t, router, "/v2/uploads/"+fileID+"/scene3d/lod/scene-lod-0.radc", func(req *http.Request) {
		req.Header.Set("Range", "bytes=0-2")
	})
	if partial.Code != http.StatusPartialContent || partial.Body.String() != "RAD" {
		t.Fatalf("RAD page range status = %d body=%q", partial.Code, partial.Body.String())
	}

	for _, name := range []string{
		"scene-lod-00.radc", "scene-lod--1.radc", "scene-lod-1.bin", "manifest.json", "..%2Fsecret.txt",
	} {
		invalid := getAsOwner(t, router, "/v2/uploads/"+fileID+"/scene3d/lod/"+name, nil)
		if invalid.Code != http.StatusBadRequest {
			t.Fatalf("RAD artifact %q status = %d, want 400", name, invalid.Code)
		}
	}
}

func TestScene3dChunkAdmissionBudgetShedsUnderPressure(t *testing.T) {
	original := scene3dChunkInFlightBudget
	scene3dChunkInFlightBudget = newByteAdmissionBudget(0)
	defer func() { scene3dChunkInFlightBudget = original }()

	router, _, root, _ := newScene3dTestRouter(t, "")
	fixture := imagingtest.Splat(6)
	sourceSHA256 := scene3dFixtureSHA(fixture)
	fileID := uploadNamedFileForProxyTest(t, router, "drone.ply", fixture)
	directory := derivedScene3dDir(root, fileID, sourceSHA256)
	if err := os.MkdirAll(directory, 0o755); err != nil {
		t.Fatal(err)
	}
	chunkPath := filepath.Join(directory, fmt.Sprintf(scene3dChunkNameFormat, 0))
	if err := os.WriteFile(chunkPath, make([]byte, 128), 0o600); err != nil {
		t.Fatal(err)
	}
	rec := getAsOwner(t, router, "/v2/uploads/"+fileID+"/scene3d/chunk/0", nil)
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("saturated chunk status = %d, want 503", rec.Code)
	}
	if rec.Header().Get("Retry-After") == "" {
		t.Fatal("saturated chunk response has no Retry-After header")
	}
}

func TestScene3dRoutesRejectNonScenesAndForeignPrincipals(t *testing.T) {
	router, _, _, _ := newScene3dTestRouter(t, "")
	notes := uploadNamedFileForProxyTest(t, router, "notes.txt", []byte("not a scene"))
	for _, route := range []string{"/scene3d/manifest", "/scene3d/chunk/0", "/scene3d/lod/scene-lod.rad"} {
		rec := getAsOwner(t, router, "/v2/uploads/"+notes+route, nil)
		if rec.Code != http.StatusUnsupportedMediaType {
			t.Fatalf("%s on a text file = %d, want 415", route, rec.Code)
		}
	}

	scene := uploadNamedFileForProxyTest(t, router, "drone.ply", imagingtest.Splat(6))
	for _, route := range []string{"/scene3d/manifest", "/scene3d/chunk/0", "/scene3d/lod/scene-lod.rad"} {
		req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+scene+route, nil)
		req.Header.Set("X-Ultra-User-Id", "other-researcher")
		req.Header.Set("X-Ultra-Org-Id", "smithsonian")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != http.StatusNotFound {
			t.Fatalf("%s for a foreign principal = %d, want a hidden 404", route, rec.Code)
		}
	}
}
