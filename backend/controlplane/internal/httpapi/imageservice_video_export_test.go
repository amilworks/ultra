package httpapi

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func videoExportRequestBody(mode, profile string) []byte {
	payload := videoExportCreateRequest{
		Mode:             mode,
		Profile:          profile,
		FixedZ:           2,
		FixedT:           1,
		Channels:         []int{0, 2},
		ChannelColors:    []string{"#ff0000", "#00ffff"},
		ScalarRenderMode: "intensity",
	}
	data, _ := json.Marshal(payload)
	return data
}

func TestVideoExportFrameSchedulesAreEndpointPreserving(t *testing.T) {
	t.Parallel()

	preview := uniformlySampledFrameIndices(756, videoExportPreviewFrameLimit)
	if len(preview) != videoExportPreviewFrameLimit || preview[0] != 0 || preview[len(preview)-1] != 755 {
		t.Fatalf("preview schedule = len %d endpoints %d/%d", len(preview), preview[0], preview[len(preview)-1])
	}
	for index := 1; index < len(preview); index++ {
		if preview[index] <= preview[index-1] {
			t.Fatalf("preview schedule is not strictly increasing at %d: %v", index, preview[index-2:index+1])
		}
	}
	complete := completeFrameIndices(405)
	if len(complete) != 405 || complete[0] != 0 || complete[404] != 404 {
		t.Fatalf("complete schedule = %v ... %v", complete[:2], complete[len(complete)-2:])
	}
}

func TestCanonicalVideoRecipeUsesCrossLanguageUTF8Identity(t *testing.T) {
	t.Parallel()

	recipe := videoExportRecipe{Schema: "<scientific>&\u03bc", ResourceID: "file_stack"}
	canonical, err := canonicalVideoExportJSON(recipe)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(canonical, []byte(`\u003c`)) || !bytes.Contains(canonical, []byte("\u03bc")) {
		t.Fatalf("canonical recipe JSON = %s", canonical)
	}
}

// The imaging worker hashes the recipe again. test_imaging_video_export.py reads the same file.
func TestVideoRecipesMatchTheSharedCases(t *testing.T) {
	t.Parallel()

	content, err := os.ReadFile("../../../shared/video_export_recipes.json")
	if err != nil {
		t.Fatal(err)
	}
	var shared struct {
		Cases []struct {
			Name     string                   `json:"name"`
			Request  videoExportCreateRequest `json:"request"`
			Recipe   json.RawMessage          `json:"recipe"`
			RenderID string                   `json:"render_id"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(content, &shared); err != nil {
		t.Fatal(err)
	}
	if len(shared.Cases) == 0 {
		t.Fatal("there are no shared cases")
	}
	for _, test := range shared.Cases {
		var want videoExportRecipe
		if err := json.Unmarshal(test.Recipe, &want); err != nil {
			t.Fatal(err)
		}
		record := resourceRecord{
			FileID: want.ResourceID, OriginalName: "stack.ome.tiff", SHA256: want.Source.SHA256, SizeBytes: want.Source.SizeBytes,
		}
		recipe, renderID, err := canonicalVideoExportRecipe(record, want.Axes, test.Request)
		if err != nil {
			t.Fatalf("%s: %v", test.Name, err)
		}
		sent, err := canonicalVideoExportJSON(recipe)
		if err != nil {
			t.Fatal(err)
		}
		if string(sent) != string(test.Recipe) || renderID != test.RenderID {
			t.Errorf("%s: Go sends\n%s\nas %s, want\n%s\nas %s", test.Name, sent, renderID, test.Recipe, test.RenderID)
		}
	}
}

func TestAVideoWithoutChannelColorsIsSentWithAnEmptyList(t *testing.T) {
	t.Parallel()

	imageService := httptest.NewServer(http.NotFoundHandler())
	defer imageService.Close()
	control := newImagingTest(t, imageService.URL, "")
	fileID := uploadNamedFileForProxyTest(t, control.router, "cells.nd2", []byte("content"))
	setAuthoritativeImageAxesForTest(t, control.store, fileID, 3, 3, 3)
	request := httptest.NewRequest(http.MethodPost, "/v2/uploads/"+fileID+"/video-exports", strings.NewReader(
		`{"mode":"z_sweep","profile":"preview","fixed_z":0,"fixed_t":0,"channels":[0],"scalar_render_mode":"intensity"}`,
	))
	request.Header.Set("Content-Type", "application/json")
	setProxyOwnerHeaders(request)
	answer := httptest.NewRecorder()
	control.jobs.jobs = nil
	control.router.ServeHTTP(answer, request)
	if answer.Code != http.StatusAccepted || len(control.jobs.jobs) != 1 {
		t.Fatalf("status = %d, body = %s, jobs = %+v", answer.Code, answer.Body, control.jobs.jobs)
	}
	message, err := json.Marshal(control.jobs.jobs[0])
	if err != nil {
		t.Fatal(err)
	}
	var sent struct {
		Metadata struct {
			RenderID string          `json:"render_id"`
			Recipe   json.RawMessage `json:"recipe"`
		} `json:"metadata"`
	}
	if err := json.Unmarshal(message, &sent); err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(sent.Metadata.Recipe, []byte(`"channel_colors":[]`)) {
		t.Errorf("the worker accepts only a list of colors: %s", sent.Metadata.Recipe)
	}
	if digest := fmt.Sprintf("%x", sha256.Sum256(sent.Metadata.Recipe)); digest != sent.Metadata.RenderID {
		t.Errorf("render id = %s, the SHA-256 of the recipe is %s", sent.Metadata.RenderID, digest)
	}
}

func TestAVideoWhoseJobIsGoneIsReportedAsFailed(t *testing.T) {
	t.Parallel()

	imageService := httptest.NewServer(http.NotFoundHandler())
	defer imageService.Close()
	control := newImagingTest(t, imageService.URL, "")
	fileID := uploadNamedFileForProxyTest(t, control.router, "cells.nd2", []byte("content"))
	setAuthoritativeImageAxesForTest(t, control.store, fileID, 3, 3, 3)
	ask := func(method, target string, body []byte) (int, videoExportResponse) {
		request := httptest.NewRequest(method, "/v2/uploads/"+fileID+"/video-exports"+target, bytes.NewReader(body))
		request.Header.Set("Content-Type", "application/json")
		setProxyOwnerHeaders(request)
		answer := httptest.NewRecorder()
		control.router.ServeHTTP(answer, request)
		var response videoExportResponse
		if err := json.Unmarshal(answer.Body.Bytes(), &response); err != nil {
			t.Fatalf("%s %s: %d %s", method, target, answer.Code, answer.Body)
		}
		return answer.Code, response
	}
	create := func() string {
		code, response := ask(http.MethodPost, "", videoExportRequestBody("z_sweep", "preview"))
		if code != http.StatusAccepted || response.Status != "queued" || response.ErrorCode != "" {
			t.Fatalf("create: status = %d, %+v", code, response)
		}
		return response.RenderID
	}
	renderID := create()
	published := len(control.jobs.jobs)
	marker := func(state string) string {
		return filepath.Join(control.root, resourceDerivedDir, videoExportMarkerName(fileID, renderID, state))
	}
	setAge := func(state string, age time.Duration) {
		changed := time.Now().Add(-age)
		if err := os.Chtimes(marker(state), changed, changed); err != nil {
			t.Fatal(err)
		}
	}
	expect := func(when, status, code string) {
		t.Helper()
		if _, response := ask(http.MethodGet, "/"+renderID, nil); response.Status != status || response.ErrorCode != code || response.FramesTotal != 3 {
			t.Errorf("%s: %+v, want status %q and code %q", when, response, status, code)
		}
	}

	const recent, old = videoExportRequeueAfter - time.Minute, videoExportRequeueAfter + time.Second
	setAge("queued", recent)
	expect("waiting", "queued", "")
	if create(); len(control.jobs.jobs) != published {
		t.Error("a video that is waiting was sent to the worker again")
	}
	setAge("queued", old)
	expect("nobody took the job", "failed", "video_export_stalled")

	if err := os.Rename(marker("queued"), marker("progress")); err != nil { // as the worker does
		t.Fatal(err)
	}
	expect("the worker is gone", "failed", "video_export_stalled")
	setAge("progress", recent)
	expect("rendering", "progress", "")

	setAge("progress", old)
	if again := create(); again != renderID || len(control.jobs.jobs) != published+1 {
		t.Errorf("a video whose worker is gone was not sent to the worker again")
	}
	expect("started again", "queued", "")
}

func TestCreateUploadVideoExportPublishesSourceBoundRecipe(t *testing.T) {
	t.Parallel()

	imageService := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/viewerinfo" {
			http.NotFound(w, r)
			return
		}
		writeJSON(w, http.StatusOK, derivativeViewerInfoForTest(3, 4, 12, 32, 48, 0))
	}))
	defer imageService.Close()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	router := NewRouter(ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(mem, bus),
		Store:           mem,
		UploadRoot:      uploadRoot,
		ImageServiceURL: imageService.URL,
		ImageJobs:       bus,
	})
	fileID := uploadNamedFileForProxyTest(t, router, "stack.ome.tiff", []byte("source-generation"))
	req := httptest.NewRequest(
		http.MethodPost,
		"/v2/uploads/"+fileID+"/video-exports",
		bytes.NewReader(videoExportRequestBody("z_sweep", "preview")),
	)
	req.Header.Set("Content-Type", "application/json")
	setProxyOwnerHeaders(req)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("create video status=%d body=%s", rec.Code, rec.Body.String())
	}
	var response videoExportResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if !videoExportRenderIDPattern.MatchString(response.RenderID) || response.FramesTotal != 12 || response.SourceFrames != 12 || response.Sampled {
		t.Fatalf("response = %+v", response)
	}
	var videoJob *eventbus.ImageJob
	for {
		select {
		case job := <-bus.ImageJobs():
			if job.JobType == "image.render_video" {
				videoJob = &job
			}
		default:
			goto jobsDrained
		}
	}

jobsDrained:
	if videoJob == nil {
		t.Fatal("no image.render_video job published")
	}
	job := *videoJob
	if job.JobType != "image.render_video" || job.OwnerUserID == "" || len(job.ResourceIDs) != 1 || job.ResourceIDs[0] != fileID {
		t.Fatalf("job envelope = %+v", job)
	}
	recipe, ok := job.Metadata["recipe"].(videoExportRecipe)
	if !ok {
		t.Fatalf("recipe type = %T", job.Metadata["recipe"])
	}
	if recipe.SourceFrameCount != 12 || recipe.FixedT != 1 || recipe.Channels[1] != 2 || recipe.Source.SHA256 == "" {
		t.Fatalf("recipe = %+v", recipe)
	}
	if filepath.Base(job.Metadata["output_path"].(string)) != videoExportArtifactName(fileID, response.RenderID) {
		t.Fatalf("output path = %v", job.Metadata["output_path"])
	}
}

func TestCreateUploadVideoExportRejectsOversizedCompleteSeries(t *testing.T) {
	t.Parallel()

	record := resourceRecord{FileID: "file_series", OriginalName: "series.ome.tiff", SHA256: string(bytes.Repeat([]byte{'a'}, 64)), SizeBytes: 10}
	request := videoExportCreateRequest{
		Mode: "time_series", Profile: "complete", FixedZ: 0, FixedT: 0,
		Channels: []int{0}, ScalarRenderMode: "intensity",
	}
	_, _, err := canonicalVideoExportRecipe(record, videoExportAxes{T: videoExportCompleteFrameLimit + 1, C: 1, Z: 1}, request)
	if err == nil {
		t.Fatal("oversized complete time series was accepted")
	}
}

func TestWorkerVideoFrameRequiresWorkerAuthenticationAndReusesSlicePath(t *testing.T) {
	t.Parallel()

	var framePNG bytes.Buffer
	imageData := image.NewRGBA(image.Rect(0, 0, 3, 2))
	imageData.Set(1, 1, color.RGBA{R: 255, A: 255})
	if err := png.Encode(&framePNG, imageData); err != nil {
		t.Fatal(err)
	}
	imageService := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/slice" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "image/png")
		_, _ = w.Write(framePNG.Bytes())
	}))
	defer imageService.Close()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	deps := ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:           mem,
		UploadRoot:      uploadRoot,
		ImageServiceURL: imageService.URL,
		WorkerToken:     "worker-secret",
	}
	router := NewRouter(deps)
	fileID := uploadNamedFileForProxyTest(t, router, "stack.ome.tiff", []byte("source-generation"))
	path := "/v2/internal/uploads/" + fileID + "/render-frame?axis=z&z=0&t=0&channels=0&full_resolution=false"
	deps.WorkOS = testWorkOSAuth(t, WorkOSAuthConfig{})
	workOSRouter := NewRouter(deps)

	for name, router := range map[string]http.Handler{"without WorkOS": router, "with WorkOS": workOSRouter} {
		unauthorized := httptest.NewRequest(http.MethodGet, path, nil)
		setProxyOwnerHeaders(unauthorized)
		unauthorizedRec := httptest.NewRecorder()
		router.ServeHTTP(unauthorizedRec, unauthorized)
		if unauthorizedRec.Code != http.StatusUnauthorized {
			t.Fatalf("%s: unauthorized frame status=%d body=%s", name, unauthorizedRec.Code, unauthorizedRec.Body.String())
		}

		authorized := httptest.NewRequest(http.MethodGet, path, nil)
		setProxyOwnerHeaders(authorized)
		authorized.Header.Set("X-Ultra-Worker-Token", "worker-secret")
		authorizedRec := httptest.NewRecorder()
		router.ServeHTTP(authorizedRec, authorized)
		if authorizedRec.Code != http.StatusOK || !bytes.Equal(authorizedRec.Body.Bytes(), framePNG.Bytes()) {
			t.Fatalf("%s: authorized frame status=%d content-type=%q body=%x", name, authorizedRec.Code, authorizedRec.Header().Get("Content-Type"), authorizedRec.Body.Bytes())
		}

		wrongOwner := httptest.NewRequest(http.MethodGet, path, nil)
		wrongOwner.Header.Set("X-Ultra-User-Id", "somebody-else")
		wrongOwner.Header.Set("X-Ultra-Worker-Token", "worker-secret")
		wrongOwnerRec := httptest.NewRecorder()
		router.ServeHTTP(wrongOwnerRec, wrongOwner)
		if wrongOwnerRec.Code != http.StatusNotFound {
			t.Fatalf("%s: frame of a file of another owner status=%d body=%s", name, wrongOwnerRec.Code, wrongOwnerRec.Body.String())
		}
	}
}

func TestDownloadVideoExportRejectsChangedSourceGeneration(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	sourceBytes := []byte("immutable-source")
	fileID := uploadNamedFileForProxyTest(t, router, "stack.ome.tiff", sourceBytes)
	sourceDigest := sha256.Sum256(sourceBytes)
	record := resourceRecord{
		FileID: fileID, OriginalName: "stack.ome.tiff", SizeBytes: int64(len(sourceBytes)),
		SHA256: fmt.Sprintf("%x", sourceDigest),
	}
	recipe, renderID, err := canonicalVideoExportRecipe(record, videoExportAxes{T: 1, C: 1, Z: 4}, videoExportCreateRequest{
		Mode: "z_sweep", Profile: "complete", Channels: []int{0}, ScalarRenderMode: "intensity",
	})
	if err != nil {
		t.Fatal(err)
	}
	artifactBytes := []byte("strict-mp4-artifact")
	artifactDigest := sha256.Sum256(artifactBytes)
	derived := filepath.Join(uploadRoot, resourceDerivedDir)
	if err := os.MkdirAll(derived, 0o700); err != nil {
		t.Fatal(err)
	}
	artifactName := videoExportArtifactName(fileID, renderID)
	if err := os.WriteFile(filepath.Join(derived, artifactName), artifactBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	manifest := videoExportManifest{
		Schema: videoExportSchema, RenderID: renderID, CreatedAt: time.Now().UTC().Format(time.RFC3339Nano),
		Source: recipe.Source, Recipe: recipe,
		Artifact: videoExportArtifact{
			Basename: artifactName, SHA256: fmt.Sprintf("%x", artifactDigest), SizeBytes: int64(len(artifactBytes)),
			MediaType: "video/mp4", Width: 8, Height: 6, FrameCount: len(recipe.FrameIndices), FPS: videoExportFPS,
		},
	}
	if err := atomicWriteVideoExportJSON(filepath.Join(derived, videoExportManifestName(fileID, renderID)), manifest); err != nil {
		t.Fatal(err)
	}

	downloadPath := "/v2/uploads/" + fileID + "/video-exports/" + renderID + "/download"
	request := httptest.NewRequest(http.MethodGet, downloadPath, nil)
	setProxyOwnerHeaders(request)
	response := httptest.NewRecorder()
	router.ServeHTTP(response, request)
	if response.Code != http.StatusOK || !bytes.Equal(response.Body.Bytes(), artifactBytes) {
		t.Fatalf("initial download status=%d body=%q", response.Code, response.Body.Bytes())
	}

	sourcePath := filepath.Join(uploadRoot, fileID+"__stack.ome.tiff")
	if err := os.WriteFile(sourcePath, bytes.Repeat([]byte{'x'}, len(sourceBytes)), 0o600); err != nil {
		t.Fatal(err)
	}
	// Linux could give it the time of the first write.
	if err := os.Chtimes(sourcePath, time.Unix(1, 0), time.Unix(1, 0)); err != nil {
		t.Fatal(err)
	}
	changedRequest := httptest.NewRequest(http.MethodGet, downloadPath, nil)
	setProxyOwnerHeaders(changedRequest)
	changedResponse := httptest.NewRecorder()
	router.ServeHTTP(changedResponse, changedRequest)
	if changedResponse.Code != http.StatusConflict {
		t.Fatalf("changed-source download status=%d body=%s", changedResponse.Code, changedResponse.Body.String())
	}
}

func TestVideoDerivativeNamesAreOwnedByResource(t *testing.T) {
	t.Parallel()

	digest := string(bytes.Repeat([]byte{'b'}, 64))
	matcher, err := derivativeNameMatcher("file_stack")
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{
		"file_stack__video." + digest + ".mp4",
		"file_stack__video." + digest + ".manifest.json",
		"file_stack__video." + digest + ".progress.json",
		".file_stack__video." + digest + ".tmp-abcdef12.mp4",
		".file_stack__video." + digest + ".queued.json.tmp-abcdef12",
	} {
		if !matcher.MatchString(name) {
			t.Fatalf("video derivative %q is not cleanup-owned", name)
		}
	}
	if matcher.MatchString("file_stack_neighbor__video." + digest + ".mp4") {
		t.Fatal("matcher claimed a neighboring resource video")
	}
}
