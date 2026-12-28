package httpapi

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func writeTestPNG(t *testing.T, path string, w, h int) {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.Set(x, y, color.RGBA{R: uint8(x % 256), G: uint8(y % 256), B: 128, A: 255})
		}
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatalf("create png: %v", err)
	}
	defer f.Close()
	if err := png.Encode(f, img); err != nil {
		t.Fatalf("encode png: %v", err)
	}
}

func openTestFigure(t *testing.T, path string) (*os.File, os.FileInfo) {
	t.Helper()
	figure, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = figure.Close() })
	info, err := figure.Stat()
	if err != nil {
		t.Fatal(err)
	}
	return figure, info
}

func TestPrepareCaptionImageDownscales(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	p := filepath.Join(dir, "fig.png")
	writeTestPNG(t, p, 2400, 1000)

	figure, info := openTestFigure(t, p)
	b64, err := prepareCaptionImageBase64(figure, info.Size(), 1280)
	if err != nil {
		t.Fatalf("prepare: %v", err)
	}
	if b64 == "" {
		t.Fatal("empty base64")
	}
	// Decode the produced JPEG back and confirm the long edge was bounded.
	raw, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		t.Fatalf("decode b64: %v", err)
	}
	img, _, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("decode jpeg: %v", err)
	}
	if b := img.Bounds(); b.Dx() > 1280 || b.Dy() > 1280 {
		t.Fatalf("long edge not bounded: %dx%d", b.Dx(), b.Dy())
	}
}

func TestCaptionerDisabledIsNoOp(t *testing.T) {
	t.Parallel()
	c := &imageCaptioner{enabled: false}
	caption, err := c.captionForFile(context.Background(), "run_1", nil, nil)
	if err != nil || caption != "" {
		t.Fatalf("disabled captioner should no-op, got (%q, %v)", caption, err)
	}
}

func TestCaptionCacheHitSkipsVLM(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	cacheDir := filepath.Join(dir, ".captions")
	if err := os.MkdirAll(filepath.Join(cacheDir, "run_1"), 0o755); err != nil {
		t.Fatal(err)
	}
	fig := filepath.Join(dir, "fig.png")
	writeTestPNG(t, fig, 64, 64)

	c := &imageCaptioner{
		enabled:  true,
		baseURL:  "http://127.0.0.1:1", // would fail if called — proves the cache short-circuits
		model:    "test",
		maxEdge:  1280,
		timeout:  time.Second,
		cacheDir: cacheDir,
		sem:      make(chan struct{}, 1),
	}
	// Pre-seed the cache for this file's stamp.
	figure, info := openTestFigure(t, fig)
	key := captionCacheKey(fig, info)
	want := "A scatter plot of X versus Y for two classes."
	if err := os.WriteFile(filepath.Join(cacheDir, "run_1", key+".txt"), []byte(want), 0o644); err != nil {
		t.Fatal(err)
	}

	got, err := c.captionForFile(context.Background(), "run_1", figure, info)
	if err != nil {
		t.Fatalf("cache hit errored: %v", err)
	}
	if got != want {
		t.Fatalf("caption = %q, want cached %q", got, want)
	}
}

func TestCaptionCacheKeyChangesWithContent(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	fig := filepath.Join(dir, "fig.png")
	writeTestPNG(t, fig, 32, 32)
	info1, _ := os.Stat(fig)
	k1 := captionCacheKey(fig, info1)

	time.Sleep(10 * time.Millisecond)
	writeTestPNG(t, fig, 48, 48) // re-rendered figure (new size/mtime)
	info2, _ := os.Stat(fig)
	k2 := captionCacheKey(fig, info2)
	if k1 == k2 {
		t.Fatal("cache key should change when the figure is re-rendered")
	}
}

func TestTheServerSaysAtStartWhyFiguresGetNoCaptions(t *testing.T) {
	logged := captureLog(t)
	missing := filepath.Join(t.TempDir(), "api-key")
	for _, start := range []struct{ enabled, baseURL, keyFile, says string }{
		{},
		{enabled: "true", baseURL: "http://127.0.0.1:1/v1"},
		{enabled: "true", says: "ULTRA_CONTROL_VLM_BASE_URL is not set"},
		{enabled: "true", baseURL: "http://127.0.0.1:1/v1", keyFile: missing, says: missing},
	} {
		t.Setenv("ULTRA_CONTROL_VLM_ENABLED", start.enabled)
		t.Setenv("ULTRA_CONTROL_VLM_BASE_URL", start.baseURL)
		t.Setenv("ULTRA_CONTROL_VLM_API_KEY", "")
		t.Setenv("ULTRA_CONTROL_VLM_API_KEY_FILE", start.keyFile)
		NewRouter(ServerDeps{ArtifactRoot: t.TempDir()})
		lines := logged.take()
		if count := strings.Count(lines, "\n"); count != min(len(start.says), 1) || !strings.Contains(lines, start.says) {
			t.Errorf("%+v: the log has %d lines: %s", start, count, lines)
		}
	}
}

func TestAFigureThatGetsNoCaptionIsNamedInTheLog(t *testing.T) {
	logged := captureLog(t)
	var status int
	var answer string
	model := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(status)
		_, _ = io.WriteString(w, answer)
	}))
	defer model.Close()
	t.Setenv("ULTRA_CONTROL_VLM_ENABLED", "true")
	t.Setenv("ULTRA_CONTROL_VLM_BASE_URL", model.URL)

	mem, root := store.NewMemoryStore(), t.TempDir()
	thread, err := mem.CreateThread(t.Context(), domain.CreateThreadInput{UserID: "local-user"})
	if err != nil {
		t.Fatal(err)
	}
	run, err := mem.CreateRun(t.Context(), domain.CreateRunInput{ThreadID: thread.ThreadID, UserID: "local-user", Goal: "draw"})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(filepath.Join(root, run.RunID), 0o755); err != nil {
		t.Fatal(err)
	}
	writeTestPNG(t, filepath.Join(root, run.RunID, "figure.png"), 8, 8)
	artifacts := map[string]string{}
	for _, name := range []string{"figure.png", "deleted.png"} {
		artifact, err := mem.CreateArtifact(t.Context(), domain.CreateArtifactInput{RunID: run.RunID, ThreadID: thread.ThreadID, Kind: "figure", Path: name})
		if err != nil {
			t.Fatal(err)
		}
		artifacts[name] = artifact.ArtifactID
	}
	router := NewRouter(ServerDeps{Runs: runcontrol.NewService(mem, eventbus.NewMemoryBus()), Store: mem, ArtifactRoot: root})
	gone, leave := context.WithCancel(t.Context())
	leave()

	const words = "Cells of patient 7"
	for _, test := range []struct {
		viewer          context.Context
		figure          string
		status          int
		answer          string
		caption, logged string
	}{
		{t.Context(), "deleted.png", http.StatusOK, words, "", "the file of this artifact is not available"},
		{t.Context(), "figure.png", http.StatusInternalServerError, words, "", "vlm caption status 500"},
		{t.Context(), "figure.png", http.StatusOK, words, "", "invalid character"},
		{t.Context(), "figure.png", http.StatusOK, `{"choices":[{"message":{"content":"<think>` + words + `</think>"}}]}`, "", "vlm returned no caption"},
		{gone, "figure.png", http.StatusOK, words, "", ""},
		{t.Context(), "figure.png", http.StatusOK, `{"choices":[{"message":{"content":"` + words + `"}}]}`, words, ""},
	} {
		status, answer = test.status, test.answer
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, httptest.NewRequestWithContext(test.viewer, http.MethodGet, "/v2/runs/"+run.RunID+"/artifacts/caption?path="+test.figure, nil))
		var got runArtifactCaptionResponse
		if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil || rec.Code != http.StatusOK || got != (runArtifactCaptionResponse{Caption: test.caption, Enabled: true}) {
			t.Errorf("%s after %d %q = %d %s, want the caption %q", test.figure, test.status, test.answer, rec.Code, rec.Body, test.caption)
		}
		lines := logged.take()
		names := strings.Contains(lines, run.RunID) && strings.Contains(lines, artifacts[test.figure]) && strings.Contains(lines, test.logged)
		if (test.logged == "") != (lines == "") || (lines != "" && !names) || strings.Contains(lines, words) {
			t.Errorf("%s after %d %q: log = %s, want run, figure and %q", test.figure, test.status, test.answer, lines, test.logged)
		}
	}
}

// TestLiveCaptionAgainstVLM hits the real VLM when ULTRA_CONTROL_VLM_BASE_URL is set
// (env-gated, skipped in CI) to confirm the Go request shape + thinking-OFF parse work
// end to end and produce a faithful, non-empty caption.
func TestLiveCaptionAgainstVLM(t *testing.T) {
	base := strings.TrimSpace(os.Getenv("ULTRA_CONTROL_VLM_BASE_URL"))
	fig := strings.TrimSpace(os.Getenv("CAPTION_TEST_FIGURE"))
	if base == "" || fig == "" {
		t.Skip("set ULTRA_CONTROL_VLM_BASE_URL + CAPTION_TEST_FIGURE to run the live VLM caption test")
	}
	t.Setenv("ULTRA_CONTROL_VLM_ENABLED", "1")
	c := newImageCaptionerFromEnv(t.TempDir())
	if !c.enabled {
		t.Fatal("captioner should be enabled with env set")
	}
	figure, info := openTestFigure(t, fig)
	caption, err := c.captionForFile(context.Background(), "run_1", figure, info)
	if err != nil {
		t.Fatalf("live caption failed: %v", err)
	}
	if len(strings.Fields(caption)) < 5 {
		t.Fatalf("caption too short / empty: %q", caption)
	}
	t.Logf("LIVE CAPTION: %s", caption)
}
