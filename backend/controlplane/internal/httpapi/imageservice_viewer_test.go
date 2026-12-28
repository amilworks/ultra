package httpapi

import (
	"bytes"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"mime"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"golang.org/x/image/tiff"
)

func TestUploadPreviewAndDisplayRuntimeMediaAreCoveredByWildcardContract(t *testing.T) {
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: t.TempDir(),
	})
	for _, fixture := range []struct {
		name        string
		body        []byte
		contentType string
	}{
		{name: "notes.txt", body: []byte("scientific notes"), contentType: "text/plain"},
		{name: "clip.mpeg", body: []byte("mpeg bytes"), contentType: "video/mpeg"},
	} {
		fileID := uploadNamedFileForProxyTest(t, router, fixture.name, fixture.body)
		for _, surface := range []string{"preview", "display"} {
			req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/"+surface, nil)
			setProxyOwnerHeaders(req)
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)
			mediaType, _, mediaErr := mime.ParseMediaType(rec.Header().Get("Content-Type"))
			if rec.Code != http.StatusOK || mediaErr != nil || mediaType != fixture.contentType {
				t.Fatalf("%s %s status/content-type = %d/%q body=%q", fixture.name, surface, rec.Code, rec.Header().Get("Content-Type"), rec.Body.String())
			}
		}
	}

	png := testPNGBytes(t, 4, 4)
	fileID := uploadNamedFileForProxyTest(t, router, "plane.png", png)
	for _, surface := range []string{"preview", "display"} {
		req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/"+surface, nil)
		req.Header.Set("Range", "bytes=0-7")
		setProxyOwnerHeaders(req)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != http.StatusPartialContent || rec.Header().Get("Content-Type") != "image/png" {
			t.Fatalf("PNG %s range status/content-type = %d/%q body=%q", surface, rec.Code, rec.Header().Get("Content-Type"), rec.Body.String())
		}
		if !bytes.Equal(rec.Body.Bytes(), png[:8]) {
			t.Fatalf("PNG %s range body = %x, want first 8 source bytes", surface, rec.Body.Bytes())
		}
	}
}

func TestV2UploadViewerProxiesImageService(t *testing.T) {
	t.Parallel()

	var gotPath string
	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/viewerinfo" {
			http.NotFound(w, r)
			return
		}
		gotPath = r.URL.Query().Get("path")
		// Representative libbioimage viewer-info core (no control-plane fields).
		_ = json.NewEncoder(w).Encode(map[string]any{
			"kind":         "image",
			"modality":     "microscopy",
			"backend_mode": "direct",
			"dims_order":   "XYCZT",
			"axis_sizes":   map[string]any{"T": 1, "C": 2, "Z": 20, "Y": 2048, "X": 2048},
			"is_volume":    true,
			"tile_scheme":  nil,
			"viewer":       map[string]any{"volume_mode": "slice_stack", "asset_preparation": map[string]any{"tile_pyramid": "none"}},
			"metadata":     map[string]any{"reader": "libbioimage"},
			"phys":         map[string]any{"channel_names": []string{"DAPI", "FITC"}},
		})
	}))
	defer imageSvc.Close()

	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:           mem,
		UploadRoot:      t.TempDir(),
		ImageServiceURL: imageSvc.URL,
	})

	fileID := uploadNamedFileForProxyTest(t, router, "cells.png", testPNGBytes(t, 4, 4))

	req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/viewer", nil)
	setProxyOwnerHeaders(req)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("viewer status = %d body=%s", rec.Code, rec.Body.String())
	}
	var vi map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &vi); err != nil {
		t.Fatalf("decode viewer: %v", err)
	}
	if vi["file_id"] != fileID {
		t.Fatalf("viewer file_id = %v, want %s", vi["file_id"], fileID)
	}
	if vi["original_name"] != "cells.png" {
		t.Fatalf("viewer original_name = %v", vi["original_name"])
	}
	if vi["modality"] != "microscopy" {
		t.Fatalf("viewer modality not preserved from image service: %v", vi["modality"])
	}
	urls, ok := vi["service_urls"].(map[string]any)
	if !ok || !strings.Contains(urls["slice"].(string), fileID) {
		t.Fatalf("viewer service_urls not injected: %v", vi["service_urls"])
	}
	if !strings.Contains(gotPath, fileID) {
		t.Fatalf("image service viewerinfo path = %q, want resolved storage path with %q", gotPath, fileID)
	}
}

func TestV2UploadViewerFallsBackWhenImageServiceErrors(t *testing.T) {
	t.Parallel()

	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "boom", http.StatusInternalServerError) // force fallback
	}))
	defer imageSvc.Close()

	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:           mem,
		UploadRoot:      t.TempDir(),
		ImageServiceURL: imageSvc.URL,
	})
	fileID := uploadNamedFileForProxyTest(t, router, "plain.png", testPNGBytes(t, 8, 8))

	req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/viewer", nil)
	setProxyOwnerHeaders(req)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	// Legacy native viewer still answers (reader=go-image), so no regression.
	if rec.Code != http.StatusOK {
		t.Fatalf("viewer fallback status = %d body=%s", rec.Code, rec.Body.String())
	}
	var vi map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &vi); err != nil {
		t.Fatalf("decode viewer: %v", err)
	}
	if vi["file_id"] != fileID {
		t.Fatalf("fallback viewer file_id = %v", vi["file_id"])
	}
}

func TestSourceViewerAxesRequirePositiveIntegers(t *testing.T) {
	t.Parallel()

	valid := map[string]any{
		"axis_sizes": map[string]any{"T": float64(2), "C": 3, "Z": float64(8)},
	}
	if gotT, gotC, gotZ, ok := sourceViewerAxes(valid); !ok || gotT != 2 || gotC != 3 || gotZ != 8 {
		t.Fatalf("sourceViewerAxes(valid) = (%d, %d, %d, %t)", gotT, gotC, gotZ, ok)
	}

	for name, axes := range map[string]map[string]any{
		"fractional": {"T": 1.5, "C": 3, "Z": 8},
		"zero":       {"T": 1, "C": 0, "Z": 8},
		"missing":    {"T": 1, "C": 3},
		"string":     {"T": 1, "C": 3, "Z": "8"},
	} {
		t.Run(name, func(t *testing.T) {
			if _, _, _, ok := sourceViewerAxes(map[string]any{"axis_sizes": axes}); ok {
				t.Fatal("sourceViewerAxes accepted malformed source axes")
			}
		})
	}
}

func TestImageServiceRasterProxyRejectsUnsafeSuccessfulMediaType(t *testing.T) {
	t.Parallel()

	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/viewerinfo" {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"axis_sizes": map[string]any{"T": 1, "C": 1, "Z": 1},
			})
			return
		}
		if r.URL.Path != "/slice" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "text/html")
		_, _ = w.Write([]byte("<script>unsafe()</script>"))
	}))
	defer imageSvc.Close()

	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:           mem,
		UploadRoot:      t.TempDir(),
		ImageServiceURL: imageSvc.URL,
	})
	fileID := uploadNamedFileForProxyTest(t, router, "cells.czi", []byte("source"))
	req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/slice?axis=z&z=0", nil)
	setProxyOwnerHeaders(req)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusBadGateway {
		t.Fatalf("unsafe raster proxy status=%d body=%s, want 502", rec.Code, rec.Body.String())
	}
	if strings.Contains(rec.Body.String(), "unsafe()") {
		t.Fatalf("unsafe upstream body crossed proxy: %s", rec.Body.String())
	}
}

// TestV2AdminOverviewIncludesImageCacheStats verifies the operator overview surfaces
// the image response cache's hit/miss/saturation so cache effectiveness is observable.
func TestV2AdminOverviewIncludesImageCacheStats(t *testing.T) {
	t.Parallel()

	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/slice" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "image/png")
		_, _ = w.Write([]byte("\x89PNG\r\n\x1a\nSLICE"))
	}))
	defer imageSvc.Close()

	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:           mem,
		UploadRoot:      t.TempDir(),
		ImageServiceURL: imageSvc.URL,
	})
	fileID := uploadNamedFileForProxyTest(t, router, "stack.png", testPNGBytes(t, 4, 4))
	setAuthoritativeImageAxesForTest(t, mem, fileID, 1, 1, 3)

	for i := 0; i < 2; i++ { // same slice twice: a miss then a hit
		req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/slice?axis=z&z=2", nil)
		setProxyOwnerHeaders(req)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("slice %d status = %d body=%s", i, rec.Code, rec.Body.String())
		}
	}

	req := httptest.NewRequest(http.MethodGet, "/v2/admin/overview", nil)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("admin overview status = %d body=%s", rec.Code, rec.Body.String())
	}
	var payload struct {
		ImageCache adminImageCacheStats `json:"image_cache"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatalf("decode admin overview: %v", err)
	}
	ic := payload.ImageCache
	if !ic.Enabled || ic.MaxBytes <= 0 {
		t.Fatalf("image cache stats = %+v, want enabled with a byte budget", ic)
	}
	if ic.Hits < 1 || ic.Misses < 1 {
		t.Fatalf("image cache stats = %+v, want >=1 hit and >=1 miss after a repeated slice", ic)
	}
	if ic.HitRate <= 0 || ic.HitRate > 1 {
		t.Fatalf("image cache hit_rate = %v, want within (0,1]", ic.HitRate)
	}
}

// TestImageServiceProxyErrorMatrix locks in graceful degradation across the viewer
// serving path: for every upstream failure status, the control plane must preserve the
// status (so the frontend's retry/fallback/placeholder logic keys correctly) but replace
// the body with a clean JSON error — never leaking the internal storage path or a sidecar
// traceback. This is the format-coverage contract for corrupt / unsupported / undecodable
// / out-of-range inputs, which all surface as one of these upstream statuses.
func TestImageServiceProxyErrorMatrix(t *testing.T) {
	t.Parallel()

	const leak = "/var/lib/ultra/uploads/file_secret__scan.ome.tiff: libtiff: bad IFD; traceback ..."
	cases := []struct {
		name     string
		upstream int
	}{
		{"bad_request_out_of_range", http.StatusBadRequest},           // e.g. region/tile past the grid
		{"not_found", http.StatusNotFound},                            // missing plane/level
		{"unsupported_media", http.StatusUnsupportedMediaType},        // format the engine can't render
		{"unprocessable_undecodable", http.StatusUnprocessableEntity}, // the .czi -> 0x0 case
		{"engine_error", http.StatusInternalServerError},              // transient/persistent decode crash
		{"engine_unavailable", http.StatusServiceUnavailable},         // pool saturated / restarting
	}
	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/slice" {
					http.NotFound(w, r)
					return
				}
				http.Error(w, leak, tc.upstream)
			}))
			defer imageSvc.Close()

			mem := store.NewMemoryStore()
			router := NewRouter(ServerDeps{
				Version:         "test-version",
				Runs:            runcontrol.NewService(mem, eventbus.NewMemoryBus()),
				Store:           mem,
				UploadRoot:      t.TempDir(),
				ImageServiceURL: imageSvc.URL,
			})
			fileID := uploadNamedFileForProxyTest(t, router, "stack.png", testPNGBytes(t, 4, 4))

			req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/slice?axis=z&z=0", nil)
			setProxyOwnerHeaders(req)
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)

			if rec.Code != tc.upstream {
				t.Fatalf("status = %d, want upstream %d preserved", rec.Code, tc.upstream)
			}
			body := rec.Body.String()
			for _, secret := range []string{"libtiff", "/var/lib", "file_secret", "traceback"} {
				if strings.Contains(body, secret) {
					t.Fatalf("leaked upstream detail %q in client body: %s", secret, body)
				}
			}
			var e map[string]string
			if err := json.Unmarshal(rec.Body.Bytes(), &e); err != nil {
				t.Fatalf("error body not clean JSON: %q (%v)", body, err)
			}
			if strings.TrimSpace(e["error"]) == "" {
				t.Fatalf("clean error body missing error field: %v", e)
			}
		})
	}
}

// TestImageServiceProxyHidesUpstreamErrorBody verifies the viewer serving proxy does
// not forward a raw image-service error body to the client (it can carry the internal
// storage path or a sidecar traceback). The upstream status is preserved so the
// frontend's retry/fallback still works, but the body is a clean JSON error.
func TestImageServiceProxyHidesUpstreamErrorBody(t *testing.T) {
	t.Parallel()

	const leak = "/var/lib/ultra/uploads/file_secret__scan.ome.tiff: libtiff error: bad IFD offset"
	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/slice" {
			http.NotFound(w, r)
			return
		}
		http.Error(w, leak, http.StatusInternalServerError) // upstream 500 with a leaky body
	}))
	defer imageSvc.Close()

	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:           mem,
		UploadRoot:      t.TempDir(),
		ImageServiceURL: imageSvc.URL,
	})
	fileID := uploadNamedFileForProxyTest(t, router, "stack.png", testPNGBytes(t, 4, 4))

	req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/slice?axis=z&z=0", nil)
	setProxyOwnerHeaders(req)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusInternalServerError {
		t.Fatalf("status = %d body=%s, want upstream 500 preserved", rec.Code, rec.Body.String())
	}
	body := rec.Body.String()
	for _, secret := range []string{leak, "libtiff", "/var/lib", "file_secret"} {
		if strings.Contains(body, secret) {
			t.Fatalf("proxy leaked upstream error detail %q in body: %s", secret, body)
		}
	}
	var e map[string]string
	if err := json.Unmarshal(rec.Body.Bytes(), &e); err != nil {
		t.Fatalf("error body is not clean JSON: %q (%v)", body, err)
	}
	if strings.TrimSpace(e["error"]) == "" {
		t.Fatalf("clean error body missing error field: %v", e)
	}
}

// A browser cannot show a TIFF file. The image service draws the plane that the request names, else the one in the
// middle, which the viewer shows first.
func TestTheImageServiceDrawsThePictureOfATIFFFile(t *testing.T) {
	var asked url.Values
	service := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path := r.URL.Query().Get("path")
		if r.URL.Path == "/viewerinfo" {
			height, width := 1, 2
			switch {
			case strings.HasSuffix(path, "large.tif"):
				height, width = 20_000, 20_000
			case strings.HasSuffix(path, "empty.tif"):
				height = 0
			}
			writeJSON(w, http.StatusOK, derivativeViewerInfoForTest(2, 3, 5, height, width, 0))
			return
		}
		asked = r.URL.Query()
		asked.Del("path")
		if strings.HasSuffix(path, "busy.tif") {
			w.Header().Set("Retry-After", "3")
			http.Error(w, "busy", http.StatusServiceUnavailable)
			return
		}
		w.Header().Set("Content-Type", "image/png")
		if !strings.HasSuffix(path, "broken.tif") {
			_, _ = w.Write(testRGBPNGBytes(t, 2, 1, []color.RGBA{{R: 10, G: 20, B: 30, A: 255}, {R: 255, A: 255}}))
		}
	}))
	defer service.Close()
	control := newImagingTest(t, service.URL, "")
	upload := func(name string) string {
		return "/v2/uploads/" + uploadNamedFileForProxyTest(t, control.router, name, []byte("content"))
	}
	stack, large, empty := upload("stack.tif"), upload("large.tif"), upload("empty.tif")
	busy, broken := upload("busy.tif"), upload("broken.tif")

	plain, inverted := color.RGBA{R: 10, G: 20, B: 30, A: 255}, color.RGBA{R: 245, G: 235, B: 225, A: 255}
	for target, want := range map[string]struct {
		status     int
		asked      string
		retryAfter string
		first      color.Color
	}{
		stack + "/display?enhancement=d&negative=false":         {http.StatusOK, "z=2", "", plain},
		stack + "/display?negative=true":                        {http.StatusOK, "z=2", "", inverted},
		stack + "/preview?t=1&z=4&channels=2,0,1&negative=true": {http.StatusOK, "channels=2,0,1&t=1&z=4", "", inverted},
		large + "/preview":                                      {http.StatusRequestEntityTooLarge, "", "", nil},
		large + "/display?negative=true":                        {http.StatusRequestEntityTooLarge, "", "", nil},
		empty + "/preview":                                      {http.StatusUnprocessableEntity, "", "", nil},
		busy + "/preview":                                       {http.StatusServiceUnavailable, "z=2", "3", nil},
		busy + "/display?negative=true":                         {http.StatusServiceUnavailable, "z=2", "3", nil},
		broken + "/display?negative=true":                       {http.StatusBadGateway, "z=2", "", nil},
	} {
		asked = nil
		answer := getAsOwner(t, control.router, target, nil)
		got, _ := url.QueryUnescape(asked.Encode())
		if answer.Code != want.status || got != want.asked || answer.Header().Get("Retry-After") != want.retryAfter {
			t.Errorf("%s: status = %d, Retry-After = %q, the service was asked for %q",
				target, answer.Code, answer.Header().Get("Retry-After"), got)
		}
		if want.first == nil {
			continue
		}
		if picture, err := png.Decode(answer.Body); err != nil || color.RGBAModel.Convert(picture.At(0, 0)) != want.first {
			t.Errorf("%s: the picture does not begin with %v: %v", target, want.first, err)
		}
	}

	// Only the inverted picture is in memory here.
	release, err := previewInFlightBudget.admit(defaultPreviewInFlightBytes)
	if err != nil {
		t.Fatalf("a picture kept its memory: %v", err)
	}
	defer release()
	for target, want := range map[string]int{
		stack + "/preview?z=1": http.StatusOK, stack + "/preview?z=1&negative=true": http.StatusServiceUnavailable,
	} {
		if answer := getAsOwner(t, control.router, target, nil); answer.Code != want {
			t.Errorf("%s, while all memory is in use: status = %d, want %d: %s", target, answer.Code, want, answer.Body)
		}
	}
}

func TestTheImageServiceCountsTheColorsOfATIFFFile(t *testing.T) {
	t.Parallel()

	var asked url.Values
	service := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/viewerinfo" {
			info := derivativeViewerInfoForTest(1, 3, 1, 1, 2, 0)
			info["viewer"] = map[string]any{"render_policy": "display"}
			writeJSON(w, http.StatusOK, info)
			return
		}
		asked = r.URL.Query()
		channels := make([]any, 3)
		for index := range channels {
			channels[index] = map[string]any{
				"index": index, "sample_count": 2, "counts": []any{2, 0, 0, 0, 0, 0, 0, 0},
				"edges": []any{0, 32, 64, 96, 128, 160, 192, 224, 256}, "min": index, "max": 10 + index,
			}
		}
		writeJSON(w, http.StatusOK, map[string]any{"bins": 8, "dtype": "uint8", "scope": "display", "t": 0, "channels": channels})
	}))
	defer service.Close()
	control := newImagingTest(t, service.URL, "")
	var photo bytes.Buffer
	if err := tiff.Encode(&photo, image.NewNRGBA(image.Rect(0, 0, 2, 1)), nil); err != nil {
		t.Fatal(err)
	}
	fileID := uploadNamedFileForProxyTest(t, control.router, "photo.tif", photo.Bytes())

	answer := getAsOwner(t, control.router, "/v2/uploads/"+fileID+"/histogram?bins=8", nil)

	var histogram uploadHistogramResponse
	if err := json.Unmarshal(answer.Body.Bytes(), &histogram); err != nil || answer.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s: %v", answer.Code, answer.Body, err)
	}
	if asked.Get("channels") != "0,1,2" || !slices.Equal(histogram.Channels, []int{0, 1, 2}) {
		t.Errorf("the service was asked for %v, the histogram has the channels %v", asked, histogram.Channels)
	}
}

func TestV2UploadViewerSliceStackDoesNotMergeDerivedTileScheme(t *testing.T) {
	t.Parallel()

	// A z-stack derives to an OME-BigTIFF whose -tile reader is broken; its
	// viewer-info must keep volume_mode=slice_stack (3D via /atlas, 2D via /slice)
	// and NOT adopt the derived pyramid's tile_scheme (which would route the
	// viewer to the failing deferred-multiscale tile path).
	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/viewerinfo" {
			http.NotFound(w, r)
			return
		}
		if strings.Contains(r.URL.Query().Get("path"), "__pyramid.tif") {
			// The derived OME-BigTIFF is pyramidal, so it DOES report a tile_scheme.
			_ = json.NewEncoder(w).Encode(map[string]any{
				"viewer":      map[string]any{"tile_scheme": map[string]any{"tile_size": 512, "levels": []any{}}},
				"tile_scheme": map[string]any{"tile_size": 512, "levels": []any{}},
			})
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"kind": "image", "modality": "microscopy", "backend_mode": "direct",
			"axis_sizes": map[string]any{"T": 1, "C": 7, "Z": 80, "Y": 624, "X": 924},
			"is_volume":  true, "tile_scheme": nil,
			"viewer": map[string]any{
				"volume_mode":   "slice_stack",
				"delivery_mode": "direct",
				"atlas_scheme":  map[string]any{"slice_count": 80, "columns": 9, "rows": 9},
			},
		})
	}))
	defer imageSvc.Close()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:           mem,
		UploadRoot:      uploadRoot,
		ImageServiceURL: imageSvc.URL,
	})
	fileID := uploadNamedFileForProxyTest(t, router, "zstack.ome.tiff", testPNGBytes(t, 4, 4))

	derivedDir := filepath.Join(uploadRoot, "derived")
	if err := os.MkdirAll(derivedDir, 0o755); err != nil {
		t.Fatalf("mkdir derived: %v", err)
	}
	if err := os.WriteFile(filepath.Join(derivedDir, derivedPyramidName(fileID)), []byte("OME-BIGTIFF"), 0o644); err != nil {
		t.Fatalf("write pyramid: %v", err)
	}

	req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/viewer", nil)
	setProxyOwnerHeaders(req)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("viewer status = %d body=%s", rec.Code, rec.Body.String())
	}
	var vi map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &vi); err != nil {
		t.Fatalf("decode viewer: %v", err)
	}
	if vi["tile_scheme"] != nil {
		t.Fatalf("slice_stack viewer adopted a tile_scheme from the derived pyramid: %v", vi["tile_scheme"])
	}
	viewer, _ := vi["viewer"].(map[string]any)
	if viewer["volume_mode"] != "slice_stack" {
		t.Fatalf("volume_mode = %v, want slice_stack (must stay atlas/slice based)", viewer["volume_mode"])
	}
	if viewer["tile_scheme"] != nil {
		t.Fatalf("viewer.tile_scheme leaked from derived pyramid: %v", viewer["tile_scheme"])
	}
	if viewer["atlas_scheme"] == nil {
		t.Fatalf("viewer.atlas_scheme dropped; 3D volume source needs it")
	}
}
