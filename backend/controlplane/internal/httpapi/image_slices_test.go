package httpapi

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestV2UploadSliceProxiesImageServiceWithZ(t *testing.T) {
	t.Parallel()

	wantPNG := []byte("\x89PNG\r\n\x1a\nZPLANE")
	var gotZ, gotPath string
	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/slice" {
			http.NotFound(w, r)
			return
		}
		gotZ = r.URL.Query().Get("z")
		gotPath = r.URL.Query().Get("path")
		w.Header().Set("Content-Type", "image/png")
		_, _ = w.Write(wantPNG)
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
	setAuthoritativeImageAxesForTest(t, mem, fileID, 1, 1, 8)

	req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/slice?axis=z&z=7", nil)
	setProxyOwnerHeaders(req)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("slice status = %d body=%s", rec.Code, rec.Body.String())
	}
	if !bytes.Equal(rec.Body.Bytes(), wantPNG) {
		t.Fatalf("slice body not proxied from image service")
	}
	if gotZ != "7" {
		t.Fatalf("slice z = %q, want 7", gotZ)
	}
	if !strings.Contains(gotPath, fileID) {
		t.Fatalf("slice path = %q, want resolved storage path with %q", gotPath, fileID)
	}
}

func TestV2UploadScientificSliceFailsClosedWhenImageServiceUnreachable(t *testing.T) {
	t.Parallel()

	// A configured-but-unreachable image service (server created, then closed).
	down := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	downURL := down.URL
	down.Close()

	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:           mem,
		UploadRoot:      t.TempDir(),
		ImageServiceURL: downURL,
	})
	fileID := uploadNamedFileForProxyTest(t, router, "plane.png", testPNGBytes(t, 8, 8))

	req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/slice?axis=z&z=0", nil)
	setProxyOwnerHeaders(req)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadGateway {
		t.Fatalf("scientific slice status = %d, want 502 without legacy display fallback", rec.Code)
	}
}

func TestV2MaskSliceUsesOriginalSourceAndCanonicalThreshold(t *testing.T) {
	t.Parallel()

	var gotPath, gotMode, gotThreshold, gotChannels, gotTime string
	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/viewerinfo":
			_ = json.NewEncoder(w).Encode(testScalarMaskViewerInfo(2, 3, 4, "uint16"))
			return
		case "/slice":
		default:
			http.NotFound(w, r)
			return
		}
		gotPath = r.URL.Query().Get("path")
		gotMode = r.URL.Query().Get("scalar_render_mode")
		gotThreshold = r.URL.Query().Get("scalar_threshold_value")
		gotChannels = r.URL.Query().Get("channels")
		gotTime = r.URL.Query().Get("t")
		w.Header().Set("Content-Type", "image/png")
		_, _ = w.Write(testPNGBytes(t, 2, 2))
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
	fileID := uploadNamedFileForProxyTest(t, router, "mask.tif", testPNGBytes(t, 4, 4))
	setAuthoritativeImageAxesForTest(t, mem, fileID, 2, 3, 4)
	if err := os.MkdirAll(filepath.Join(uploadRoot, "derived"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(
		filepath.Join(uploadRoot, "derived", derivedPyramidName(fileID)),
		[]byte("display derivative"),
		0o644,
	); err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(
		http.MethodGet,
		"/v2/uploads/"+fileID+"/slice?z=1&channels=2&t=1&scalar_render_mode=mask&scalar_threshold_value=120.9&scalar_threshold_foreground=above",
		nil,
	)
	setProxyOwnerHeaders(req)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("mask slice status = %d body=%s", rec.Code, rec.Body.String())
	}
	if strings.Contains(gotPath, "__pyramid") || gotMode != "mask" || gotThreshold != "120" ||
		gotChannels != "2" || gotTime != "1" {
		t.Fatalf("mask slice path=%q mode=%q threshold=%q channels=%q t=%q", gotPath, gotMode, gotThreshold, gotChannels, gotTime)
	}

	gotMode, gotThreshold = "unreached", "unreached"
	intensityReq := httptest.NewRequest(
		http.MethodGet,
		"/v2/uploads/"+fileID+"/slice?z=1&channels=0&scalar_render_mode=intensity",
		nil,
	)
	setProxyOwnerHeaders(intensityReq)
	intensityRec := httptest.NewRecorder()
	router.ServeHTTP(intensityRec, intensityReq)
	if intensityRec.Code != http.StatusOK || gotMode != "" || gotThreshold != "" {
		t.Fatalf(
			"intensity slice status=%d forwarded_mode=%q forwarded_threshold=%q body=%s",
			intensityRec.Code,
			gotMode,
			gotThreshold,
			intensityRec.Body.String(),
		)
	}
}

func TestParseMaskSliceRequestRejectsNonCanonicalOrAmbiguousSelectors(t *testing.T) {
	t.Parallel()

	valid := httptest.NewRequest(
		http.MethodGet,
		"/slice?scalar_render_mode=mask&scalar_threshold_value=120.5&scalar_threshold_foreground=above",
		nil,
	)
	parsed, err := parseMaskSliceRequest(valid)
	if err != nil || !parsed.enabled || parsed.threshold != 120.5 {
		t.Fatalf("valid mask selectors parsed as (%+v, %v)", parsed, err)
	}
	intensity := httptest.NewRequest(
		http.MethodGet,
		"/slice?scalar_render_mode=intensity",
		nil,
	)
	if parsed, err := parseMaskSliceRequest(intensity); err != nil || parsed.enabled {
		t.Fatalf("canonical intensity selector parsed as (%+v, %v)", parsed, err)
	}

	for name, rawQuery := range map[string]string{
		"uppercase mode":         "scalar_render_mode=Mask&scalar_threshold_value=1&scalar_threshold_foreground=above",
		"unknown mode":           "scalar_render_mode=auto",
		"intensity with mask":    "scalar_render_mode=intensity&scalar_threshold_value=1",
		"repeated mode":          "scalar_render_mode=mask&scalar_render_mode=mask&scalar_threshold_value=1&scalar_threshold_foreground=above",
		"missing threshold":      "scalar_render_mode=mask&scalar_threshold_foreground=above",
		"missing foreground":     "scalar_render_mode=mask&scalar_threshold_value=1",
		"nonfinite threshold":    "scalar_render_mode=mask&scalar_threshold_value=NaN&scalar_threshold_foreground=above",
		"unknown foreground":     "scalar_render_mode=mask&scalar_threshold_value=1&scalar_threshold_foreground=below",
		"threshold without mode": "scalar_threshold_value=1&scalar_threshold_foreground=above",
		"mixed channel aliases":  "scalar_render_mode=mask&scalar_threshold_value=1&scalar_threshold_foreground=above&channel=0&channels=0",
		"comma channels":         "scalar_render_mode=mask&scalar_threshold_value=1&scalar_threshold_foreground=above&channels=0%2C1",
		"negative channel":       "scalar_render_mode=mask&scalar_threshold_value=1&scalar_threshold_foreground=above&channels=-1",
		"repeated time":          "scalar_render_mode=mask&scalar_threshold_value=1&scalar_threshold_foreground=above&t=0&t=0",
	} {
		t.Run(name, func(t *testing.T) {
			request := httptest.NewRequest(http.MethodGet, "/slice?"+rawQuery, nil)
			if _, err := parseMaskSliceRequest(request); err == nil {
				t.Fatalf("accepted query %q", rawQuery)
			}
		})
	}
}

func TestMaskSliceFailsClosedWithoutSidecarOrForNifti(t *testing.T) {
	t.Parallel()

	maskPath := "/v2/uploads/missing/slice?scalar_render_mode=mask&scalar_threshold_value=1&scalar_threshold_foreground=above"
	unconfigured := NewRouter(ServerDeps{Store: store.NewMemoryStore(), UploadRoot: t.TempDir()})
	req := httptest.NewRequest(http.MethodGet, maskPath, nil)
	rec := httptest.NewRecorder()
	unconfigured.ServeHTTP(rec, req)
	if rec.Code != http.StatusNotFound {
		t.Fatalf("unconfigured mask status = %d body=%s", rec.Code, rec.Body.String())
	}

	serviceRequests := 0
	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		serviceRequests++
		http.Error(w, "must not proxy NIfTI mask", http.StatusInternalServerError)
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
	fileID := uploadNamedFileForProxyTest(t, router, "volume.nii", []byte("nifti"))
	req = httptest.NewRequest(
		http.MethodGet,
		"/v2/uploads/"+fileID+"/slice?scalar_render_mode=mask&scalar_threshold_value=1&scalar_threshold_foreground=above",
		nil,
	)
	setProxyOwnerHeaders(req)
	rec = httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnprocessableEntity || serviceRequests != 0 {
		t.Fatalf("NIfTI mask status=%d sidecar_requests=%d body=%s", rec.Code, serviceRequests, rec.Body.String())
	}
}
