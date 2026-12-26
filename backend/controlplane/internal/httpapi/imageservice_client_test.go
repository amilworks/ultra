package httpapi

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"log"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/imagingtest"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/getkin/kin-openapi/openapi3"
	"github.com/go-chi/chi/v5"
	"github.com/go-chi/chi/v5/middleware"
)

// imagingTest is a control plane in front of the two services that draw images.
type imagingTest struct {
	router http.Handler
	store  *store.MemoryStore
	root   string
	jobs   *recordingImageJobPublisher
}

func newImagingTest(t *testing.T, imageServiceURL, ngffServiceURL string) imagingTest {
	t.Helper()
	test := imagingTest{store: store.NewMemoryStore(), root: t.TempDir(), jobs: &recordingImageJobPublisher{}}
	test.router = describedAnswers(t, NewRouter(ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(test.store, eventbus.NewMemoryBus()),
		Store:           test.store,
		UploadRoot:      test.root,
		ImageServiceURL: imageServiceURL,
		NgffServiceURL:  ngffServiceURL,
		ImageJobs:       test.jobs,
	}))
	return test
}

// apiDescription reads api/openapi.yaml once for all tests, which only read it.
var apiDescription = sync.OnceValues(func() (*openapi3.T, error) {
	return openapi3.NewLoader().LoadFromFile("../../api/openapi.yaml")
})

// describedAnswers fails a test when a status is missing from the API description. Any address may answer 500.
func describedAnswers(t *testing.T, router http.Handler) http.Handler {
	t.Helper()
	description, err := apiDescription()
	if err != nil {
		t.Fatal(err)
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		route, answer := chi.NewRouteContext(), middleware.NewWrapResponseWriter(w, r.ProtoMajor)
		router.ServeHTTP(answer, r.WithContext(context.WithValue(r.Context(), chi.RouteCtxKey, route)))
		if answer.Status() == http.StatusInternalServerError {
			return
		}
		address := description.Paths.Find(route.RoutePattern())
		if address == nil || address.GetOperation(r.Method) == nil {
			t.Errorf("%s %s is not described", r.Method, route.RoutePattern())
		} else if address.GetOperation(r.Method).Responses.Status(answer.Status()) == nil {
			t.Errorf("%s %s answers %d, which is not described", r.Method, route.RoutePattern(), answer.Status())
		}
	})
}

// testLog collects what is logged while a test runs. The logger belongs to the whole process, so such a test cannot
// run in parallel with others.
type testLog struct {
	mu    sync.Mutex
	lines bytes.Buffer
}

func captureLog(t *testing.T) *testLog {
	logger, output, flags := slog.Default(), log.Writer(), log.Flags()
	t.Cleanup(func() {
		slog.SetDefault(logger)
		log.SetOutput(output)
		log.SetFlags(flags)
	})
	captured := &testLog{}
	slog.SetDefault(slog.New(slog.NewJSONHandler(captured, nil)))
	return captured
}

func (captured *testLog) Write(line []byte) (int, error) {
	captured.mu.Lock()
	defer captured.mu.Unlock()
	return captured.lines.Write(line)
}

func (captured *testLog) take() string {
	captured.mu.Lock()
	defer captured.mu.Unlock()
	defer captured.lines.Reset()
	return captured.lines.String()
}

// The control plane reads some files itself. Where a file is on the server is for the log as well.
func TestAFileThatCannotBeReadIsNamedInTheLogOnly(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root reads every file")
	}
	logged := captureLog(t)
	control := newImagingTest(t, "", "")
	volume := testNifti1Int16Bytes(t, 2, 2, 2, make([]int16, 8))
	_, matrix := imagingtest.WriteCifti(t, "matrix.dtseries.nii", 4, 30, func(row, col int) float32 { return float32(row) })
	for name, file := range map[string]struct {
		content []byte
		routes  []string
	}{
		"brain.nii":           {volume, []string{"/viewer", "/slice?axis=z&z=0", "/preview", "/display", "/scalar-volume", "/histogram"}},
		"matrix.dtseries.nii": {matrix, []string{"/viewer"}},
		"photo.png":           {testPNGBytes(t, 4, 4), []string{"/display?negative=true", "/histogram"}},
	} {
		fileID := uploadNamedFileForProxyTest(t, control.router, name, file.content)
		path := uploadedSourcePathForTest(t, control.root, fileID)
		if err := os.Chmod(path, 0); err != nil {
			t.Fatal(err)
		}
		for _, route := range file.routes {
			logged.take()
			answer := getAsOwner(t, control.router, "/v2/uploads/"+fileID+route, nil)
			if answer.Code != http.StatusInternalServerError || answer.Body.String() != "{\"error\":\"internal error\"}\n" {
				t.Errorf("%s%s: status = %d, body = %s", name, route, answer.Code, answer.Body)
			}
			if lines := logged.take(); !strings.Contains(lines, path) {
				t.Errorf("%s%s: the log does not say which file: %s", name, route, lines)
			}
		}
	}
}

// departedBrowser takes nothing of an answer.
type departedBrowser struct{ header http.Header }

func (browser departedBrowser) Header() http.Header { return browser.header }
func (browser departedBrowser) WriteHeader(int)     {}
func (browser departedBrowser) Write([]byte) (int, error) {
	return 0, errors.New("the browser has gone")
}

func TestAPictureIsNotRefusedWhenTheBrowserHasGone(t *testing.T) {
	control := newImagingTest(t, "", "")
	volume := uploadNamedFileForProxyTest(t, control.router, "volume.nii", testNifti1Uint16Bytes(t, 2, 2, 1, []uint16{1, 2, 3, 4}))
	photo := uploadNamedFileForProxyTest(t, control.router, "photo.png", testPNGBytes(t, 4, 3))
	logged := captureLog(t)
	for _, target := range []string{volume + "/slice?axis=z&z=0", volume + "/preview", photo + "/preview?negative=true"} {
		target = "/v2/uploads/" + target
		if answer := getAsOwner(t, control.router, target, nil); answer.Code != http.StatusOK {
			t.Fatalf("%s: status = %d, body = %s", target, answer.Code, answer.Body)
		}
		request := httptest.NewRequest(http.MethodGet, target, nil)
		setProxyOwnerHeaders(request)
		control.router.ServeHTTP(departedBrowser{header: http.Header{}}, request)
		if text := logged.take(); text != "" {
			t.Errorf("%s: %s", target, text)
		}
	}
}

func TestAStoppedServiceIsDescribedInTheLogOnly(t *testing.T) {
	logged := captureLog(t)
	stopped := httptest.NewServer(http.NotFoundHandler())
	stopped.Close()
	address := stopped.Listener.Addr().String()
	control := newImagingTest(t, stopped.URL, stopped.URL)
	control.jobs.err = errors.New("no answer from " + address)
	upload := func(name string) string {
		return uploadNamedFileForProxyTest(t, control.router, name, []byte("content"))
	}
	stack, video, cells, zarr, hdf5 := upload("stack.ome.tif"), upload("clip.mp4"), upload("cells.nd2"), upload("scan.ome.zarr"), upload("grains.h5")
	setAuthoritativeImageAxesForTest(t, control.store, cells, 3, 3, 3)

	const (
		image     = "image service is not reachable"
		omeZarr   = "OME-Zarr service is not reachable"
		axes      = "authoritative source image metadata is unavailable"
		thumbnail = "thumbnail rendering is temporarily unavailable"
	)
	requests := []struct{ method, target, reason string }{
		{"GET", "uploads/" + stack + "/slice?z=0", image},
		{"GET", "uploads/" + stack + "/preview", axes},
		{"GET", "uploads/" + stack + "/display?negative=true", axes},
		{"GET", "uploads/" + stack + "/slice?scalar_render_mode=mask&scalar_threshold_value=1&scalar_threshold_foreground=above", axes},
		{"GET", "uploads/" + stack + "/tiles/z/0/0/0", image},
		{"GET", "uploads/" + stack + "/atlas", image},
		{"GET", "uploads/" + stack + "/scalar-volume", axes},
		{"GET", "uploads/" + stack + "/histogram", axes},
		{"GET", "uploads/" + stack + "/histogram?scope=volume", axes},
		{"POST", "uploads/" + stack + "/video-exports", axes},
		{"POST", "uploads/" + cells + "/video-exports", "failed to enqueue video export"},
		{"GET", "resources/" + video + "/thumbnail", thumbnail},
		{"GET", "uploads/" + zarr + "/viewer", omeZarr},
		{"GET", "uploads/" + zarr + "/slice?z=0", omeZarr},
		{"GET", "uploads/" + zarr + "/tiles/z/0/0/0", omeZarr},
		{"GET", "uploads/" + zarr + "/display", omeZarr},
		{"POST", "uploads/" + zarr + "/video-exports", axes},
		{"GET", "resources/" + zarr + "/thumbnail", thumbnail},
	}
	for route := range hdf5ProxyRoutes {
		requests = append(requests, struct{ method, target, reason string }{"GET", "uploads/" + hdf5 + route + "?dataset_path=/data", image})
	}
	for _, test := range requests {
		request := httptest.NewRequest(test.method, "/v2/"+test.target, bytes.NewReader(videoExportRequestBody("z_sweep", "preview")))
		request.Header.Set("Content-Type", "application/json")
		setProxyOwnerHeaders(request)
		answer := httptest.NewRecorder()
		logged.take()
		control.router.ServeHTTP(answer, request)
		if want := fmt.Sprintf("{\"error\":%q}\n", test.reason); answer.Code < 502 || answer.Body.String() != want {
			t.Errorf("%s %s: status = %d, body = %s, want %s", test.method, test.target, answer.Code, answer.Body, want)
		}
		if lines := logged.take(); !strings.Contains(lines, address) {
			t.Errorf("%s %s: the log does not say what failed: %s", test.method, test.target, lines)
		}
	}
}

func TestScalarVolumeTellsWhenTheImageServiceIsBusy(t *testing.T) {
	t.Parallel()
	imageService := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/viewerinfo" {
			writeJSON(w, http.StatusOK, derivativeViewerInfoForTest(1, 1, 8, 32, 32, 0))
			return
		}
		w.Header().Set("Retry-After", "3")
		http.Error(w, "the residency budget is used up", http.StatusServiceUnavailable)
	}))
	defer imageService.Close()
	control := newImagingTest(t, imageService.URL, "")
	fileID := uploadNamedFileForProxyTest(t, control.router, "stack.ome.tif", []byte("stack"))

	answer := getAsOwner(t, control.router, "/v2/uploads/"+fileID+"/scalar-volume", nil)

	if answer.Code != http.StatusServiceUnavailable || answer.Header().Get("Retry-After") != "3" {
		t.Fatalf("status = %d, Retry-After = %q, body = %s", answer.Code, answer.Header().Get("Retry-After"), answer.Body)
	}
	if strings.Contains(answer.Body.String(), "NIfTI") {
		t.Fatalf("the answer speaks of another format: %s", answer.Body)
	}
}

func TestImageServiceAnswersKeepTheirLimits(t *testing.T) {
	t.Parallel()
	small := imageServiceLimits{maxBytes: 8}
	for name, test := range map[string]struct {
		limits  imageServiceLimits
		headers map[string]string
		body    string
		want    string
	}{
		"another kind":              {pictureLimits, map[string]string{"Content-Type": "text/html"}, "page", "image service sent another kind of answer"},
		"no kind":                   {jsonLimits, map[string]string{"Content-Type": ""}, "{}", "image service sent another kind of answer"},
		"a volume as a picture":     {volumeLimits, map[string]string{"Content-Type": "image/png"}, "voxels", "image service sent another kind of answer"},
		"a volume without a length": {volumeLimits, map[string]string{"Content-Type": "application/octet-stream"}, "voxels", "image service did not say how large the volume is"},
		"a volume above the budget": {volumeLimits, map[string]string{"Content-Type": "application/octet-stream", "Content-Length": "1099511627776"}, "", errImageTooLarge.Error()},
		"announced too large":       {small, map[string]string{"Content-Length": "9"}, "123456789", "image service sent too much"},
		"grows too large":           {small, nil, "123456789", "image service sent too much"},
		"breaks off":                {small, map[string]string{"Content-Length": "8"}, "1234", "image service stopped answering"},
		"just fits":                 {small, map[string]string{"Content-Length": "8"}, "12345678", ""},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			service := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				for key, value := range test.headers {
					w.Header().Set(key, value)
				}
				w.WriteHeader(http.StatusOK)
				w.(http.Flusher).Flush()
				_, _ = io.WriteString(w, test.body)
			}))
			defer service.Close()
			answer, err := ServerDeps{ImageServiceURL: service.URL}.imageService().get(context.Background(), "/any", url.Values{}, test.limits)
			if err == nil {
				defer answer.Close()
				_, err = io.ReadAll(answer)
			}
			if fmt.Sprint(err) != test.want && !(err == nil && test.want == "") {
				t.Fatalf("error = %v, want %q", err, test.want)
			}
		})
	}
}

func TestHdf5AnswersKeepTheirKind(t *testing.T) {
	t.Parallel()
	service := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/html")
		_, _ = io.WriteString(w, "a page")
	}))
	defer service.Close()
	router := newHdf5ProxyRouter(t, service.URL)
	fileID := uploadHdf5ForProxyTest(t, router)
	for route := range hdf5ProxyRoutes {
		answer := getAsOwner(t, router, "/v2/uploads/"+fileID+route+"?dataset_path=/data", nil)
		if answer.Code != http.StatusBadGateway || strings.Contains(answer.Body.String(), "a page") {
			t.Errorf("%s: status = %d, body = %s", route, answer.Code, answer.Body)
		}
	}
}

// The status is out before a volume is complete, so only the connection can tell that something is missing.
func TestACutOffVolumeBreaksTheConnection(t *testing.T) {
	t.Parallel()
	service := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/viewerinfo" {
			writeJSON(w, http.StatusOK, derivativeViewerInfoForTest(1, 1, 8, 32, 32, 0))
			return
		}
		w.Header().Set("Content-Type", "application/octet-stream")
		w.Header().Set("Content-Length", fmt.Sprint(defaultScalarVolumeInFlightBytes*3/4))
		_, _ = io.WriteString(w, "voxels")
	}))
	defer service.Close()
	control := newImagingTest(t, service.URL, "")
	stack := uploadNamedFileForProxyTest(t, control.router, "stack.ome.tif", []byte("stack"))
	grains := uploadHdf5ForProxyTest(t, control.router)
	front := httptest.NewServer(control.router)
	defer front.Close()

	// Only one volume of this size fits into the budget, so each has to give its bytes back.
	for _, target := range []string{
		stack + "/scalar-volume", grains + "/hdf5/preview/scalar-volume?dataset_path=/data", stack + "/scalar-volume",
	} {
		request, err := http.NewRequest(http.MethodGet, front.URL+"/v2/uploads/"+target, nil)
		if err != nil {
			t.Fatal(err)
		}
		setProxyOwnerHeaders(request)
		var body []byte
		response, err := http.DefaultClient.Do(request)
		if err == nil {
			body, err = io.ReadAll(response.Body)
			_ = response.Body.Close()
		}
		if err == nil {
			t.Fatalf("%s: status = %d, body = %q; want an answer that breaks off", target, response.StatusCode, body)
		}
	}
}

func TestACutOffTileIsNotKept(t *testing.T) {
	t.Parallel()
	cutOff := true
	service := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "image/png")
		if cutOff {
			w.Header().Set("Content-Length", "100")
		}
		_, _ = io.WriteString(w, "tile")
	}))
	defer service.Close()
	control := newImagingTest(t, service.URL, "")
	tile := "/v2/uploads/" + uploadNamedFileForProxyTest(t, control.router, "stack.ome.tif", []byte("stack")) + "/tiles/z/0/0/0"

	if answer := getAsOwner(t, control.router, tile, nil); answer.Code != http.StatusBadGateway {
		t.Fatalf("cut off: status = %d, body = %s", answer.Code, answer.Body)
	}
	cutOff = false
	for _, from := range []string{"miss", "hit"} {
		answer := getAsOwner(t, control.router, tile, nil)
		if answer.Code != http.StatusOK || answer.Body.String() != "tile" || answer.Header().Get("X-Ultra-Cache") != from {
			t.Fatalf("status = %d, cache = %q, body = %s; want a complete tile as a %s", answer.Code, answer.Header().Get("X-Ultra-Cache"), answer.Body, from)
		}
	}
}

func TestAServiceThatDoesNotAnswerIsNotAskedForTheOriginal(t *testing.T) {
	t.Parallel()
	info := derivativeViewerInfoForTest(1, 1, 1, 8, 16, 512)
	var asked []string
	service := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/viewerinfo" {
			writeJSON(w, http.StatusOK, info)
			return
		}
		asked = append(asked, r.URL.Query().Get("path"))
		panic(http.ErrAbortHandler)
	}))
	defer service.Close()
	control := newImagingTest(t, service.URL, "")
	fileID := uploadNamedFileForProxyTest(t, control.router, "stack.ome.tif", []byte("stack"))
	source := uploadedSourcePathForTest(t, control.root, fileID)
	semantics, _ := viewerDerivativeSemantics(info)
	derived := writeStrictDerivativeForTest(t, control.root, source, uploadedResourceRecordForTest(t, control.store, fileID),
		info, derivativeCapabilitiesForViewer(info, semantics), []byte("derived"))

	answer := getAsOwner(t, control.router, "/v2/uploads/"+fileID+"/slice?z=0", nil)

	if answer.Code != http.StatusBadGateway || !slices.Contains(asked, derived) || slices.Contains(asked, source) {
		t.Fatalf("status = %d, asked for %v; want 502 after the derived file only", answer.Code, asked)
	}
}
