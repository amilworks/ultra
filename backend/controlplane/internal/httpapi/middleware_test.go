package httpapi

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"net/url"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/go-chi/chi/v5"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/imagingtest"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestRecoverPanicsReturnsCleanJSON500(t *testing.T) {
	h := recoverPanics(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		panic("boom: simulated nil pointer dereference")
	}))
	rec := httptest.NewRecorder()
	// Must not propagate the panic out of ServeHTTP.
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v2/uploads/x/viewer", nil))

	if rec.Code != http.StatusInternalServerError {
		t.Fatalf("status = %d, want 500", rec.Code)
	}
	body := rec.Body.String()
	if !strings.Contains(body, `"error"`) || !strings.Contains(body, "internal error") {
		t.Fatalf("body = %q, want clean JSON error", body)
	}
	// The client must never see the panic value or a stack trace.
	if strings.Contains(body, "boom") || strings.Contains(body, "goroutine") {
		t.Fatalf("body leaked panic/stack detail: %q", body)
	}
	if ct := rec.Header().Get("Content-Type"); ct != "application/json" {
		t.Fatalf("content-type = %q, want application/json", ct)
	}
}

func TestRecoverPanicsHappyPathUnchanged(t *testing.T) {
	h := recoverPanics(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusTeapot)
		_, _ = w.Write([]byte("ok"))
	}))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/", nil))

	if rec.Code != http.StatusTeapot || rec.Body.String() != "ok" {
		t.Fatalf("happy path altered: code=%d body=%q", rec.Code, rec.Body.String())
	}
}

func TestRecoverPanicsRepanicsAbortHandler(t *testing.T) {
	// http.ErrAbortHandler is the sentinel net/http uses to abort a response
	// silently (streaming/flush paths). The recoverer must NOT swallow it.
	h := recoverPanics(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		panic(http.ErrAbortHandler)
	}))
	defer func() {
		if got := recover(); got != http.ErrAbortHandler {
			t.Fatalf("recover = %v, want ErrAbortHandler re-panicked", got)
		}
	}()
	h.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodGet, "/", nil))
	t.Fatal("expected ErrAbortHandler to propagate")
}

// A failed request leaves one line that says which route failed and why. The client does not
// read the cause: it can name hosts, paths and queries.
func TestGuardResponseWriterLogsFailedRequestsWithTheirCause(t *testing.T) {
	var logged bytes.Buffer
	previous := slog.Default()
	slog.SetDefault(slog.New(slog.NewJSONHandler(&logged, nil)))
	t.Cleanup(func() { slog.SetDefault(previous) })

	cause := errors.New("dial tcp 10.0.0.5:5432: connection refused")
	router := chi.NewRouter()
	router.Use(guardResponseWriter)
	router.Get("/things/{id}/{status}", func(w http.ResponseWriter, r *http.Request) {
		status := map[string]int{"broken": 500, "gateway": 502, "busy": 503, "missing": 404, "fine": 200}
		writeError(w, status[chi.URLParam(r, "status")], cause)
	})
	ask := func(path string, ctx context.Context) (int, string, []map[string]any) {
		logged.Reset()
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, path, nil).WithContext(ctx))
		var lines []map[string]any
		for _, line := range strings.Split(strings.TrimSpace(logged.String()), "\n") {
			entry := map[string]any{}
			if json.Unmarshal([]byte(line), &entry) == nil {
				lines = append(lines, entry)
			}
		}
		return rec.Code, rec.Body.String(), lines
	}

	status, body, lines := ask("/things/7/broken", t.Context())
	if status != http.StatusInternalServerError || body != `{"error":"internal error"}`+"\n" {
		t.Errorf("client reads %d %q", status, body)
	}
	if len(lines) != 1 || lines[0]["level"] != "ERROR" || lines[0]["error"] != cause.Error() ||
		lines[0]["route"] != "/things/{id}/{status}" || lines[0]["method"] != http.MethodGet || lines[0]["status"] != 500.0 {
		t.Errorf("logged %v", lines)
	}
	for path, level := range map[string]string{"gateway": "ERROR", "busy": "WARN"} {
		if _, _, lines := ask("/things/7/"+path, t.Context()); len(lines) != 1 || lines[0]["level"] != level {
			t.Errorf("%s: logged %v, want one line at level %s", path, lines, level)
		}
	}
	for _, path := range []string{"missing", "fine"} {
		if _, _, lines := ask("/things/7/"+path, t.Context()); len(lines) != 0 {
			t.Errorf("%s: logged %v", path, lines)
		}
	}
	gone, leave := context.WithCancel(t.Context())
	leave()
	if _, _, lines := ask("/things/7/broken", gone); len(lines) != 0 {
		t.Errorf("a client that left: logged %v", lines)
	}
}

// The admin screen encodes the account in the address, which turns the colon into %3A.
func TestPathParametersAreDecodedOnce(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{Runs: runcontrol.NewService(mem, eventbus.NewMemoryBus()), Store: mem})
	for _, id := range []string{"bisque:ada", "bisque:ada@example.org", "50%25", "bisque:50%25"} {
		if _, err := mem.CreateUser(t.Context(), domain.CreateUserInput{UserID: id, Status: "pending"}); err != nil {
			t.Fatal(err)
		}
		account := "/v2/admin/users/" + url.QueryEscape(id)
		for _, step := range []struct{ method, path, body, status string }{
			{http.MethodPatch, account + "/status", `{"status":"active"}`, "active"},
			{http.MethodDelete, account, "", "disabled"},
		} {
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, httptest.NewRequest(step.method, step.path, strings.NewReader(step.body)))
			var user domain.UserAccount
			if err := json.Unmarshal(rec.Body.Bytes(), &user); err != nil {
				t.Fatal(err)
			}
			if rec.Code != http.StatusOK || user.UserID != id || user.Status != step.status {
				t.Errorf("%s %s = %d %s, want %s %s", step.method, step.path, rec.Code, rec.Body, id, step.status)
			}
		}
	}
}

func TestEveryRouteRefusesASlashInsideAPathParameter(t *testing.T) {
	t.Parallel()
	router := NewRouter(ServerDeps{})
	refused := func(request *http.Request) {
		t.Helper()
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, request)
		if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "in the path") {
			t.Errorf("%s %s = %d %s, want 400", request.Method, request.URL.RawPath, rec.Code, rec.Body)
		}
	}
	parameter := regexp.MustCompile(`\{[^}]*\}`)
	if err := chi.Walk(router.(chi.Routes), func(method, route string, _ http.Handler, _ ...func(http.Handler) http.Handler) error {
		for _, at := range parameter.FindAllStringIndex(route, -1) {
			target := parameter.ReplaceAllString(route[:at[0]], "x") + "a%2Fb" + parameter.ReplaceAllString(route[at[1]:], "x")
			refused(httptest.NewRequest(method, target, nil))
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}

	undecodable := httptest.NewRequest(http.MethodGet, "/v2/threads/x", nil)
	undecodable.URL.RawPath = "/v2/threads/%zz"
	refused(undecodable)
}

// The routes that make a file name of a parameter give out no file and leave none behind
// when the name leads elsewhere.
func TestPathParametersCannotNameAFileElsewhere(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	root := t.TempDir()
	router := NewRouter(ServerDeps{
		Runs:         runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:        mem,
		UploadRoot:   filepath.Join(root, "uploads"),
		ArtifactRoot: filepath.Join(root, "artifacts"),
	})
	scene := uploadNamedFileForProxyTest(t, router, "scene.ply", imagingtest.Splat(6))
	chunk := "a chunk"
	session := createUploadSessionForTest(t, router,
		uploadSessionCreateBody("key", "file-1", "notes.txt", "text/plain", []byte(chunk), ""),
		"field-researcher", "smithsonian", http.StatusCreated).Session.SessionID
	files := func() (names []string) {
		if err := filepath.WalkDir(root, func(path string, _ fs.DirEntry, err error) error {
			names = append(names, path)
			return err
		}); err != nil {
			t.Fatal(err)
		}
		return names
	}
	before := files()

	for _, name := range []string{"..", "%2E%2E", "..%5Cx", "%2E%2E%5Cx", "..%2Fx", "%2E%2E%2Fx"} {
		for _, route := range []string{
			"GET /v2/resources/NAME/download",
			"GET /v2/resources/NAME/thumbnail",
			"GET /v2/resources/NAME/text-head",
			"GET /v2/uploads/NAME/preview",
			"GET /v2/uploads/" + scene + "/scene3d/lod/NAME",
			"GET /v2/uploads/" + scene + "/video-exports/NAME/download",
			"GET /v2/runs/NAME/artifacts/download?path=x",
			"GET /v2/artifacts/NAME/download",
			"PUT /v2/upload-sessions/NAME/files/file-1/chunks/0",
			"PUT /v2/upload-sessions/" + session + "/files/NAME/chunks/0",
		} {
			method, target, _ := strings.Cut(strings.Replace(route, "NAME", name, 1), " ")
			req := httptest.NewRequest(method, target, strings.NewReader(chunk))
			setProxyOwnerHeaders(req)
			req.Header.Set("X-Upload-Offset", "0")
			req.Header.Set("X-Upload-Chunk-Sha256", fmt.Sprintf("%x", sha256.Sum256([]byte(chunk))))
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)
			if rec.Code < 400 || rec.Code >= 500 {
				t.Errorf("%s %s = %d %s, want a refusal", method, target, rec.Code, rec.Body)
			}
		}
	}
	if after := files(); !slices.Equal(before, after) {
		t.Errorf("files after the requests = %q, want %q", after, before)
	}
}
