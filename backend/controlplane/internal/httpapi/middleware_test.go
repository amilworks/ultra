package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/go-chi/chi/v5"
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
