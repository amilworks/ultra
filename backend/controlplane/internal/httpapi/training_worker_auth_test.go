package httpapi

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// The training job mutation paths belong to the training worker. Once a worker
// token is configured, a user session (or nobody) must not reach them, and the
// worker's own token must pass, including under WorkOS.

func trainingWorkerAuthRouter(t *testing.T, workerToken string, workOS bool) http.Handler {
	t.Helper()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	deps := ServerDeps{
		Version: "test", Runs: runcontrol.NewService(mem, bus), Store: mem,
		TrainingJobs: bus, WorkerToken: workerToken,
	}
	if workOS {
		deps.WorkOS = testWorkOSAuth(t, WorkOSAuthConfig{})
	}
	return NewRouter(deps)
}

func serveTrainingWorkerRequest(router http.Handler, method, path, body string, header map[string]string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(method, path, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	for key, value := range header {
		req.Header.Set(key, value)
	}
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	return rec
}

var trainingWorkerOnlyRequests = []struct {
	method, path, body string
}{
	{http.MethodPost, "/v2/training/jobs/missing-job/lease", `{"worker_id":"w","ttl_seconds":60}`},
	{http.MethodPatch, "/v2/training/jobs/missing-job/lease", `{"lease_token":"t","ttl_seconds":60}`},
	{http.MethodDelete, "/v2/training/jobs/missing-job/lease", `{"lease_token":"t"}`},
	{http.MethodPost, "/v2/training/jobs/missing-job/events", `{"kind":"progress"}`},
	{http.MethodPatch, "/v2/training/jobs/missing-job/status", `{"status":"failed"}`},
	{http.MethodPost, "/v2/training/jobs/missing-job/benchmark-result", `{}`},
	{http.MethodPost, "/v2/training/jobs/missing-job/gold-result", `{}`},
	{http.MethodPost, "/v2/training/jobs/missing-job/status-result", `{}`},
}

func TestTrainingWorkerEndpointsRequireTheWorkerToken(t *testing.T) {
	t.Parallel()
	router := trainingWorkerAuthRouter(t, "w", false)
	for _, tc := range trainingWorkerOnlyRequests {
		for name, header := range map[string]map[string]string{
			"no credential": nil,
			"wrong token":   {"X-Ultra-Worker-Token": "not-the-worker"},
		} {
			rec := serveTrainingWorkerRequest(router, tc.method, tc.path, tc.body, header)
			if rec.Code != http.StatusUnauthorized {
				t.Fatalf("%s %s with %s = %d, want 401 body=%s", tc.method, tc.path, name, rec.Code, rec.Body.String())
			}
		}
		for name, header := range map[string]map[string]string{
			"worker header": {"X-Ultra-Worker-Token": "w"},
			"bearer":        {"Authorization": "Bearer w"},
		} {
			rec := serveTrainingWorkerRequest(router, tc.method, tc.path, tc.body, header)
			if rec.Code == http.StatusUnauthorized || rec.Code == http.StatusForbidden {
				t.Fatalf("%s %s with %s = %d, want the handler to run body=%s", tc.method, tc.path, name, rec.Code, rec.Body.String())
			}
		}
	}
	// The handler itself answers once the worker passes: the job is unknown.
	rec := serveTrainingWorkerRequest(router, http.MethodPatch, "/v2/training/jobs/missing-job/status", `{"status":"failed"}`, map[string]string{"X-Ultra-Worker-Token": "w"})
	if rec.Code != http.StatusNotFound {
		t.Fatalf("worker PATCH status on an unknown job = %d, want 404 body=%s", rec.Code, rec.Body.String())
	}
}

func TestTrainingWorkerEndpointsStayOpenWithoutAConfiguredToken(t *testing.T) {
	t.Parallel()
	router := trainingWorkerAuthRouter(t, "", false)
	rec := serveTrainingWorkerRequest(router, http.MethodPatch, "/v2/training/jobs/missing-job/status", `{"status":"failed"}`, nil)
	if rec.Code != http.StatusNotFound {
		t.Fatalf("PATCH status without a configured worker token = %d, want 404 passthrough body=%s", rec.Code, rec.Body.String())
	}
}

func TestTrainingWorkerTokenBypassesWorkOSOnlyOnWorkerPaths(t *testing.T) {
	t.Parallel()
	router := trainingWorkerAuthRouter(t, "w", true)
	worker := map[string]string{"X-Ultra-Worker-Token": "w"}

	if rec := serveTrainingWorkerRequest(router, http.MethodPatch, "/v2/training/jobs/missing-job/status", `{"status":"failed"}`, nil); rec.Code != http.StatusUnauthorized {
		t.Fatalf("anonymous PATCH status under WorkOS = %d, want 401", rec.Code)
	}
	if rec := serveTrainingWorkerRequest(router, http.MethodPatch, "/v2/training/jobs/missing-job/status", `{"status":"failed"}`, worker); rec.Code != http.StatusNotFound {
		t.Fatalf("worker PATCH status under WorkOS = %d, want 404 passthrough body=%s", rec.Code, rec.Body.String())
	}
	// External version registration is a worker call: the token passes WorkOS
	// and the handler validates the body.
	if rec := serveTrainingWorkerRequest(router, http.MethodPost, "/v2/training/models/missing-model/versions", `{}`, worker); rec.Code != http.StatusBadRequest {
		t.Fatalf("worker version registration under WorkOS = %d, want 400 from the handler body=%s", rec.Code, rec.Body.String())
	}
	// An agent worker asks which version answers a run and reports a trial run.
	resolve := "/v2/training/models/yolov5_rarespot/resolve?run_id=run-1"
	observations := "/v2/training/models/yolov5_rarespot/canary-observations"
	observation := `{"run_id":"run-1","canary_version_id":"yolov5_rarespot-v1"}`
	if rec := serveTrainingWorkerRequest(router, http.MethodGet, resolve, "", worker); rec.Code != http.StatusOK {
		t.Fatalf("worker resolve under WorkOS = %d, want 200 body=%s", rec.Code, rec.Body.String())
	}
	if rec := serveTrainingWorkerRequest(router, http.MethodPost, observations, observation, worker); rec.Code != http.StatusOK {
		t.Fatalf("worker observation under WorkOS = %d, want 200 body=%s", rec.Code, rec.Body.String())
	}
	if rec := serveTrainingWorkerRequest(router, http.MethodPost, observations, observation, nil); rec.Code != http.StatusUnauthorized {
		t.Fatalf("anonymous observation under WorkOS = %d, want 401", rec.Code)
	}
	// A worker token is not a user session on user routes.
	for _, path := range []string{"/v2/training/models", observations} {
		if rec := serveTrainingWorkerRequest(router, http.MethodGet, path, "", worker); rec.Code != http.StatusUnauthorized {
			t.Fatalf("worker token on GET %s under WorkOS = %d, want 401", path, rec.Code)
		}
	}
}
