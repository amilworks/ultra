package httpapi

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// The reports about training jobs and trial runs belong to the workers. Once a worker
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
	{http.MethodPost, "/v2/training/models/yolov5_rarespot/canary-observations", `{"run_id":"run-1","canary_version_id":"yolov5_rarespot-v1"}`},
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

// signedInToTraining answers a router with WorkOS sign-in over a store of its
// own, and the cookie of each account in it.
func signedInToTraining(t *testing.T, roles ...string) (*store.MemoryStore, http.Handler, map[string]map[string]string) {
	t.Helper()
	mem := store.NewMemoryStore()
	session := map[string]map[string]string{}
	for _, role := range roles {
		email := role + "@example.org"
		if _, err := mem.CreateUser(t.Context(), domain.CreateUserInput{
			UserID: "workos:user_" + role, Email: email, Role: role, Status: "active", OrgID: "lab",
		}); err != nil {
			t.Fatalf("CreateUser: %v", err)
		}
		session[role] = map[string]string{"Cookie": testWorkOSSessionCookie(t, "user_"+role, email, "lab", role).String()}
	}
	bus := eventbus.NewMemoryBus()
	return mem, NewRouter(ServerDeps{
		Runs: runcontrol.NewService(mem, bus), Store: mem, TrainingJobs: bus, WorkerToken: "w",
		WorkOS: testWorkOSAuth(t, WorkOSAuthConfig{}),
	}), session
}

func TestOnlyAnAdminDecidesOnModelVersions(t *testing.T) {
	t.Parallel()
	_, signedIn, session := signedInToTraining(t, "researcher", "admin")
	local := trainingWorkerAuthRouter(t, "w", false)
	worker := map[string]string{"X-Ultra-Worker-Token": "w"}

	// The handler answers 404 for an unknown version and 400 for a version
	// without weights: whoever gets that answer was let through.
	for _, tc := range []struct {
		path               string
		handler, forWorker int
	}{
		{"/v2/training/model-versions/no-such-version/promote", http.StatusNotFound, http.StatusUnauthorized},
		{"/v2/training/model-versions/no-such-version/rollback", http.StatusNotFound, http.StatusUnauthorized},
		{"/v2/training/models/yolov5_rarespot/versions", http.StatusBadRequest, http.StatusBadRequest},
	} {
		for _, request := range []struct {
			who    string
			router http.Handler
			header map[string]string
			want   int
		}{
			{"a researcher", signedIn, session["researcher"], http.StatusForbidden},
			{"an admin", signedIn, session["admin"], tc.handler},
			{"the training worker", signedIn, worker, tc.forWorker},
			{"a local sign-in", local, nil, tc.handler},
		} {
			rec := serveTrainingWorkerRequest(request.router, http.MethodPost, tc.path, `{}`, request.header)
			if rec.Code != request.want {
				t.Fatalf("POST %s by %s = %d, want %d body=%s", tc.path, request.who, rec.Code, request.want, rec.Body.String())
			}
		}
	}
}

func TestARegisteredVersionNamesWhoseJobMadeIt(t *testing.T) {
	t.Parallel()
	mem, router, _ := signedInToTraining(t)
	rec := serveTrainingWorkerRequest(router, http.MethodPost, "/v2/training/models/yolov5_rarespot/versions",
		`{"version_id":"v2","weights_uri":"file:///v2.pt","provenance":{"job_id":"job-1"}}`,
		map[string]string{"X-Ultra-Worker-Token": "w", "X-Ultra-User-Id": "ada", "X-Ultra-Org-Id": "lab"})
	if rec.Code != http.StatusCreated {
		t.Fatalf("register = %d, want 201 body=%s", rec.Code, rec.Body.String())
	}
	events, err := mem.ListTrainingModelVersionEvents(t.Context(), "v2", 10)
	if err != nil || len(events) != 1 || events[0].ActorUserID != "ada" {
		t.Fatalf("events of the version = %+v (%v), want one by ada", events, err)
	}
}

func TestSettingAVersionAsideTakesAnAdminDuringItsLiveTrial(t *testing.T) {
	t.Parallel()
	mem, router, session := signedInToTraining(t, "researcher", "admin")
	lineage, ok := trainingSharedLineageForModel(t.Context(), mem, "yolov5_rarespot")
	if !ok {
		t.Fatal("the seeded model has no lineage")
	}
	for id, status := range map[string]string{"waiting": "candidate", "on-trial": "canary"} {
		if _, err := mem.CreateTrainingModelVersion(t.Context(), domain.CreateTrainingModelVersionInput{
			VersionID: id, LineageID: lineage.LineageID, ModelKey: "yolov5_rarespot", Status: status,
		}); err != nil {
			t.Fatalf("CreateTrainingModelVersion: %v", err)
		}
	}
	for _, tc := range []struct {
		who, version string
		want         int
		status       string
	}{
		{"researcher", "waiting", http.StatusOK, "rejected"},
		{"researcher", "on-trial", http.StatusForbidden, "canary"},
		{"admin", "on-trial", http.StatusOK, "rejected"},
	} {
		rec := serveTrainingWorkerRequest(router, http.MethodPost, "/v2/training/model-versions/"+tc.version+"/reject", `{}`, session[tc.who])
		if rec.Code != tc.want {
			t.Fatalf("%s sets %s aside = %d, want %d body=%s", tc.who, tc.version, rec.Code, tc.want, rec.Body.String())
		}
		if version, err := mem.GetTrainingModelVersion(t.Context(), tc.version); err != nil || version.Status != tc.status {
			t.Fatalf("%s after the %s = %q (%v), want %q", tc.version, tc.who, version.Status, err, tc.status)
		}
	}
}

// trialBegins puts a version on trial after a handler has read it.
type trialBegins struct {
	*store.MemoryStore
	begin func()
}

func (s trialBegins) GetTrainingModelVersion(ctx context.Context, versionID string) (domain.TrainingModelVersionRecord, error) {
	version, err := s.MemoryStore.GetTrainingModelVersion(ctx, versionID)
	s.begin()
	return version, err
}

func TestAVersionThatEntersItsTrialMeanwhileIsNotSetAside(t *testing.T) {
	t.Parallel()
	mem, _, session := signedInToTraining(t, "researcher")
	bus := eventbus.NewMemoryBus()
	deps := ServerDeps{Runs: runcontrol.NewService(mem, bus), Store: mem, TrainingJobs: bus}
	local := NewRouter(deps)
	gold, hash := freezeGoldViaAPI(t, local, "yolov5_rarespot", "populated")
	if rec, _ := doJSON(t, local, http.MethodPost, "/v2/training/models/yolov5_rarespot/versions", map[string]any{
		"version_id": "v1", "weights_uri": "store:/v1.pt", "provenance": map[string]any{"src": "test"},
	}); rec.Code != http.StatusCreated {
		t.Fatalf("register = %d body=%s", rec.Code, rec.Body)
	}
	// The active version first: the new one is compared with it.
	postBenchmarkResult(t, local, "yolov5_rarespot", store.TrainingSeedVersionID, gold, hash, passingDetectionMetrics(0.83))
	postBenchmarkResult(t, local, "yolov5_rarespot", "v1", gold, hash, passingDetectionMetrics(0.84))
	deps.WorkOS = testWorkOSAuth(t, WorkOSAuthConfig{})
	deps.Store = trialBegins{mem, func() {
		if rec, _ := doJSON(t, local, http.MethodPost, "/v2/training/model-versions/v1/promote", nil); rec.Code != http.StatusOK {
			t.Errorf("promote = %d body=%s", rec.Code, rec.Body)
		}
	}}
	rec := serveTrainingWorkerRequest(NewRouter(deps), http.MethodPost, "/v2/training/model-versions/v1/reject", `{}`, session["researcher"])
	if rec.Code != http.StatusConflict {
		t.Fatalf("set aside = %d, want 409 body=%s", rec.Code, rec.Body)
	}
	if version, err := mem.GetTrainingModelVersion(t.Context(), "v1"); err != nil || version.Status != "canary" {
		t.Fatalf("version = %+v (err %v), want it on trial", version, err)
	}
}
