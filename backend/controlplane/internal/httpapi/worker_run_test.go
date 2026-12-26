package httpapi

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestAWorkerActsOnlyForTheRunItHasLeased(t *testing.T) {
	t.Parallel()
	ctx, mem := t.Context(), store.NewMemoryStore()
	thread, err := mem.CreateThread(ctx, domain.CreateThreadInput{UserID: "ada", Title: "Runs"})
	if err != nil {
		t.Fatal(err)
	}
	leased := func(worker string, until time.Duration) (domain.RunRecord, domain.RunLeaseRecord) {
		run, err := mem.CreateRun(ctx, domain.CreateRunInput{ThreadID: thread.ThreadID, UserID: "ada", Goal: "count"})
		if err != nil {
			t.Fatal(err)
		}
		lease, err := mem.AcquireRunLease(ctx, domain.AcquireRunLeaseInput{
			RunID: run.RunID, WorkerID: worker, TTL: time.Minute, Now: domain.Now().Add(until - time.Minute),
		})
		if err != nil {
			t.Fatal(err)
		}
		return run, lease
	}
	run, lease := leased("worker-1", time.Minute)
	late, lateLease := leased("worker-1", -time.Second)
	ended, endedLease := leased("worker-1", time.Minute)
	if _, err := mem.UpdateRunStatus(ctx, ended.RunID, domain.RunStatusSucceeded, "", ""); err != nil {
		t.Fatal(err)
	}

	for name, test := range map[string]struct {
		run, worker, token string
		want               int
	}{
		"its own run":               {run.RunID, "worker-1", lease.LeaseToken, http.StatusOK},
		"no lease":                  {run.RunID, "", "", http.StatusUnauthorized},
		"another worker":            {run.RunID, "worker-2", lease.LeaseToken, http.StatusUnauthorized},
		"another lease":             {run.RunID, "worker-1", endedLease.LeaseToken, http.StatusUnauthorized},
		"another run":               {ended.RunID, "worker-1", lease.LeaseToken, http.StatusUnauthorized},
		"a lease that is over":      {late.RunID, "worker-1", lateLease.LeaseToken, http.StatusUnauthorized},
		"a run that is over":        {ended.RunID, "worker-1", endedLease.LeaseToken, http.StatusUnauthorized},
		"a run that does not exist": {"run_0", "worker-1", lease.LeaseToken, http.StatusUnauthorized},
		"no run":                    {"", "worker-1", lease.LeaseToken, http.StatusUnauthorized},
	} {
		request := httptest.NewRequest(http.MethodPost, "/v2/bisque/search", nil)
		request.Header.Set("X-Ultra-Run-Id", test.run)
		request.Header.Set("X-Ultra-Worker-Id", test.worker)
		request.Header.Set("X-Ultra-Run-Lease-Token", test.token)
		answer := httptest.NewRecorder()
		got, ok := ServerDeps{Store: mem}.leasedRun(answer, request)
		if ok != (test.want == http.StatusOK) || answer.Code != test.want || ok && got.RunID != test.run {
			t.Errorf("%s: %v with status %d, want %d", name, ok, answer.Code, test.want)
		}
	}
}

func TestAWorkerGetsTheChatOnlyOfTheRunItHolds(t *testing.T) {
	t.Parallel()
	ctx, mem, bus := t.Context(), store.NewMemoryStore(), eventbus.NewMemoryBus()
	runs := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{Store: mem, Runs: runs, Bus: bus, WorkerToken: "worker-secret"})
	start := func(question string) (domain.RunRecord, domain.RunLeaseRecord) {
		thread, err := runs.CreateThread(ctx, runcontrol.CreateThreadRequest{UserID: "ada", Title: question})
		if err != nil {
			t.Fatal(err)
		}
		run, err := runs.CreateRun(ctx, runcontrol.CreateRunRequest{
			ThreadID: thread.ThreadID, UserID: "ada", Goal: question, Messages: []domain.ThreadMessage{{Role: "user", Content: question}},
		})
		if err != nil {
			t.Fatal(err)
		}
		return run, startTestWorkerRunLease(t, mem, run.RunID, "worker-1")
	}
	mine, lease := start("What is in this picture?")
	other, _ := start("What did the doctor say?")

	for name, test := range map[string]struct {
		runID string
		lease domain.RunLeaseRecord
		want  int
	}{
		"its own run": {mine.RunID, lease, http.StatusOK},
		"another run": {other.RunID, lease, http.StatusUnauthorized},
		"no lease":    {mine.RunID, domain.RunLeaseRecord{}, http.StatusUnauthorized},
	} {
		request := httptest.NewRequest(http.MethodGet, "/v2/runs/"+test.runID+"/job", nil)
		setTestWorkerRunHeaders(request, test.lease.RunID, test.lease.WorkerID, test.lease.LeaseToken, "")
		answer := httptest.NewRecorder()
		router.ServeHTTP(answer, request)
		var job eventbus.Job
		if err := json.Unmarshal(answer.Body.Bytes(), &job); err != nil {
			t.Fatal(err)
		}
		got := len(job.Messages) == 1 && job.RunID == mine.RunID && job.Messages[0].Content == "What is in this picture?"
		if answer.Code != test.want || got != (test.want == http.StatusOK) {
			t.Errorf("%s: %d %s, want %d", name, answer.Code, answer.Body, test.want)
		}
	}
}

func TestARunWorksOnlyForAPersonThatIsFullyRecorded(t *testing.T) {
	t.Parallel()
	ada := requestPrincipal{UserID: "ada", OrgID: "lab", Role: "researcher"}
	for name, change := range map[string]func(*domain.RunRecord){
		"no user": func(run *domain.RunRecord) { run.UserID = " " },
		"no organization": func(run *domain.RunRecord) {
			run.Metadata = metadataWithPrincipal(nil, requestPrincipal{UserID: "ada", Role: "researcher"})
		},
		"no role": func(run *domain.RunRecord) {
			run.Metadata = metadataWithPrincipal(nil, requestPrincipal{UserID: "ada", OrgID: "lab"})
		},
		"two organizations": func(run *domain.RunRecord) { run.Metadata["org_id"] = "another" },
		"nothing":           func(run *domain.RunRecord) { run.Metadata = nil },
	} {
		run := domain.RunRecord{UserID: "ada", Metadata: metadataWithPrincipal(nil, ada)}
		if got, ok := runPrincipal(run); !ok || got != ada {
			t.Fatalf("person of a complete run = %+v %v", got, ok)
		}
		change(&run)
		if got, ok := runPrincipal(run); ok {
			t.Errorf("%s: the run works for %+v", name, got)
		}
	}
}
