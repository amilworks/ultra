package runcontrol

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestServiceRequeueRunPublishesExistingRunWithFreshDispatchID(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Recover run",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID:          thread.ThreadID,
		UserID:            "user-1",
		Goal:              "Continue a long analysis.",
		Messages:          []domain.ThreadMessage{{Role: "user", Content: "Continue a long analysis."}},
		FileIDs:           []string{"file-1"},
		ResourceURIs:      []string{"resource://file-1"},
		SelectedToolNames: []string{"python"},
		KnowledgeContext:  domain.JSONMap{"paper_id": "arxiv:2509.26626"},
		IdempotencyKey:    "recover-run-key",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainJobs(bus)
	drainRunEvents(bus)
	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt_" + run.RunID + "_started",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.started",
		Message:   "started",
	}); err != nil {
		t.Fatalf("IngestRunEvent started: %v", err)
	}
	drainRunEvents(bus)
	messagesBefore, err := mem.ListThreadMessages(ctx, thread.ThreadID)
	if err != nil {
		t.Fatalf("ListThreadMessages before: %v", err)
	}

	requeued, err := service.RequeueRun(ctx, RequeueRunRequest{
		RunID:  run.RunID,
		Reason: "lease expired",
	})
	if err != nil {
		t.Fatalf("RequeueRun: %v", err)
	}
	if requeued.RunID != run.RunID || requeued.Status != domain.RunStatusRunning {
		t.Fatalf("requeued run = %+v, want same running run", requeued)
	}

	select {
	case job := <-bus.Jobs():
		if job.RunID != run.RunID || job.ThreadID != thread.ThreadID || job.UserID != "user-1" {
			t.Fatalf("job identity = %+v, want original run/thread/user", job)
		}
		if job.DispatchID == "" {
			t.Fatalf("job dispatch id is empty; explicit requeue must bypass JetStream job:<run_id> dedupe")
		}
		if job.Goal != "Continue a long analysis." || len(job.Messages) != 1 || job.Messages[0].Content != "Continue a long analysis." {
			t.Fatalf("job context = %+v, want original prompt context", job)
		}
		if got := job.Metadata["requeue_reason"]; got != "lease expired" {
			t.Fatalf("job metadata requeue_reason = %#v, want lease expired", got)
		}
		if got := job.Metadata["idempotency_key"]; got != "recover-run-key" {
			t.Fatalf("job metadata idempotency_key = %#v, want original key", got)
		}
	case <-time.After(time.Second):
		t.Fatalf("expected requeued job")
	}
	select {
	case event := <-bus.Events():
		if event.EventKind != "run.requeued" || event.RunID != run.RunID {
			t.Fatalf("event = %+v, want run.requeued for run", event)
		}
	case <-time.After(time.Second):
		t.Fatalf("expected requeued event fanout")
	}
	events, err := mem.ListRunEvents(ctx, run.RunID, 10)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	if events[len(events)-1].EventKind != "run.requeued" {
		t.Fatalf("last event = %+v, want run.requeued", events[len(events)-1])
	}
	messagesAfter, err := mem.ListThreadMessages(ctx, thread.ThreadID)
	if err != nil {
		t.Fatalf("ListThreadMessages after: %v", err)
	}
	if len(messagesAfter) != len(messagesBefore) {
		t.Fatalf("thread messages grew from %d to %d; requeue must not duplicate prompts", len(messagesBefore), len(messagesAfter))
	}
}

func TestServiceRequeueRunEvictsActiveLeaseForImmediateRecovery(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Recover leased run",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Continue a leased long analysis.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Continue a leased long analysis."}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainJobs(bus)
	drainRunEvents(bus)
	lease, err := service.AcquireRunLease(ctx, AcquireRunLeaseRequest{
		RunID:    run.RunID,
		WorkerID: "worker-a",
		TTL:      time.Hour,
	})
	if err != nil {
		t.Fatalf("AcquireRunLease: %v", err)
	}

	if _, err := service.RequeueRun(ctx, RequeueRunRequest{
		RunID:  run.RunID,
		Reason: "stale worker heartbeat",
	}); err != nil {
		t.Fatalf("RequeueRun: %v", err)
	}

	if _, err := service.RenewRunLease(ctx, RenewRunLeaseRequest{
		RunID:      run.RunID,
		LeaseToken: lease.LeaseToken,
		TTL:        time.Hour,
	}); !errors.Is(err, store.ErrConflict) {
		t.Fatalf("RenewRunLease with evicted token err = %v, want ErrConflict", err)
	}
	replacement, err := service.AcquireRunLease(ctx, AcquireRunLeaseRequest{
		RunID:    run.RunID,
		WorkerID: "worker-b",
		TTL:      time.Hour,
	})
	if err != nil {
		t.Fatalf("AcquireRunLease replacement: %v", err)
	}
	if replacement.WorkerID != "worker-b" {
		t.Fatalf("replacement lease = %+v, want worker-b", replacement)
	}
	drainJobs(bus)
	event := <-bus.Events()
	if event.EventKind != "run.requeued" {
		t.Fatalf("event kind = %s, want run.requeued", event.EventKind)
	}
	if event.Payload["evicted_lease_worker_id"] != "worker-a" {
		t.Fatalf("event payload = %+v, want evicted lease worker", event.Payload)
	}
}

func TestServiceRequeueRunRejectsTerminalRuns(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "terminal"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Finish.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Finish."}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt_" + run.RunID + "_completed",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.completed",
		Payload:   domain.JSONMap{"response_text": "done"},
	}); err != nil {
		t.Fatalf("IngestRunEvent completed: %v", err)
	}
	drainJobs(bus)
	drainRunEvents(bus)

	_, err = service.RequeueRun(ctx, RequeueRunRequest{RunID: run.RunID, Reason: "operator retry"})
	if !errors.Is(err, store.ErrConflict) {
		t.Fatalf("RequeueRun terminal err = %v, want ErrConflict", err)
	}
	select {
	case job := <-bus.Jobs():
		t.Fatalf("unexpected job for terminal requeue: %+v", job)
	default:
	}
}

func TestServiceRecoverExpiredRunLeasesRequeuesOnlyExpiredLeases(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Recover expired leases",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	expiredRun, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "expired long analysis",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "expired long analysis"}},
	})
	if err != nil {
		t.Fatalf("CreateRun expired: %v", err)
	}
	activeRun, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "active long analysis",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "active long analysis"}},
	})
	if err != nil {
		t.Fatalf("CreateRun active: %v", err)
	}
	drainJobs(bus)
	drainRunEvents(bus)
	expiredLease, err := mem.AcquireRunLease(ctx, domain.AcquireRunLeaseInput{
		RunID:    expiredRun.RunID,
		WorkerID: "worker-expired",
		TTL:      time.Minute,
		Now:      now.Add(-2 * time.Minute),
	})
	if err != nil {
		t.Fatalf("AcquireRunLease expired: %v", err)
	}
	activeLease, err := mem.AcquireRunLease(ctx, domain.AcquireRunLeaseInput{
		RunID:    activeRun.RunID,
		WorkerID: "worker-active",
		TTL:      time.Hour,
		Now:      now,
	})
	if err != nil {
		t.Fatalf("AcquireRunLease active: %v", err)
	}

	result, err := service.RecoverExpiredRunLeases(ctx, RecoverExpiredRunLeasesRequest{
		Now:    now,
		Reason: "automatic expired lease recovery",
		Limit:  100,
	})
	if err != nil {
		t.Fatalf("RecoverExpiredRunLeases: %v", err)
	}
	if result.Checked != 2 {
		t.Fatalf("checked = %d, want 2", result.Checked)
	}
	if len(result.RequeuedRuns) != 1 || result.RequeuedRuns[0].RunID != expiredRun.RunID {
		t.Fatalf("requeued runs = %+v, want only expired run", result.RequeuedRuns)
	}
	if _, err := service.RenewRunLease(ctx, RenewRunLeaseRequest{
		RunID:      expiredRun.RunID,
		LeaseToken: expiredLease.LeaseToken,
		TTL:        time.Hour,
	}); !errors.Is(err, store.ErrConflict) {
		t.Fatalf("RenewRunLease expired old token err = %v, want ErrConflict", err)
	}
	if _, err := mem.RenewRunLease(ctx, domain.RenewRunLeaseInput{
		RunID:      activeRun.RunID,
		LeaseToken: activeLease.LeaseToken,
		TTL:        time.Hour,
		Now:        now.Add(time.Minute),
	}); err != nil {
		t.Fatalf("RenewRunLease active token: %v", err)
	}
	requeuedJobs := 0
	for {
		select {
		case job := <-bus.Jobs():
			if job.RunID == expiredRun.RunID && job.DispatchID != "" {
				requeuedJobs++
			}
			if job.RunID == activeRun.RunID {
				t.Fatalf("active run was requeued: %+v", job)
			}
		default:
			if requeuedJobs != 1 {
				t.Fatalf("requeued jobs = %d, want 1", requeuedJobs)
			}
			return
		}
	}
}

func TestServiceRecoverExpiredRunLeasesUsesTheClockOfTheStore(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	// The worker of these runs sends one heartbeat, when it takes the run.
	for ahead, want := range map[time.Duration]string{
		0:                "",
		30 * time.Minute: "stale_run_lease_worker_heartbeat",
		2 * time.Hour:    "expired_run_lease",
	} {
		mem := aheadStore{store.NewMemoryStore(), ahead}
		service := NewService(mem, eventbus.NewMemoryBus())
		thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1"})
		if err != nil {
			t.Fatalf("CreateThread: %v", err)
		}
		run, err := service.CreateRun(ctx, CreateRunRequest{ThreadID: thread.ThreadID, UserID: "user-1", Goal: "long analysis"})
		if err != nil {
			t.Fatalf("CreateRun: %v", err)
		}
		if _, err := service.AcquireRunLease(ctx, AcquireRunLeaseRequest{RunID: run.RunID, WorkerID: "worker", TTL: time.Hour}); err != nil {
			t.Fatalf("AcquireRunLease: %v", err)
		}
		if _, err := mem.UpsertWorkerHeartbeat(ctx, domain.UpsertWorkerHeartbeatInput{WorkerID: "worker"}); err != nil {
			t.Fatalf("UpsertWorkerHeartbeat: %v", err)
		}
		if _, err := service.RecoverExpiredRunLeases(ctx, RecoverExpiredRunLeasesRequest{Limit: 10}); err != nil {
			t.Fatalf("RecoverExpiredRunLeases: %v", err)
		}
		events, err := mem.ListRunEvents(ctx, run.RunID, 10)
		if err != nil {
			t.Fatalf("ListRunEvents: %v", err)
		}
		if got, _ := events[len(events)-1].Payload["recovery"].(string); got != want {
			t.Errorf("recovery with a clock that is %s ahead = %q, want %q", ahead, got, want)
		}
	}
}

func TestServiceRecoverExpiredRunLeasesRequeuesStaleLeaseOwnerHeartbeat(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	now := time.Date(2026, 6, 11, 9, 30, 0, 0, time.UTC)
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Recover stale lease owner",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	staleRun, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "long stale worker analysis",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "long stale worker analysis"}},
	})
	if err != nil {
		t.Fatalf("CreateRun stale: %v", err)
	}
	activeRun, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "long active worker analysis",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "long active worker analysis"}},
	})
	if err != nil {
		t.Fatalf("CreateRun active: %v", err)
	}
	drainJobs(bus)
	drainRunEvents(bus)

	staleLease, err := mem.AcquireRunLease(ctx, domain.AcquireRunLeaseInput{
		RunID:    staleRun.RunID,
		WorkerID: "worker-stale",
		TTL:      20 * time.Minute,
		Now:      now.Add(-5 * time.Minute),
	})
	if err != nil {
		t.Fatalf("AcquireRunLease stale: %v", err)
	}
	activeLease, err := mem.AcquireRunLease(ctx, domain.AcquireRunLeaseInput{
		RunID:    activeRun.RunID,
		WorkerID: "worker-active",
		TTL:      20 * time.Minute,
		Now:      now.Add(-30 * time.Second),
	})
	if err != nil {
		t.Fatalf("AcquireRunLease active: %v", err)
	}
	if _, err := mem.UpsertWorkerHeartbeat(ctx, domain.UpsertWorkerHeartbeatInput{
		WorkerID:        "worker-stale",
		WorkerKind:      "deepagents",
		Status:          "busy",
		CurrentRunID:    staleRun.RunID,
		LastHeartbeatAt: now.Add(-5 * time.Minute),
	}); err != nil {
		t.Fatalf("UpsertWorkerHeartbeat stale: %v", err)
	}
	if _, err := mem.UpsertWorkerHeartbeat(ctx, domain.UpsertWorkerHeartbeatInput{
		WorkerID:        "worker-active",
		WorkerKind:      "deepagents",
		Status:          "busy",
		CurrentRunID:    activeRun.RunID,
		LastHeartbeatAt: now.Add(-30 * time.Second),
	}); err != nil {
		t.Fatalf("UpsertWorkerHeartbeat active: %v", err)
	}

	result, err := service.RecoverExpiredRunLeases(ctx, RecoverExpiredRunLeasesRequest{
		Now:                       now,
		Reason:                    "automatic expired run lease recovery",
		Limit:                     100,
		WorkerHeartbeatStaleAfter: 2 * time.Minute,
	})
	if err != nil {
		t.Fatalf("RecoverExpiredRunLeases: %v", err)
	}
	if len(result.RequeuedRuns) != 1 || result.RequeuedRuns[0].RunID != staleRun.RunID {
		t.Fatalf("requeued runs = %+v, want only stale heartbeat run", result.RequeuedRuns)
	}
	if _, err := service.RenewRunLease(ctx, RenewRunLeaseRequest{
		RunID:      staleRun.RunID,
		LeaseToken: staleLease.LeaseToken,
		TTL:        time.Hour,
	}); !errors.Is(err, store.ErrConflict) {
		t.Fatalf("RenewRunLease stale old token err = %v, want ErrConflict", err)
	}
	if _, err := mem.RenewRunLease(ctx, domain.RenewRunLeaseInput{
		RunID:      activeRun.RunID,
		LeaseToken: activeLease.LeaseToken,
		TTL:        time.Hour,
		Now:        now,
	}); err != nil {
		t.Fatalf("RenewRunLease active token: %v", err)
	}
	events, err := mem.ListRunEvents(ctx, staleRun.RunID, 10)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	last := events[len(events)-1]
	if last.EventKind != "run.requeued" || last.Payload["recovery"] != "stale_run_lease_worker_heartbeat" {
		t.Fatalf("last event = %+v, want stale heartbeat requeue", last)
	}
	if last.Payload["lease_worker_id"] != "worker-stale" {
		t.Fatalf("event payload = %+v, want stale lease worker id", last.Payload)
	}
}

func TestServiceRecoverExpiredRunLeasesDoesNotRequeueStaleHeartbeatWhenRunEventsAreFresh(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	now := time.Date(2026, 7, 1, 12, 0, 0, 0, time.UTC)
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Recover active worker stream",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "long active worker analysis",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "long active worker analysis"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainJobs(bus)
	drainRunEvents(bus)

	lease, err := mem.AcquireRunLease(ctx, domain.AcquireRunLeaseInput{
		RunID:    run.RunID,
		WorkerID: "worker-active-stream",
		TTL:      20 * time.Minute,
		Now:      now.Add(-5 * time.Minute),
	})
	if err != nil {
		t.Fatalf("AcquireRunLease: %v", err)
	}
	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt-active-stream-started",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.started",
		EventType: "run",
		Level:     "info",
		TS:        now.Add(-30 * time.Second),
		Message:   "Run started.",
		Payload:   domain.JSONMap{"worker_id": "worker-active-stream"},
	}); err != nil {
		t.Fatalf("IngestRunEvent started: %v", err)
	}
	drainRunEvents(bus)
	if _, err := mem.UpsertWorkerHeartbeat(ctx, domain.UpsertWorkerHeartbeatInput{
		WorkerID:        "worker-active-stream",
		WorkerKind:      "deepagents",
		Status:          "busy",
		CurrentRunID:    run.RunID,
		LastHeartbeatAt: now.Add(-5 * time.Minute),
	}); err != nil {
		t.Fatalf("UpsertWorkerHeartbeat: %v", err)
	}

	result, err := service.RecoverExpiredRunLeases(ctx, RecoverExpiredRunLeasesRequest{
		Now:                       now,
		Reason:                    "automatic expired run lease recovery",
		Limit:                     100,
		WorkerHeartbeatStaleAfter: 2 * time.Minute,
	})
	if err != nil {
		t.Fatalf("RecoverExpiredRunLeases: %v", err)
	}
	if len(result.RequeuedRuns) != 0 {
		t.Fatalf("requeued runs = %+v, want none while run events are fresh", result.RequeuedRuns)
	}
	if _, err := service.RenewRunLease(ctx, RenewRunLeaseRequest{
		RunID:      run.RunID,
		LeaseToken: lease.LeaseToken,
		TTL:        time.Hour,
		Now:        now,
	}); err != nil {
		t.Fatalf("RenewRunLease active token: %v", err)
	}
	select {
	case job := <-bus.Jobs():
		t.Fatalf("unexpected replacement job for active stream: %+v", job)
	default:
	}
}

func TestServiceRecoverExpiredRunLeasesRequeuesMissingLeaseOwnerHeartbeat(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	now := time.Date(2026, 7, 1, 12, 0, 0, 0, time.UTC)
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Recover missing heartbeat owner",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "worker crashes before first heartbeat",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "worker crashes before first heartbeat"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainJobs(bus)
	drainRunEvents(bus)

	lease, err := mem.AcquireRunLease(ctx, domain.AcquireRunLeaseInput{
		RunID:    run.RunID,
		WorkerID: "worker-missing-heartbeat",
		TTL:      20 * time.Minute,
		Now:      now.Add(-5 * time.Minute),
	})
	if err != nil {
		t.Fatalf("AcquireRunLease: %v", err)
	}

	result, err := service.RecoverExpiredRunLeases(ctx, RecoverExpiredRunLeasesRequest{
		Now:                       now,
		Reason:                    "automatic expired run lease recovery",
		Limit:                     100,
		WorkerHeartbeatStaleAfter: 2 * time.Minute,
	})
	if err != nil {
		t.Fatalf("RecoverExpiredRunLeases: %v", err)
	}
	if len(result.RequeuedRuns) != 1 || result.RequeuedRuns[0].RunID != run.RunID {
		t.Fatalf("requeued runs = %+v, want missing-heartbeat run", result.RequeuedRuns)
	}
	if _, err := service.RenewRunLease(ctx, RenewRunLeaseRequest{
		RunID:      run.RunID,
		LeaseToken: lease.LeaseToken,
		TTL:        time.Hour,
	}); !errors.Is(err, store.ErrConflict) {
		t.Fatalf("RenewRunLease old token err = %v, want ErrConflict", err)
	}
	events, err := mem.ListRunEvents(ctx, run.RunID, 10)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	last := events[len(events)-1]
	if last.EventKind != "run.requeued" || last.Payload["recovery"] != "stale_run_lease_worker_heartbeat" {
		t.Fatalf("last event = %+v, want stale heartbeat requeue", last)
	}
	if last.Payload["worker_heartbeat_missing"] != true {
		t.Fatalf("event payload = %+v, want worker_heartbeat_missing marker", last.Payload)
	}
	if _, ok := last.Payload["worker_last_heartbeat_at"]; ok {
		t.Fatalf("event payload = %+v, want no zero worker_last_heartbeat_at for missing heartbeat", last.Payload)
	}
	select {
	case job := <-bus.Jobs():
		if job.RunID != run.RunID || job.DispatchID == "" {
			t.Fatalf("replacement job = %+v, want redispatch for missing-heartbeat run", job)
		}
	default:
		t.Fatalf("expected replacement job for missing-heartbeat run")
	}
}

func TestServiceRecoverExpiredRunLeasesRedispatchesStaleQueuedRunWithoutLease(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Recover stale queued run",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	staleRun, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "long analysis whose dispatched job was lost",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "long analysis"}},
	})
	if err != nil {
		t.Fatalf("CreateRun stale: %v", err)
	}
	drainJobs(bus)
	drainRunEvents(bus)

	// The dispatched job was consumed and dropped: the run is queued with no
	// lease and no worker will ever claim it again without recovery.
	fresh, err := service.RecoverExpiredRunLeases(ctx, RecoverExpiredRunLeasesRequest{
		Now:    domain.Now().Add(30 * time.Second),
		Reason: "automatic expired run lease recovery",
		Limit:  100,
	})
	if err != nil {
		t.Fatalf("RecoverExpiredRunLeases fresh: %v", err)
	}
	if len(fresh.RequeuedRuns) != 0 {
		t.Fatalf("fresh queued run was requeued early: %+v", fresh.RequeuedRuns)
	}

	result, err := service.RecoverExpiredRunLeases(ctx, RecoverExpiredRunLeasesRequest{
		Now:    domain.Now().Add(10 * time.Minute),
		Reason: "automatic expired run lease recovery",
		Limit:  100,
	})
	if err != nil {
		t.Fatalf("RecoverExpiredRunLeases stale: %v", err)
	}
	if len(result.RequeuedRuns) != 1 || result.RequeuedRuns[0].RunID != staleRun.RunID {
		t.Fatalf("requeued runs = %+v, want stale queued run", result.RequeuedRuns)
	}

	requeuedJobs := 0
	for {
		select {
		case job := <-bus.Jobs():
			if job.RunID == staleRun.RunID && job.DispatchID != "" {
				requeuedJobs++
			}
		default:
			if requeuedJobs != 1 {
				t.Fatalf("requeued jobs = %d, want 1", requeuedJobs)
			}
			recovered, err := mem.GetRun(ctx, staleRun.RunID)
			if err != nil {
				t.Fatalf("GetRun recovered: %v", err)
			}
			if recovered.Status != domain.RunStatusQueued {
				t.Fatalf("recovered run status = %s, want queued", recovered.Status)
			}
			return
		}
	}
}

func TestServiceRecoverExpiredRunLeasesScansRecoverableStatusesBeyondTerminalHistory(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "recovery-user",
		Title:  "Recovery scan",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	staleRun, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "recovery-user",
		Goal:     "stale queued run",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "stale queued run"}},
	})
	if err != nil {
		t.Fatalf("CreateRun stale: %v", err)
	}
	drainJobs(bus)
	drainRunEvents(bus)
	now := time.Date(2026, 6, 13, 12, 0, 0, 0, time.UTC)
	if _, err := mem.MarkRunDispatched(ctx, staleRun.RunID, now.Add(-30*time.Minute)); err != nil {
		t.Fatalf("MarkRunDispatched stale: %v", err)
	}

	for i := 0; i < 8; i++ {
		run, err := service.CreateRun(ctx, CreateRunRequest{
			ThreadID: thread.ThreadID,
			UserID:   "recovery-user",
			Goal:     fmt.Sprintf("terminal run %d", i),
			Messages: []domain.ThreadMessage{{Role: "user", Content: "terminal run"}},
		})
		if err != nil {
			t.Fatalf("CreateRun terminal %d: %v", i, err)
		}
		drainJobs(bus)
		if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
			EventID:   fmt.Sprintf("evt-terminal-%d", i),
			RunID:     run.RunID,
			ThreadID:  thread.ThreadID,
			EventKind: "run.completed",
			Payload:   domain.JSONMap{"response_text": "done"},
		}); err != nil {
			t.Fatalf("IngestRunEvent terminal %d: %v", i, err)
		}
	}
	drainRunEvents(bus)

	result, err := service.RecoverExpiredRunLeases(ctx, RecoverExpiredRunLeasesRequest{
		Now:                   now,
		Reason:                "automatic expired run lease recovery",
		Limit:                 5,
		RedispatchQueuedAfter: time.Minute,
	})
	if err != nil {
		t.Fatalf("RecoverExpiredRunLeases: %v", err)
	}
	for _, run := range result.RequeuedRuns {
		if run.RunID == staleRun.RunID {
			return
		}
	}
	t.Fatalf("requeued runs = %+v, want stale queued run %s despite newer terminal history", result.RequeuedRuns, staleRun.RunID)
}

func TestServiceRecoverExpiredRunLeasesDoesNotStormRedispatchedRun(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Recovery storm guard",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "stale run",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "stale run"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainJobs(bus)
	drainRunEvents(bus)

	first, err := service.RecoverExpiredRunLeases(ctx, RecoverExpiredRunLeasesRequest{
		Now:   domain.Now().Add(10 * time.Minute),
		Limit: 100,
	})
	if err != nil {
		t.Fatalf("RecoverExpiredRunLeases first: %v", err)
	}
	if len(first.RequeuedRuns) != 1 {
		t.Fatalf("first pass requeued = %+v, want one run", first.RequeuedRuns)
	}

	// A second recovery pass shortly after the redispatch (e.g. the other
	// replica's loop ticking) must not redispatch the same run again: the
	// requeue refreshed job_dispatched_at.
	second, err := service.RecoverExpiredRunLeases(ctx, RecoverExpiredRunLeasesRequest{
		Now:   domain.Now().Add(30 * time.Second),
		Limit: 100,
	})
	if err != nil {
		t.Fatalf("RecoverExpiredRunLeases second: %v", err)
	}
	if len(second.RequeuedRuns) != 0 {
		t.Fatalf("second pass requeued = %+v, want none", second.RequeuedRuns)
	}
	_ = run
}

// A job that the queue refuses must not keep the runs behind it from being sent again.
func TestServiceRecoverExpiredRunLeasesContinuesPastARunThatFails(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := &refusingJobBus{MemoryBus: eventbus.NewMemoryBus(), err: errors.New("nats: maximum payload exceeded")}
	service := NewService(mem, bus)

	runIDs := make([]string, 0, 3)
	for range 3 {
		thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "Lost job"})
		if err != nil {
			t.Fatalf("CreateThread: %v", err)
		}
		run, err := service.CreateRun(ctx, CreateRunRequest{
			ThreadID: thread.ThreadID, UserID: "user-1", Goal: "lost job",
			Messages: []domain.ThreadMessage{{Role: "user", Content: "lost job"}},
		})
		if err != nil {
			t.Fatalf("CreateRun: %v", err)
		}
		runIDs = append(runIDs, run.RunID)
	}

	for _, refused := range runIDs {
		bus.refusedRunID = refused
		result, err := service.RecoverExpiredRunLeases(ctx, RecoverExpiredRunLeasesRequest{
			Now:   domain.Now().Add(24 * time.Hour),
			Limit: 100,
		})
		if !errors.Is(err, bus.err) || !strings.Contains(err.Error(), refused) {
			t.Fatalf("err = %v, want the refusal with run %s", err, refused)
		}
		sentAgain := map[string]bool{}
		for _, run := range result.RequeuedRuns {
			sentAgain[run.RunID] = true
		}
		for _, runID := range runIDs {
			if sentAgain[runID] != (runID != refused) {
				t.Errorf("run %s refused: sent again %v, want every other run of %v", refused, sentAgain, runIDs)
				break
			}
		}
	}
}

// Its events would show whether a run still has its worker. While they cannot be read, the
// run stays where it is.
func TestServiceRecoverExpiredRunLeasesLeavesARunWhoseEventsCannotBeRead(t *testing.T) {
	t.Parallel()
	for name, leaseTTL := range map[string]time.Duration{
		"no lease": 0, "expired lease": time.Minute, "lease of a silent worker": 48 * time.Hour,
	} {
		t.Run(name, func(t *testing.T) {
			ctx := t.Context()
			db := &unreadableEventsStore{MemoryStore: store.NewMemoryStore()}
			service := NewService(db, eventbus.NewMemoryBus())
			thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1"})
			if err != nil {
				t.Fatal(err)
			}
			run, err := service.CreateRun(ctx, CreateRunRequest{ThreadID: thread.ThreadID, UserID: "user-1", Goal: "count"})
			if err != nil {
				t.Fatal(err)
			}
			if _, err := db.UpdateRunStatus(ctx, run.RunID, domain.RunStatusRunning, "", ""); err != nil {
				t.Fatal(err)
			}
			if leaseTTL > 0 {
				if _, err := db.AcquireRunLease(ctx, domain.AcquireRunLeaseInput{RunID: run.RunID, WorkerID: "w1", TTL: leaseTTL}); err != nil {
					t.Fatal(err)
				}
			}
			tomorrow := RecoverExpiredRunLeasesRequest{Now: domain.Now().Add(24 * time.Hour)}

			db.err = errors.New("the store is away")
			result, err := service.RecoverExpiredRunLeases(ctx, tomorrow)
			if len(result.RequeuedRuns) != 0 || !errors.Is(err, db.err) || !strings.Contains(err.Error(), run.RunID) {
				t.Errorf("sent again: %v, error: %v, want no run and the error with run %s", result.RequeuedRuns, err, run.RunID)
			}
			db.err = nil
			result, err = service.RecoverExpiredRunLeases(ctx, tomorrow)
			if len(result.RequeuedRuns) != 1 || err != nil {
				t.Errorf("sent again: %v, error: %v, want the run", result.RequeuedRuns, err)
			}
		})
	}
}

func TestServiceRecoverExpiredRunLeasesLeavesRunningLeaselessRunAlone(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Running leaseless run",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "legacy leaseless run",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "legacy"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	if _, err := mem.UpdateRunStatus(ctx, run.RunID, domain.RunStatusRunning, "", ""); err != nil {
		t.Fatalf("UpdateRunStatus: %v", err)
	}
	drainJobs(bus)
	drainRunEvents(bus)

	result, err := service.RecoverExpiredRunLeases(ctx, RecoverExpiredRunLeasesRequest{
		Now:    domain.Now().Add(10 * time.Minute),
		Reason: "automatic expired run lease recovery",
		Limit:  100,
	})
	if err != nil {
		t.Fatalf("RecoverExpiredRunLeases: %v", err)
	}
	if len(result.RequeuedRuns) != 0 {
		t.Fatalf("running leaseless run was requeued: %+v", result.RequeuedRuns)
	}
}

func TestServiceRequeueOfAJobThatIsTooLarge(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := &failingJobBus{}
	service := NewService(mem, bus)
	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "Long chat"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID, UserID: "user-1", Goal: "Go on.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Go on."}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	bus.jobErr = eventbus.ErrMessageTooLarge

	// A worker may still have the run, so a requeue by hand leaves it as it is.
	if _, err := service.RequeueRun(ctx, RequeueRunRequest{RunID: run.RunID}); !errors.Is(err, ErrJobTooLarge) {
		t.Fatalf("RequeueRun error = %v, want ErrJobTooLarge", err)
	}
	if run, err = mem.GetRun(ctx, run.RunID); err != nil || run.Status != domain.RunStatusQueued {
		t.Fatalf("run after the requeue = %s, %v, want queued", run.Status, err)
	}

	// The recovery knows that no worker has it, and ends it instead of trying forever.
	later := RecoverExpiredRunLeasesRequest{Now: domain.Now().Add(24 * time.Hour), Limit: 10}
	if _, err := service.RecoverExpiredRunLeases(ctx, later); !errors.Is(err, ErrJobTooLarge) {
		t.Fatalf("RecoverExpiredRunLeases error = %v, want ErrJobTooLarge", err)
	}
	if run, err = mem.GetRun(ctx, run.RunID); err != nil || run.Status != domain.RunStatusFailed || run.Error != ErrJobTooLarge.Error() {
		t.Fatalf("run after the recovery = %s %q, %v, want failed with the reason", run.Status, run.Error, err)
	}
	attempts := len(bus.jobs)
	if _, err := service.RecoverExpiredRunLeases(ctx, later); err != nil || len(bus.jobs) != attempts {
		t.Fatalf("second recovery sent %d jobs, %v, want none", len(bus.jobs)-attempts, err)
	}
}

// A4(2): an expired lease alone must NOT requeue a run whose worker is still
// emitting progress events (e.g. the control plane was briefly unreachable
// so renewals failed, but computation continued).
func TestServiceRecoverExpiredLeaseVetoedByFreshWorkerProgress(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)
	base := time.Date(2026, 7, 1, 12, 0, 0, 0, time.UTC)

	thread, _ := service.CreateThread(ctx, CreateThreadRequest{UserID: "u", Title: "t"})
	run, err := service.CreateRun(ctx, CreateRunRequest{ThreadID: thread.ThreadID, UserID: "u", Goal: "g"})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainJobs(bus)
	drainRunEvents(bus)
	if _, err := mem.AcquireRunLease(ctx, domain.AcquireRunLeaseInput{
		RunID: run.RunID, WorkerID: "w1", TTL: time.Minute, Now: base,
	}); err != nil {
		t.Fatalf("AcquireRunLease: %v", err)
	}
	now := base.Add(5 * time.Minute) // lease long expired
	// Fresh worker progress 30s ago.
	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID: "evt-progress-1", RunID: run.RunID, ThreadID: thread.ThreadID,
		EventKind: "message.delta", TS: now.Add(-30 * time.Second), Message: "delta",
	}); err != nil {
		t.Fatalf("IngestRunEvent: %v", err)
	}
	result, err := service.RecoverExpiredRunLeases(ctx, RecoverExpiredRunLeasesRequest{
		Now: now, Limit: 100, WorkerHeartbeatStaleAfter: 2 * time.Minute,
	})
	if err != nil {
		t.Fatalf("RecoverExpiredRunLeases: %v", err)
	}
	if len(result.RequeuedRuns) != 0 {
		t.Fatalf("requeued = %+v, want none while progress is fresh", result.RequeuedRuns)
	}
	// Later pass: progress is now stale -> the expired lease is reclaimed.
	later := now.Add(10 * time.Minute)
	result, err = service.RecoverExpiredRunLeases(ctx, RecoverExpiredRunLeasesRequest{
		Now: later, Limit: 100, WorkerHeartbeatStaleAfter: 2 * time.Minute,
	})
	if err != nil {
		t.Fatalf("RecoverExpiredRunLeases(later): %v", err)
	}
	if len(result.RequeuedRuns) != 1 {
		t.Fatalf("requeued = %+v, want the dead run reclaimed once progress went stale", result.RequeuedRuns)
	}
}

// A6: a running run with NO lease, stale dispatch, and no worker progress is
// a zombie and must be reclaimed; fresh progress vetoes.
func TestServiceRecoverReclaimsLeaselessZombieRun(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, _ := service.CreateThread(ctx, CreateThreadRequest{UserID: "u", Title: "t"})
	run, err := service.CreateRun(ctx, CreateRunRequest{ThreadID: thread.ThreadID, UserID: "u", Goal: "g"})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainJobs(bus)
	drainRunEvents(bus)
	if _, err := mem.UpdateRunStatus(ctx, run.RunID, domain.RunStatusRunning, "", ""); err != nil {
		t.Fatalf("UpdateRunStatus: %v", err)
	}
	// No lease exists. Dispatch happened "now" (real clock at CreateRun).
	// Within the grace window: not reclaimed.
	soon := domain.Now().Add(5 * time.Minute)
	result, err := service.RecoverExpiredRunLeases(ctx, RecoverExpiredRunLeasesRequest{
		Now: soon, Limit: 100, WorkerHeartbeatStaleAfter: 2 * time.Minute,
	})
	if err != nil {
		t.Fatalf("RecoverExpiredRunLeases: %v", err)
	}
	if len(result.RequeuedRuns) != 0 {
		t.Fatalf("requeued = %+v, want none inside the zombie grace window", result.RequeuedRuns)
	}
	// Past the grace with no progress: reclaimed.
	later := domain.Now().Add(20 * time.Minute)
	result, err = service.RecoverExpiredRunLeases(ctx, RecoverExpiredRunLeasesRequest{
		Now: later, Limit: 100, WorkerHeartbeatStaleAfter: 2 * time.Minute,
	})
	if err != nil {
		t.Fatalf("RecoverExpiredRunLeases(later): %v", err)
	}
	if len(result.RequeuedRuns) != 1 {
		t.Fatalf("requeued = %+v, want the zombie reclaimed after grace", result.RequeuedRuns)
	}
}
