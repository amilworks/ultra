package runcontrol

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestServiceCancelRunPersistsDurableCancellationWhenCancelSignalFails(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := &failingCancelBus{cancelErr: errors.New("nats unavailable")}
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Cancel transport failure",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Run until explicitly stopped.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Run until explicitly stopped."}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	bus.events = nil

	canceled, err := service.CancelRun(ctx, CancelRunRequest{RunID: run.RunID, Reason: "user stop"})
	if err != nil {
		t.Fatalf("CancelRun should persist durable cancellation despite NATS signal failure: %v", err)
	}
	if canceled.Status != domain.RunStatusCanceled {
		t.Fatalf("run status = %s, want canceled", canceled.Status)
	}
	updated, err := mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	if updated.Status != domain.RunStatusCanceled {
		t.Fatalf("stored run status = %s, want canceled", updated.Status)
	}
	events, err := mem.ListRunEvents(ctx, run.RunID, 10)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	foundCanceled := false
	for _, event := range events {
		if event.EventKind == "run.canceled" {
			foundCanceled = true
		}
	}
	if !foundCanceled {
		t.Fatalf("events = %+v, want durable run.canceled event despite cancel signal failure", events)
	}
	if len(bus.cancellations) != 1 {
		t.Fatalf("cancel attempts = %d, want exactly one attempted signal", len(bus.cancellations))
	}
	if len(bus.events) != 1 || bus.events[0].EventKind != "run.canceled" {
		t.Fatalf("fanout events = %+v, want run.canceled fanout before best-effort cancel signal", bus.events)
	}
}

func TestServiceCancelRunPersistsDurableCancellationWhenRunEventFanoutFails(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := &failingRunEventBus{eventErr: errors.New("event fanout unavailable")}
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Cancel fanout failure",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Run until explicitly stopped.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Run until explicitly stopped."}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	bus.events = nil

	canceled, err := service.CancelRun(ctx, CancelRunRequest{RunID: run.RunID, Reason: "user stop"})
	if err != nil {
		t.Fatalf("CancelRun should not fail when run-event fanout fails after durable cancel: %v", err)
	}
	if canceled.Status != domain.RunStatusCanceled {
		t.Fatalf("run status = %s, want canceled", canceled.Status)
	}
	if len(bus.events) != 1 || bus.events[0].EventKind != "run.canceled" {
		t.Fatalf("fanout attempts = %+v, want one run.canceled fanout attempt", bus.events)
	}
	if len(bus.cancellations) != 1 || bus.cancellations[0].RunID != run.RunID {
		t.Fatalf("cancel attempts = %+v, want cancel interrupt attempted after durable event", bus.cancellations)
	}
}

func TestServiceCancelRunDoesNotMarkCanceledWhenCanceledEventAppendFails(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := &failingAppendEventStore{
		MemoryStore: store.NewMemoryStore(),
		matchKind:   "run.canceled",
		err:         errors.New("event store unavailable"),
	}
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Cancel event append failure",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Run until explicitly stopped.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Run until explicitly stopped."}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}

	if _, err := service.CancelRun(ctx, CancelRunRequest{RunID: run.RunID, Reason: "user stop"}); err == nil {
		t.Fatalf("CancelRun error = nil, want event append error")
	}
	updated, err := mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	if updated.Status == domain.RunStatusCanceled {
		t.Fatalf("run status = %s, want non-terminal because run.canceled was not durable", updated.Status)
	}
	events, err := mem.ListRunEvents(ctx, run.RunID, 10)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	for _, event := range events {
		if event.EventKind == "run.canceled" {
			t.Fatalf("run.canceled event should not be persisted when append fails: %+v", events)
		}
	}
	select {
	case cancel := <-bus.Cancellations():
		t.Fatalf("cancel signal = %+v, want none because run.canceled was not durable", cancel)
	default:
	}
}

func TestServiceCancelRunUsesWorkerCompatibleCanceledEventID(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Cancel idempotency",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Run until canceled.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Run until canceled."}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainRunEvents(bus)

	canceled, err := service.CancelRun(ctx, CancelRunRequest{RunID: run.RunID, Reason: "user stop"})
	if err != nil {
		t.Fatalf("CancelRun: %v", err)
	}
	if canceled.Status != domain.RunStatusCanceled {
		t.Fatalf("run status = %s, want canceled", canceled.Status)
	}
	select {
	case event := <-bus.Events():
		if event.EventID != "evt_"+run.RunID+"_canceled" || event.EventKind != "run.canceled" {
			t.Fatalf("cancel fanout event = %+v, want deterministic run.canceled", event)
		}
	case <-time.After(time.Second):
		t.Fatalf("expected cancel fanout event")
	}

	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt_" + run.RunID + "_canceled",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.canceled",
		Message:   "worker replay should not create a new terminal event",
		Payload:   domain.JSONMap{"reason": "worker observed cancel"},
	}); err != nil {
		t.Fatalf("IngestRunEvent duplicate canceled: %v", err)
	}
	events, err := mem.ListRunEvents(ctx, run.RunID, 20)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	var canceledEvents int
	for _, event := range events {
		if event.EventID == "evt_"+run.RunID+"_canceled" {
			canceledEvents++
		}
	}
	if canceledEvents != 1 {
		t.Fatalf("canceled event count = %d, want 1; events=%+v", canceledEvents, events)
	}
	select {
	case event := <-bus.Events():
		if event.EventID != "evt_"+run.RunID+"_canceled" || event.Payload["reason"] != "user stop" {
			t.Fatalf("duplicate cancel fanout = %+v, want stored control-plane event", event)
		}
	case <-time.After(time.Second):
		t.Fatalf("expected duplicate worker cancel to fan out stored event")
	}
}

// A4(3): a worker that outlived a control-plane outage revives its EXPIRED
// lease by token; once recovery cleared the lease, renewal conflicts.
func TestServiceRenewRunLeaseRevivesExpiredLeaseByToken(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	service := NewService(mem, eventbus.NewMemoryBus())
	base := time.Date(2026, 7, 1, 12, 0, 0, 0, time.UTC)

	thread, _ := service.CreateThread(ctx, CreateThreadRequest{UserID: "u", Title: "t"})
	run, _ := service.CreateRun(ctx, CreateRunRequest{ThreadID: thread.ThreadID, UserID: "u", Goal: "g"})
	lease, err := mem.AcquireRunLease(ctx, domain.AcquireRunLeaseInput{
		RunID: run.RunID, WorkerID: "w1", TTL: time.Minute, Now: base,
	})
	if err != nil {
		t.Fatalf("AcquireRunLease: %v", err)
	}
	expiredNow := base.Add(10 * time.Minute)
	renewed, err := service.RenewRunLease(ctx, RenewRunLeaseRequest{
		RunID: run.RunID, LeaseToken: lease.LeaseToken, TTL: 10 * time.Minute, Now: expiredNow,
	})
	if err != nil {
		t.Fatalf("RenewRunLease of expired lease with matching token must succeed: %v", err)
	}
	if !renewed.LeaseExpiresAt.After(expiredNow) {
		t.Fatalf("revived lease expires %v, want after %v", renewed.LeaseExpiresAt, expiredNow)
	}
	// Cleared lease (requeue path) -> renewal must conflict.
	if _, _, err := mem.ClearRunLease(ctx, run.RunID); err != nil {
		t.Fatalf("ClearRunLease: %v", err)
	}
	_, err = service.RenewRunLease(ctx, RenewRunLeaseRequest{
		RunID: run.RunID, LeaseToken: lease.LeaseToken, TTL: time.Minute, Now: expiredNow,
	})
	if !errors.Is(err, store.ErrConflict) {
		t.Fatalf("renewal after ClearRunLease = %v, want ErrConflict (authoritative stop)", err)
	}
}

// Cancel and requeue append control-plane events to a LIVE run whose worker is
// already past sequencer seeding. They must never claim a worker
// source_sequence slot: a defaulted claim either collides with an existing
// worker stamp (the append itself 409s, so the cancel/requeue FAILS) or steals
// the worker's next stamp (ingest silently drops that worker event).
func TestCancelAndRequeueEventsClaimNoWorkerSourceSequence(t *testing.T) {
	t.Parallel()
	ctx, mem, service, run := newSteeringFixture(t)

	if _, err := service.RequeueRun(ctx, RequeueRunRequest{RunID: run.RunID, Reason: "expired lease"}); err != nil {
		t.Fatalf("RequeueRun: %v", err)
	}
	if _, err := service.CancelRun(ctx, CancelRunRequest{RunID: run.RunID, Reason: "user stop"}); err != nil {
		t.Fatalf("CancelRun: %v", err)
	}

	events, err := mem.ListRunEvents(ctx, run.RunID, 100)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	sawCanceled, sawRequeued := false, false
	for _, event := range events {
		switch event.EventKind {
		case "run.canceled":
			sawCanceled = true
			if event.SourceSequence != 0 {
				t.Fatalf("run.canceled claimed source_sequence %d — worker slot theft", event.SourceSequence)
			}
		case "run.requeued":
			sawRequeued = true
			if event.SourceSequence != 0 {
				t.Fatalf("run.requeued claimed source_sequence %d — worker slot theft", event.SourceSequence)
			}
		}
	}
	if !sawCanceled || !sawRequeued {
		t.Fatalf("events missing run.canceled (%v) or run.requeued (%v)", sawCanceled, sawRequeued)
	}
}
