package runcontrol

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestServiceIngestRunHeartbeatMarksRunRunning(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Heartbeat thread",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "long silent compute",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "long silent compute"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainRunEvents(bus)

	event, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt-heartbeat-1",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.heartbeat",
		EventType: "run",
		NodeName:  "worker",
		Level:     "info",
		Message:   "Worker heartbeat.",
		Payload:   domain.JSONMap{"status": "alive"},
	})
	if err != nil {
		t.Fatalf("IngestRunEvent heartbeat: %v", err)
	}
	if event.EventKind != "run.heartbeat" {
		t.Fatalf("event kind = %s, want run.heartbeat", event.EventKind)
	}
	updated, err := mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	if updated.Status != domain.RunStatusRunning {
		t.Fatalf("status = %s, want running", updated.Status)
	}
	if updated.StartedAt == nil {
		t.Fatalf("heartbeat should initialize StartedAt")
	}
}

func TestServiceIngestRunEventUpdatesLifecycleAndArtifacts(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "ingest"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "ingest",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "ingest"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainRunEvents(bus)

	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt-start",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.started",
		Payload:   domain.JSONMap{"status": "running"},
	}); err != nil {
		t.Fatalf("IngestRunEvent started: %v", err)
	}
	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt-artifact",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "artifact.created",
		Message:   "Report",
		Payload: domain.JSONMap{
			"artifact_id": "artifact-python",
			"kind":        "report",
			"path":        "outputs/report.md",
			"title":       "Report",
			"mime_type":   "text/markdown",
			"size_bytes":  42,
			"sha256":      "abc123",
			"tool_name":   "save_report_output",
			"output_id":   "out-report",
		},
	}); err != nil {
		t.Fatalf("IngestRunEvent artifact: %v", err)
	}
	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt-complete",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.completed",
		Message:   "done",
		Payload:   domain.JSONMap{"response_text": "done"},
	}); err != nil {
		t.Fatalf("IngestRunEvent completed: %v", err)
	}

	updated, err := mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	if updated.Status != domain.RunStatusSucceeded || updated.ResponseText != "done" {
		t.Fatalf("updated run = %+v, want succeeded with response text", updated)
	}
	artifacts, err := mem.ListRunArtifactsForUser(ctx, run.RunID, run.UserID, 10)
	if err != nil {
		t.Fatalf("ListRunArtifactsForUser: %v", err)
	}
	if len(artifacts) != 1 || artifacts[0].Path != "outputs/report.md" {
		t.Fatalf("artifacts = %+v, want ingested artifact", artifacts)
	}
	if artifacts[0].ArtifactID != "artifact-python" {
		t.Fatalf("artifact id = %q, want Python artifact id", artifacts[0].ArtifactID)
	}
	if artifacts[0].Metadata["output_id"] != "out-report" {
		t.Fatalf("artifact metadata = %+v, want output id preserved", artifacts[0].Metadata)
	}
}

func TestServiceIngestRunEventWaitsForSourceSequencePredecessor(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "ordering"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "preserve source order",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "go"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainRunEvents(bus)

	completed := domain.AppendRunEventInput{
		EventID:        "evt-ordering-000004",
		RunID:          run.RunID,
		ThreadID:       thread.ThreadID,
		EventKind:      "run.completed",
		SourceSequence: 4,
		Payload:        domain.JSONMap{"response_text": "done"},
	}
	if _, err := service.IngestRunEvent(ctx, completed); !errors.Is(err, ErrRunEventPredecessorPending) {
		t.Fatalf("IngestRunEvent completed before predecessors err = %v, want ErrRunEventPredecessorPending", err)
	}
	current, err := mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	if current.Status != domain.RunStatusQueued {
		t.Fatalf("run status = %s, want queued until source predecessors arrive", current.Status)
	}

	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:        "evt-ordering-000002",
		RunID:          run.RunID,
		ThreadID:       thread.ThreadID,
		EventKind:      "run.started",
		SourceSequence: 2,
	}); err != nil {
		t.Fatalf("IngestRunEvent source sequence 2: %v", err)
	}
	if _, err := service.IngestRunEvent(ctx, completed); !errors.Is(err, ErrRunEventPredecessorPending) {
		t.Fatalf("IngestRunEvent completed before sequence 3 err = %v, want ErrRunEventPredecessorPending", err)
	}
	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:        "evt-ordering-000003",
		RunID:          run.RunID,
		ThreadID:       thread.ThreadID,
		EventKind:      "message.delta",
		SourceSequence: 3,
		Message:        "almost done",
	}); err != nil {
		t.Fatalf("IngestRunEvent source sequence 3: %v", err)
	}
	if _, err := service.IngestRunEvent(ctx, completed); err != nil {
		t.Fatalf("IngestRunEvent completed after predecessors: %v", err)
	}

	current, err = mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun after completed: %v", err)
	}
	if current.Status != domain.RunStatusSucceeded {
		t.Fatalf("run status = %s, want succeeded after ordered terminal event", current.Status)
	}
	events, err := mem.ListRunEventsAfter(ctx, run.RunID, 0, 10)
	if err != nil {
		t.Fatalf("ListRunEventsAfter: %v", err)
	}
	if len(events) != 4 {
		t.Fatalf("events = %d, want accepted plus 3 worker events", len(events))
	}
	for index, event := range events {
		wantSourceSequence := int64(index + 1)
		if event.SourceSequence != wantSourceSequence {
			t.Fatalf("event %d source sequence = %d, want %d (events=%+v)", index, event.SourceSequence, wantSourceSequence, events)
		}
	}
}

func TestServiceIngestRunCompletedFailsClosedForEmptyVisibleResponse(t *testing.T) {
	t.Parallel()
	const wantFailure = "Deep Agents worker completed without a user-visible response."
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-empty-response",
		Title:  "empty response defense",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-empty-response",
		Goal:     "Can you provide some real computations on delta attention?",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Can you provide some real computations on delta attention?"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainJobs(bus)
	drainRunEvents(bus)

	completed := domain.AppendRunEventInput{
		EventID:        "evt-empty-visible-completed",
		SourceSequence: 2,
		RunID:          run.RunID,
		ThreadID:       thread.ThreadID,
		EventKind:      "run.completed",
		EventType:      "run",
		Message:        "  ",
		Payload:        domain.JSONMap{"response_text": "  "},
	}
	first, err := service.IngestRunEvent(ctx, completed)
	if err != nil {
		t.Fatalf("IngestRunEvent empty completed: %v", err)
	}
	duplicate, err := service.IngestRunEvent(ctx, completed)
	if err != nil {
		t.Fatalf("IngestRunEvent duplicate empty completed: %v", err)
	}
	for _, event := range []domain.RunEventRecord{first, duplicate} {
		if event.EventID != completed.EventID || event.SourceSequence != completed.SourceSequence || event.EventKind != "run.failed" {
			t.Fatalf("normalized terminal event = %+v, want same event id stored as run.failed", event)
		}
		if got := stringFromPayload(event.Payload, "error"); got != wantFailure {
			t.Fatalf("normalized terminal error = %q, want %q", got, wantFailure)
		}
	}
	for delivery := 0; delivery < 2; delivery++ {
		select {
		case event := <-bus.Events():
			if event.EventID != completed.EventID || event.SourceSequence != completed.SourceSequence || event.EventKind != "run.failed" {
				t.Fatalf("fanout delivery %d = %+v, want normalized run.failed", delivery, event)
			}
		case <-time.After(time.Second):
			t.Fatalf("timed out waiting for normalized failure fanout delivery %d", delivery)
		}
	}

	stored, err := mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	if stored.Status != domain.RunStatusFailed || stored.Error != wantFailure {
		t.Fatalf("stored run = %+v, want failed with empty-response error", stored)
	}
	if stored.ResponseText != "" {
		t.Fatalf("stored response = %q, want empty", stored.ResponseText)
	}
	events, err := mem.ListRunEventsAfter(ctx, run.RunID, 0, 10)
	if err != nil {
		t.Fatalf("ListRunEventsAfter: %v", err)
	}
	if len(events) != 2 || events[1].EventKind != "run.failed" {
		t.Fatalf("stored events = %+v, want accepted then normalized run.failed", events)
	}
	messages, err := mem.ListThreadMessages(ctx, thread.ThreadID)
	if err != nil {
		t.Fatalf("ListThreadMessages: %v", err)
	}
	if len(messages) != 1 || messages[0].Role != "user" {
		t.Fatalf("thread messages = %+v, want only the original user message", messages)
	}
}

func TestServiceIngestRunCompletedPreservesEmptyInternalCompletion(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-internal-empty",
		Title:  "internal empty response",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-internal-empty",
		Goal:     "Internal tool handoff.",
		Messages: []domain.ThreadMessage{{Role: "tool", Content: "Internal tool handoff."}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	if !isInternalRunRecord(run) {
		t.Fatalf("run metadata = %+v, want explicit internal run", run.Metadata)
	}
	drainJobs(bus)

	event, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt-empty-internal-completed",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.completed",
		EventType: "run",
		Payload:   domain.JSONMap{"response_text": ""},
	})
	if err != nil {
		t.Fatalf("IngestRunEvent internal completed: %v", err)
	}
	if event.EventKind != "run.completed" {
		t.Fatalf("internal terminal event kind = %q, want run.completed", event.EventKind)
	}
	stored, err := mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	if stored.Status != domain.RunStatusSucceeded || stored.ResponseText != "" {
		t.Fatalf("stored internal run = %+v, want succeeded with empty response", stored)
	}
}

func TestServiceIngestRunCompletedPreservesLegacyMessageResponse(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-legacy-message",
		Title:  "legacy completion message",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-legacy-message",
		Goal:     "Return an answer.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Return an answer."}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainJobs(bus)

	event, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt-legacy-message-completed",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.completed",
		EventType: "run",
		Message:   "Legacy worker answer.",
		Payload:   domain.JSONMap{},
	})
	if err != nil {
		t.Fatalf("IngestRunEvent legacy completed: %v", err)
	}
	if event.EventKind != "run.completed" {
		t.Fatalf("legacy terminal event kind = %q, want run.completed", event.EventKind)
	}
	stored, err := mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	if stored.Status != domain.RunStatusSucceeded || stored.ResponseText != "Legacy worker answer." {
		t.Fatalf("stored legacy run = %+v, want succeeded with message response", stored)
	}
}

func TestServiceIngestRunCompletedFailsClosedForEmptyVisibleResponseInPostgres(t *testing.T) {
	ctx := context.Background()
	pg := newPostgresStore(t)
	service := NewService(pg, eventbus.NewMemoryBus())
	userID := "user-empty-response-" + domain.NewID("test")

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: userID,
		Title:  "postgres empty response defense",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   userID,
		Goal:     "Can you provide some real computations on delta attention?",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Can you provide some real computations on delta attention?"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	completed := domain.AppendRunEventInput{
		EventID:        "evt-" + run.RunID + "-empty-completed",
		SourceSequence: 2,
		RunID:          run.RunID,
		ThreadID:       thread.ThreadID,
		EventKind:      "run.completed",
		EventType:      "run",
		Payload:        domain.JSONMap{"response_text": ""},
	}
	first, err := service.IngestRunEvent(ctx, completed)
	if err != nil {
		t.Fatalf("IngestRunEvent empty completed: %v", err)
	}
	duplicate, err := service.IngestRunEvent(ctx, completed)
	if err != nil {
		t.Fatalf("IngestRunEvent duplicate empty completed: %v", err)
	}
	if first.EventKind != "run.failed" || duplicate.EventKind != "run.failed" {
		t.Fatalf("terminal events = %s/%s, want idempotent run.failed", first.EventKind, duplicate.EventKind)
	}
	if first.EventID != completed.EventID || duplicate.EventID != completed.EventID || first.SourceSequence != completed.SourceSequence || duplicate.SourceSequence != completed.SourceSequence {
		t.Fatalf("terminal replay identities = %+v/%+v, want original event id and source sequence", first, duplicate)
	}
	stored, err := pg.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	if stored.Status != domain.RunStatusFailed || stored.Error != emptyFinalResponseFailureMessage {
		t.Fatalf("stored Postgres run = %+v, want failed with empty-response error", stored)
	}
	events, err := pg.ListRunEventsAfter(ctx, run.RunID, 0, 10)
	if err != nil {
		t.Fatalf("ListRunEventsAfter: %v", err)
	}
	if len(events) != 2 || events[1].EventKind != "run.failed" {
		t.Fatalf("stored Postgres events = %+v, want accepted then run.failed", events)
	}
}

func TestServiceIngestRunCompletedPersistsAssistantMessageOnce(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "completed transcript"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Create a durable report.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Create a durable report."}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainJobs(bus)

	completed := domain.AppendRunEventInput{
		EventID:   "evt-completed-transcript",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.completed",
		Payload:   domain.JSONMap{"response_text": "The durable report is ready."},
	}
	if _, err := service.IngestRunEvent(ctx, completed); err != nil {
		t.Fatalf("IngestRunEvent completed: %v", err)
	}
	if _, err := service.IngestRunEvent(ctx, completed); err != nil {
		t.Fatalf("IngestRunEvent duplicate completed: %v", err)
	}

	messages, err := mem.ListThreadMessages(ctx, thread.ThreadID)
	if err != nil {
		t.Fatalf("ListThreadMessages: %v", err)
	}
	if got, want := len(messages), 2; got != want {
		t.Fatalf("persisted messages = %d, want %d: %+v", got, want, messages)
	}
	if messages[0].Role != "user" || messages[0].RunID != run.RunID {
		t.Fatalf("user message = %+v, want run-owned user message", messages[0])
	}
	if messages[1].Role != "assistant" || messages[1].Content != "The durable report is ready." || messages[1].RunID != run.RunID {
		t.Fatalf("assistant message = %+v, want completed response owned by run %s", messages[1], run.RunID)
	}
}

func TestServiceIngestRunCompletedRecordsTokenUsageExactlyOnce(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-tok", Title: "token usage"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-tok",
		Goal:     "Analyze tokens.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Analyze tokens."}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainJobs(bus)

	completed := domain.AppendRunEventInput{
		EventID:   "evt-completed-usage",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.completed",
		Payload: domain.JSONMap{
			"response_text": "Done.",
			// JSON-decoded payloads carry numbers as float64; mirror that here.
			"usage": domain.JSONMap{
				"input_tokens":  float64(1200),
				"output_tokens": float64(300),
				"total_tokens":  float64(1500),
				"model":         "deepseek_v4",
			},
		},
	}
	if _, err := service.IngestRunEvent(ctx, completed); err != nil {
		t.Fatalf("IngestRunEvent completed: %v", err)
	}
	// Redeliver the same terminal event; the increment must not double count.
	if _, err := service.IngestRunEvent(ctx, completed); err != nil {
		t.Fatalf("IngestRunEvent duplicate completed: %v", err)
	}

	stats, err := mem.GetUserTokenUsageStats(ctx, "user-tok")
	if err != nil {
		t.Fatalf("GetUserTokenUsageStats: %v", err)
	}
	if stats.InputTokens != 1200 || stats.OutputTokens != 300 || stats.TotalTokens != 1500 {
		t.Fatalf("lifetime usage = %+v, want single-count 1200/300/1500", stats)
	}
	if stats.PeakDailyTotal != 1500 {
		t.Fatalf("peak daily total = %d, want 1500", stats.PeakDailyTotal)
	}

	daily, err := mem.ListUserTokenUsageDaily(ctx, "user-tok", time.Time{})
	if err != nil {
		t.Fatalf("ListUserTokenUsageDaily: %v", err)
	}
	if len(daily) != 1 {
		t.Fatalf("daily rows = %d, want 1: %+v", len(daily), daily)
	}
	if daily[0].TotalTokens != 1500 || daily[0].RunCount != 1 {
		t.Fatalf("daily[0] = %+v, want total 1500 run_count 1", daily[0])
	}
}

func TestServiceIngestRunTokenUsageEventsAreDurableAndFinalizedOnce(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-ledger", Title: "token ledger"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-ledger",
		Goal:     "Analyze tokens.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Analyze tokens."}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainJobs(bus)

	firstUsage := domain.AppendRunEventInput{
		EventID:   "evt-usage-call-1",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.token_usage",
		EventType: "run",
		Payload: domain.JSONMap{
			"usage_event_id": "model-call-1",
			"input_tokens":   float64(100),
			"output_tokens":  float64(20),
			"total_tokens":   float64(120),
			"model":          "deepseek_v4",
		},
	}
	if _, err := service.IngestRunEvent(ctx, firstUsage); err != nil {
		t.Fatalf("IngestRunEvent first usage: %v", err)
	}
	duplicateUsage := firstUsage
	duplicateUsage.EventID = "evt-usage-call-1-redelivered"
	if _, err := service.IngestRunEvent(ctx, duplicateUsage); err != nil {
		t.Fatalf("IngestRunEvent duplicate usage: %v", err)
	}
	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt-usage-call-2",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.token_usage",
		EventType: "run",
		Payload: domain.JSONMap{
			"usage_event_id": "model-call-2",
			"input_tokens":   float64(50),
			"output_tokens":  float64(10),
			"total_tokens":   float64(60),
			"model":          "deepseek_v4",
		},
	}); err != nil {
		t.Fatalf("IngestRunEvent second usage: %v", err)
	}
	completed := domain.AppendRunEventInput{
		EventID:   "evt-ledger-completed",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.completed",
		Payload: domain.JSONMap{
			"response_text": "Done.",
		},
	}
	if _, err := service.IngestRunEvent(ctx, completed); err != nil {
		t.Fatalf("IngestRunEvent completed: %v", err)
	}
	if _, err := service.IngestRunEvent(ctx, completed); err != nil {
		t.Fatalf("IngestRunEvent duplicate completed: %v", err)
	}

	stats, err := mem.GetUserTokenUsageStats(ctx, "user-ledger")
	if err != nil {
		t.Fatalf("GetUserTokenUsageStats: %v", err)
	}
	if stats.InputTokens != 150 || stats.OutputTokens != 30 || stats.TotalTokens != 180 {
		t.Fatalf("lifetime usage = %+v, want deduped ledger total 150/30/180", stats)
	}
	daily, err := mem.ListUserTokenUsageDaily(ctx, "user-ledger", time.Time{})
	if err != nil {
		t.Fatalf("ListUserTokenUsageDaily: %v", err)
	}
	if len(daily) != 1 {
		t.Fatalf("daily rows = %d, want 1: %+v", len(daily), daily)
	}
	if daily[0].TotalTokens != 180 || daily[0].RunCount != 1 {
		t.Fatalf("daily[0] = %+v, want total 180 run_count 1", daily[0])
	}
}

func TestServiceIngestRunCompletedRecordsTokenUsageInPostgres(t *testing.T) {
	ctx := context.Background()
	pg := newPostgresStore(t)
	service := NewService(pg, eventbus.NewMemoryBus())

	userID := fmt.Sprintf("rc-tok-%d", time.Now().UnixNano())
	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: userID, Title: "pg token usage"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   userID,
		Goal:     "Analyze tokens.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Analyze tokens."}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}

	completed := domain.AppendRunEventInput{
		EventID:   fmt.Sprintf("evt-%s-completed", run.RunID),
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.completed",
		Payload: domain.JSONMap{
			"response_text": "Done.",
			"usage": domain.JSONMap{
				"input_tokens":  float64(1200),
				"output_tokens": float64(300),
				"total_tokens":  float64(1500),
				"model":         "deepseek_v4",
			},
		},
	}
	if _, err := service.IngestRunEvent(ctx, completed); err != nil {
		t.Fatalf("IngestRunEvent completed: %v", err)
	}
	// Redeliver: the increment must remain single-counted through live Postgres.
	if _, err := service.IngestRunEvent(ctx, completed); err != nil {
		t.Fatalf("IngestRunEvent duplicate: %v", err)
	}

	stats, err := pg.GetUserTokenUsageStats(ctx, userID)
	if err != nil {
		t.Fatalf("GetUserTokenUsageStats: %v", err)
	}
	if stats.InputTokens != 1200 || stats.OutputTokens != 300 || stats.TotalTokens != 1500 {
		t.Fatalf("postgres lifetime usage = %+v, want single-count 1200/300/1500", stats)
	}
	if stats.PeakDailyTotal != 1500 {
		t.Fatalf("postgres peak daily = %d, want 1500", stats.PeakDailyTotal)
	}
}

func TestServiceIngestRunCompletedAppliesFirstGeneratedThreadTitle(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Run RareSpot on this prairie dog image and summarize burrow detections.",
		Metadata: domain.JSONMap{
			"frontend_bridge": "v2-chat",
			"title_state": domain.JSONMap{
				"source":   "auto",
				"strategy": "initial_request",
			},
		},
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Run RareSpot on this prairie dog image and summarize burrow detections.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Run RareSpot on this prairie dog image and summarize burrow detections."}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainJobs(bus)

	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt-title-completed",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.completed",
		Payload: domain.JSONMap{
			"response_text":      "RareSpot completed.",
			"conversation_title": "RareSpot Prairie Dog Analysis",
			"title_generation":   domain.JSONMap{"strategy": "llm", "model": "deepseek_v4"},
		},
	}); err != nil {
		t.Fatalf("IngestRunEvent completed: %v", err)
	}

	updated, err := mem.GetThread(ctx, thread.ThreadID)
	if err != nil {
		t.Fatalf("GetThread: %v", err)
	}
	if updated.Title != "RareSpot Prairie Dog Analysis" {
		t.Fatalf("thread title = %q, want generated title", updated.Title)
	}
	titleState, ok := updated.Metadata["title_state"].(domain.JSONMap)
	if !ok {
		t.Fatalf("title_state = %#v, want metadata map", updated.Metadata["title_state"])
	}
	if titleState["source"] != "generated" || titleState["run_id"] != run.RunID || titleState["strategy"] != "llm" {
		t.Fatalf("title_state = %+v, want generated metadata for run", titleState)
	}

	secondRun, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Follow up.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Follow up."}},
	})
	if err != nil {
		t.Fatalf("CreateRun second: %v", err)
	}
	drainJobs(bus)
	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt-title-second-completed",
		RunID:     secondRun.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.completed",
		Payload: domain.JSONMap{
			"response_text":      "Second run done.",
			"conversation_title": "Generic Follow Up",
			"title_generation":   domain.JSONMap{"strategy": "llm", "model": "deepseek_v4"},
		},
	}); err != nil {
		t.Fatalf("IngestRunEvent second completed: %v", err)
	}
	sticky, err := mem.GetThread(ctx, thread.ThreadID)
	if err != nil {
		t.Fatalf("GetThread sticky: %v", err)
	}
	if sticky.Title != "RareSpot Prairie Dog Analysis" {
		t.Fatalf("thread title after second completion = %q, want first generated title to stay sticky", sticky.Title)
	}
}

func TestServiceIngestRunEventIsIdempotentForDuplicateWorkerEvents(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "duplicate events"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "duplicate events",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainRunEvents(bus)

	input := domain.AppendRunEventInput{
		EventID:   "evt-artifact",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "artifact.created",
		Message:   "Plot",
		Payload: domain.JSONMap{
			"artifact_id": "artifact-python",
			"kind":        "figure",
			"path":        "outputs/plot.png",
			"title":       "Plot",
			"mime_type":   "image/png",
			"size_bytes":  123,
			"sha256":      "abc123",
		},
	}
	if _, err := service.IngestRunEvent(ctx, input); err != nil {
		t.Fatalf("IngestRunEvent first: %v", err)
	}
	drainRunEvents(bus)
	if _, err := service.IngestRunEvent(ctx, input); err != nil {
		t.Fatalf("IngestRunEvent duplicate: %v", err)
	}

	events, err := mem.ListRunEvents(ctx, run.RunID, 20)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	var artifactEvents int
	for _, event := range events {
		if event.EventID == "evt-artifact" {
			artifactEvents++
		}
	}
	if artifactEvents != 1 {
		t.Fatalf("artifact event count = %d, want 1; events=%+v", artifactEvents, events)
	}
	artifacts, err := mem.ListRunArtifactsForUser(ctx, run.RunID, run.UserID, 20)
	if err != nil {
		t.Fatalf("ListRunArtifactsForUser: %v", err)
	}
	if len(artifacts) != 1 || artifacts[0].ArtifactID != "artifact-python" {
		t.Fatalf("artifacts = %+v, want one Python artifact", artifacts)
	}
	select {
	case event := <-bus.Events():
		if event.EventID != "evt-artifact" || event.EventKind != "artifact.created" {
			t.Fatalf("duplicate fanout event = %+v, want original artifact event", event)
		}
	case <-time.After(time.Second):
		t.Fatalf("expected duplicate event to retry fanout with same event id")
	}
}

func TestServiceIngestDuplicateArtifactEventWithoutArtifactIDCreatesOneArtifact(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "artifact replay"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "artifact replay",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainRunEvents(bus)

	input := domain.AppendRunEventInput{
		EventID:   "evt-artifact-no-id",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "artifact.created",
		Message:   "Plot without artifact id",
		Payload: domain.JSONMap{
			"kind":       "figure",
			"path":       "outputs/plot.png",
			"title":      "Plot",
			"mime_type":  "image/png",
			"size_bytes": 123,
			"sha256":     "abc123",
		},
	}
	if _, err := service.IngestRunEvent(ctx, input); err != nil {
		t.Fatalf("IngestRunEvent first: %v", err)
	}
	if _, err := service.IngestRunEvent(ctx, input); err != nil {
		t.Fatalf("IngestRunEvent duplicate: %v", err)
	}

	artifacts, err := mem.ListRunArtifactsForUser(ctx, run.RunID, run.UserID, 20)
	if err != nil {
		t.Fatalf("ListRunArtifactsForUser: %v", err)
	}
	if len(artifacts) != 1 {
		t.Fatalf("artifacts = %+v, want one artifact after duplicate event replay", artifacts)
	}
	if artifacts[0].ArtifactID != "artifact_evt-artifact-no-id" {
		t.Fatalf("artifact id = %q, want deterministic event-derived id", artifacts[0].ArtifactID)
	}
}

func TestServiceIngestRunEventSerializesConcurrentDuplicateEventIDs(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	base := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	serviceStore := &duplicateEventRaceStore{MemoryStore: base, targetID: "evt-concurrent-duplicate"}
	service := NewService(serviceStore, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "duplicate race"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "duplicate race",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}

	input := domain.AppendRunEventInput{
		EventID:   serviceStore.targetID,
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "message.delta",
		Message:   "duplicate",
	}
	var wg sync.WaitGroup
	errs := make(chan error, 2)
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, err := service.IngestRunEvent(ctx, input)
			errs <- err
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatalf("IngestRunEvent concurrent duplicate: %v", err)
		}
	}
	if serviceStore.overlapped.Load() {
		t.Fatal("two deliveries of one event were stored at the same time")
	}

	events, err := base.ListRunEvents(ctx, run.RunID, 20)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	duplicates := 0
	for _, event := range events {
		if event.EventID == serviceStore.targetID {
			duplicates++
		}
	}
	if duplicates != 1 {
		t.Fatalf("stored duplicate event count = %d, want 1; events=%+v", duplicates, events)
	}
}

func TestServiceIngestDuplicateHeartbeatDoesNotRegressTerminalRun(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "heartbeat replay"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "heartbeat replay",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainRunEvents(bus)

	heartbeat := domain.AppendRunEventInput{
		EventID:   "evt-heartbeat-before-terminal",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.heartbeat",
		Message:   "still working",
	}
	if _, err := service.IngestRunEvent(ctx, heartbeat); err != nil {
		t.Fatalf("IngestRunEvent heartbeat: %v", err)
	}
	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt-terminal-after-heartbeat",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.completed",
		Payload:   domain.JSONMap{"response_text": "done"},
	}); err != nil {
		t.Fatalf("IngestRunEvent completed: %v", err)
	}
	drainRunEvents(bus)

	if _, err := service.IngestRunEvent(ctx, heartbeat); err != nil {
		t.Fatalf("IngestRunEvent duplicate heartbeat: %v", err)
	}

	updated, err := mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	if updated.Status != domain.RunStatusSucceeded {
		t.Fatalf("run status = %s, want succeeded after duplicate pre-terminal heartbeat", updated.Status)
	}
	if updated.ResponseText != "done" {
		t.Fatalf("response text = %q, want terminal response text", updated.ResponseText)
	}
}

func TestServiceIngestDuplicateEventUsesStoredEventForSideEffects(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "duplicate collision"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "duplicate collision",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainRunEvents(bus)

	storedInput := domain.AppendRunEventInput{
		EventID:   "evt-terminal",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.completed",
		Payload:   domain.JSONMap{"response_text": "verified answer"},
	}
	if _, err := service.IngestRunEvent(ctx, storedInput); err != nil {
		t.Fatalf("IngestRunEvent stored: %v", err)
	}
	drainRunEvents(bus)

	mutatedReplay := domain.AppendRunEventInput{
		EventID:   "evt-terminal",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.failed",
		Message:   "mutated replay should not win",
		Payload:   domain.JSONMap{"error": "mutated replay should not corrupt status"},
	}
	if _, err := service.IngestRunEvent(ctx, mutatedReplay); err != nil {
		t.Fatalf("IngestRunEvent duplicate replay: %v", err)
	}

	updated, err := mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	if updated.Status != domain.RunStatusSucceeded {
		t.Fatalf("run status = %s, want succeeded from stored event", updated.Status)
	}
	if updated.ResponseText != "verified answer" {
		t.Fatalf("response text = %q, want stored completed response", updated.ResponseText)
	}
	if updated.Error != "" {
		t.Fatalf("run error = %q, want no error from mutated duplicate payload", updated.Error)
	}
	select {
	case event := <-bus.Events():
		if event.EventID != "evt-terminal" || event.EventKind != "run.completed" {
			t.Fatalf("duplicate fanout event = %+v, want stored completed event", event)
		}
	case <-time.After(time.Second):
		t.Fatalf("expected duplicate replay to fan out stored event")
	}
}

func TestServiceIngestDuplicateArtifactEventDoesNotTrustMutatedReplay(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "artifact replay"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "artifact replay",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainRunEvents(bus)

	storedInput := domain.AppendRunEventInput{
		EventID:   "evt-artifact",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "artifact.created",
		Message:   "Good plot",
		Payload: domain.JSONMap{
			"artifact_id": "artifact-good",
			"kind":        "figure",
			"path":        "outputs/good.png",
			"title":       "Good plot",
			"mime_type":   "image/png",
		},
	}
	if _, err := service.IngestRunEvent(ctx, storedInput); err != nil {
		t.Fatalf("IngestRunEvent stored artifact: %v", err)
	}
	drainRunEvents(bus)

	mutatedReplay := domain.AppendRunEventInput{
		EventID:   "evt-artifact",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "artifact.created",
		Message:   "Bad replay plot",
		Payload: domain.JSONMap{
			"artifact_id": "artifact-bad",
			"kind":        "figure",
			"path":        "outputs/bad.png",
			"title":       "Bad replay plot",
			"mime_type":   "image/png",
		},
	}
	if _, err := service.IngestRunEvent(ctx, mutatedReplay); err != nil {
		t.Fatalf("IngestRunEvent duplicate artifact replay: %v", err)
	}

	artifacts, err := mem.ListRunArtifactsForUser(ctx, run.RunID, run.UserID, 10)
	if err != nil {
		t.Fatalf("ListRunArtifactsForUser: %v", err)
	}
	if len(artifacts) != 1 {
		t.Fatalf("artifact count = %d, want only stored artifact; artifacts=%+v", len(artifacts), artifacts)
	}
	if artifacts[0].ArtifactID != "artifact-good" || artifacts[0].Path != "outputs/good.png" {
		t.Fatalf("artifact = %+v, want stored artifact metadata", artifacts[0])
	}
	select {
	case event := <-bus.Events():
		if event.EventID != "evt-artifact" || event.Payload["artifact_id"] != "artifact-good" {
			t.Fatalf("duplicate fanout event = %+v, want stored artifact event", event)
		}
	case <-time.After(time.Second):
		t.Fatalf("expected duplicate replay to fan out stored artifact event")
	}
}

func TestServiceIngestDuplicateTerminalEventRetriesLifecycleSideEffects(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := &failOnceStatusStore{
		MemoryStore: store.NewMemoryStore(),
		failStatus:  domain.RunStatusSucceeded,
		err:         errors.New("temporary status write failure"),
	}
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "retry terminal"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "retry terminal",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainRunEvents(bus)

	input := domain.AppendRunEventInput{
		EventID:   "evt-complete",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.completed",
		Payload:   domain.JSONMap{"response_text": "final answer"},
	}
	if _, err := service.IngestRunEvent(ctx, input); err == nil {
		t.Fatalf("first IngestRunEvent error = nil, want transient status write failure")
	}
	afterFailure, err := mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun after failure: %v", err)
	}
	if afterFailure.Status == domain.RunStatusSucceeded {
		t.Fatalf("run unexpectedly succeeded after injected status failure: %+v", afterFailure)
	}

	if _, err := service.IngestRunEvent(ctx, input); err != nil {
		t.Fatalf("second IngestRunEvent duplicate should finish lifecycle: %v", err)
	}
	updated, err := mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	if updated.Status != domain.RunStatusSucceeded || updated.ResponseText != "final answer" {
		t.Fatalf("updated run = %+v, want succeeded with response text after duplicate retry", updated)
	}
	events, err := mem.ListRunEvents(ctx, run.RunID, 20)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	var completedEvents int
	for _, event := range events {
		if event.EventID == "evt-complete" {
			completedEvents++
		}
	}
	if completedEvents != 1 {
		t.Fatalf("completed event count = %d, want 1; events=%+v", completedEvents, events)
	}
}

func TestServiceCompletedRunDoesNotPersistAssistantWhenTerminalStatusFails(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := &failOnceStatusStore{
		MemoryStore: store.NewMemoryStore(),
		failStatus:  domain.RunStatusSucceeded,
		err:         errors.New("temporary terminal write failure"),
	}
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "atomic terminal"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "finish atomically",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "finish atomically"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainRunEvents(bus)

	input := domain.AppendRunEventInput{
		EventID:   "evt-atomic-complete",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.completed",
		Payload:   domain.JSONMap{"response_text": "durable answer"},
	}
	if _, err := service.IngestRunEvent(ctx, input); err == nil {
		t.Fatalf("first IngestRunEvent error = nil, want transient terminal write failure")
	}
	messagesAfterFailure, err := mem.ListThreadMessages(ctx, thread.ThreadID)
	if err != nil {
		t.Fatalf("ListThreadMessages after failed terminal write: %v", err)
	}
	if got, want := len(messagesAfterFailure), 1; got != want {
		t.Fatalf("messages after failed terminal write = %d, want %d user-only messages: %+v", got, want, messagesAfterFailure)
	}

	if _, err := service.IngestRunEvent(ctx, input); err != nil {
		t.Fatalf("duplicate completed event should finish atomic terminal write: %v", err)
	}
	messagesAfterRetry, err := mem.ListThreadMessages(ctx, thread.ThreadID)
	if err != nil {
		t.Fatalf("ListThreadMessages after retry: %v", err)
	}
	if got, want := len(messagesAfterRetry), 2; got != want {
		t.Fatalf("messages after retry = %d, want %d user+assistant messages: %+v", got, want, messagesAfterRetry)
	}
	if messagesAfterRetry[1].Role != "assistant" || messagesAfterRetry[1].Content != "durable answer" || messagesAfterRetry[1].RunID != run.RunID {
		t.Fatalf("assistant message after retry = %+v, want durable answer owned by run", messagesAfterRetry[1])
	}
	updated, err := mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun after retry: %v", err)
	}
	if updated.Status != domain.RunStatusSucceeded || updated.ResponseText != "durable answer" {
		t.Fatalf("updated run after retry = %+v, want succeeded with response text", updated)
	}
}

func TestServiceIngestDuplicateTerminalEventRetriesFanoutAfterPublishFailure(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := &failOnceRunEventBus{
		MemoryBus: eventbus.NewMemoryBus(),
		matchKind: "run.completed",
		err:       errors.New("temporary fanout failure"),
	}
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "retry fanout"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "retry fanout",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainRunEvents(bus.MemoryBus)

	input := domain.AppendRunEventInput{
		EventID:   "evt-complete",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.completed",
		Payload:   domain.JSONMap{"response_text": "final answer"},
	}
	if _, err := service.IngestRunEvent(ctx, input); err == nil {
		t.Fatalf("first IngestRunEvent error = nil, want transient fanout failure")
	}
	afterFailure, err := mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun after failure: %v", err)
	}
	if afterFailure.Status != domain.RunStatusSucceeded {
		t.Fatalf("run status = %s, want succeeded even though fanout failed", afterFailure.Status)
	}
	if _, err := service.IngestRunEvent(ctx, input); err != nil {
		t.Fatalf("duplicate terminal IngestRunEvent should retry fanout: %v", err)
	}

	select {
	case event := <-bus.Events():
		if event.EventID != "evt-complete" || event.EventKind != "run.completed" {
			t.Fatalf("fanned event = %+v, want original completed event", event)
		}
	case <-time.After(time.Second):
		t.Fatalf("expected duplicate terminal event to be fanned out after retry")
	}
	events, err := mem.ListRunEvents(ctx, run.RunID, 20)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	var completedEvents int
	for _, event := range events {
		if event.EventID == "evt-complete" {
			completedEvents++
		}
	}
	if completedEvents != 1 {
		t.Fatalf("completed event count = %d, want 1; events=%+v", completedEvents, events)
	}
}

func TestServiceIngestRunEventDropsLateEventsAfterTerminalRun(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "late events"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "late events",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainRunEvents(bus)

	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt-complete",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.completed",
		Payload:   domain.JSONMap{"response_text": "final answer"},
	}); err != nil {
		t.Fatalf("IngestRunEvent completed: %v", err)
	}
	drainRunEvents(bus)

	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt-late",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "message.delta",
		Payload:   domain.JSONMap{"text": "late text"},
	}); err != nil {
		t.Fatalf("IngestRunEvent late: %v", err)
	}

	updated, err := mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	if updated.Status != domain.RunStatusSucceeded || updated.ResponseText != "final answer" {
		t.Fatalf("updated run = %+v, want terminal state preserved", updated)
	}
	events, err := mem.ListRunEvents(ctx, run.RunID, 20)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	for _, event := range events {
		if event.EventID == "evt-late" {
			t.Fatalf("late event should not be persisted after terminal run: %+v", events)
		}
	}
	select {
	case event := <-bus.Events():
		t.Fatalf("late event should not be fanned out: %+v", event)
	default:
	}
}

func TestServiceIngestRunEventDropsUnknownRunEvent(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	event, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt-missing-run-completed",
		RunID:     "run-missing",
		ThreadID:  "thread-missing",
		EventKind: "run.completed",
		Payload:   domain.JSONMap{"response_text": "stale event"},
	})
	if err != nil {
		t.Fatalf("IngestRunEvent missing run error = %v, want stale event dropped", err)
	}
	if event.EventID != "evt-missing-run-completed" || event.RunID != "run-missing" {
		t.Fatalf("dropped event = %+v, want metadata preserved for ack/drop path", event)
	}
}

func TestServiceCompletedRunPersistsAssistantBeforeTerminalStatusVisible(t *testing.T) {
	ctx := context.Background()
	mem := &blockingCompleteRunStore{
		MemoryStore: store.NewMemoryStore(),
		started:     make(chan struct{}),
		release:     make(chan struct{}),
	}
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)
	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Terminal transcript ordering",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Complete with transcript.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Complete with transcript."}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	drainJobs(bus)
	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt_" + run.RunID + "_started",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.started",
	}); err != nil {
		t.Fatalf("IngestRunEvent started: %v", err)
	}

	result := make(chan error, 1)
	go func() {
		_, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
			EventID:   "evt_" + run.RunID + "_completed",
			RunID:     run.RunID,
			ThreadID:  thread.ThreadID,
			EventKind: "run.completed",
			Payload:   domain.JSONMap{"response_text": "terminal answer"},
		})
		result <- err
	}()

	select {
	case <-mem.started:
	case <-time.After(time.Second):
		t.Fatalf("assistant append was not attempted")
	}
	visible, err := mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun while assistant append is blocked: %v", err)
	}
	if visible.Status == domain.RunStatusSucceeded {
		t.Fatalf("run status became succeeded before assistant message append completed")
	}
	close(mem.release)
	select {
	case err := <-result:
		if err != nil {
			t.Fatalf("IngestRunEvent completed: %v", err)
		}
	case <-time.After(time.Second):
		t.Fatalf("completed event did not finish after releasing assistant append")
	}
	terminal, err := mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun terminal: %v", err)
	}
	if terminal.Status != domain.RunStatusSucceeded {
		t.Fatalf("terminal status = %s, want succeeded", terminal.Status)
	}
	messages, err := mem.ListThreadMessages(ctx, thread.ThreadID)
	if err != nil {
		t.Fatalf("ListThreadMessages: %v", err)
	}
	if len(messages) != 2 || messages[1].Role != "assistant" || messages[1].Content != "terminal answer" {
		t.Fatalf("messages = %+v, want user plus assistant terminal answer", messages)
	}
}

func TestServiceIngestRunEventGivesConcurrentDuplicatesOneSequence(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "concurrent duplicates"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "concurrent duplicates",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}

	input := domain.AppendRunEventInput{
		EventID:   "evt-concurrent-duplicate",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "message.delta",
		Message:   "duplicate",
	}
	const workers = 8
	var wg sync.WaitGroup
	results := make(chan domain.RunEventRecord, workers)
	errs := make(chan error, workers)
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			event, err := service.IngestRunEvent(ctx, input)
			results <- event
			errs <- err
		}()
	}
	wg.Wait()
	close(results)
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatalf("IngestRunEvent concurrent duplicate: %v", err)
		}
	}
	var sequence int64
	for event := range results {
		if event.EventID != input.EventID {
			t.Fatalf("event id = %q, want %q", event.EventID, input.EventID)
		}
		if sequence == 0 {
			sequence = event.Sequence
		} else if event.Sequence != sequence {
			t.Fatalf("event sequence = %d, want every caller to observe %d", event.Sequence, sequence)
		}
	}
	events, err := mem.ListRunEvents(ctx, run.RunID, 50)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	stored := 0
	for _, event := range events {
		if event.EventID == input.EventID {
			stored++
		}
	}
	if stored != 1 {
		t.Fatalf("stored duplicate event count = %d, want exactly 1", stored)
	}
}

func TestServiceIngestHeartbeatsThrottleStatusWrites(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	counting := &statusWriteCountingStore{MemoryStore: store.NewMemoryStore()}
	bus := eventbus.NewMemoryBus()
	service := NewService(counting, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "heartbeat throttle"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "heartbeat throttle",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}

	const heartbeats = 5
	for i := 0; i < heartbeats; i++ {
		if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
			EventID:   fmt.Sprintf("evt-heartbeat-throttle-%d", i),
			RunID:     run.RunID,
			ThreadID:  thread.ThreadID,
			EventKind: "run.heartbeat",
			Message:   "heartbeat",
		}); err != nil {
			t.Fatalf("IngestRunEvent heartbeat %d: %v", i, err)
		}
	}

	// The first heartbeat must still transition the queued run to running.
	updated, err := counting.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	if updated.Status != domain.RunStatusRunning {
		t.Fatalf("run status = %s, want running after first heartbeat", updated.Status)
	}
	counting.mu.Lock()
	writes := counting.statusWriteCounts[run.RunID]
	counting.mu.Unlock()
	if writes != 1 {
		t.Fatalf("status writes = %d, want 1 of %d heartbeats inside the throttle window", writes, heartbeats)
	}

	events, err := counting.ListRunEvents(ctx, run.RunID, 50)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	stored := 0
	for _, event := range events {
		if event.EventKind == "run.heartbeat" {
			stored++
		}
	}
	if stored != heartbeats {
		t.Fatalf("stored heartbeats = %d, want all %d events persisted despite throttled status writes", stored, heartbeats)
	}
}

// Fix #3: a successor event whose predecessor is missing must NOT stall
// (ErrRunEventPredecessorPending) when the run is already terminal — the gate
// short-circuits so the normal drop path acks the late event.
func TestServiceIngestTerminalRunMissingPredecessorDropsInsteadOfPending(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	service := NewService(mem, eventbus.NewMemoryBus())
	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "u", Title: "t"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{ThreadID: thread.ThreadID, UserID: "u", Goal: "g"})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	if _, err := mem.UpdateRunStatus(ctx, run.RunID, domain.RunStatusCanceled, "", "done"); err != nil {
		t.Fatalf("UpdateRunStatus: %v", err)
	}
	// SourceSequence=5, predecessor (4) never stored, run terminal.
	_, err = service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:        "evt-late-5",
		SourceSequence: 5,
		RunID:          run.RunID,
		ThreadID:       thread.ThreadID,
		EventKind:      "message.delta",
		Message:        "late",
	})
	if err != nil {
		t.Fatalf("IngestRunEvent returned error (should drop cleanly): %v", err)
	}
	if errors.Is(err, ErrRunEventPredecessorPending) {
		t.Fatal("terminal run successor must not be predecessor-pending")
	}
}

// Fix #3 (negative): an ACTIVE run with a genuinely missing predecessor still
// pends, so legitimate reordering is retried rather than dropped.
func TestServiceIngestActiveRunMissingPredecessorStillPends(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	service := NewService(mem, eventbus.NewMemoryBus())
	thread, _ := service.CreateThread(ctx, CreateThreadRequest{UserID: "u", Title: "t"})
	run, _ := service.CreateRun(ctx, CreateRunRequest{ThreadID: thread.ThreadID, UserID: "u", Goal: "g"})
	_, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:        "evt-5",
		SourceSequence: 5,
		RunID:          run.RunID,
		ThreadID:       thread.ThreadID,
		EventKind:      "message.delta",
	})
	if !errors.Is(err, ErrRunEventPredecessorPending) {
		t.Fatalf("active run missing predecessor: err=%v, want ErrRunEventPredecessorPending", err)
	}
}

// Fix #2a: a source_sequence collision (two event_ids, same run_id+source_sequence)
// must resolve to a clean drop (ack), never a hard error that InProgress-loops.
// Uses live Postgres, which enforces the UNIQUE(run_id, source_sequence) index.
func TestServiceIngestSourceSequenceCollisionDropsNotStalls(t *testing.T) {
	ctx := context.Background()
	pg := newPostgresStore(t)
	service := NewService(pg, eventbus.NewMemoryBus())
	uid := fmt.Sprintf("collide-%d", time.Now().UnixNano())
	thread, err := pg.CreateThread(ctx, domain.CreateThreadInput{UserID: uid, Title: "t"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := pg.CreateRun(ctx, domain.CreateRunInput{ThreadID: thread.ThreadID, UserID: uid, Goal: "g", Messages: []domain.ThreadMessage{{Role: "user", Content: "x"}}})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	evtA := "evt-A-" + uid
	evtB := "evt-B-" + uid

	// First event claims (run, source_sequence=1).
	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID: evtA, SourceSequence: 1, RunID: run.RunID, ThreadID: thread.ThreadID, EventKind: "message.delta", Message: "A",
	}); err != nil {
		t.Fatalf("ingest A: %v", err)
	}
	// Colliding event: different event_id, SAME source_sequence.
	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID: evtB, SourceSequence: 1, RunID: run.RunID, ThreadID: thread.ThreadID, EventKind: "message.delta", Message: "B",
	}); err != nil {
		t.Fatalf("collision ingest must drop cleanly, got error: %v", err)
	}
	// Only event A is stored at source_sequence 1; B was absorbed.
	events, err := pg.ListRunEvents(ctx, run.RunID, 50)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	count := 0
	for _, e := range events {
		if e.SourceSequence == 1 {
			count++
		}
	}
	if count != 1 {
		t.Fatalf("events at source_sequence 1 = %d, want 1 (collision absorbed)", count)
	}
}
