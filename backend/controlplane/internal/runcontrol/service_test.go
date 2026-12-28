package runcontrol

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestServiceCreateRunEmitsAcceptedAndDispatches(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Test thread",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}

	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Run deterministic worker.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Run deterministic worker."}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	if run.Status != domain.RunStatusQueued {
		t.Fatalf("run status = %s, want queued", run.Status)
	}

	events, err := mem.ListRunEvents(ctx, run.RunID, 10)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	if len(events) != 1 || events[0].EventKind != "run.accepted" {
		t.Fatalf("events = %+v, want run.accepted", events)
	}
	if got, want := events[0].EventID, "evt_"+run.RunID+"_accepted"; got != want {
		t.Fatalf("accepted event id = %q, want %q", got, want)
	}

	select {
	case job := <-bus.Jobs():
		if job.RunID != run.RunID || job.ThreadID != thread.ThreadID {
			t.Fatalf("job = %+v, want run/thread ids", job)
		}
	case <-time.After(time.Second):
		t.Fatalf("expected dispatched job")
	}
}

func TestServiceCreateRunStampsRuntimeFacts(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	now := time.Date(2026, time.June, 25, 0, 42, 5, 123456789, time.UTC)
	service := NewServiceWithOptions(mem, bus, ServiceOptions{
		Now: func() time.Time { return now },
		RuntimeFacts: RuntimeFactsConfig{
			ProductName:         "Ultra",
			AppName:             "BisQue Ultra Control Plane",
			AppVersion:          "2026.6",
			Environment:         "production",
			PublicURL:           "https://ultra.example.edu",
			DefaultUserTimezone: "UTC",
		},
	})

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Runtime facts",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "What is today's date?",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "What is today's date?"}},
		Metadata: domain.JSONMap{
			"user_timezone": "America/Los_Angeles",
			"runtime_facts": domain.JSONMap{"current_datetime_utc": "not-trusted"},
		},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}

	runtimeFacts, ok := run.Metadata["runtime_facts"].(domain.JSONMap)
	if !ok {
		t.Fatalf("runtime_facts = %#v, want metadata map", run.Metadata["runtime_facts"])
	}
	assertRuntimeFacts(t, runtimeFacts)

	select {
	case job := <-bus.Jobs():
		jobFacts, ok := job.Metadata["runtime_facts"].(domain.JSONMap)
		if !ok {
			t.Fatalf("job runtime_facts = %#v, want metadata map", job.Metadata["runtime_facts"])
		}
		assertRuntimeFacts(t, jobFacts)
	case <-time.After(time.Second):
		t.Fatalf("expected dispatched job")
	}
}

func TestServiceCreateRunWithRetiredRareSpotToolUsesDeepAgentsPathAndPreservesMetadata(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "RareSpot thread",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}

	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID:          thread.ThreadID,
		UserID:            "user-1",
		Goal:              "Run RareSpot ecology inference.",
		Messages:          []domain.ThreadMessage{{Role: "user", Content: "Run RareSpot."}},
		FileIDs:           []string{"file-1"},
		ResourceURIs:      []string{"bisque://resource/abc"},
		DatasetURIs:       []string{"bisque://dataset/def"},
		SelectedToolNames: []string{"rarespot_ecology_inference"},
		WorkflowHint:      domain.JSONMap{"id": "rarespot_ecology"},
		KnowledgeContext:  domain.JSONMap{"active_paper": "arxiv:2509.26626"},
		SelectionContext:  domain.JSONMap{"source": "sidebar"},
		ReasoningMode:     "deep",
		Budgets:           domain.JSONMap{"max_runtime_seconds": 1800},
		Benchmark:         domain.JSONMap{"suite": "rarespot-smoke"},
		Metadata:          domain.JSONMap{"existing": "kept"},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}

	// RareSpot dispatch is retired: a run that still requests the old tool/hint now
	// takes the normal deep_agents path (the prairie-dog-detection Skill runs in the
	// sandbox), instead of routing to a rarespot queue with no consumer.
	if run.WorkflowKind != "deep_agents" {
		t.Fatalf("workflow kind = %q, want deep_agents", run.WorkflowKind)
	}
	if run.Metadata["existing"] != "kept" {
		t.Fatalf("metadata existing = %v, want kept", run.Metadata["existing"])
	}
	if got := run.Metadata["file_ids"]; !sameStringSlice(got, []string{"file-1"}) {
		t.Fatalf("metadata file_ids = %#v, want file-1", got)
	}
	if got := run.Metadata["resource_uris"]; !sameStringSlice(got, []string{"bisque://resource/abc"}) {
		t.Fatalf("metadata resource_uris = %#v, want resource URI", got)
	}
	if got := run.Metadata["dataset_uris"]; !sameStringSlice(got, []string{"bisque://dataset/def"}) {
		t.Fatalf("metadata dataset_uris = %#v, want dataset URI", got)
	}
	if got := run.Metadata["selected_tool_names"]; !sameStringSlice(got, []string{"rarespot_ecology_inference"}) {
		t.Fatalf("metadata selected_tool_names = %#v, want RareSpot tool", got)
	}
	if workflow, ok := run.Metadata["workflow_hint"].(domain.JSONMap); !ok || workflow["id"] != "rarespot_ecology" {
		t.Fatalf("metadata workflow_hint = %#v, want rarespot_ecology", run.Metadata["workflow_hint"])
	}
	if knowledge, ok := run.Metadata["knowledge_context"].(domain.JSONMap); !ok || knowledge["active_paper"] != "arxiv:2509.26626" {
		t.Fatalf("metadata knowledge_context = %#v, want active paper", run.Metadata["knowledge_context"])
	}
	if run.Metadata["reasoning_mode"] != "deep" {
		t.Fatalf("metadata reasoning_mode = %#v, want deep", run.Metadata["reasoning_mode"])
	}
	if benchmark, ok := run.Metadata["benchmark"].(domain.JSONMap); !ok || benchmark["suite"] != "rarespot-smoke" {
		t.Fatalf("metadata benchmark = %#v, want rarespot smoke", run.Metadata["benchmark"])
	}

	select {
	case job := <-bus.Jobs():
		if job.WorkflowKind != "deep_agents" {
			t.Fatalf("job workflow kind = %q, want deep_agents", job.WorkflowKind)
		}
		if len(job.Messages) != 1 || job.Messages[0].Content != "Run RareSpot." {
			t.Fatalf("job messages = %+v, want full prompt context", job.Messages)
		}
		if got := job.FileIDs; !sameStringSlice(got, []string{"file-1"}) {
			t.Fatalf("job file ids = %#v, want file-1", got)
		}
		if got := job.ResourceURIs; !sameStringSlice(got, []string{"bisque://resource/abc"}) {
			t.Fatalf("job resource uris = %#v, want resource URI", got)
		}
		if got := job.DatasetURIs; !sameStringSlice(got, []string{"bisque://dataset/def"}) {
			t.Fatalf("job dataset uris = %#v, want dataset URI", got)
		}
		if got := job.SelectedToolNames; !sameStringSlice(got, []string{"rarespot_ecology_inference"}) {
			t.Fatalf("job selected tools = %#v, want RareSpot tool", got)
		}
		if job.SelectionContext["source"] != "sidebar" {
			t.Fatalf("job selection context = %#v, want sidebar", job.SelectionContext)
		}
		if job.KnowledgeContext["active_paper"] != "arxiv:2509.26626" {
			t.Fatalf("job knowledge context = %#v, want active paper", job.KnowledgeContext)
		}
		if job.ReasoningMode != "deep" {
			t.Fatalf("job reasoning mode = %q, want deep", job.ReasoningMode)
		}
		if job.Benchmark["suite"] != "rarespot-smoke" {
			t.Fatalf("job benchmark = %#v, want rarespot smoke", job.Benchmark)
		}
		if job.Budgets["max_runtime_seconds"] != 1800 {
			t.Fatalf("job budgets = %#v, want runtime budget", job.Budgets)
		}
		if got := job.Metadata["selected_tool_names"]; !sameStringSlice(got, []string{"rarespot_ecology_inference"}) {
			t.Fatalf("job metadata selected_tool_names = %#v, want RareSpot tool", got)
		}
	case <-time.After(time.Second):
		t.Fatalf("expected dispatched RareSpot job")
	}
}

func TestServiceCreateRunReusesExistingRunForIdempotencyKey(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Idempotent thread",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}

	req := CreateRunRequest{
		ThreadID:         thread.ThreadID,
		UserID:           "user-1",
		Goal:             "Run a long autonomous analysis.",
		Messages:         []domain.ThreadMessage{{Role: "user", Content: "Run a long autonomous analysis."}},
		IdempotencyKey:   "prompt-key-1",
		SelectionContext: domain.JSONMap{"source": "chat"},
	}
	first, err := service.CreateRun(ctx, req)
	if err != nil {
		t.Fatalf("CreateRun first: %v", err)
	}
	second, err := service.CreateRun(ctx, req)
	if err != nil {
		t.Fatalf("CreateRun second: %v", err)
	}

	if second.RunID != first.RunID {
		t.Fatalf("second run id = %q, want original %q", second.RunID, first.RunID)
	}
	events, err := mem.ListRunEvents(ctx, first.RunID, 10)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	if len(events) != 1 || events[0].EventKind != "run.accepted" {
		t.Fatalf("events = %+v, want single run.accepted", events)
	}
	select {
	case <-bus.Jobs():
	case <-time.After(time.Second):
		t.Fatalf("expected first job")
	}
	select {
	case job := <-bus.Jobs():
		t.Fatalf("unexpected duplicate job: %+v", job)
	default:
	}
	messages, err := mem.ListThreadMessages(ctx, thread.ThreadID)
	if err != nil {
		t.Fatalf("ListThreadMessages: %v", err)
	}
	if len(messages) != 1 {
		t.Fatalf("thread messages = %d, want exactly one user message", len(messages))
	}
}

func TestServiceCreateRunConcurrentRetriesReuseOneRun(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := newRacingIdempotencyStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Concurrent idempotency",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}

	req := CreateRunRequest{
		ThreadID:       thread.ThreadID,
		UserID:         "user-1",
		Goal:           "Run one expensive job.",
		Messages:       []domain.ThreadMessage{{Role: "user", Content: "Run one expensive job."}},
		IdempotencyKey: "prompt-key-concurrent",
	}
	start := make(chan struct{})
	var wg sync.WaitGroup
	results := make([]domain.RunRecord, 2)
	errs := make([]error, 2)
	for index := range results {
		wg.Add(1)
		go func(index int) {
			defer wg.Done()
			<-start
			results[index], errs[index] = service.CreateRun(ctx, req)
		}(index)
	}
	close(start)
	wg.Wait()

	for index, err := range errs {
		if err != nil {
			t.Fatalf("CreateRun %d: %v", index, err)
		}
	}
	if results[0].RunID != results[1].RunID {
		t.Fatalf("concurrent run ids = %q and %q, want same run", results[0].RunID, results[1].RunID)
	}
	events, err := mem.ListRunEvents(ctx, results[0].RunID, 10)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	if len(events) != 1 || events[0].EventKind != "run.accepted" {
		t.Fatalf("events = %+v, want one accepted event", events)
	}
	select {
	case <-bus.Jobs():
	case <-time.After(time.Second):
		t.Fatalf("expected one dispatched job")
	}
	select {
	case job := <-bus.Jobs():
		t.Fatalf("unexpected duplicate job: %+v", job)
	default:
	}
}

func TestServiceCreateRunRecoversExistingRunAfterStoreIdempotencyConflict(t *testing.T) {
	ctx := context.Background()
	base := store.NewMemoryStore()
	thread, err := base.CreateThread(ctx, domain.CreateThreadInput{
		UserID: "user-1",
		Title:  "Cross instance idempotency",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	existing, err := base.CreateRun(ctx, domain.CreateRunInput{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Only one long run.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Only one long run."}},
		Metadata: domain.JSONMap{"idempotency_key": "same-browser-submit"},
	})
	if err != nil {
		t.Fatalf("seed CreateRun: %v", err)
	}
	mem := &conflictingIdempotencyStore{MemoryStore: base}
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	recovered, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID:       thread.ThreadID,
		UserID:         "user-1",
		Goal:           "Only one long run.",
		Messages:       []domain.ThreadMessage{{Role: "user", Content: "Only one long run."}},
		IdempotencyKey: "same-browser-submit",
	})
	if err != nil {
		t.Fatalf("CreateRun should recover existing idempotent run after store conflict: %v", err)
	}
	if recovered.RunID != existing.RunID {
		t.Fatalf("recovered run id = %s, want existing %s", recovered.RunID, existing.RunID)
	}
	events, err := base.ListRunEvents(ctx, existing.RunID, 10)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	if len(events) != 1 || events[0].EventID != "evt_"+existing.RunID+"_accepted" {
		t.Fatalf("events = %+v, want one stable accepted event", events)
	}
	select {
	case job := <-bus.Jobs():
		if job.RunID != existing.RunID {
			t.Fatalf("job run id = %s, want %s", job.RunID, existing.RunID)
		}
	case <-time.After(time.Second):
		t.Fatalf("expected recovery dispatch job")
	}
}

func TestServiceControlPlaneSoakConcurrentIdempotentRunsAndWorkerEvents(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Control-plane soak",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}

	const uniqueRuns = 40
	const duplicateSubmitsPerRun = 4
	const deltasPerRun = 32

	start := make(chan struct{})
	var wg sync.WaitGroup
	type submitResult struct {
		key string
		run domain.RunRecord
		err error
	}
	results := make(chan submitResult, uniqueRuns*duplicateSubmitsPerRun)
	for runIndex := 0; runIndex < uniqueRuns; runIndex++ {
		key := "soak-key-" + twoDigit(runIndex)
		for submitIndex := 0; submitIndex < duplicateSubmitsPerRun; submitIndex++ {
			wg.Add(1)
			go func(runIndex int, key string) {
				defer wg.Done()
				<-start
				goal := "Run autonomous soak task " + twoDigit(runIndex)
				run, err := service.CreateRun(ctx, CreateRunRequest{
					ThreadID:       thread.ThreadID,
					UserID:         "user-1",
					Goal:           goal,
					Messages:       []domain.ThreadMessage{{Role: "user", Content: goal}},
					IdempotencyKey: key,
				})
				results <- submitResult{key: key, run: run, err: err}
			}(runIndex, key)
		}
	}
	close(start)
	wg.Wait()
	close(results)

	runsByKey := map[string]string{}
	for result := range results {
		if result.err != nil {
			t.Fatalf("CreateRun for %s: %v", result.key, result.err)
		}
		if existing := runsByKey[result.key]; existing != "" && existing != result.run.RunID {
			t.Fatalf("idempotency key %s produced runs %s and %s", result.key, existing, result.run.RunID)
		}
		runsByKey[result.key] = result.run.RunID
	}
	if len(runsByKey) != uniqueRuns {
		t.Fatalf("unique run count = %d, want %d: %+v", len(runsByKey), uniqueRuns, runsByKey)
	}

	jobsByRunID := map[string]int{}
	for i := 0; i < uniqueRuns; i++ {
		select {
		case job := <-bus.Jobs():
			jobsByRunID[job.RunID]++
		case <-time.After(time.Second):
			t.Fatalf("received %d/%d jobs before timeout", i, uniqueRuns)
		}
	}
	select {
	case job := <-bus.Jobs():
		t.Fatalf("unexpected duplicate job after soak submissions: %+v", job)
	default:
	}
	for key, runID := range runsByKey {
		if jobsByRunID[runID] != 1 {
			t.Fatalf("run %s for key %s job count = %d, want 1; jobs=%+v", runID, key, jobsByRunID[runID], jobsByRunID)
		}
	}

	var eventWG sync.WaitGroup
	for key, runID := range runsByKey {
		eventWG.Add(1)
		go func(key string, runID string) {
			defer eventWG.Done()
			_, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
				EventID:   "evt_" + runID + "_started",
				RunID:     runID,
				ThreadID:  thread.ThreadID,
				EventKind: "run.started",
				EventType: "run",
				Message:   "Worker started.",
				Payload:   domain.JSONMap{"key": key},
			})
			if err != nil {
				t.Errorf("IngestRunEvent started for %s: %v", runID, err)
				return
			}
			for index := 0; index < deltasPerRun; index++ {
				_, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
					EventID:   "evt_" + runID + "_delta_" + twoDigit(index),
					RunID:     runID,
					ThreadID:  thread.ThreadID,
					EventKind: "message.delta",
					EventType: "message",
					Message:   "delta",
					Payload:   domain.JSONMap{"text": "chunk " + twoDigit(index)},
				})
				if err != nil {
					t.Errorf("IngestRunEvent delta %d for %s: %v", index, runID, err)
					return
				}
			}
			_, err = service.IngestRunEvent(ctx, domain.AppendRunEventInput{
				EventID:   "evt_" + runID + "_completed",
				RunID:     runID,
				ThreadID:  thread.ThreadID,
				EventKind: "run.completed",
				EventType: "run",
				Message:   "Run completed.",
				Payload:   domain.JSONMap{"response_text": "completed " + key},
			})
			if err != nil {
				t.Errorf("IngestRunEvent completed for %s: %v", runID, err)
			}
		}(key, runID)
	}
	eventWG.Wait()

	for key, runID := range runsByKey {
		run, err := mem.GetRun(ctx, runID)
		if err != nil {
			t.Fatalf("GetRun %s: %v", runID, err)
		}
		if run.Status != domain.RunStatusSucceeded {
			t.Fatalf("run %s status = %s, want succeeded", runID, run.Status)
		}
		if run.ResponseText != "completed "+key {
			t.Fatalf("run %s response = %q, want completed %s", runID, run.ResponseText, key)
		}
		events, err := mem.ListRunEventsAfter(ctx, runID, 0, 1000)
		if err != nil {
			t.Fatalf("ListRunEventsAfter %s: %v", runID, err)
		}
		if got, want := len(events), deltasPerRun+3; got != want {
			t.Fatalf("run %s events = %d, want %d", runID, got, want)
		}
		if events[0].Sequence != 1 || events[len(events)-1].Sequence != int64(deltasPerRun+3) {
			t.Fatalf("run %s event sequence range = %d..%d, want 1..%d", runID, events[0].Sequence, events[len(events)-1].Sequence, deltasPerRun+3)
		}
		if events[len(events)-1].EventKind != "run.completed" {
			t.Fatalf("run %s last event = %s, want run.completed", runID, events[len(events)-1].EventKind)
		}
	}
	messages, err := mem.ListThreadMessages(ctx, thread.ThreadID)
	if err != nil {
		t.Fatalf("ListThreadMessages: %v", err)
	}
	if got, want := len(messages), uniqueRuns*2; got != want {
		t.Fatalf("thread messages = %d, want %d user+assistant messages", got, want)
	}
}

func TestServiceControlPlaneSoakHighVolumeToolEventsRemainReplayable(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "High-volume tool event soak",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID:       thread.ThreadID,
		UserID:         "user-1",
		Goal:           "Run a long autonomous tool-heavy analysis.",
		Messages:       []domain.ThreadMessage{{Role: "user", Content: "Run a long autonomous tool-heavy analysis."}},
		IdempotencyKey: "tool-heavy-soak",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}

	const toolIterations = 1000
	const artifactEvery = 10
	const heartbeatEvery = 25
	const deltaEvery = 20
	const replayPageSize = 137

	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt_" + run.RunID + "_started",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.started",
		EventType: "run",
		Message:   "Worker started tool-heavy run.",
		Payload:   domain.JSONMap{"phase": "started"},
	}); err != nil {
		t.Fatalf("IngestRunEvent started: %v", err)
	}

	for index := 0; index < toolIterations; index++ {
		suffix := fmt.Sprintf("%04d", index)
		if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
			EventID:   "evt_" + run.RunID + "_tool_started_" + suffix,
			RunID:     run.RunID,
			ThreadID:  thread.ThreadID,
			EventKind: "tool_call.started",
			EventType: "tool_call",
			NodeName:  "execute",
			TaskID:    "tool-" + suffix,
			Message:   "execute started " + suffix,
			Payload: domain.JSONMap{
				"tool_name": "execute",
				"index":     index,
			},
		}); err != nil {
			t.Fatalf("IngestRunEvent tool started %d: %v", index, err)
		}
		if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
			EventID:   "evt_" + run.RunID + "_tool_completed_" + suffix,
			RunID:     run.RunID,
			ThreadID:  thread.ThreadID,
			EventKind: "tool_call.completed",
			EventType: "tool_call",
			NodeName:  "execute",
			TaskID:    "tool-" + suffix,
			Message:   "execute completed " + suffix,
			Payload: domain.JSONMap{
				"tool_name":   "execute",
				"index":       index,
				"duration_ms": 7,
			},
		}); err != nil {
			t.Fatalf("IngestRunEvent tool completed %d: %v", index, err)
		}
		if index%artifactEvery == 0 {
			if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
				EventID:   "evt_" + run.RunID + "_artifact_" + suffix,
				RunID:     run.RunID,
				ThreadID:  thread.ThreadID,
				EventKind: "artifact.created",
				EventType: "artifact",
				Message:   "Artifact " + suffix,
				Payload: domain.JSONMap{
					"artifact_id": "artifact_" + run.RunID + "_" + suffix,
					"kind":        "figure",
					"title":       "Diagnostic figure " + suffix,
					"path":        "figures/diagnostic_" + suffix + ".png",
					"mime_type":   "image/png",
					"tool_name":   "save_figure_output",
					"sha256":      "sha256-" + suffix,
				},
			}); err != nil {
				t.Fatalf("IngestRunEvent artifact %d: %v", index, err)
			}
		}
		if index%heartbeatEvery == 0 {
			if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
				EventID:   "evt_" + run.RunID + "_heartbeat_" + suffix,
				RunID:     run.RunID,
				ThreadID:  thread.ThreadID,
				EventKind: "run.heartbeat",
				EventType: "run",
				Message:   "heartbeat " + suffix,
				Payload:   domain.JSONMap{"tool_iterations_completed": index + 1},
			}); err != nil {
				t.Fatalf("IngestRunEvent heartbeat %d: %v", index, err)
			}
		}
		if index%deltaEvery == 0 {
			if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
				EventID:   "evt_" + run.RunID + "_delta_" + suffix,
				RunID:     run.RunID,
				ThreadID:  thread.ThreadID,
				EventKind: "message.delta",
				EventType: "message",
				Message:   "coordinator delta " + suffix,
				Payload:   domain.JSONMap{"text": "coordinator delta " + suffix},
			}); err != nil {
				t.Fatalf("IngestRunEvent delta %d: %v", index, err)
			}
		}
	}
	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt_" + run.RunID + "_completed",
		RunID:     run.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.completed",
		EventType: "run",
		Message:   "Run completed.",
		Payload:   domain.JSONMap{"response_text": "Final coordinator answer from the tool-heavy run."},
	}); err != nil {
		t.Fatalf("IngestRunEvent completed: %v", err)
	}

	expectedArtifacts := toolIterations / artifactEvery
	expectedHeartbeats := toolIterations / heartbeatEvery
	expectedDeltas := toolIterations / deltaEvery
	expectedEvents := 1 + 1 + (toolIterations * 2) + expectedArtifacts + expectedHeartbeats + expectedDeltas + 1

	var replayed []domain.RunEventRecord
	var after int64
	for {
		page, err := mem.ListRunEventsAfter(ctx, run.RunID, after, replayPageSize)
		if err != nil {
			t.Fatalf("ListRunEventsAfter after=%d: %v", after, err)
		}
		if len(page) == 0 {
			break
		}
		for _, event := range page {
			if event.Sequence != after+1 {
				t.Fatalf("event sequence after %d = %d, want %d", after, event.Sequence, after+1)
			}
			after = event.Sequence
			replayed = append(replayed, event)
		}
		if len(page) > replayPageSize {
			t.Fatalf("page length = %d, want <= %d", len(page), replayPageSize)
		}
	}
	if got := len(replayed); got != expectedEvents {
		t.Fatalf("replayed events = %d, want %d", got, expectedEvents)
	}
	if replayed[0].EventKind != "run.accepted" {
		t.Fatalf("first event kind = %s, want run.accepted", replayed[0].EventKind)
	}
	if replayed[len(replayed)-1].EventKind != "run.completed" {
		t.Fatalf("last event kind = %s, want run.completed", replayed[len(replayed)-1].EventKind)
	}

	storedRun, err := mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	if storedRun.Status != domain.RunStatusSucceeded {
		t.Fatalf("run status = %s, want succeeded", storedRun.Status)
	}
	if storedRun.ResponseText != "Final coordinator answer from the tool-heavy run." {
		t.Fatalf("response text = %q, want final coordinator answer only", storedRun.ResponseText)
	}
	artifacts, err := mem.ListRunArtifactsForUser(ctx, run.RunID, run.UserID, expectedArtifacts+1)
	if err != nil {
		t.Fatalf("ListRunArtifactsForUser: %v", err)
	}
	if got := len(artifacts); got != expectedArtifacts {
		t.Fatalf("artifacts = %d, want %d", got, expectedArtifacts)
	}
	messages, err := mem.ListThreadMessages(ctx, thread.ThreadID)
	if err != nil {
		t.Fatalf("ListThreadMessages: %v", err)
	}
	if got, want := len(messages), 2; got != want {
		t.Fatalf("thread messages = %d, want user+assistant", got)
	}
	if messages[1].Role != "assistant" || messages[1].RunID != run.RunID {
		t.Fatalf("assistant message = %+v, want persisted terminal assistant answer for run", messages[1])
	}
}

func TestServiceRunThatCannotBeSentIsSentLater(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	for way, sendAgain := range map[string]func(*Service, CreateRunRequest) error{
		"the recovery": func(service *Service, _ CreateRunRequest) error {
			_, err := service.RecoverExpiredRunLeases(ctx, RecoverExpiredRunLeasesRequest{Now: domain.Now().Add(time.Hour), Limit: 10})
			return err
		},
		"the same request": func(service *Service, request CreateRunRequest) error {
			_, err := service.CreateRun(ctx, request)
			return err
		},
	} {
		mem := store.NewMemoryStore()
		bus := &failingJobBus{jobErr: errors.New("nats unavailable")}
		service := NewService(mem, bus)
		thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "NATS is away"})
		if err != nil {
			t.Fatalf("CreateThread: %v", err)
		}
		request := CreateRunRequest{
			ThreadID: thread.ThreadID, UserID: "user-1", Goal: "Count the cells.", IdempotencyKey: "count",
			Messages: []domain.ThreadMessage{{Role: "user", Content: "Count the cells."}},
		}
		run, err := service.CreateRun(ctx, request)
		if err != nil || run.Status != domain.RunStatusQueued {
			t.Fatalf("CreateRun = %s, %v, want a run that waits", run.Status, err)
		}

		_ = sendAgain(service, request)
		if run, err = mem.GetRun(ctx, run.RunID); err != nil || run.Status != domain.RunStatusQueued {
			t.Fatalf("%s while NATS is away: run %s, %v, want it queued", way, run.Status, err)
		}
		bus.jobErr, bus.jobs = nil, nil
		if err := sendAgain(service, request); err != nil {
			t.Fatalf("%s: %v", way, err)
		}
		if len(bus.jobs) != 1 || bus.jobs[0].RunID != run.RunID || len(bus.jobs[0].Messages) != 1 {
			t.Fatalf("%s sent %+v, want the run", way, bus.jobs)
		}
	}
}

func TestServiceCreateRunDoesNotMarkFailedWhenDispatchFailureEventAppendFails(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := &failingAppendEventStore{
		MemoryStore: store.NewMemoryStore(),
		matchKind:   "run.failed",
		err:         errors.New("event store unavailable"),
	}
	bus := &failingJobBus{jobErr: eventbus.ErrMessageTooLarge}
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Dispatch event append failure",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}

	created, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID:       thread.ThreadID,
		UserID:         "user-1",
		Goal:           "Run a long autonomous analysis.",
		Messages:       []domain.ThreadMessage{{Role: "user", Content: "Run a long autonomous analysis."}},
		IdempotencyKey: "dispatch-key-event-append-fails",
	})
	if err == nil {
		t.Fatalf("CreateRun error = nil, want event append failure")
	}
	run, found, err := mem.FindRunByIdempotencyKey(ctx, thread.ThreadID, "user-1", "dispatch-key-event-append-fails")
	if err != nil {
		t.Fatalf("FindRunByIdempotencyKey: %v", err)
	}
	if !found {
		t.Fatalf("created run with idempotency key was not persisted; returned run=%+v", created)
	}
	if run.Status == domain.RunStatusFailed {
		t.Fatalf("run status = %s, want non-terminal because run.failed was not durable", run.Status)
	}
	events, err := mem.ListRunEvents(ctx, run.RunID, 10)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	for _, event := range events {
		if event.EventKind == "run.failed" {
			t.Fatalf("run.failed event should not be persisted when append fails: %+v", events)
		}
	}
}

func TestServiceCreateRunIdempotentRetryReconcilesStoredDispatchFailureEvent(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := &failOnceStatusStore{
		MemoryStore: store.NewMemoryStore(),
		failStatus:  domain.RunStatusFailed,
		err:         errors.New("temporary status write failure"),
	}
	bus := &failingJobBus{jobErr: eventbus.ErrMessageTooLarge}
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Dispatch status retry",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	req := CreateRunRequest{
		ThreadID:       thread.ThreadID,
		UserID:         "user-1",
		Goal:           "Run a long autonomous analysis.",
		Messages:       []domain.ThreadMessage{{Role: "user", Content: "Run a long autonomous analysis."}},
		IdempotencyKey: "dispatch-key-status-retry",
	}

	if _, err := service.CreateRun(ctx, req); err == nil {
		t.Fatalf("first CreateRun error = nil, want status write failure after dispatch failure event append")
	}
	run, found, err := mem.FindRunByIdempotencyKey(ctx, thread.ThreadID, "user-1", req.IdempotencyKey)
	if err != nil {
		t.Fatalf("FindRunByIdempotencyKey: %v", err)
	}
	if !found {
		t.Fatalf("created run with idempotency key was not persisted")
	}
	if run.Status == domain.RunStatusFailed {
		t.Fatalf("run unexpectedly failed after injected status failure: %+v", run)
	}
	attempts := len(bus.jobs)
	events, err := mem.ListRunEvents(ctx, run.RunID, 10)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	if got, want := events[len(events)-1].EventKind, "run.failed"; got != want {
		t.Fatalf("last stored event = %q, want durable %q; events=%+v", got, want, events)
	}

	reconciled, err := service.CreateRun(ctx, req)
	if err != nil {
		t.Fatalf("second CreateRun should reconcile stored failure event: %v", err)
	}
	if reconciled.Status != domain.RunStatusFailed {
		t.Fatalf("reconciled run status = %s, want failed from stored dispatch failure event", reconciled.Status)
	}
	if reconciled.Error == "" {
		t.Fatalf("reconciled run error is empty, want dispatch failure text")
	}
	events, err = mem.ListRunEvents(ctx, run.RunID, 20)
	if err != nil {
		t.Fatalf("ListRunEvents after retry: %v", err)
	}
	var failedEvents int
	for _, event := range events {
		if event.EventID == "evt_"+run.RunID+"_dispatch_failed" {
			failedEvents++
		}
	}
	if failedEvents != 1 {
		t.Fatalf("dispatch failure event count = %d, want 1; events=%+v", failedEvents, events)
	}
	if attempts == 0 || len(bus.jobs) != attempts {
		t.Fatalf("job publish attempts = %d then %d, want those of the first request only", attempts, len(bus.jobs))
	}
}

// The queue has the run, so it goes on; the log says that recovery may send it again.
func TestServiceCreateRunGoesOnWhenTheSentRunCannotBeMarked(t *testing.T) {
	var log bytes.Buffer
	defer slog.SetDefault(slog.Default())
	slog.SetDefault(slog.New(slog.NewTextHandler(&log, nil)))
	ctx := t.Context()
	bus := eventbus.NewMemoryBus()
	service := NewService(unmarkableRunStore{store.NewMemoryStore()}, bus)
	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1"})
	if err != nil {
		t.Fatal(err)
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{ThreadID: thread.ThreadID, UserID: "user-1", Goal: "count"})
	if err != nil || run.Status != domain.RunStatusQueued {
		t.Fatalf("CreateRun = %+v, %v, want a queued run", run, err)
	}
	if job := <-bus.Jobs(); job.RunID != run.RunID {
		t.Errorf("sent %q, want %q", job.RunID, run.RunID)
	}
	for _, part := range []string{"level=WARN", run.RunID, "the store is away"} {
		if !strings.Contains(log.String(), part) {
			t.Errorf("the log says %q, want %q in it", log.String(), part)
		}
	}
}

func TestServiceCreateRunStillDispatchesWhenAcceptedFanoutFails(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := &failingRunEventBus{eventErr: errors.New("event fanout unavailable")}
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Accepted fanout failure",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}

	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Run despite fanout failure.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Run despite fanout failure."}},
	})
	if err != nil {
		t.Fatalf("CreateRun should not fail when accepted-event fanout fails after durable append: %v", err)
	}
	updated, err := mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	if updated.Status != domain.RunStatusQueued {
		t.Fatalf("run status = %s, want queued for dispatched worker job", updated.Status)
	}
	if len(bus.jobs) != 1 || bus.jobs[0].RunID != run.RunID {
		t.Fatalf("jobs = %+v, want dispatched run job despite accepted fanout failure", bus.jobs)
	}
	events, err := mem.ListRunEvents(ctx, run.RunID, 10)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	if len(events) != 1 || events[0].EventKind != "run.accepted" {
		t.Fatalf("stored events = %+v, want durable run.accepted", events)
	}
	if len(bus.events) != 1 || bus.events[0].EventKind != "run.accepted" {
		t.Fatalf("event fanout attempts = %+v, want one accepted fanout attempt", bus.events)
	}
}

func TestServiceCreateRunIdempotentRetryDispatchesQueuedRunAfterAcceptedAppendFailure(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := &failOnceAppendEventStore{
		MemoryStore: store.NewMemoryStore(),
		matchKind:   "run.accepted",
		err:         errors.New("temporary accepted event write failure"),
	}
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Accepted event retry",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	req := CreateRunRequest{
		ThreadID:       thread.ThreadID,
		UserID:         "user-1",
		Goal:           "Run a long autonomous analysis.",
		Messages:       []domain.ThreadMessage{{Role: "user", Content: "Run a long autonomous analysis."}},
		IdempotencyKey: "accepted-append-retry",
	}

	if _, err := service.CreateRun(ctx, req); err == nil {
		t.Fatalf("first CreateRun error = nil, want accepted event append failure")
	}
	run, found, err := mem.FindRunByIdempotencyKey(ctx, thread.ThreadID, "user-1", req.IdempotencyKey)
	if err != nil {
		t.Fatalf("FindRunByIdempotencyKey: %v", err)
	}
	if !found {
		t.Fatalf("run should be persisted even though accepted event append failed")
	}
	if run.Status != domain.RunStatusQueued {
		t.Fatalf("run status = %s, want queued before retry", run.Status)
	}
	select {
	case job := <-bus.Jobs():
		t.Fatalf("unexpected job after failed accepted event append: %+v", job)
	default:
	}

	retried, err := service.CreateRun(ctx, req)
	if err != nil {
		t.Fatalf("second CreateRun should recover and dispatch existing queued run: %v", err)
	}
	if retried.RunID != run.RunID {
		t.Fatalf("retried run id = %s, want existing run %s", retried.RunID, run.RunID)
	}
	select {
	case job := <-bus.Jobs():
		if job.RunID != run.RunID {
			t.Fatalf("job run id = %s, want %s", job.RunID, run.RunID)
		}
	case <-time.After(time.Second):
		t.Fatalf("expected retry to dispatch queued run")
	}
	events, err := mem.ListRunEvents(ctx, run.RunID, 10)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	if len(events) != 1 || events[0].EventKind != "run.accepted" {
		t.Fatalf("events = %+v, want recovered run.accepted event", events)
	}
}

func TestServiceCreateRunIdempotentRetryDispatchesQueuedRunAfterAcceptedPersistedBeforePublish(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Accepted-before-publish retry",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	req := CreateRunRequest{
		ThreadID:       thread.ThreadID,
		UserID:         "user-1",
		Goal:           "Run a long autonomous analysis.",
		Messages:       []domain.ThreadMessage{{Role: "user", Content: "Run a long autonomous analysis."}},
		IdempotencyKey: "accepted-before-publish-retry",
	}
	stored, err := mem.CreateRun(ctx, domain.CreateRunInput{
		ThreadID: req.ThreadID,
		UserID:   req.UserID,
		Goal:     req.Goal,
		Messages: req.Messages,
		Metadata: domain.JSONMap{"idempotency_key": req.IdempotencyKey},
	})
	if err != nil {
		t.Fatalf("CreateRun seed: %v", err)
	}
	if _, err := mem.AppendRunEvent(ctx, domain.AppendRunEventInput{
		RunID:     stored.RunID,
		ThreadID:  stored.ThreadID,
		EventKind: "run.accepted",
		Message:   "Run accepted.",
		Payload:   domain.JSONMap{"status": string(stored.Status), "workflow_kind": stored.WorkflowKind},
	}); err != nil {
		t.Fatalf("AppendRunEvent seed accepted: %v", err)
	}

	retried, err := service.CreateRun(ctx, req)
	if err != nil {
		t.Fatalf("CreateRun retry should redispatch accepted queued run: %v", err)
	}
	if retried.RunID != stored.RunID {
		t.Fatalf("retried run id = %s, want existing run %s", retried.RunID, stored.RunID)
	}
	select {
	case job := <-bus.Jobs():
		if job.RunID != stored.RunID {
			t.Fatalf("redispatched job run id = %s, want %s", job.RunID, stored.RunID)
		}
	case <-time.After(time.Second):
		t.Fatalf("expected retry to redispatch queued run after accepted-before-publish crash window")
	}
	events, err := mem.ListRunEvents(ctx, stored.RunID, 10)
	if err != nil {
		t.Fatalf("ListRunEvents: %v", err)
	}
	if len(events) != 1 || events[0].EventKind != "run.accepted" {
		t.Fatalf("events = %+v, want existing single run.accepted only", events)
	}
}

func TestServiceCreateRunIdempotentQueuedRetryDispatchesOnlyStoredInputContract(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "Stored retry contract"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	const idempotencyKey = "stored-input-contract-retry"
	storedDescriptor := domain.JSONMap{
		"type":           "selected_resource",
		"binding_schema": "ultra.selected_resource.v1",
		"authority":      "control_resource_catalog",
		"resource_id":    "file-original",
		"file_id":        "file-original",
		"sha256":         strings.Repeat("a", 64),
		"size_bytes":     int64(1234),
	}
	stored, err := mem.CreateRun(ctx, domain.CreateRunInput{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Analyze the originally authorized TDB.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Analyze original.csv"}},
		Metadata: domain.JSONMap{
			"idempotency_key":      idempotencyKey,
			"file_ids":             []string{"file-original"},
			"resource_uris":        []string{"catalog://file-original"},
			"knowledge_context":    domain.JSONMap{"source": "stored"},
			"resource_descriptors": []domain.JSONMap{storedDescriptor},
		},
	})
	if err != nil {
		t.Fatalf("CreateRun seed: %v", err)
	}
	if _, err := mem.AppendRunEvent(ctx, domain.AppendRunEventInput{
		RunID: stored.RunID, ThreadID: stored.ThreadID, EventKind: "run.accepted",
		Message: "Run accepted.", Payload: domain.JSONMap{"status": string(stored.Status)},
	}); err != nil {
		t.Fatalf("AppendRunEvent: %v", err)
	}

	retried, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID:         thread.ThreadID,
		UserID:           "user-1",
		Goal:             "Try to replace the stored contract.",
		Messages:         []domain.ThreadMessage{{Role: "user", Content: "Analyze foreign.csv"}},
		FileIDs:          []string{"file-foreign"},
		ResourceURIs:     []string{"catalog://file-foreign"},
		KnowledgeContext: domain.JSONMap{"source": "retry"},
		ResourceDescriptors: []domain.JSONMap{{
			"type": "selected_resource", "resource_id": "file-foreign", "file_id": "file-foreign",
			"sha256": strings.Repeat("f", 64), "size_bytes": int64(1),
		}},
		IdempotencyKey: idempotencyKey,
	})
	if err != nil {
		t.Fatalf("CreateRun retry: %v", err)
	}
	if retried.RunID != stored.RunID {
		t.Fatalf("retried run id = %s, want stored %s", retried.RunID, stored.RunID)
	}
	select {
	case job := <-bus.Jobs():
		if got := job.FileIDs; len(got) != 1 || got[0] != "file-original" {
			t.Fatalf("retry job file_ids = %#v, want stored original", got)
		}
		if got := job.ResourceURIs; len(got) != 1 || got[0] != "catalog://file-original" {
			t.Fatalf("retry job resource_uris = %#v, want stored original", got)
		}
		if len(job.ResourceDescriptors) != 1 || job.ResourceDescriptors[0]["resource_id"] != "file-original" || job.ResourceDescriptors[0]["sha256"] != strings.Repeat("a", 64) {
			t.Fatalf("retry job descriptors = %#v, want stored binding", job.ResourceDescriptors)
		}
		if len(job.Messages) != 1 || job.Messages[0].Content != "Analyze original.csv" {
			t.Fatalf("retry job messages = %#v, want stored transcript", job.Messages)
		}
		if job.KnowledgeContext["source"] != "stored" || strings.Contains(fmt.Sprint(job), "file-foreign") {
			t.Fatalf("retry request contaminated stored job: %+v", job)
		}
	case <-time.After(time.Second):
		t.Fatal("expected queued retry dispatch")
	}
}

func TestServiceCreateRunPersistsOnlyNewTranscriptSuffixForFollowups(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Followup thread",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}

	firstRun, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Make the first plot.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Make the first plot."}},
	})
	if err != nil {
		t.Fatalf("CreateRun first: %v", err)
	}
	drainJobs(bus)

	fullFollowupTranscript := []domain.ThreadMessage{
		{Role: "user", Content: "Make the first plot."},
		{Role: "assistant", Content: "The first plot is saved."},
		{Role: "user", Content: "Change the plot color to viridis."},
	}
	followupRun, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Change the plot color to viridis.",
		Messages: fullFollowupTranscript,
	})
	if err != nil {
		t.Fatalf("CreateRun followup: %v", err)
	}

	messages, err := mem.ListThreadMessages(ctx, thread.ThreadID)
	if err != nil {
		t.Fatalf("ListThreadMessages: %v", err)
	}
	if got, want := len(messages), 3; got != want {
		t.Fatalf("persisted messages = %d, want %d: %+v", got, want, messages)
	}
	if messages[0].Content != "Make the first plot." || messages[1].Content != "The first plot is saved." || messages[2].Content != "Change the plot color to viridis." {
		t.Fatalf("persisted messages = %+v, want non-duplicated transcript order", messages)
	}
	if messages[0].RunID != firstRun.RunID {
		t.Fatalf("first user message run id = %q, want %q", messages[0].RunID, firstRun.RunID)
	}
	if messages[1].RunID != firstRun.RunID {
		t.Fatalf("previous assistant message run id = %q, want previous run id %q", messages[1].RunID, firstRun.RunID)
	}
	if messages[1].RunID == followupRun.RunID {
		t.Fatalf("previous assistant message was mislabeled with followup run id %q", followupRun.RunID)
	}
	if messages[2].RunID != followupRun.RunID {
		t.Fatalf("followup user message run id = %q, want %q", messages[2].RunID, followupRun.RunID)
	}
	select {
	case job := <-bus.Jobs():
		if len(job.Messages) != len(fullFollowupTranscript) {
			t.Fatalf("job messages = %d, want full transcript %d", len(job.Messages), len(fullFollowupTranscript))
		}
	case <-time.After(time.Second):
		t.Fatalf("expected followup job")
	}
}

func TestServiceCreateRunDoesNotDuplicatePriorAssistantWhenDisplayTextDrifts(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Followup display drift",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}

	firstRun, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Create a plot.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Create a plot."}},
	})
	if err != nil {
		t.Fatalf("CreateRun first: %v", err)
	}
	drainJobs(bus)
	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt-" + firstRun.RunID + "-completed",
		RunID:     firstRun.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.completed",
		Payload:   domain.JSONMap{"response_text": "Stored answer with /outputs/plot.png."},
	}); err != nil {
		t.Fatalf("IngestRunEvent completed: %v", err)
	}

	fullFollowupTranscript := []domain.ThreadMessage{
		{Role: "user", Content: "Create a plot."},
		{Role: "assistant", Content: "Stored answer with [plot](/v2/artifacts/artifact_1/download)."},
		{Role: "user", Content: "Now explain the axes."},
	}
	followupRun, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Now explain the axes.",
		Messages: fullFollowupTranscript,
	})
	if err != nil {
		t.Fatalf("CreateRun followup: %v", err)
	}

	messages, err := mem.ListThreadMessages(ctx, thread.ThreadID)
	if err != nil {
		t.Fatalf("ListThreadMessages: %v", err)
	}
	if got, want := len(messages), 3; got != want {
		t.Fatalf("persisted messages = %d, want existing user+assistant plus followup user only: %+v", got, messages)
	}
	if messages[1].Content != "Stored answer with /outputs/plot.png." || messages[1].RunID != firstRun.RunID {
		t.Fatalf("previous assistant message = %+v, want original durable assistant owned by first run", messages[1])
	}
	if messages[2].Role != "user" || messages[2].Content != "Now explain the axes." || messages[2].RunID != followupRun.RunID {
		t.Fatalf("followup user message = %+v, want new user turn owned by followup run %s", messages[2], followupRun.RunID)
	}
	select {
	case job := <-bus.Jobs():
		if len(job.Messages) != len(fullFollowupTranscript) {
			t.Fatalf("job messages = %d, want full incoming transcript %d", len(job.Messages), len(fullFollowupTranscript))
		}
	case <-time.After(time.Second):
		t.Fatalf("expected followup job")
	}
}

func TestServiceCreateRunKeepsInternalToolRunsOutOfVisibleThreadState(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "RareSpot followup thread",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}

	firstRun, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Run prairie dog detection on this image.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Run prairie dog detection on this image."}},
	})
	if err != nil {
		t.Fatalf("CreateRun first: %v", err)
	}
	drainJobs(bus)

	internalRun, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID:          thread.ThreadID,
		UserID:            "user-1",
		Goal:              "Run RareSpot ecology inference.",
		Messages:          []domain.ThreadMessage{{Role: "tool", Content: "RareSpot ecology inference requested."}},
		SelectedToolNames: []string{"rarespot_ecology_inference"},
		WorkflowHint:      domain.JSONMap{"id": "rarespot_ecology"},
		Metadata:          domain.JSONMap{"parent_run_id": firstRun.RunID, "tool_name": "rarespot_ecology_inference"},
	})
	if err != nil {
		t.Fatalf("CreateRun internal tool run: %v", err)
	}
	if internalRun.RunID == firstRun.RunID {
		t.Fatalf("internal run reused first run id %q", firstRun.RunID)
	}
	drainJobs(bus)

	if _, err := service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt-internal-rarespot-completed",
		RunID:     internalRun.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "run.completed",
		Payload:   domain.JSONMap{"response_text": "Internal RareSpot run completed."},
	}); err != nil {
		t.Fatalf("IngestRunEvent internal completed: %v", err)
	}

	afterInternal, err := mem.GetThread(ctx, thread.ThreadID)
	if err != nil {
		t.Fatalf("GetThread after internal run: %v", err)
	}
	if afterInternal.LatestRunID != firstRun.RunID {
		t.Fatalf("thread latest run id = %q, want user-facing run %q", afterInternal.LatestRunID, firstRun.RunID)
	}
	messagesAfterInternal, err := mem.ListThreadMessages(ctx, thread.ThreadID)
	if err != nil {
		t.Fatalf("ListThreadMessages after internal run: %v", err)
	}
	if got, want := len(messagesAfterInternal), 1; got != want {
		t.Fatalf("messages after internal run = %d, want %d: %+v", got, want, messagesAfterInternal)
	}
	if messagesAfterInternal[0].Role != "user" {
		t.Fatalf("first visible message role = %q, want user", messagesAfterInternal[0].Role)
	}

	followupTranscript := []domain.ThreadMessage{
		{Role: "user", Content: "Run prairie dog detection on this image."},
		{Role: "assistant", Content: "RareSpot detection completed with downloadable outputs."},
		{Role: "user", Content: "Now summarize the GPS metadata and compare detections."},
	}
	followupRun, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Now summarize the GPS metadata and compare detections.",
		Messages: followupTranscript,
	})
	if err != nil {
		t.Fatalf("CreateRun followup: %v", err)
	}

	messages, err := mem.ListThreadMessages(ctx, thread.ThreadID)
	if err != nil {
		t.Fatalf("ListThreadMessages followup: %v", err)
	}
	if got, want := len(messages), 3; got != want {
		t.Fatalf("persisted messages = %d, want %d: %+v", got, want, messages)
	}
	if messages[1].RunID != firstRun.RunID {
		t.Fatalf("previous assistant run id = %q, want first user-facing run %q", messages[1].RunID, firstRun.RunID)
	}
	if messages[2].RunID != followupRun.RunID {
		t.Fatalf("followup user run id = %q, want followup run %q", messages[2].RunID, followupRun.RunID)
	}
}

func TestServiceCreateRunIncludesPriorArtifactsInFollowupJob(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Artifact followup",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}

	firstRun, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Create the first plot.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Create the first plot."}},
	})
	if err != nil {
		t.Fatalf("CreateRun first: %v", err)
	}
	drainJobs(bus)

	_, err = service.IngestRunEvent(ctx, domain.AppendRunEventInput{
		EventID:   "evt-artifact-1",
		RunID:     firstRun.RunID,
		ThreadID:  thread.ThreadID,
		EventKind: "artifact.created",
		EventType: "artifact",
		Message:   "Created plot.",
		Payload: domain.JSONMap{
			"artifact_id": "artifact-plot",
			"output_id":   "output-plot",
			"kind":        "figure",
			"title":       "Squared Plot",
			"path":        "outputs/plot_squared.png",
			"source_path": "/tmp/artifacts/" + firstRun.RunID + "/outputs/plot_squared.png",
			"mime_type":   "image/png",
			"size_bytes":  123,
			"sha256":      "abc123",
			"tool_name":   "outputs_collector",
		},
	})
	if err != nil {
		t.Fatalf("IngestRunEvent artifact: %v", err)
	}

	foreignThread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-2",
		Title:  "Foreign artifact source",
	})
	if err != nil {
		t.Fatalf("CreateThread foreign: %v", err)
	}
	foreignRun, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: foreignThread.ThreadID,
		UserID:   "user-2",
		Goal:     "Create a private foreign table.",
	})
	if err != nil {
		t.Fatalf("CreateRun foreign: %v", err)
	}
	drainJobs(bus)
	if _, err := mem.CreateArtifact(ctx, domain.CreateArtifactInput{
		ArtifactID: "artifact-foreign",
		RunID:      foreignRun.RunID,
		ThreadID:   foreignThread.ThreadID,
		Kind:       "table",
		Path:       "outputs/private.csv",
		SourcePath: "/tmp/artifacts/" + foreignRun.RunID + "/outputs/private.csv",
	}); err != nil {
		t.Fatalf("CreateArtifact foreign: %v", err)
	}
	// A caller-controlled transcript reference must not turn another owner's run
	// into a prior-artifact capability for this thread.
	if _, err := mem.AppendThreadMessage(ctx, domain.ThreadMessage{
		ThreadID: thread.ThreadID,
		Role:     "assistant",
		Content:  "Guessed a foreign run id.",
		RunID:    foreignRun.RunID,
	}); err != nil {
		t.Fatalf("AppendThreadMessage foreign run reference: %v", err)
	}

	_, err = service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Add a reference line.",
		Messages: []domain.ThreadMessage{
			{Role: "user", Content: "Create the first plot."},
			{Role: "assistant", Content: "Created the first plot."},
			{Role: "user", Content: "Add a reference line."},
		},
	})
	if err != nil {
		t.Fatalf("CreateRun followup: %v", err)
	}

	select {
	case job := <-bus.Jobs():
		if got, want := len(job.ResourceDescriptors), 1; got != want {
			t.Fatalf("job resource descriptors = %d, want %d: %+v", got, want, job.ResourceDescriptors)
		}
		descriptor := job.ResourceDescriptors[0]
		if descriptor["artifact_id"] != "artifact-plot" {
			t.Fatalf("descriptor artifact id = %#v, want artifact-plot", descriptor["artifact_id"])
		}
		if descriptor["run_id"] != firstRun.RunID {
			t.Fatalf("descriptor run id = %#v, want %s", descriptor["run_id"], firstRun.RunID)
		}
		if descriptor["path"] != "outputs/plot_squared.png" {
			t.Fatalf("descriptor path = %#v, want outputs/plot_squared.png", descriptor["path"])
		}
	case <-time.After(time.Second):
		t.Fatalf("expected followup job")
	}
}

func TestServiceCreateRunDropsCallerArtifactsButKeepsServerSelectedResources(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := NewService(mem, bus)

	thread, err := service.CreateThread(ctx, CreateThreadRequest{
		UserID: "user-1",
		Title:  "Descriptor trust boundary",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	selected := domain.JSONMap{
		"type":           "selected_resource",
		"binding_schema": "ultra.selected_resource.v1",
		"authority":      "control_resource_catalog",
		"resource_id":    "file-owned",
		"file_id":        "file-owned",
		"sha256":         strings.Repeat("a", 64),
		"size_bytes":     int64(123),
		"metadata": domain.JSONMap{
			"caption": "owned-db",
		},
	}
	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "Analyze the selected database.",
		ResourceDescriptors: []domain.JSONMap{
			selected,
			{
				"type": "artifact", "artifact_id": "artifact-foreign",
				"run_id": "run-foreign", "path": "outputs/private.csv",
			},
			{
				"artifact_id": "artifact-foreign-untyped",
				"run_id":      "run-foreign",
				"path":        "outputs/private.csv",
			},
		},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}

	select {
	case job := <-bus.Jobs():
		if len(job.ResourceDescriptors) != 1 {
			t.Fatalf("job descriptors = %#v, want only selected resource", job.ResourceDescriptors)
		}
		if job.ResourceDescriptors[0]["resource_id"] != "file-owned" ||
			job.ResourceDescriptors[0]["authority"] != "control_resource_catalog" {
			t.Fatalf("selected resource binding changed: %#v", job.ResourceDescriptors[0])
		}
		metadata, ok := job.ResourceDescriptors[0]["metadata"].(domain.JSONMap)
		if !ok {
			t.Fatalf("selected resource metadata type = %T", job.ResourceDescriptors[0]["metadata"])
		}
		if metadata["caption"] != "owned-db" {
			t.Fatalf("selected resource metadata changed: %#v", metadata)
		}
	default:
		t.Fatal("CreateRun did not dispatch a job")
	}
	stored, err := mem.GetRun(ctx, run.RunID)
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	descriptors, ok := stored.Metadata["resource_descriptors"].([]domain.JSONMap)
	if !ok || len(descriptors) != 1 || descriptors[0]["resource_id"] != "file-owned" {
		t.Fatalf("stored descriptors = %T %#v, want only selected resource", stored.Metadata["resource_descriptors"], stored.Metadata["resource_descriptors"])
	}
	if strings.Contains(fmt.Sprint(stored.Metadata), "artifact-foreign") ||
		strings.Contains(fmt.Sprint(stored.Metadata), "run-foreign") {
		t.Fatalf("caller artifact capability persisted: %#v", stored.Metadata)
	}
}

func TestServiceCreateRunTellsThePersonWhenTheJobIsTooLarge(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	service := NewService(mem, &failingJobBus{jobErr: fmt.Errorf("%w: 9 bytes, the server accepts 8", eventbus.ErrMessageTooLarge)})
	thread, err := service.CreateThread(ctx, CreateThreadRequest{UserID: "user-1", Title: "Long chat"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}

	run, err := service.CreateRun(ctx, CreateRunRequest{
		ThreadID: thread.ThreadID, UserID: "user-1", Goal: "Go on.",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "Go on."}},
	})
	if !errors.Is(err, ErrJobTooLarge) {
		t.Fatalf("CreateRun error = %v, want ErrJobTooLarge", err)
	}
	if run.Status != domain.RunStatusFailed || run.Error != ErrJobTooLarge.Error() {
		t.Fatalf("run = %s %q, want failed with the reason alone", run.Status, run.Error)
	}
}
