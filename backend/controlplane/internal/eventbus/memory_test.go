package eventbus

import (
	"context"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func TestMemoryBusSubscribersReceiveIndependentRunEventStreams(t *testing.T) {
	t.Parallel()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	bus := NewMemoryBus()
	subA, unsubscribeA := bus.SubscribeRunEvents(ctx, "run-1")
	defer unsubscribeA()
	subB, unsubscribeB := bus.SubscribeRunEvents(ctx, "run-1")
	defer unsubscribeB()

	event := domain.RunEventRecord{RunID: "run-1", EventKind: "run.progress"}
	if err := bus.PublishRunEvent(ctx, event); err != nil {
		t.Fatalf("PublishRunEvent: %v", err)
	}
	if err := bus.PublishRunEvent(ctx, domain.RunEventRecord{RunID: "run-other", EventKind: "ignored"}); err != nil {
		t.Fatalf("PublishRunEvent other: %v", err)
	}

	for name, ch := range map[string]<-chan domain.RunEventRecord{"subscriber A": subA, "subscriber B": subB} {
		select {
		case got := <-ch:
			if got.RunID != "run-1" || got.EventKind != "run.progress" {
				t.Fatalf("%s got event = %+v, want run-1 progress", name, got)
			}
		case <-time.After(time.Second):
			t.Fatalf("%s did not receive fanout event", name)
		}
		select {
		case got := <-ch:
			t.Fatalf("%s received unrelated event: %+v", name, got)
		case <-time.After(20 * time.Millisecond):
		}
	}
}

func TestMemoryBusPublishRunEventDoesNotBlockWhenEventsChannelIsUndrained(t *testing.T) {
	t.Parallel()
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()

	bus := NewMemoryBus()
	for i := 0; i < 1100; i++ {
		if err := bus.PublishRunEvent(ctx, domain.RunEventRecord{
			RunID:     "run-long",
			EventKind: "message.delta",
			Sequence:  int64(i + 1),
		}); err != nil {
			t.Fatalf("PublishRunEvent %d returned %v; long runs must not block when Events() is undrained", i+1, err)
		}
	}
}

func TestMemoryBusPublishJobBuffersThousandJobBurstWhenWorkerIsStarting(t *testing.T) {
	t.Parallel()
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()

	bus := NewMemoryBus()
	for i := 0; i < 1000; i++ {
		if err := bus.PublishJob(ctx, Job{
			RunID:    "run-burst",
			ThreadID: "thread-burst",
			UserID:   "user-1",
			Goal:     "burst job",
		}); err != nil {
			t.Fatalf("PublishJob %d returned %v; burst submits should survive worker startup lag", i+1, err)
		}
	}
}

func TestMemoryBusPublishReportsAFullQueue(t *testing.T) {
	t.Parallel()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	bus := NewMemoryBus()
	for i := 0; i < jobBufferSize; i++ {
		if err := bus.PublishJob(ctx, Job{RunID: "run-unread"}); err != nil {
			t.Fatalf("PublishJob %d: %v", i+1, err)
		}
	}
	if err := bus.PublishJob(ctx, Job{RunID: "run-unread"}); err == nil || ctx.Err() != nil {
		t.Fatalf("PublishJob on a full queue = %v (context: %v), want an immediate error", err, ctx.Err())
	}
}

func TestMemoryBusPublishesImageJobs(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	bus := NewMemoryBus()
	job := ImageJob{
		JobID:       "imgjob_memory",
		OwnerUserID: "user-1",
		OwnerOrgID:  "org-1",
		JobType:     "image.derive_pyramid",
		ResourceIDs: []string{"file-a"},
	}

	if err := bus.PublishImageJob(ctx, job); err != nil {
		t.Fatalf("PublishImageJob: %v", err)
	}

	select {
	case got := <-bus.ImageJobs():
		if got.JobID != job.JobID || got.JobType != job.JobType || got.OwnerUserID != job.OwnerUserID {
			t.Fatalf("image job = %+v, want %+v", got, job)
		}
	case <-time.After(time.Second):
		t.Fatalf("expected published image job")
	}
}

func TestMemoryBusPublishCancelBuffersThousandCancelBurstWhenWorkerIsStarting(t *testing.T) {
	t.Parallel()
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()

	bus := NewMemoryBus()
	for i := 0; i < 1000; i++ {
		if err := bus.PublishCancel(ctx, CancelSignal{
			RunID:  "run-burst",
			UserID: "user-1",
			Reason: "operator soak",
		}); err != nil {
			t.Fatalf("PublishCancel %d returned %v; burst cancels should survive worker startup lag", i+1, err)
		}
	}
}

func TestMemoryBusSubscriberBuffersThousandEventBurst(t *testing.T) {
	t.Parallel()
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()

	bus := NewMemoryBus()
	events, unsubscribe := bus.SubscribeRunEvents(ctx, "run-long")
	defer unsubscribe()

	for i := 0; i < 1000; i++ {
		if err := bus.PublishRunEvent(ctx, domain.RunEventRecord{
			RunID:     "run-long",
			EventKind: "message.delta",
			Sequence:  int64(i + 1),
		}); err != nil {
			t.Fatalf("PublishRunEvent %d: %v", i+1, err)
		}
	}

	for i := 0; i < 1000; i++ {
		select {
		case event := <-events:
			if event.Sequence != int64(i+1) {
				t.Fatalf("event %d sequence = %d, want %d", i+1, event.Sequence, i+1)
			}
		case <-ctx.Done():
			t.Fatalf("received %d/1000 burst events before timeout", i)
		}
	}
}
