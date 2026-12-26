package eventbus

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/testdb"
	"github.com/nats-io/nats.go"
)

func TestNATSMessageIDForTrainingJobUsesDispatchID(t *testing.T) {
	t.Parallel()

	if got := natsMessageIDForTrainingJob(TrainingJob{JobID: "training_job_abc"}); got != "training-job:training_job_abc" {
		t.Fatalf("natsMessageIDForTrainingJob() = %q, want training-job:training_job_abc", got)
	}
	if got := natsMessageIDForTrainingJob(TrainingJob{JobID: "training_job_abc", DispatchID: "dispatch-2"}); got != "training-job:training_job_abc:dispatch-2" {
		t.Fatalf("natsMessageIDForTrainingJob() = %q, want training-job:training_job_abc:dispatch-2", got)
	}
}

func TestNATSBusKnowsWhetherTrainingJobsWait(t *testing.T) {
	url := testdb.NATSURL(t)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	suffix := fmt.Sprintf("%d", time.Now().UnixNano())
	stream := "ULTRA_TEST_TRAINING_QUEUE_" + suffix
	subject := "ultra.test." + suffix + ".training"
	bus, err := newTestBus(ctx, NATSConfig{
		URL:                   url,
		Stream:                stream,
		JobsSubject:           "ultra.test." + suffix + ".jobs",
		TrainingJobsSubject:   subject,
		EventsSubject:         "ultra.test." + suffix + ".events",
		CancelSubject:         "ultra.test." + suffix + ".cancel",
		TrainingWorkerDurable: "trainer",
	})
	if err != nil {
		t.Fatalf("NewNATSBus: %v", err)
	}
	defer bus.Close()
	defer func() {
		_ = bus.js.DeleteStream(stream)
	}()
	wantWaiting := func(want bool, when string) {
		t.Helper()
		if got, err := bus.TrainingJobsWaiting(ctx); err != nil || got != want {
			t.Fatalf("TrainingJobsWaiting %s = %t (err %v), want %t", when, got, err, want)
		}
	}

	if err := bus.PublishTrainingJob(ctx, TrainingJob{JobID: "training_job_1"}); err != nil {
		t.Fatalf("PublishTrainingJob: %v", err)
	}
	wantWaiting(true, "before the first worker")
	worker, err := bus.js.PullSubscribe(subject, "trainer", nats.BindStream(stream), nats.MaxAckPending(1))
	if err != nil {
		t.Fatalf("PullSubscribe: %v", err)
	}
	wantWaiting(true, "before the first fetch")
	messages, err := worker.Fetch(1, nats.Context(ctx))
	if err != nil || len(messages) != 1 {
		t.Fatalf("Fetch = %d messages (err %v), want 1", len(messages), err)
	}
	wantWaiting(false, "while a worker has the only job")
	if err := bus.PublishJob(ctx, Job{RunID: "run-1"}); err != nil {
		t.Fatalf("PublishJob: %v", err)
	}
	wantWaiting(false, "while only a run waits")
	if err := bus.PublishTrainingJob(ctx, TrainingJob{JobID: "training_job_2"}); err != nil {
		t.Fatalf("PublishTrainingJob: %v", err)
	}
	wantWaiting(true, "behind a job in work")
	if err := messages[0].AckSync(nats.Context(ctx)); err != nil {
		t.Fatalf("AckSync: %v", err)
	}
	wantWaiting(true, "until the second job is fetched")
}
