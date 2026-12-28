package httpapi

import (
	"context"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/jackc/pgx/v5/pgxpool"
)

type trainingRecoveryTestStore interface {
	TrainingRecoveryStore
	CreateTrainingJob(context.Context, domain.CreateTrainingJobInput) (domain.TrainingJobRecord, error)
	AcquireTrainingJobLease(context.Context, domain.AcquireTrainingJobLeaseInput) (domain.TrainingJobLeaseRecord, domain.TrainingJobRecord, error)
}

// loseTrainingWorker lets a worker take the job and die so long ago that the
// recovery is due.
func loseTrainingWorker(t *testing.T, jobs trainingRecoveryTestStore, jobID string) {
	t.Helper()
	if _, _, err := jobs.AcquireTrainingJobLease(context.Background(), domain.AcquireTrainingJobLeaseInput{
		JobID: jobID, WorkerID: "dead", TTL: time.Minute, Now: domain.Now().Add(-time.Hour),
	}); err != nil {
		t.Fatal(err)
	}
}

func newLostTrainingJob(t *testing.T, jobs trainingRecoveryTestStore, params domain.JSONMap) domain.TrainingJobRecord {
	t.Helper()
	job, err := jobs.CreateTrainingJob(context.Background(), domain.CreateTrainingJobInput{ModelKey: store.TrainingSeedModelKey, JobType: "training.sync", Params: params})
	if err != nil {
		t.Fatal(err)
	}
	loseTrainingWorker(t, jobs, job.JobID)
	return job
}

func TestRecoverTrainingJobsSendsTheSameJobAgain(t *testing.T) {
	router, mem, bus := newTrainingTestRouter(t)
	if rec, _ := doJSON(t, router, http.MethodPost, "/v2/training/models/"+store.TrainingSeedModelKey+"/sync", nil); rec.Code != http.StatusAccepted {
		t.Fatalf("dispatch = %d body=%s", rec.Code, rec.Body.String())
	}
	loseTrainingWorker(t, mem, bus.TrainingJobs()[0].JobID)
	for range 2 { // The second pass finds nothing to do.
		if err := RecoverTrainingJobs(context.Background(), mem, bus, "", 0); err != nil {
			t.Fatal(err)
		}
	}
	sent := bus.TrainingJobs()
	if len(sent) != 2 {
		t.Fatalf("messages = %+v, want the first one and one more", sent)
	}
	again := sent[1]
	if again.DispatchID == "" {
		t.Fatal("NATS would drop the second message as a repeat")
	}
	again.DispatchID = ""
	if !reflect.DeepEqual(again, sent[0]) {
		t.Fatalf("second message = %+v, want %+v", again, sent[0])
	}
}

// trainingQueueStandIn is a queue with waiting jobs or with trouble.
type trainingQueueStandIn struct {
	*eventbus.MemoryBus
	waiting     bool
	unreachable bool
	refuses     string // a job id
}

func (q trainingQueueStandIn) TrainingJobsWaiting(ctx context.Context) (bool, error) {
	if q.unreachable {
		return false, errors.New("nats unavailable")
	}
	return q.waiting, requireDeadline(ctx)
}

func (q trainingQueueStandIn) PublishTrainingJob(ctx context.Context, job eventbus.TrainingJob) error {
	if job.JobID == q.refuses {
		return errors.New("nats unavailable")
	}
	return errors.Join(requireDeadline(ctx), q.MemoryBus.PublishTrainingJob(ctx, job))
}

func requireDeadline(ctx context.Context) error {
	if _, ok := ctx.Deadline(); !ok {
		return errors.New("NATS can keep a caller without a deadline waiting for good")
	}
	return nil
}

func TestRecoverTrainingJobsGoesOnWhenOneCannotBeSent(t *testing.T) {
	mem, bus := store.NewMemoryStore(), eventbus.NewMemoryBus()
	first, second, third := newLostTrainingJob(t, mem, nil), newLostTrainingJob(t, mem, nil), newLostTrainingJob(t, mem, nil)
	err := RecoverTrainingJobs(context.Background(), mem, trainingQueueStandIn{MemoryBus: bus, refuses: second.JobID}, "", 0)
	if err == nil || !strings.Contains(err.Error(), second.JobID) || !strings.Contains(err.Error(), "nats unavailable") {
		t.Fatalf("error = %v, want the job and the reason", err)
	}
	if sent := bus.TrainingJobs(); len(sent) != 2 || sent[0].JobID != first.JobID || sent[1].JobID != third.JobID {
		t.Fatalf("messages = %+v, want the other two, oldest first", sent)
	}
	if job, err := mem.GetTrainingJob(context.Background(), second.JobID); err != nil || job.Status != "queued" {
		t.Fatalf("job = %+v (err %v), want it queued for a later pass", job, err)
	}
}

func TestRecoverTrainingJobsLooksIntoTheQueueFirst(t *testing.T) {
	mem, bus := store.NewMemoryStore(), eventbus.NewMemoryBus()
	job := newLostTrainingJob(t, mem, nil)
	queued, changed, err := mem.RecoverTrainingJob(context.Background(), domain.RecoverTrainingJobInput{JobID: job.JobID, DispatchID: "second", Now: domain.Now().Add(-30 * time.Minute)})
	if err != nil || !changed {
		t.Fatalf("changed %t (err %v), want a job that was queued half an hour ago", changed, err)
	}
	if err := RecoverTrainingJobs(context.Background(), mem, trainingQueueStandIn{MemoryBus: bus, waiting: true}, "", 0); err != nil {
		t.Fatal(err)
	}
	if err := RecoverTrainingJobs(context.Background(), mem, trainingQueueStandIn{MemoryBus: bus, unreachable: true}, "", 0); err == nil || !strings.Contains(err.Error(), "nats unavailable") {
		t.Fatalf("error = %v, want the reason", err)
	}
	if after, err := mem.GetTrainingJob(context.Background(), job.JobID); err != nil || !reflect.DeepEqual(after, queued) || len(bus.TrainingJobs()) != 0 {
		t.Fatalf("job = %+v (err %v), messages = %+v, want nothing touched", after, err, bus.TrainingJobs())
	}
	if err := RecoverTrainingJobs(context.Background(), mem, trainingQueueStandIn{MemoryBus: bus}, "", 0); err != nil {
		t.Fatal(err)
	}
	if sent := bus.TrainingJobs(); len(sent) != 1 || sent[0].JobID != job.JobID {
		t.Fatalf("messages = %+v, want the job, for the queue is empty", sent)
	}
}

func TestRecoverTrainingJobsRemovesTheSnapshotOfAJobItGivesUp(t *testing.T) {
	mem, bus, root := store.NewMemoryStore(), eventbus.NewMemoryBus(), t.TempDir()
	snapshot := filepath.Join(root, reviewSnapshotPrefix+"job")
	if err := os.Mkdir(snapshot, 0o700); err != nil {
		t.Fatal(err)
	}
	job := newLostTrainingJob(t, mem, domain.JSONMap{"review_pool_digest": "digest", "frame_source_dir": snapshot})
	for start := 1; ; start++ {
		if err := RecoverTrainingJobs(context.Background(), mem, bus, root, 0); err != nil {
			t.Fatal(err)
		}
		if start == 3 {
			break
		}
		if _, err := os.Stat(snapshot); err != nil {
			t.Fatalf("the snapshot is gone after start %d: %v", start, err)
		}
		loseTrainingWorker(t, mem, job.JobID)
	}
	if after, err := mem.GetTrainingJob(context.Background(), job.JobID); err != nil || after.Status != "failed" {
		t.Fatalf("job = %+v (err %v), want it given up", after, err)
	}
	if _, err := os.Stat(snapshot); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("the snapshot of a job that was given up is still there (err %v)", err)
	}
	if sent := bus.TrainingJobs(); len(sent) != 2 {
		t.Fatalf("messages = %+v, want one after each of the first two starts", sent)
	}
}

func TestTwoControlPlanesSendALostTrainingJobOnce(t *testing.T) {
	recoverAtOnce := func(t *testing.T, controlPlanes ...trainingRecoveryTestStore) {
		bus := eventbus.NewMemoryBus()
		want := map[string]int{}
		for range 20 {
			want[newLostTrainingJob(t, controlPlanes[0], nil).JobID] = 1
		}
		var start, done sync.WaitGroup
		start.Add(1)
		for _, jobs := range controlPlanes {
			done.Go(func() {
				start.Wait()
				if err := RecoverTrainingJobs(context.Background(), jobs, bus, "", 1000); err != nil {
					t.Error(err)
				}
			})
		}
		start.Done()
		done.Wait()
		got := map[string]int{}
		for _, message := range bus.TrainingJobs() {
			if want[message.JobID] > 0 { // The database may hold jobs of other tests.
				got[message.JobID]++
			}
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("messages per job = %v, want one for each of the %d", got, len(want))
		}
	}
	t.Run("memory", func(t *testing.T) {
		mem := store.NewMemoryStore()
		recoverAtOnce(t, mem, mem)
	})
	t.Run("postgres", func(t *testing.T) {
		dsn := os.Getenv("ULTRA_CONTROL_TEST_DATABASE_URL")
		if dsn == "" {
			t.Skip("ULTRA_CONTROL_TEST_DATABASE_URL is not set")
		}
		connect := func() trainingRecoveryTestStore {
			pool, err := pgxpool.New(context.Background(), dsn)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(pool.Close)
			if err := store.ApplyPostgresSchema(context.Background(), pool); err != nil {
				t.Fatal(err)
			}
			return store.NewPostgresStore(pool)
		}
		recoverAtOnce(t, connect(), connect())
	})
}
