package runcontrol

import (
	"context"
	"errors"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/testdb"
)

func assertRuntimeFacts(t *testing.T, facts domain.JSONMap) {
	t.Helper()
	wantInstant := "2026-06-25T00:42:05.123456789Z"
	if facts["run_started_at"] != wantInstant {
		t.Fatalf("run_started_at = %#v, want %s", facts["run_started_at"], wantInstant)
	}
	if facts["current_datetime_utc"] != wantInstant {
		t.Fatalf("current_datetime_utc = %#v, want %s", facts["current_datetime_utc"], wantInstant)
	}
	if facts["current_date_utc"] != "Thursday, June 25, 2026" {
		t.Fatalf("current_date_utc = %#v", facts["current_date_utc"])
	}
	if facts["user_timezone"] != "America/Los_Angeles" {
		t.Fatalf("user_timezone = %#v", facts["user_timezone"])
	}
	if facts["local_datetime"] != "Wednesday, June 24, 2026 17:42:05 PDT" {
		t.Fatalf("local_datetime = %#v", facts["local_datetime"])
	}
	if facts["product_name"] != "Ultra" {
		t.Fatalf("product_name = %#v", facts["product_name"])
	}
	if facts["app_name"] != "BisQue Ultra Control Plane" {
		t.Fatalf("app_name = %#v", facts["app_name"])
	}
	if facts["app_version"] != "2026.6" {
		t.Fatalf("app_version = %#v", facts["app_version"])
	}
	if facts["deployment_environment"] != "production" {
		t.Fatalf("deployment_environment = %#v", facts["deployment_environment"])
	}
	if facts["public_url"] != "https://ultra.example.edu" {
		t.Fatalf("public_url = %#v", facts["public_url"])
	}
}

// aheadStore reads its leases with a clock that is ahead of this host.
type aheadStore struct {
	*store.MemoryStore
	by time.Duration
}

func (s aheadStore) GetRunLease(ctx context.Context, runID string) (domain.RunLeaseRecord, bool, error) {
	lease, found, err := s.MemoryStore.GetRunLease(ctx, runID)
	lease.ReadAt = lease.ReadAt.Add(s.by)
	return lease, found, err
}

func newPostgresStore(t testing.TB) *store.PostgresStore {
	t.Helper()
	pool := testdb.Pool(t)
	if err := store.ApplyPostgresSchema(context.Background(), pool); err != nil {
		t.Fatal(err)
	}
	return store.NewPostgresStore(pool)
}

type racingIdempotencyStore struct {
	*store.MemoryStore
	mu      sync.Mutex
	calls   int
	release chan struct{}
	once    sync.Once
}

func newRacingIdempotencyStore() *racingIdempotencyStore {
	return &racingIdempotencyStore{
		MemoryStore: store.NewMemoryStore(),
		release:     make(chan struct{}),
	}
}

func (s *racingIdempotencyStore) FindRunByIdempotencyKey(ctx context.Context, threadID string, userID string, idempotencyKey string) (domain.RunRecord, bool, error) {
	run, found, err := s.MemoryStore.FindRunByIdempotencyKey(ctx, threadID, userID, idempotencyKey)
	s.mu.Lock()
	s.calls++
	if s.calls == 2 {
		s.once.Do(func() { close(s.release) })
	}
	s.mu.Unlock()
	select {
	case <-s.release:
	case <-time.After(50 * time.Millisecond):
		s.once.Do(func() { close(s.release) })
	}
	return run, found, err
}

type conflictingIdempotencyStore struct {
	*store.MemoryStore
	mu        sync.Mutex
	findCalls int
}

func (s *conflictingIdempotencyStore) FindRunByIdempotencyKey(ctx context.Context, threadID string, userID string, idempotencyKey string) (domain.RunRecord, bool, error) {
	s.mu.Lock()
	s.findCalls++
	call := s.findCalls
	s.mu.Unlock()
	if call == 1 {
		return domain.RunRecord{}, false, nil
	}
	return s.MemoryStore.FindRunByIdempotencyKey(ctx, threadID, userID, idempotencyKey)
}

func (s *conflictingIdempotencyStore) CreateRun(ctx context.Context, input domain.CreateRunInput) (domain.RunRecord, error) {
	_ = ctx
	_ = input
	return domain.RunRecord{}, store.ErrConflict
}

type blockingCompleteRunStore struct {
	*store.MemoryStore
	once    sync.Once
	started chan struct{}
	release chan struct{}
}

func (s *blockingCompleteRunStore) CompleteRun(ctx context.Context, input domain.CompleteRunInput) (domain.RunRecord, error) {
	if strings.TrimSpace(input.ResponseText) != "" {
		s.once.Do(func() { close(s.started) })
		select {
		case <-s.release:
		case <-ctx.Done():
			return domain.RunRecord{}, ctx.Err()
		}
	}
	return s.MemoryStore.CompleteRun(ctx, input)
}

type failOnceStatusStore struct {
	*store.MemoryStore
	mu         sync.Mutex
	failStatus domain.RunStatus
	err        error
	failed     bool
}

func (s *failOnceStatusStore) UpdateRunStatus(ctx context.Context, runID string, status domain.RunStatus, responseText string, errorText string) (domain.RunRecord, error) {
	s.mu.Lock()
	shouldFail := !s.failed && status == s.failStatus
	if shouldFail {
		s.failed = true
	}
	s.mu.Unlock()
	if shouldFail {
		return domain.RunRecord{}, s.err
	}
	return s.MemoryStore.UpdateRunStatus(ctx, runID, status, responseText, errorText)
}

func (s *failOnceStatusStore) CompleteRun(ctx context.Context, input domain.CompleteRunInput) (domain.RunRecord, error) {
	s.mu.Lock()
	shouldFail := !s.failed && s.failStatus == domain.RunStatusSucceeded
	if shouldFail {
		s.failed = true
	}
	s.mu.Unlock()
	if shouldFail {
		return domain.RunRecord{}, s.err
	}
	return s.MemoryStore.CompleteRun(ctx, input)
}

type unreadableEventsStore struct {
	*store.MemoryStore
	err error
}

func (s *unreadableEventsStore) ListRunEvents(ctx context.Context, runID string, limit int) ([]domain.RunEventRecord, error) {
	if s.err != nil {
		return nil, s.err
	}
	return s.MemoryStore.ListRunEvents(ctx, runID, limit)
}

type unmarkableRunStore struct{ *store.MemoryStore }

func (unmarkableRunStore) MarkRunDispatched(context.Context, string, time.Time) (domain.RunRecord, error) {
	return domain.RunRecord{}, errors.New("the store is away")
}

type failingAppendEventStore struct {
	*store.MemoryStore
	matchKind string
	err       error
}

func (s *failingAppendEventStore) AppendRunEvent(ctx context.Context, input domain.AppendRunEventInput) (domain.RunEventRecord, error) {
	if input.EventKind == s.matchKind {
		return domain.RunEventRecord{}, s.err
	}
	return s.MemoryStore.AppendRunEvent(ctx, input)
}

type failOnceAppendEventStore struct {
	*store.MemoryStore
	mu        sync.Mutex
	matchKind string
	err       error
	failed    bool
}

func (s *failOnceAppendEventStore) AppendRunEvent(ctx context.Context, input domain.AppendRunEventInput) (domain.RunEventRecord, error) {
	s.mu.Lock()
	shouldFail := !s.failed && input.EventKind == s.matchKind
	if shouldFail {
		s.failed = true
	}
	s.mu.Unlock()
	if shouldFail {
		return domain.RunEventRecord{}, s.err
	}
	return s.MemoryStore.AppendRunEvent(ctx, input)
}

// duplicateEventRaceStore notices when the target event is appended twice at once.
type duplicateEventRaceStore struct {
	*store.MemoryStore
	targetID   string
	inAppend   atomic.Int32
	overlapped atomic.Bool
}

func (s *duplicateEventRaceStore) AppendRunEventIfRunActive(ctx context.Context, input domain.AppendRunEventInput) (domain.RunEventRecord, store.RunEventAppendOutcome, error) {
	if input.EventID == s.targetID {
		if s.inAppend.Add(1) > 1 {
			s.overlapped.Store(true)
		}
		defer s.inAppend.Add(-1)
		time.Sleep(20 * time.Millisecond) // the second delivery has time to arrive
	}
	return s.MemoryStore.AppendRunEventIfRunActive(ctx, input)
}

type failOnceRunEventBus struct {
	*eventbus.MemoryBus
	mu        sync.Mutex
	matchKind string
	err       error
	failed    bool
}

func (b *failOnceRunEventBus) PublishRunEvent(ctx context.Context, event domain.RunEventRecord) error {
	b.mu.Lock()
	shouldFail := !b.failed && event.EventKind == b.matchKind
	if shouldFail {
		b.failed = true
	}
	b.mu.Unlock()
	if shouldFail {
		return b.err
	}
	return b.MemoryBus.PublishRunEvent(ctx, event)
}

func sameStringSlice(value any, want []string) bool {
	switch typed := value.(type) {
	case []string:
		if len(typed) != len(want) {
			return false
		}
		for index := range typed {
			if typed[index] != want[index] {
				return false
			}
		}
		return true
	case []any:
		if len(typed) != len(want) {
			return false
		}
		for index := range typed {
			if typed[index] != want[index] {
				return false
			}
		}
		return true
	default:
		return false
	}
}

func drainRunEvents(bus *eventbus.MemoryBus) {
	for {
		select {
		case <-bus.Events():
		default:
			return
		}
	}
}

func drainJobs(bus *eventbus.MemoryBus) {
	for {
		select {
		case <-bus.Jobs():
		default:
			return
		}
	}
}

func twoDigit(value int) string {
	if value < 10 {
		return "0" + string(rune('0'+value))
	}
	return string(rune('0'+(value/10)%10)) + string(rune('0'+value%10))
}

type failingCancelBus struct {
	cancelErr     error
	jobs          []eventbus.Job
	cancellations []eventbus.CancelSignal
	events        []domain.RunEventRecord
}

func (b *failingCancelBus) PublishJob(ctx context.Context, job eventbus.Job) error {
	_ = ctx
	b.jobs = append(b.jobs, job)
	return nil
}

func (b *failingCancelBus) PublishCancel(ctx context.Context, cancel eventbus.CancelSignal) error {
	_ = ctx
	b.cancellations = append(b.cancellations, cancel)
	return b.cancelErr
}

func (b *failingCancelBus) PublishRunEvent(ctx context.Context, event domain.RunEventRecord) error {
	_ = ctx
	b.events = append(b.events, event)
	return nil
}

type failingJobBus struct {
	jobErr        error
	jobs          []eventbus.Job
	cancellations []eventbus.CancelSignal
	events        []domain.RunEventRecord
}

func (b *failingJobBus) PublishJob(ctx context.Context, job eventbus.Job) error {
	_ = ctx
	b.jobs = append(b.jobs, job)
	return b.jobErr
}

func (b *failingJobBus) PublishCancel(ctx context.Context, cancel eventbus.CancelSignal) error {
	_ = ctx
	b.cancellations = append(b.cancellations, cancel)
	return nil
}

func (b *failingJobBus) PublishRunEvent(ctx context.Context, event domain.RunEventRecord) error {
	_ = ctx
	b.events = append(b.events, event)
	return nil
}

type refusingJobBus struct {
	*eventbus.MemoryBus
	refusedRunID string
	err          error
}

func (b *refusingJobBus) PublishJob(ctx context.Context, job eventbus.Job) error {
	if job.RunID == b.refusedRunID {
		return b.err
	}
	return b.MemoryBus.PublishJob(ctx, job)
}

type failingRunEventBus struct {
	eventErr      error
	jobs          []eventbus.Job
	cancellations []eventbus.CancelSignal
	events        []domain.RunEventRecord
}

func (b *failingRunEventBus) PublishJob(ctx context.Context, job eventbus.Job) error {
	_ = ctx
	b.jobs = append(b.jobs, job)
	return nil
}

func (b *failingRunEventBus) PublishCancel(ctx context.Context, cancel eventbus.CancelSignal) error {
	_ = ctx
	b.cancellations = append(b.cancellations, cancel)
	return nil
}

func (b *failingRunEventBus) PublishRunEvent(ctx context.Context, event domain.RunEventRecord) error {
	_ = ctx
	b.events = append(b.events, event)
	return b.eventErr
}

type statusWriteCountingStore struct {
	*store.MemoryStore
	mu                sync.Mutex
	statusWriteCounts map[string]int
}

func (s *statusWriteCountingStore) UpdateRunStatus(ctx context.Context, runID string, status domain.RunStatus, node string, errorText string) (domain.RunRecord, error) {
	s.mu.Lock()
	if s.statusWriteCounts == nil {
		s.statusWriteCounts = map[string]int{}
	}
	s.statusWriteCounts[runID]++
	s.mu.Unlock()
	return s.MemoryStore.UpdateRunStatus(ctx, runID, status, node, errorText)
}
