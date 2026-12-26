package store

import (
	"context"
	"fmt"
	"sort"
	"sync"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func appendEventTestRun(t *testing.T, s *PostgresStore) domain.RunRecord {
	t.Helper()
	ctx := context.Background()
	userID := fmt.Sprintf("append-evt-user-%d", time.Now().UnixNano())
	thread, err := s.CreateThread(ctx, domain.CreateThreadInput{UserID: userID, Title: "append event"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := s.CreateRun(ctx, domain.CreateRunInput{
		ThreadID: thread.ThreadID,
		UserID:   userID,
		Goal:     "append event",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "append"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	return run
}

// The single-statement allocator must hand out gapless, duplicate-free
// sequences under heavy same-run concurrency with zero unique-violation
// errors surfacing to callers.
func TestPostgresAppendRunEventConcurrentSameRunSequences(t *testing.T) {
	s := newPostgresTestStore(t)
	run := appendEventTestRun(t, s)
	ctx := context.Background()

	const workers = 16
	const eventsPerWorker = 25
	var wg sync.WaitGroup
	sequences := make(chan int64, workers*eventsPerWorker)
	errs := make(chan error, workers*eventsPerWorker)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < eventsPerWorker; i++ {
				event, err := s.AppendRunEvent(ctx, domain.AppendRunEventInput{
					RunID:     run.RunID,
					ThreadID:  run.ThreadID,
					EventKind: "log.delta",
					Message:   "concurrent append",
				})
				if err != nil {
					errs <- err
					return
				}
				sequences <- event.Sequence
			}
		}()
	}
	wg.Wait()
	close(sequences)
	close(errs)
	for err := range errs {
		t.Fatalf("AppendRunEvent: %v", err)
	}
	collected := make([]int64, 0, workers*eventsPerWorker)
	for sequence := range sequences {
		collected = append(collected, sequence)
	}
	if len(collected) != workers*eventsPerWorker {
		t.Fatalf("appended %d events, want %d", len(collected), workers*eventsPerWorker)
	}
	sort.Slice(collected, func(i, j int) bool { return collected[i] < collected[j] })
	for index, sequence := range collected {
		if sequence != int64(index+1) {
			t.Fatalf("sequence[%d] = %d, want gapless 1..%d (got %v...)", index, sequence, len(collected), collected[:index+1])
		}
	}
}

// The allocator must self-heal when its counter row is missing or stale
// relative to the events table (deleted backfill, mixed-version writers).
func TestPostgresAppendRunEventSelfHealsStaleSequenceCounter(t *testing.T) {
	s := newPostgresTestStore(t)
	run := appendEventTestRun(t, s)
	ctx := context.Background()

	first, err := s.AppendRunEvent(ctx, domain.AppendRunEventInput{
		RunID: run.RunID, EventKind: "log.delta", Message: "one",
	})
	if err != nil {
		t.Fatalf("AppendRunEvent: %v", err)
	}
	// Sabotage the counter both ways: delete it, then recreate it stale.
	if _, err := s.pool.Exec(ctx, `DELETE FROM control_run_event_sequences WHERE run_id = $1`, run.RunID); err != nil {
		t.Fatalf("delete counter: %v", err)
	}
	second, err := s.AppendRunEvent(ctx, domain.AppendRunEventInput{
		RunID: run.RunID, EventKind: "log.delta", Message: "two",
	})
	if err != nil {
		t.Fatalf("AppendRunEvent after deleted counter: %v", err)
	}
	if second.Sequence <= first.Sequence {
		t.Fatalf("sequence after deleted counter = %d, want > %d", second.Sequence, first.Sequence)
	}
	if _, err := s.pool.Exec(ctx, `UPDATE control_run_event_sequences SET last_sequence = 0 WHERE run_id = $1`, run.RunID); err != nil {
		t.Fatalf("stale counter: %v", err)
	}
	third, err := s.AppendRunEvent(ctx, domain.AppendRunEventInput{
		RunID: run.RunID, EventKind: "log.delta", Message: "three",
	})
	if err != nil {
		t.Fatalf("AppendRunEvent after stale counter: %v", err)
	}
	if third.Sequence <= second.Sequence {
		t.Fatalf("sequence after stale counter = %d, want > %d", third.Sequence, second.Sequence)
	}
}
