package app

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/config"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestLoopGoesOnAfterAPassThatPanicsOrFails(t *testing.T) {
	var log bytes.Buffer
	defer slog.SetDefault(slog.Default())
	slog.SetDefault(slog.New(slog.NewTextHandler(&log, nil)))
	synctest.Test(t, func(t *testing.T) {
		ctx, stop := context.WithCancel(context.Background())
		start := time.Now()
		var background loops
		var passes []time.Duration
		background.every(ctx, "example", time.Second, time.Minute, func(context.Context) error {
			passes = append(passes, time.Since(start))
			switch len(passes) {
			case 1:
				panic("the first pass panics")
			case 2:
				return errors.New("the second pass fails")
			}
			return nil
		})
		time.Sleep(3 * time.Minute)
		stop()
		background.Wait()
		if want := []time.Duration{time.Second, 61 * time.Second, 121 * time.Second}; !slices.Equal(passes, want) {
			t.Errorf("passes ran after %v, want %v", passes, want)
		}
	})
	for _, want := range []string{"pass=example", "the first pass panics", "the second pass fails"} {
		if !strings.Contains(log.String(), want) {
			t.Errorf("the log does not say %q:\n%s", want, &log)
		}
	}
}

// watchedStore tells called which part of the background work asks for something.
type watchedStore struct {
	Store
	called func(pass string)
}

func (s watchedStore) ExpireNoteAppendProposals(ctx context.Context, now time.Time, limit int) (int, error) {
	s.called("note proposals")
	return s.Store.ExpireNoteAppendProposals(ctx, now, limit)
}

func (s watchedStore) ClaimResourcesPastRetention(ctx context.Context, lease time.Duration, limit int) ([]domain.ResourceRecord, error) {
	s.called("retention")
	return s.Store.ClaimResourcesPastRetention(ctx, lease, limit)
}

func (s watchedStore) PruneRunEventDeltas(ctx context.Context, olderThan time.Time, kinds []string, limit int) (int64, error) {
	s.called("event deltas")
	return s.Store.PruneRunEventDeltas(ctx, olderThan, kinds, limit)
}

func (s watchedStore) ListRuns(ctx context.Context, input domain.RunListInput) ([]domain.RunRecord, error) {
	if input.Status == string(domain.RunStatusQueued) {
		s.called("run leases")
	}
	return s.Store.ListRuns(ctx, input)
}

func TestAppRunsItsPassesOnTime(t *testing.T) {
	uploadRoot := t.TempDir()
	markers := []string{
		filepath.Join(uploadRoot, ".tombstones", "deleted", "file_in_use"),
		filepath.Join(uploadRoot, ".tombstones", "cleanup", "file_gone"),
	}
	left := func() (left []string) {
		for _, marker := range markers {
			if _, err := os.Stat(marker); err == nil {
				left = append(left, marker)
			}
		}
		return left
	}
	synctest.Test(t, func(t *testing.T) {
		application, err := New(config.Config{
			UploadRoot:             uploadRoot,
			RunRecoveryEnabled:     true,
			RetentionGCEnabled:     true,
			RetentionGCBatch:       10,
			RunEventDeltaRetention: time.Hour,
		})
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		if _, err := application.Store.(*store.MemoryStore).UpsertResource(t.Context(), domain.UpsertResourceInput{
			ResourceID: "file_in_use", OwnerUserID: "u", OwnerOrgID: "o", Status: domain.ResourceStatusActive,
		}); err != nil {
			t.Fatalf("UpsertResource: %v", err)
		}
		start := time.Now()
		var mu sync.Mutex
		times := map[string][]time.Duration{}
		watched := watchedStore{Store: application.Store, called: func(pass string) {
			mu.Lock()
			defer mu.Unlock()
			times[pass] = append(times[pass], time.Since(start))
		}}
		application.Store = watched
		application.files = resources.New(uploadRoot, watched, nil)
		application.Runs = runcontrol.NewServiceWithOptions(watched, application.Bus, runcontrol.ServiceOptions{})
		if err := application.Start(t.Context()); err != nil {
			t.Fatalf("Start: %v", err)
		}
		for _, marker := range markers {
			if err := os.MkdirAll(filepath.Dir(marker), 0o700); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(marker, nil, 0o600); err != nil {
				t.Fatal(err)
			}
		}

		time.Sleep(59 * time.Second)
		if left := left(); len(left) != 2 {
			t.Errorf("after 59 seconds: markers %v, want both", left)
		}
		time.Sleep(2 * time.Second)
		if left := left(); len(left) != 0 {
			t.Errorf("after 61 seconds: markers %v, want none", left)
		}
		time.Sleep(2 * time.Hour)
		application.Close()

		for pass, want := range map[string][]time.Duration{
			"note proposals": {0, time.Minute, 2 * time.Minute},
			"run leases":     {2 * time.Minute, 150 * time.Second, 3 * time.Minute},
			"retention":      {0, time.Hour, 2 * time.Hour},
			"event deltas":   {time.Hour, 2 * time.Hour},
		} {
			got := times[pass]
			if len(got) < len(want) || !slices.Equal(got[:len(want)], want) {
				t.Errorf("%s: passes ran after %v…, want %v", pass, got[:min(len(got), 3)], want)
			}
			delete(times, pass)
		}
		if len(times) > 0 {
			t.Errorf("unexpected passes: %v", slices.Collect(maps.Keys(times)))
		}
	})
}

func TestCloseWaitsForThePassInHand(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		application, err := New(config.Config{UploadRoot: t.TempDir()})
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		var ended []string
		application.closeFns = append(application.closeFns, func() { ended = append(ended, "store") })
		application.Store = watchedStore{Store: application.Store, called: func(pass string) {
			time.Sleep(3 * time.Second)
			ended = append(ended, pass)
		}}
		if err := application.Start(context.Background()); err != nil {
			t.Fatalf("Start: %v", err)
		}
		synctest.Wait() // the first pass is asking the store
		application.Close()
		if want := []string{"note proposals", "store"}; !slices.Equal(ended, want) {
			t.Fatalf("ended: %v, want %v", ended, want)
		}
	})
}

func TestIngestRunEventReturnsAPanicAsAnError(t *testing.T) {
	application := &App{} // without a run service every event panics
	err := application.ingestRunEvent(context.Background(), domain.AppendRunEventInput{EventID: "evt-1", RunID: "run-1"})
	if err == nil || !strings.Contains(err.Error(), "panic: ") {
		t.Fatalf("error = %v, want the panic", err)
	}
}
