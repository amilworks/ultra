package bytecache

import (
	"context"
	"errors"
	"math"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"
)

type maker = func(context.Context) ([]byte, error)

// blockOf makes a block of this size at once.
func blockOf(size int) maker {
	return func(context.Context) ([]byte, error) { return make([]byte, size), nil }
}

// get asks for a block without errors. create is nil if the block has to be there.
func get(t *testing.T, cache *Cache[string], key string, size int64, create maker) []byte {
	t.Helper()
	block, err := cache.Get(t.Context(), key, size, create)
	if err != nil {
		t.Fatalf("%s: %v", key, err)
	}
	return block
}

// expectKept looks into the cache without changing the order of use.
func expectKept(t *testing.T, cache *Cache[string], keys ...string) {
	t.Helper()
	cache.mu.Lock()
	defer cache.mu.Unlock()
	if len(cache.kept) != len(keys) {
		t.Errorf("%d blocks are kept, not %q", len(cache.kept), keys)
	}
	for _, key := range keys {
		if cache.kept[key] == nil {
			t.Errorf("%s is not kept", key)
		}
	}
}

// answer is what somebody has got who asks in a goroutine of their own.
type answer struct {
	block []byte
	err   error
}

func ask(ctx context.Context, cache *Cache[string], key string, size int64, create maker) <-chan answer {
	answers := make(chan answer, 1)
	go func() {
		block, err := cache.Get(ctx, key, size, create)
		answers <- answer{block, err}
	}()
	return answers
}

func TestABlockIsMadeOnce(t *testing.T) {
	cache := New[string](100)
	made := 0
	for range 3 {
		block := get(t, cache, "a", 3, func(context.Context) ([]byte, error) {
			made++
			return []byte{1, 2, 3}, nil
		})
		if string(block) != "\x01\x02\x03" {
			t.Fatalf("got %v", block)
		}
	}
	if made != 1 {
		t.Fatalf("made %d times", made)
	}
}

func TestTheBlockUsedLongestAgoGoesFirst(t *testing.T) {
	cache := New[string](30)
	get(t, cache, "a", 10, blockOf(10))
	get(t, cache, "b", 10, blockOf(10))
	get(t, cache, "c", 10, blockOf(10))
	expectKept(t, cache, "a", "b", "c")
	get(t, cache, "a", 10, nil)
	get(t, cache, "d", 10, blockOf(10))
	expectKept(t, cache, "a", "c", "d")
	get(t, cache, "e", 15, blockOf(15))
	expectKept(t, cache, "d", "e")
}

func TestWhatIsDroppedLeavesItsRoomToOthers(t *testing.T) {
	cache := New[string](30)
	for _, key := range []string{"a", "useless", "useless too"} {
		get(t, cache, key, 10, blockOf(10))
	}
	cache.Drop(func(key string) bool { return strings.HasPrefix(key, "useless") })
	expectKept(t, cache, "a")
	get(t, cache, "b", 10, blockOf(10))
	get(t, cache, "useless", 10, blockOf(10))
	expectKept(t, cache, "a", "b", "useless")
}

func TestWhoAsksMeanwhileWaitsForTheSameBlock(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cache := New[string](100)
		finish := make(chan bool)
		var made atomic.Int32
		var answers []<-chan answer
		for range 5 {
			answers = append(answers, ask(t.Context(), cache, "a", 3, func(context.Context) ([]byte, error) {
				made.Add(1)
				<-finish
				return []byte{1, 2, 3}, nil
			}))
		}
		synctest.Wait()
		close(finish)
		first := get(t, cache, "a", 3, nil)
		for _, answers := range answers {
			if got := <-answers; got.err != nil || &got.block[0] != &first[0] {
				t.Errorf("got %v, %v", got.block, got.err)
			}
		}
		if made.Load() != 1 {
			t.Errorf("made %d times", made.Load())
		}
	})
}

func TestWhoGivesUpDoesNotSpoilItForTheOthers(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cache := New[string](100)
		type name struct{}
		impatient, cancel := context.WithTimeout(context.WithValue(t.Context(), name{}, "first"), time.Second)
		defer cancel()
		first := ask(impatient, cache, "a", 3, func(ctx context.Context) ([]byte, error) {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(time.Minute):
				return []byte(ctx.Value(name{}).(string)), nil
			}
		})
		synctest.Wait()
		start := time.Now()
		second, third := ask(t.Context(), cache, "a", 3, nil), ask(impatient, cache, "a", 3, nil)
		if got := <-third; !errors.Is(got.err, context.DeadlineExceeded) || time.Since(start) != time.Second {
			t.Errorf("one who waited got %v after %v", got.err, time.Since(start))
		}
		// The first one still makes the block, so that make can use what its caller has opened.
		if got := <-first; !errors.Is(got.err, context.DeadlineExceeded) || time.Since(start) != time.Minute {
			t.Errorf("the first got %v after %v", got.err, time.Since(start))
		}
		if got := <-second; got.err != nil || string(got.block) != "first" {
			t.Errorf("the second got %q, %v", got.block, got.err)
		}
		expectKept(t, cache, "a")
	})
}

func TestWorkIsCancelledWhenTheLastOneHasGivenUp(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cache := New[string](100)
		cancelled := make(chan bool)
		wait := func(ctx context.Context) ([]byte, error) {
			<-ctx.Done()
			close(cancelled)
			return []byte{1}, nil
		}
		one, cancelOne := context.WithCancel(t.Context())
		two, cancelTwo := context.WithCancel(t.Context())
		first, second := ask(one, cache, "a", 1, wait), ask(two, cache, "a", 1, wait)
		synctest.Wait()
		cancelOne()
		synctest.Wait()
		select {
		case <-cancelled:
			t.Error("the work has ended although somebody waits for it")
		default:
		}
		cancelTwo()
		<-cancelled
		if got := <-first; !errors.Is(got.err, context.Canceled) {
			t.Errorf("the first got %v", got.err)
		}
		if got := <-second; !errors.Is(got.err, context.Canceled) {
			t.Errorf("the second got %v", got.err)
		}
		synctest.Wait()
		expectKept(t, cache)
	})
}

func TestTheContextOfMakeEndsWithTheWork(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var work context.Context
		get(t, New[string](1), "a", 1, func(ctx context.Context) ([]byte, error) {
			work = ctx
			return []byte{1}, ctx.Err()
		})
		synctest.Wait()
		if work.Err() == nil {
			t.Error("what the work has started may go on for ever")
		}
	})
}

func TestWhoComesAfterwardsStartsAnew(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cache := New[string](100)
		finish := make(chan bool)
		ctx, cancel := context.WithCancel(t.Context())
		first := ask(ctx, cache, "a", 1, func(context.Context) ([]byte, error) {
			<-finish // It does not look at its context.
			return []byte{1}, nil
		})
		synctest.Wait()
		cancel()
		synctest.Wait()
		again := make(chan bool)
		second := ask(t.Context(), cache, "a", 1, func(ctx context.Context) ([]byte, error) {
			<-again
			return []byte{2}, ctx.Err()
		})
		synctest.Wait()
		close(finish)
		if got := <-first; !errors.Is(got.err, context.Canceled) {
			t.Errorf("the first got %v", got.err)
		}
		close(again)
		if got := <-second; got.err != nil || got.block[0] != 2 {
			t.Errorf("got %v, %v", got.block, got.err)
		}
		if block := get(t, cache, "a", 1, nil); block[0] != 2 {
			t.Errorf("%v is kept", block)
		}
	})
}

func TestWhoGivesUpTooLateDoesNotSpoilItForWhoStartedAnew(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cache := New[string](100)
		// The first work fails, and its maker gives up at the same time.
		_, late, _, _ := cache.find(t.Context(), "a", 1)
		cache.run("a", late, func(context.Context) ([]byte, error) {
			return nil, errors.New("the file is broken")
		})
		finish := make(chan bool)
		second := ask(t.Context(), cache, "a", 1, func(ctx context.Context) ([]byte, error) {
			<-finish
			return []byte{2}, ctx.Err()
		})
		synctest.Wait()
		cache.giveUp("a", late)
		third := ask(t.Context(), cache, "a", 1, nil)
		synctest.Wait()
		close(finish)
		for _, answers := range []<-chan answer{second, third} {
			if got := <-answers; got.err != nil || got.block[0] != 2 {
				t.Errorf("got %v, %v", got.block, got.err)
			}
		}
		expectKept(t, cache, "a")
	})
}

func TestWhoHasGivenUpAlreadyStartsNothing(t *testing.T) {
	cache := New[string](10)
	get(t, cache, "a", 10, blockOf(10))
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := cache.Get(ctx, "b", 10, nil); !errors.Is(err, context.Canceled) {
		t.Errorf("got %v", err)
	}
	expectKept(t, cache, "a")
}

func TestBlocksThatAreBeingMadeCount(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cache := New[string](30)
		for _, key := range []string{"a", "b", "c"} {
			get(t, cache, key, 10, blockOf(10))
		}
		finish := make(chan bool)
		ctx, cancel := context.WithCancel(t.Context())
		work := ask(ctx, cache, "d", 15, func(context.Context) ([]byte, error) {
			<-finish
			return nil, nil
		})
		synctest.Wait()
		expectKept(t, cache, "c")
		if _, err := cache.Get(t.Context(), "e", 16, nil); err != ErrFull {
			t.Errorf("got %v", err)
		}
		// Nothing is dropped if it does not help.
		expectKept(t, cache, "c")
		// Work that nobody wants any more has its memory until it ends.
		cancel()
		synctest.Wait()
		if _, err := cache.Get(t.Context(), "e", 16, nil); err != ErrFull {
			t.Errorf("got %v", err)
		}
		close(finish)
		<-work
		get(t, cache, "e", 16, blockOf(16))
		expectKept(t, cache, "c", "e")
	})
}

func TestABlockLargerThanTheLimitIsRefused(t *testing.T) {
	cache := New[string](10)
	get(t, cache, "a", 10, blockOf(10))
	// Those below zero are what is left of sizes that do not fit into 64 bits.
	for _, size := range []int64{11, math.MaxInt64, math.MinInt64, -1} {
		if _, err := cache.Get(t.Context(), "b", size, nil); err != ErrFull {
			t.Errorf("%d bytes: %v", size, err)
		}
	}
	expectKept(t, cache, "a")
}

func TestABlockCountsAsLargeAsItIs(t *testing.T) {
	cache := New[string](10)
	get(t, cache, "a", 10, blockOf(4))
	get(t, cache, "b", 6, blockOf(6))
	expectKept(t, cache, "a", "b")
	get(t, cache, "b", 6, nil)
	// This one is announced to be smaller than it is.
	if block := get(t, cache, "c", 0, blockOf(4)); len(block) != 4 {
		t.Errorf("got %d bytes", len(block))
	}
	expectKept(t, cache, "b", "c")
	// And this one does not fit at all. It is handed out, but takes the place of no other.
	if block := get(t, cache, "d", 0, blockOf(11)); len(block) != 11 {
		t.Errorf("got %d bytes", len(block))
	}
	expectKept(t, cache, "b", "c")
}

func TestWhatABlockHasInReserveCounts(t *testing.T) {
	cache := New[string](10)
	get(t, cache, "a", 5, blockOf(5))
	get(t, cache, "b", 5, func(context.Context) ([]byte, error) { return make([]byte, 5, 6), nil })
	expectKept(t, cache, "b")
	get(t, cache, "c", 4, blockOf(4))
	expectKept(t, cache, "b", "c")
}

func TestAnErrorIsNotKept(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cache := New[string](10)
		broken := errors.New("the file is broken")
		finish := make(chan bool)
		fail := func(context.Context) ([]byte, error) {
			<-finish
			return nil, broken
		}
		first, second := ask(t.Context(), cache, "a", 10, fail), ask(t.Context(), cache, "a", 10, fail)
		synctest.Wait()
		close(finish)
		for _, answers := range []<-chan answer{first, second} {
			if got := <-answers; got.err != broken {
				t.Errorf("got %v", got.err)
			}
		}
		// The memory is free again.
		if block := get(t, cache, "a", 10, blockOf(10)); len(block) != 10 {
			t.Errorf("got %d bytes", len(block))
		}
	})
}

func TestNobodyWaitsForEverWhenMakeDoesNotReturn(t *testing.T) {
	for name, end := range map[string]func(){
		"panic": func() { panic("a mistake") },
		"exit":  runtime.Goexit,
	} {
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				cache := New[string](10)
				finish := make(chan bool)
				stop := func(context.Context) ([]byte, error) {
					<-finish
					end()
					return []byte{1}, nil
				}
				first := ask(t.Context(), cache, "a", 10, stop)
				synctest.Wait()
				second := ask(t.Context(), cache, "a", 10, stop)
				synctest.Wait()
				close(finish)
				if got := <-second; got.err == nil || got.block != nil {
					t.Errorf("the second got %v, %v", got.block, got.err)
				}
				if name != "exit" { // Else the first one has no goroutine left to answer with.
					if got := <-first; got.err == nil || got.block != nil {
						t.Errorf("the first got %v, %v", got.block, got.err)
					}
				}
				if block := get(t, cache, "a", 10, blockOf(10)); len(block) != 10 {
					t.Errorf("got %d bytes", len(block))
				}
			})
		})
	}
}

func TestTheCauseOfAPanicIsNotInTheError(t *testing.T) {
	_, err := New[string](10).Get(t.Context(), "a", 10, func(context.Context) ([]byte, error) {
		panic("cannot read /data/a.tif")
	})
	if err == nil || strings.Contains(err.Error(), "a.tif") {
		t.Fatalf("got %v", err)
	}
}
