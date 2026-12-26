package bytecache

import (
	"context"
	"errors"
	"math/rand/v2"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"
)

const (
	trialLimit = 150
	trialKeys  = 12
)

// trial is a cache that many use at once, and what the calls of make have seen.
type trial struct {
	*testing.T
	cache *Cache[int]
	// making is the size of all blocks that are being made.
	making atomic.Int64
	last   [trialKeys]atomic.Pointer[call]
	// clock puts events in order that happen at the same time.
	clock atomic.Int64
}

// call is one call of make. It is also the error with which it fails, so that everybody who gets
// it can tell where it comes from.
type call struct {
	key   int
	ctx   context.Context
	ended atomic.Bool
	// heard is when somebody got the error for the first time.
	heard atomic.Int64
}

func (*call) Error() string { return "this call has failed" }

// TestPromisesHoldWhateverHappensAtOnce lets many ask for a few blocks and give up. Should one of
// them wait for ever, or a goroutine be left behind, synctest reports it.
func TestPromisesHoldWhateverHappensAtOnce(t *testing.T) {
	for seed := range uint64(12) {
		synctest.Test(t, func(t *testing.T) {
			trial := &trial{T: t, cache: New[int](trialLimit)}
			var all sync.WaitGroup
			for asker := range uint64(24) {
				all.Go(func() {
					dice := rand.New(rand.NewPCG(seed, asker))
					for range 60 {
						if way := dice.IntN(20); way < 3 {
							trial.cache.Drop(func(key int) bool { return key%3 == way })
						}
						trial.ask(dice)
						trial.checkAccounts()
					}
				})
			}
			all.Wait()
			time.Sleep(time.Second) // Some work goes on although nobody waits for it any more.
			trial.checkAccounts()
			if cache := trial.cache; cache.makingBytes != 0 || len(cache.making) != 0 {
				t.Errorf("%d bytes are still being made for %d keys", cache.makingBytes, len(cache.making))
			}
		})
	}
}

// ask gets one block or gives up, and checks the answer.
func (trial *trial) ask(dice *rand.Rand) {
	key := dice.IntN(trialKeys)
	size := 5 + 3*key
	way, pause := dice.IntN(8), time.Duration(dice.IntN(4))
	length := size - 2 + dice.IntN(5) // Not every block is as large as announced.
	block := make([]byte, length, length+dice.IntN(3))
	ctx, cancel := context.WithTimeout(trial.Context(), time.Duration(dice.IntN(10)))
	defer cancel()
	began := trial.clock.Add(1)
	started, ended := false, false // Without a lock, because Get has to wait for make.
	got, err := trial.cache.Get(ctx, key, int64(size), func(ctx context.Context) ([]byte, error) {
		started = true
		defer func() { ended = true }()
		return trial.produce(ctx, key, size, way, pause, block)
	})
	if started != ended {
		trial.Errorf("block %d is still being made after its maker has left", key)
	}
	var failed *call
	switch {
	case err == nil:
		if got[0] != byte(key) || got[len(got)-1] != byte(key) {
			trial.Errorf("block %d has the bytes %v", key, got)
		}
	case errors.As(err, &failed):
		failed.heard.CompareAndSwap(0, trial.clock.Add(1))
		if failed.key != key || failed.heard.Load() < began {
			trial.Errorf("block %d has an error of block %d that was known before", key, failed.key)
		}
	case err != ErrFull && (ctx.Err() == nil || !errors.Is(err, context.DeadlineExceeded)):
		trial.Errorf("block %d: %v", key, err)
	}
}

// produce is what make does. It ends in one of several ways, once only when it is cancelled.
func (trial *trial) produce(ctx context.Context, key, size, way int, pause time.Duration, block []byte) ([]byte, error) {
	call := &call{key: key, ctx: ctx}
	before := trial.last[key].Swap(call)
	if before != nil && !before.ended.Load() && before.ctx.Err() == nil {
		trial.Errorf("block %d is made twice at the same time", key)
	}
	if making := trial.making.Add(int64(size)); making > trialLimit {
		trial.Errorf("%d bytes are being made", making)
	}
	defer func() {
		trial.making.Add(-int64(size))
		call.ended.Store(true)
	}()
	switch way {
	case 0:
		<-ctx.Done()
		return nil, ctx.Err()
	case 1:
		return nil, call
	case 2:
		time.Sleep(pause)
		return nil, call
	default:
		time.Sleep(pause)
		for i := range block {
			block[i] = byte(key)
		}
		return block, nil
	}
}

// checkAccounts compares what the cache has counted with what it has.
func (trial *trial) checkAccounts() {
	cache := trial.cache
	cache.mu.Lock()
	defer cache.mu.Unlock()
	kept := int64(0)
	for _, element := range cache.kept {
		kept += int64(cap(element.Value.(finished[int]).block))
	}
	if kept != cache.keptBytes || len(cache.kept) != cache.order.Len() {
		trial.Errorf("%d bytes are kept in %d blocks, but %d in %d are counted",
			kept, len(cache.kept), cache.keptBytes, cache.order.Len())
	}
	if kept+cache.makingBytes > trialLimit {
		trial.Errorf("%d bytes are kept, and %d are being made", kept, cache.makingBytes)
	}
}
