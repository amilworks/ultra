// Package bytecache keeps blocks of bytes in memory up to a limit. What takes long to make is
// then made once for all who need it at about the same time.
package bytecache

import (
	"container/list"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"runtime/debug"
	"sync"
)

// ErrFull says that the blocks which are being made leave no room for another one. To ask again
// later may help, unless the block alone is larger than the limit.
var ErrFull = errors.New("no memory is left for another block")

// Cache keeps the blocks that were used last. It is safe for use by several goroutines at once.
//
// Everybody who asks for a block gets the same bytes, so nobody may change them. A block that
// had to go stays valid for those who still have it, but does not count any more. Neither do the
// few hundred bytes that it takes to keep track of a block, so blocks should be much larger.
type Cache[K comparable] struct {
	limit int64

	mu sync.Mutex
	// kept has the finished blocks. They are also in order, with the one used last in front.
	kept      map[K]*list.Element
	order     list.List
	keptBytes int64
	// making has the work that somebody waits for. The bytes are those of all work that has not
	// ended, also if nobody waits any more.
	making      map[K]*work
	makingBytes int64
}

// finished is an element of the list.
type finished[K comparable] struct {
	key   K
	block []byte
}

// work is a block that is being made.
type work struct {
	// ctx is the one of make. It ends when nobody waits any more.
	ctx     context.Context
	cancel  context.CancelFunc
	size    int64
	waiting int
	// done is closed when block and err are there.
	done  chan struct{}
	block []byte
	err   error
}

// New returns an empty cache for so many bytes.
func New[K comparable](limit int64) *Cache[K] {
	return &Cache[K]{limit: limit, kept: map[K]*list.Element{}, making: map[K]*work{}}
}

// Get returns the block of a key, which has size bytes. Who asks first makes it; who asks
// meanwhile waits for the same one.
//
// Blocks that are being made count towards the limit with their size. Older blocks go to make
// room for them. If that is not enough, the answer is ErrFull. A finished block counts with its
// capacity. An error goes to all who wait and is not kept. A panic in make is an error too.
//
// Who waits and gives up gets the error of ctx at once. Who makes the block stays until make has
// returned, even if only others still want it. So make may use what its caller closes after Get.
// The context of make has the values of its caller's, but it ends only when everybody has given
// up. Then make should return soon, because its block counts until it does. What it returns is
// not kept.
func (cache *Cache[K]) Get(ctx context.Context, key K, size int64, make func(context.Context) ([]byte, error)) ([]byte, error) {
	block, work, isNew, err := cache.find(ctx, key, size)
	if work == nil {
		return block, err
	}
	if isNew {
		stop := context.AfterFunc(ctx, func() { cache.giveUp(key, work) })
		defer stop()
		cache.run(key, work, make)
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return work.block, work.err
	}
	select {
	case <-work.done:
		return work.block, work.err
	case <-ctx.Done():
		cache.giveUp(key, work)
		return nil, ctx.Err()
	}
}

// Drop forgets the finished blocks that nobody needs any more, before they push out others.
func (cache *Cache[K]) Drop(isUseless func(key K) bool) {
	cache.mu.Lock()
	defer cache.mu.Unlock()
	for key, element := range cache.kept {
		if isUseless(key) {
			cache.forget(element)
		}
	}
}

// find returns a finished block, or work to wait for. New work has to be done by whoever asked.
func (cache *Cache[K]) find(ctx context.Context, key K, size int64) (block []byte, found *work, isNew bool, err error) {
	cache.mu.Lock()
	defer cache.mu.Unlock()
	if element, ok := cache.kept[key]; ok {
		cache.order.MoveToFront(element)
		return element.Value.(finished[K]).block, nil, false, nil
	}
	if work, ok := cache.making[key]; ok {
		work.waiting++
		return nil, work, false, nil
	}
	if ctx.Err() != nil {
		return nil, nil, false, ctx.Err()
	}
	if !cache.makeRoom(size) {
		return nil, nil, false, ErrFull
	}
	started := &work{size: size, waiting: 1, done: make(chan struct{})}
	started.ctx, started.cancel = context.WithCancel(context.WithoutCancel(ctx))
	cache.making[key] = started
	cache.makingBytes += size
	return nil, started, true, nil
}

// makeRoom drops the blocks that were used longest ago until there is room for so many bytes. If
// there cannot be, it drops none. A size below zero is one that has overflowed.
func (cache *Cache[K]) makeRoom(size int64) bool {
	left := cache.limit - cache.makingBytes - size
	if size < 0 || left < 0 {
		return false
	}
	for cache.keptBytes > left {
		cache.forget(cache.order.Back())
	}
	return true
}

func (cache *Cache[K]) forget(element *list.Element) {
	block := cache.order.Remove(element).(finished[K])
	delete(cache.kept, block.key)
	cache.keptBytes -= int64(cap(block.block))
}

// run makes a block. Whatever happens there, nobody waits for ever.
func (cache *Cache[K]) run(key K, work *work, produce func(context.Context) ([]byte, error)) {
	defer work.cancel()
	var block []byte
	err := errors.New("the block was not made") // Holds unless produce returns.
	defer func() {
		if cause := recover(); cause != nil {
			// The cause may name a file, so only the log has it.
			slog.ErrorContext(work.ctx, "recovered panic while making a block",
				"panic", fmt.Sprint(cause), "stack", string(debug.Stack()))
		}
		cache.finish(key, work, block, err)
	}()
	block, err = produce(work.ctx)
}

func (cache *Cache[K]) finish(key K, work *work, block []byte, err error) {
	cache.mu.Lock()
	defer cache.mu.Unlock()
	cache.makingBytes -= work.size
	work.block, work.err = block, err
	close(work.done)
	if cache.making[key] != work {
		return // Everybody has given up, and somebody else may have started anew.
	}
	delete(cache.making, key)
	if size := int64(cap(block)); err == nil && cache.makeRoom(size) {
		cache.kept[key] = cache.order.PushFront(finished[K]{key, block})
		cache.keptBytes += size
	}
}

func (cache *Cache[K]) giveUp(key K, work *work) {
	cache.mu.Lock()
	defer cache.mu.Unlock()
	work.waiting--
	if work.waiting > 0 {
		return
	}
	work.cancel()
	if cache.making[key] == work {
		// Nobody can join work that is cancelled. Who asks now starts anew.
		delete(cache.making, key)
	}
}
