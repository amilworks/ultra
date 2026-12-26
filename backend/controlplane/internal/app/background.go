package app

import (
	"context"
	"fmt"
	"log/slog"
	"runtime/debug"
	"sync"
	"time"
)

// loops is the work that goes on next to the HTTP server. Wait returns when all of it has
// stopped.
type loops struct{ sync.WaitGroup }

// every runs pass when first has gone by, and again and again interval after the last one
// ended, until ctx is done. A pass that fails or panics is logged, and the next one runs.
func (l *loops) every(ctx context.Context, name string, first, interval time.Duration, pass func(context.Context) error) {
	l.Go(func() {
		timer := time.NewTimer(first)
		defer timer.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-timer.C:
			}
			if err := recovered(func() error { return pass(ctx) }); err != nil && ctx.Err() == nil {
				slog.Error("background pass failed", "pass", name, "error", err)
			}
			timer.Reset(interval)
		}
	})
}

// recovered calls fn and turns a panic in it into an error.
func recovered(fn func() error) (err error) {
	defer func() {
		if cause := recover(); cause != nil {
			err = fmt.Errorf("panic: %v\n%s", cause, debug.Stack())
		}
	}()
	return fn()
}
