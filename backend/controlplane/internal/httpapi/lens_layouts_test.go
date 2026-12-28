package httpapi

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

func TestLensKeepsTheLayoutsUsedLast(t *testing.T) {
	layouts := newLensLayouts(lensTIFFPlanes)
	put := func(name string, planes int64) {
		layouts.put(name, &tiff.File{Pictures: []*tiff.Picture{{
			Size: [5]int64{planes / 4, 2, 1, 1, 1}, Levels: make([]tiff.Level, 2),
		}}})
	}
	expect := func(names ...string) {
		t.Helper()
		var kept []string
		for _, layout := range layouts.kept {
			kept = append(kept, layout.version)
		}
		if !slices.Equal(kept, names) {
			t.Errorf("%q are kept, not %q", kept, names)
		}
	}
	const half = lensLayoutPlanes / 2
	put("a", 4)
	put("b", half)
	put("c", 4)
	if layouts.get("a") == nil || layouts.get("d") != nil {
		t.Error("found what is not there, or not what is")
	}
	expect("a", "c", "b")
	put("d", half-4*lensFilePlanes-8)
	expect("d", "a", "c", "b")
	put("a", 4) // This one was opened twice at the same time.
	expect("a", "d", "c", "b")
	put("e", 4)
	expect("e", "a", "d", "c")
	put("f", 3*lensLayoutPlanes)
	expect("f")
	put("g", 4)
	expect("g")
}

// The pages of a large stack take seconds and hundreds of MiB to go through. A browser asks for many
// parts of it at the same time.
func TestLensGoesThroughAFileOnceForAllWhoAsk(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const together = 20
		layouts := newLensLayouts(lensTIFFPlanes)
		var reads atomic.Int32
		goOn := make(chan struct{})
		read := func(ctx context.Context) (*tiff.File, error) {
			reads.Add(1)
			<-goOn
			return &tiff.File{}, ctx.Err()
		}
		gone, leave := context.WithCancel(t.Context())
		results := make(chan error)
		ask := func(ctx context.Context) {
			content, err := layouts.find(ctx, "a", false, read)
			if err == nil && content == nil {
				err = errors.New("nothing was found")
			}
			results <- err
		}
		go ask(gone)
		synctest.Wait()
		for range together - 1 {
			go ask(t.Context())
		}
		synctest.Wait()
		// The one who reads leaves. The others need what is found, and so does the next one.
		leave()
		close(goOn)
		left := 0
		for range together {
			if err := <-results; errors.Is(err, context.Canceled) {
				left++
			} else if err != nil {
				t.Error(err)
			}
		}
		if left != 1 || reads.Load() != 1 {
			t.Errorf("%d were told that they left, and the file was read %d times", left, reads.Load())
		}
		if _, err := layouts.find(t.Context(), "a", false, read); err != nil || reads.Load() != 1 {
			t.Errorf("afterwards the file is read again, or the error is %v", err)
		}
	})
}

func TestLensGoesThroughFewFilesAtOnce(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		layouts := newLensLayouts(lensTIFFPlanes)
		var begun atomic.Int32
		goOn := make(chan struct{})
		var files sync.WaitGroup
		for i := range 3 * lensLayoutsAtOnce {
			files.Go(func() {
				_, err := layouts.find(t.Context(), fmt.Sprint(i), false, func(context.Context) (*tiff.File, error) {
					begun.Add(1)
					<-goOn
					return &tiff.File{}, nil
				})
				if err != nil {
					t.Error(err)
				}
			})
		}
		for round := range int32(3) {
			synctest.Wait()
			if got := begun.Load(); got != (round+1)*lensLayoutsAtOnce {
				t.Errorf("after %d files %d more are read at once", round*lensLayoutsAtOnce, got-round*lensLayoutsAtOnce)
			}
			for range lensLayoutsAtOnce {
				goOn <- struct{}{}
			}
		}
		files.Wait()
	})
}

func TestLensForgetsWhatWentWrong(t *testing.T) {
	layouts := newLensLayouts(lensTIFFPlanes)
	broken := errors.New("broken")
	for _, want := range []error{broken, nil} {
		_, err := layouts.find(t.Context(), "a", false, func(context.Context) (*tiff.File, error) {
			return &tiff.File{}, want
		})
		if !errors.Is(err, want) {
			t.Errorf("error = %v, want %v", err, want)
		}
	}
}
