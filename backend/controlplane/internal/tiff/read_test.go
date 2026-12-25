package tiff

import (
	"bytes"
	"context"
	"errors"
	"runtime"
	"slices"
	"sync"
	"testing"
	"time"
)

func TestABoxHasChannelsBeforeSlices(t *testing.T) {
	// Two time points, two channels and two slices of 2 x 2 samples. The tens count the planes.
	pages := make([]sheet, 8)
	for i := range pages {
		n := byte(10 * i)
		pages[i] = grey(2, n, n+1, n+2, n+3)
	}
	pages[0] = pages[0].described("ImageJ=1.53t\nimages=8\nchannels=2\nslices=2\nframes=2\n")
	picture := only(t, plain.file(pages...))
	samples, err := box(picture, 0, [5]int64{0, 0, 0, 1, 0}, [5]int64{2, 2, 2, 1, 2})
	if err != nil {
		t.Fatal(err)
	}
	is(t, "the last rows of all planes", samples, []byte{2, 3, 22, 23, 12, 13, 32, 33, 42, 43, 62, 63, 52, 53, 72, 73})
	samples, err = box(picture, 0, [5]int64{1, 1, 0, 0, 1}, [5]int64{1, 1, 2, 2, 1})
	if err != nil {
		t.Fatal(err)
	}
	is(t, "the last columns of a channel", samples, []byte{51, 53, 71, 73})
}

func TestABoxHasToLieInThePicture(t *testing.T) {
	picture := only(t, plain.file(flat(4, 3, 1), flat(4, 3, 2), flat(2, 2, 3).reduced(), flat(2, 2, 4).reduced()))
	is(t, "the number of levels", len(picture.Levels), 2)
	for name, box := range map[string]struct {
		level       int
		first, size [5]int64
		bytes       int
	}{
		"behind the last column":           {0, [5]int64{0, 0, 0, 0, 1}, [5]int64{1, 1, 1, 1, 4}, 4},
		"behind the last slice":            {0, [5]int64{0, 0, 2, 0, 0}, [5]int64{1, 1, 1, 1, 1}, 1},
		"behind the last column of level":  {1, [5]int64{0, 0, 0, 0, 2}, [5]int64{1, 1, 1, 1, 1}, 1},
		"behind the last row of its level": {1, [5]int64{0, 0, 0, 2, 0}, [5]int64{1, 1, 1, 1, 1}, 1},
		"before the first row":             {0, [5]int64{0, 0, 0, -1, 0}, [5]int64{1, 1, 1, 1, 1}, 1},
		"without rows":                     {0, [5]int64{}, [5]int64{1, 1, 1, 0, 1}, 0},
		"with fewer than no rows":          {0, [5]int64{}, [5]int64{1, 1, 1, -1, -1}, 1},
		"far too large":                    {0, [5]int64{0, 0, 0, 0, 1}, [5]int64{1, 1, 1, 1, 1<<63 - 1}, 1},
		"at a level above":                 {-1, [5]int64{}, [5]int64{1, 1, 1, 1, 1}, 1},
		"at a level below":                 {2, [5]int64{}, [5]int64{1, 1, 1, 1, 1}, 1},
		"in a buffer too short":            {0, [5]int64{}, [5]int64{1, 1, 1, 2, 2}, 3},
		"in a buffer too long":             {0, [5]int64{}, [5]int64{1, 1, 1, 2, 2}, 5},
	} {
		err := picture.Read(context.Background(), box.level, box.first, box.size, make([]byte, box.bytes), nil)
		if err == nil || errors.Is(err, ErrDamaged) || errors.Is(err, ErrUnsupported) || errors.Is(err, ErrAbsent) {
			t.Errorf("a box %s: %v", name, err)
		}
	}
}

// shared keeps blocks for several goroutines.
type shared struct {
	mutex sync.Mutex
	kept  kept
}

func (shared *shared) Get(
	ctx context.Context, key BlockKey, size int64, decode func(context.Context) ([]byte, error),
) ([]byte, error) {
	shared.mutex.Lock()
	block, ok := shared.kept.blocks[key]
	shared.mutex.Unlock()
	if ok {
		return block, nil
	}
	block, err := decode(ctx)
	if err != nil {
		return nil, err
	}
	shared.mutex.Lock()
	defer shared.mutex.Unlock()
	return shared.kept.Get(ctx, key, size, func(context.Context) ([]byte, error) { return block, nil })
}

func TestSeveralGoroutinesReadAtOnce(t *testing.T) {
	before := runtime.NumGoroutine()
	for _, name := range []string{"strips-i8-zstd", "levels", "jpeg-ycbcr", "rgb-apart"} {
		picture := only(t, testFile(t, name))
		want := all(t, picture, 0)
		blocks := &shared{}
		var group sync.WaitGroup
		for range 8 {
			group.Go(func() {
				into := make([]byte, len(want))
				err := picture.Read(context.Background(), 0, [5]int64{}, picture.Size, into, blocks)
				if err != nil || !slices.Equal(into, want) {
					t.Errorf("%s: other samples, %v", name, err)
				}
			})
		}
		group.Wait()
	}
	// Those of the test need a moment to end, too.
	for wait := time.Millisecond; runtime.NumGoroutine() > before; wait *= 2 {
		if wait > time.Second {
			t.Fatalf("there were %d goroutines, and now there are %d", before, runtime.NumGoroutine())
		}
		time.Sleep(wait)
	}
}

func TestAPictureCanBeReadFromAnotherReader(t *testing.T) {
	picture := only(t, plain.file(grey(1, 1)))
	again := picture.From(bytes.NewReader(plain.file(grey(1, 2))))
	is(t, "the sample", all(t, again, 0), []byte{2})
	is(t, "the sample of the first reader", all(t, picture, 0), []byte{1})
}
