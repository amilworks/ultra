package raster

import (
	"bytes"
	"image"
	"math/rand/v2"
	"runtime"
	"sync/atomic"
	"testing"
)

func TestEveryRowIsDoneOnce(t *testing.T) {
	for _, rows := range []int{1, 2, 7, 8, 9, 1000} {
		for _, pixels := range []int{1, handful, 3 * handful, 100 * handful} {
			done := make([]atomic.Int32, rows)
			shareRows(rows, pixels, func(first, end int) {
				for row := first; row < end; row++ {
					done[row].Add(1)
				}
			})
			for row := range done {
				if times := done[row].Load(); times != 1 {
					t.Fatalf("row %d of %d, %d pixels: done %d times", row, rows, pixels, times)
				}
			}
		}
	}
}

func TestAPanicOfOneProcessorReachesTheCaller(t *testing.T) {
	for _, pixels := range []int{1, 100 * handful} {
		func() {
			defer func() {
				if cause := recover(); cause != "the last row" {
					t.Errorf("%d pixels: recovered %v", pixels, cause)
				}
			}()
			shareRows(100, pixels, func(_, end int) {
				if end == 100 {
					panic("the last row")
				}
			})
		}()
	}
}

func TestSeveralProcessorsMakeTheSamePicture(t *testing.T) {
	const width, height = 1031, 769 // more than 3 * handful, and no multiple of anything
	random := rand.New(rand.NewPCG(7, 8))
	fill := func(plane []byte) []byte {
		for i := range plane {
			plane[i] = byte(random.Uint32())
		}
		return plane
	}
	photo := image.NewYCbCr(image.Rect(0, 0, width, height), image.YCbCrSubsampleRatio420)
	fill(photo.Y)
	fill(photo.Cb)
	fill(photo.Cr)
	pixels, deep := fill(make([]byte, 4*width*height)), fill(make([]byte, 8*width*height))
	opaque := bytes.Repeat([]byte{1, 2, 3, 255}, width*height)
	almost := bytes.Clone(opaque)
	almost[len(almost)-1] = 254 // Only one processor sees the last pixel.
	plane := fill(make([]byte, 2*width*height))

	type result struct {
		planes      []byte
		transparent bool
	}
	makers := map[string]func() result{
		"colours":            func() result { return result{fromYCbCr(photo), false} },
		"pixels":             func() result { a, b := fromRGBA(pixels, 3); return result{a, b} },
		"pixels of 16 bits":  func() result { a, b := fromRGBA64(deep, 3); return result{a, b} },
		"opaque pixels":      func() result { a, b := fromRGBA(opaque, 3); return result{a, b} },
		"one that is not":    func() result { a, b := fromRGBA(almost, 3); return result{a, b} },
		"on its left side":   func() result { a := bytes.Clone(plane); turn(a, nil, width, height, 1, 8); return result{a, false} },
		"with the head down": func() result { a := bytes.Clone(plane); turn(a, nil, width, height, 1, 3); return result{a, false} },
	}
	for name, maker := range makers {
		alone := func() result {
			defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
			return maker()
		}()
		together := func() result {
			defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(4))
			return maker()
		}()
		if !bytes.Equal(alone.planes, together.planes) || alone.transparent != together.transparent {
			t.Errorf("%s: four processors make something else than one", name)
		}
		if want := name != "opaque pixels" && name != "colours"; alone.transparent != want &&
			name != "on its left side" && name != "with the head down" {
			t.Errorf("%s: transparent = %v, want %v", name, alone.transparent, want)
		}
	}
}
