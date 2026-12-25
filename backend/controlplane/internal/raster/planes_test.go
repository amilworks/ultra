package raster

import (
	"bytes"
	"image"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/chroma"
)

func TestOverWhiteIsTheNearestNumber(t *testing.T) {
	// No result lies between two numbers with the same distance to both.
	exact := func(value, alpha, white float64) float64 {
		return math.Round(value*alpha/white + white - alpha)
	}
	for value := range 256 {
		for alpha := range 256 {
			got, want := overWhite(uint8(value), uint8(alpha)), exact(float64(value), float64(alpha), 255)
			if float64(got) != want {
				t.Fatalf("%d with an alpha of %d: got %d, want %v", value, alpha, got, want)
			}
		}
	}
	random := rand.New(rand.NewPCG(3, 4))
	values := []uint16{0, 1, 127, 255, 256, 32767, 32768, 65534, 65535}
	for range 200 {
		values = append(values, uint16(random.Uint32()))
	}
	for _, value := range values {
		for _, alpha := range values {
			got, want := overWhite(value, alpha), exact(float64(value), float64(alpha), 65535)
			if float64(got) != want {
				t.Fatalf("%d with an alpha of %d: got %d, want %v", value, alpha, got, want)
			}
		}
	}
}

func TestEveryPixelHasItsBrightnessAndItsColours(t *testing.T) {
	const width, height = 23, 9
	random := rand.New(rand.NewPCG(5, 6))
	for ratio := image.YCbCrSubsampleRatio444; ratio <= image.YCbCrSubsampleRatio410; ratio++ {
		// The decoder hands out a part of whole blocks.
		whole := image.NewYCbCr(image.Rect(0, 0, 32, 16), ratio)
		for _, plane := range [][]byte{whole.Y, whole.Cb, whole.Cr} {
			for i := range plane {
				plane[i] = byte(random.Uint32())
			}
		}
		picture := whole.SubImage(image.Rect(0, 0, width, height)).(*image.YCbCr)
		planes := fromYCbCr(picture)
		blues, reds := chroma.Components(picture)
		cb, cr := make([]byte, width), make([]byte, width)
		for y := range height {
			blues.Row(y, cb)
			reds.Row(y, cr)
			for x := range width {
				red, green, blue := chroma.ToRGB(picture.Y[y*picture.YStride+x], cb[x], cr[x])
				at := y*width + x
				got := [3]byte{planes[at], planes[width*height+at], planes[2*width*height+at]}
				if want := [3]byte{red, green, blue}; got != want {
					t.Fatalf("%v, row %d, column %d: got %v, want %v", ratio, y, x, got, want)
				}
			}
		}
	}
}

func TestTheRowsOfAGreyJPEGAreMovedTogether(t *testing.T) {
	block := image.NewGray(image.Rect(0, 0, 8, 8))
	copy(block.Pix, []byte{1, 2, 3, 9, 9, 9, 9, 9, 4, 5, 6, 9, 9, 9, 9, 9, 7, 8, 9})
	got := fromGray(block.SubImage(image.Rect(0, 0, 3, 2)).(*image.Gray))
	if want := []byte{1, 2, 3, 4, 5, 6}; !bytes.Equal(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}
}
