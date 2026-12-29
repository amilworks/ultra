package raster

import (
	"encoding/binary"
	"image"
	"sync/atomic"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/chroma"
)

// The decoders return pictures in several forms. These functions turn them into planes, one
// after the other for each channel.

// overWhite lays a sample over white. The result is the nearest number, and an opaque sample
// stays as it is.
func overWhite[T uint8 | uint16](value, alpha T) T {
	white := uint32(^T(0))
	return T((uint32(value)*uint32(alpha) + white*(white-uint32(alpha)) + white/2) / white)
}

// noteBytes is the room behind samples that may have been transparent. With it, the text of the
// notes can be kept there without a second copy of everything.
const noteBytes = 32

// fromRGBA takes pixels of red, green, blue and alpha apart. For a grey picture the first
// channel is enough, because its colours are the same.
func fromRGBA(pixels []byte, channels int) (planes []byte, transparent bool) {
	size := len(pixels) / 4
	planes = make([]byte, channels*size, channels*size+noteBytes)
	var isTransparent atomic.Bool
	shareRows(size, size, func(first, end int) {
		transparent := false
		for channel := range channels {
			plane := planes[channel*size:][:size]
			for i := first; i < end; i++ {
				pixel := pixels[4*i:][:4]
				value, alpha := pixel[channel], pixel[3]
				if alpha != 255 {
					value, transparent = overWhite(value, alpha), true
				}
				plane[i] = value
			}
		}
		if transparent {
			isTransparent.Store(true)
		}
	})
	return planes, isTransparent.Load()
}

// fromRGBA64 is fromRGBA for samples of 16 bits, which the decoder stores big-endian.
func fromRGBA64(pixels []byte, channels int) (planes []byte, transparent bool) {
	size := len(pixels) / 8
	planes = make([]byte, 2*channels*size, 2*channels*size+noteBytes)
	var isTransparent atomic.Bool
	shareRows(size, size, func(first, end int) {
		transparent := false
		for channel := range channels {
			plane := planes[2*channel*size:][:2*size]
			for i := first; i < end; i++ {
				pixel := pixels[8*i:][:8]
				value := binary.BigEndian.Uint16(pixel[2*channel:])
				alpha := binary.BigEndian.Uint16(pixel[6:])
				if alpha != 65535 {
					value, transparent = overWhite(value, alpha), true
				}
				binary.LittleEndian.PutUint16(plane[2*i:], value)
			}
		}
		if transparent {
			isTransparent.Store(true)
		}
	})
	return planes, isTransparent.Load()
}

// swapBytes turns big-endian samples of 16 bits into little-endian ones.
func swapBytes(plane []byte) {
	for i := 0; i < len(plane); i += 2 {
		plane[i], plane[i+1] = plane[i+1], plane[i]
	}
}

// fromGray moves the rows of a JPEG picture together. The decoder works in blocks of 8 x 8
// pixels, so its rows are longer than those of the picture.
func fromGray(picture *image.Gray) []byte {
	width, height := picture.Rect.Dx(), picture.Rect.Dy()
	for y := range height {
		copy(picture.Pix[y*width:], picture.Pix[y*picture.Stride:][:width])
	}
	return picture.Pix[:width*height]
}

// fromYCbCr converts brightness and two samples of colour to red, green and blue. In most files
// two or four pixels share their samples of colour.
func fromYCbCr(picture *image.YCbCr) []byte {
	width, height := picture.Rect.Dx(), picture.Rect.Dy()
	size := width * height
	planes := make([]byte, 3*size)
	red, green, blue := planes[:size], planes[size:2*size], planes[2*size:]
	blues, reds := chroma.Components(picture)
	shareRows(height, size, func(first, end int) {
		cb, cr := make([]byte, width), make([]byte, width)
		i := first * width
		for y := first; y < end; y++ {
			blues.Row(y, cb)
			reds.Row(y, cr)
			for x, light := range picture.Y[y*picture.YStride:][:width] {
				red[i], green[i], blue[i] = chroma.ToRGB(light, cb[x], cr[x])
				i++
			}
		}
	})
	return planes
}
