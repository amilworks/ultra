// Package chroma turns the brightness and the two colour components of JPEG into red, green and
// blue.
//
// JPEG often stores the colour components at half the resolution. How they are spread over the pixels
// again is not in the standard, but nearly every program uses the library libjpeg. This package does
// what that library does, so that the numbers are the usual ones.
package chroma

import "image"

// Component is one of the two colour components of a picture.
type Component struct {
	samples       []byte
	stride        int
	columns, rows int
	// across and down are how many pixels share a sample.
	across, down int
}

// Components returns the colour components of a decoded picture whose first pixel is at 0, 0.
func Components(picture *image.YCbCr) (blue, red Component) {
	component := Component{stride: picture.CStride, across: 1, down: 1}
	switch picture.SubsampleRatio {
	case image.YCbCrSubsampleRatio422:
		component.across = 2
	case image.YCbCrSubsampleRatio420:
		component.across, component.down = 2, 2
	case image.YCbCrSubsampleRatio440:
		component.down = 2
	case image.YCbCrSubsampleRatio411:
		component.across = 4
	case image.YCbCrSubsampleRatio410:
		component.across, component.down = 4, 2
	}
	size := picture.Rect.Size()
	component.columns = (size.X + component.across - 1) / component.across
	component.rows = (size.Y + component.down - 1) / component.down
	blue, red = component, component
	blue.samples, red.samples = picture.Cb, picture.Cr
	return blue, red
}

// Row writes a value for every pixel of a row of the picture.
func (component Component) Row(y int, to []byte) {
	row := func(number int) []byte {
		return component.samples[number*component.stride:][:component.columns]
	}
	near := row(y / component.down)
	far := near
	if component.down == 2 {
		// The row above or the one below, whichever is closer.
		far = row(min(max(y/2-1+y%2*2, 0), component.rows-1))
	}
	switch {
	case component.across == 1 && component.down == 1:
		copy(to, near)
	case component.across == 1:
		for x := range to {
			to[x] = byte((3*int(near[x]) + int(far[x]) + 1 + y%2) >> 2)
		}
	case component.across == 4 || component.columns < 3:
		for x := range to {
			to[x] = near[x/component.across]
		}
	case component.down == 1:
		smooth(to, near, near, 4, 8)
	default:
		smooth(to, near, far, 8, 7)
	}
}

// smooth fills a row that has two pixels for each value. A value counts three times as much as the
// one on the other side of the pixel, and the nearer row three times as much as the other one.
// Halves are rounded by what is added for the first and for the second pixel.
func smooth(to, near, far []byte, first, second int) {
	sum := func(i int) int { return 3*int(near[i]) + int(far[i]) }
	here := sum(0)
	before := here
	for i := range near {
		after := here
		if i+1 < len(near) {
			after = sum(i + 1)
		}
		to[2*i] = byte((3*here + before + first) >> 4)
		if 2*i+1 < len(to) { // The last value of an odd row has one pixel.
			to[2*i+1] = byte((3*here + after + second) >> 4)
		}
		before, here = here, after
	}
}

// ToRGB returns the red, green and blue of a pixel. The factors are 1.402, 0.34414, 0.71414 and
// 1.772, with 16 bits behind the point.
func ToRGB(light, blue, red byte) (r, g, b byte) {
	const half = 1 << 15
	y, cb, cr := int(light), int(blue)-128, int(red)-128
	return toByte(y + (91881*cr+half)>>16),
		toByte(y + (-22554*cb-46802*cr+half)>>16),
		toByte(y + (116130*cb+half)>>16)
}

func toByte(number int) byte { return byte(min(max(number, 0), 255)) }
