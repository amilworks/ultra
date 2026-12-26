package httpapi

import (
	"context"
	"image"
	"math"
	"slices"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	xdraw "golang.org/x/image/draw"
)

// A small picture is there to find a file again, not to read it. So this is the only place where the server
// makes a picture of numbers: a slice in the middle, at the first time, in the simplest contrast, from its
// darkest to its brightest sample. The interface shows a file like that as well until it has found a better one.

// lensThumbnailBytes is the most that is read for a small picture, unpacked.
const lensThumbnailBytes = 256 << 20

// lensLight is a slice of a channel on its way to a small picture.
type lensLight struct {
	values []float64 // as the slice is stored, NaN where there is none
	// low and high are the smallest and the largest value, and then what is black and what is brightest.
	low, high float64
}

// thumbnail draws a slice across an axis, as large as a small picture may be.
func (picture *lensPicture) thumbnail(
	ctx context.Context, across int, convention lensConvention,
) (image.Image, error) {
	level, places, err := picture.thumbnailLevel(across)
	if err != nil {
		return nil, err
	}
	light, err := picture.look(ctx, level, across, places)
	if err != nil {
		return nil, err
	}
	picture.setWindow(&light)
	screen := picture.facts.Space.onScreen(across, convention)
	return picture.inProportion(light.draw(level.shape, screen), screen), nil
}

// thumbnailLevel is made for a small picture alone. places are the slices of it to look at, the one in the
// middle first. The error says that a slice has more than may be read.
func (picture *lensPicture) thumbnailLevel(across int) (level lensLevel, places []int64, err error) {
	level = lensLevel{lensGrid: picture.grids[0], rule: lensRuleFor(picture.facts.Semantics)}
	slice := level.shape
	slice[0], slice[1], slice[4-across] = 1, 1, 1
	bytes, ok := lensProduct(slice[2], slice[3], slice[4], picture.number.Bytes())
	if !ok || bytes > lensThumbnailBytes {
		return level, nil, lensUnsupported(lensReasonNoCoarseLevel)
	}
	count := level.shape[4-across]
	places = slices.Compact([]int64{count / 2, 3 * count / 4, count / 4})
	places = places[:min(int64(len(places)), lensThumbnailBytes/bytes)]
	factor := max(slices.Max(slice[:])/thumbnailMaxDimension, 1)
	level.factor = &[3]int64{factor, factor, factor}
	level.factor[across] = 1
	for axis, factor := range level.factor {
		level.shape[4-axis] = lensCeil(level.shape[4-axis], factor)
	}
	// Slices are made one by one, and each of them in the order of the file, because a packed one cannot be
	// read in any other.
	level.chunk = level.shape
	level.chunk[4-across] = 1
	return level, places, nil
}

// look reads the first of these slices in which there is something to see. If there is none, the first one has
// to do. So it has if the others cannot be read, such as those further in front in a packed file.
func (picture *lensPicture) look(
	ctx context.Context, level lensLevel, across int, places []int64,
) (first lensLight, err error) {
	for i, at := range places {
		light, err := picture.slice(ctx, level, across, at)
		switch {
		case i == 0 && err != nil, err == nil && light.low < light.high:
			return light, err
		case i == 0:
			first = light
		}
	}
	return first, ctx.Err()
}

// slice reads a slice of the first channel, at the first time.
func (picture *lensPicture) slice(
	ctx context.Context, level lensLevel, across int, at int64,
) (light lensLight, err error) {
	first, size := [5]int64{}, level.shape
	first[4-across] = at
	size[0], size[1], size[4-across] = 1, 1, 1
	raw := make([]byte, lensBoxSize(size)*picture.number.Bytes())
	if err := picture.reduce(ctx, level, first, size, raw); err != nil {
		return light, err
	}
	light = lensLight{values: make([]float64, lensBoxSize(size)), low: math.Inf(1), high: math.Inf(-1)}
	picture.number.Decode(light.values, raw)
	facts := picture.factsOf(0)
	for i, number := range light.values {
		value := facts.valueOf(number)
		if !numberIsFinite(value) {
			light.values[i] = math.NaN()
			continue
		}
		light.values[i] = value
		light.low, light.high = min(light.low, value), max(light.high, value)
	}
	return light, nil
}

func (picture *lensPicture) factsOf(channel int) lensChannel {
	if channel < len(picture.facts.Channels) {
		return picture.facts.Channels[channel]
	}
	return lensChannel{}
}

// valueOf is what a stored number stands for.
func (channel lensChannel) valueOf(number float64) float64 {
	if channel.Slope == nil || channel.Intercept == nil {
		return number
	}
	return number**channel.Slope + *channel.Intercept
}

// setWindow says what is black and what is as bright as can be.
func (picture *lensPicture) setWindow(light *lensLight) {
	facts := picture.factsOf(0)
	switch {
	case picture.facts.Semantics == lensLabels:
		light.low = 0 // The interface has no window for labels either, whatever the file says.
	case facts.Window != nil:
		light.low, light.high = facts.Window[0], facts.Window[1]
	case picture.isSurelyCT(light):
		light.low, light.high = 0, 80 // The interface shows the brain first.
	case light.low >= light.high:
		// Nothing differs. The interface then takes all that the type can hold. Here that begins with 0,
		// so that a slice without anything in it is black in every type.
		light.low, light.high = facts.valueOf(0), facts.valueOf(lensLargest(picture.number))
	}
}

// lensLargest is the largest number that a type can hold. By custom, floats run from 0 to 1.
func lensLargest(number samples.Number) float64 {
	bits := 8 * int(number.Bytes())
	switch number {
	case samples.Float32, samples.Float64:
		return 1
	case samples.Int8, samples.Int16, samples.Int32, samples.Int64:
		bits--
	}
	return math.Ldexp(1, bits) - 1
}

// isSurelyCT goes by the numbers, as isSurelyCt does in frontend/src/lens/model/contrast.ts: air is at -1000,
// and bone above 300. Broken numbers, which functional MR has too, need enough air for that.
func (picture *lensPicture) isSurelyCT(light *lensLight) bool {
	if !picture.facts.Space.isPatient() ||
		light.low < -3100 || light.low > -900 || light.high < 300 || light.high > 32000 {
		return false
	}
	air := 0
	for _, value := range light.values {
		if value < -900 {
			air++
		}
	}
	return picture.isWhole(0) || 100*air >= len(light.values)
}

// isWhole reports whether the values of a channel are whole numbers.
func (picture *lensPicture) isWhole(channel int) bool {
	facts := picture.factsOf(channel)
	zero, one := facts.valueOf(0), facts.valueOf(1)
	return !picture.number.IsFloat() && zero == math.Trunc(zero) && one == math.Trunc(one)
}

// draw makes a picture of a slice that has a pixel for each sample.
func (light *lensLight) draw(shape [5]int64, screen lensScreen) *image.Gray {
	right, down := screen.right.axis, screen.down.axis
	width, height := int(shape[4-right]), int(shape[4-down])
	// The samples lie in rows of the axis with the lower number.
	stepRight, stepDown := 1, width
	if right > down {
		stepRight, stepDown = height, 1
	}
	gray := image.NewGray(image.Rect(0, 0, width, height))
	for i := range gray.Pix {
		x, y := i%width, i/width
		if screen.right.isMirrored {
			x = width - 1 - x
		}
		if screen.down.isMirrored {
			y = height - 1 - y
		}
		gray.Pix[i] = uint8(255*light.brightness(x*stepRight+y*stepDown) + 0.5)
	}
	return gray
}

// brightness is from 0 to 1. Where there is no value it is dark.
func (light *lensLight) brightness(at int) float64 {
	shown := (light.values[at] - light.low) / (light.high - light.low)
	if !(shown > 0) {
		return 0 // Also without a value, or without any room between black and white.
	}
	return min(shown, 1)
}

// inProportion scales a slice so that a sample is as wide and as high as it is in the body. One sample is not
// made larger than it takes for that.
func (picture *lensPicture) inProportion(slice image.Image, screen lensScreen) image.Image {
	steps, shape := picture.alike(), picture.grids[0].shape
	right, down := screen.right.axis, screen.down.axis
	width, height := float64(shape[4-right])*steps[right], float64(shape[4-down])*steps[down]
	scale := min(1/min(steps[right], steps[down]), thumbnailMaxDimension/max(width, height))
	size := image.Rect(0, 0, max(int(width*scale+0.5), 1), max(int(height*scale+0.5), 1))
	if size == slice.Bounds() {
		return slice
	}
	var scaler xdraw.Scaler = xdraw.BiLinear
	if picture.facts.Semantics == lensLabels {
		scaler = xdraw.NearestNeighbor
	}
	target := image.NewGray(size)
	scaler.Scale(target, size, slice, slice.Bounds(), xdraw.Src, nil)
	return target
}
