package httpapi

import (
	"context"
	"encoding/binary"
	"errors"
	"image"
	"image/color"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	xdraw "golang.org/x/image/draw"
)

// A small picture is there to find a file again, not to read it. So this is the only place where the server
// makes a picture of numbers: a slice in the middle, at the first time, in a simple contrast, from its darkest to
// its brightest sample without the few that lie farthest out. The interface has more ways to find a better one.

const (
	// lensThumbnailBytes is the most that is read of a file for a small picture, unpacked. The largest photo that
	// is decoded has as much.
	lensThumbnailBytes = lensMaxRasterBytes
	// lensThumbnailChannels are shown at once, as in the interface.
	lensThumbnailChannels = 3
	// lensContrastSamples is about how many samples say what is black and what is brightest. One in lensContrastRest
	// may lie beyond each of the two.
	lensContrastSamples, lensContrastRest = 1 << 16, 2000
)

var (
	lensPureColors = [lensThumbnailChannels]string{"#ff0000", "#00ff00", "#0000ff"}
	// lensFirstColors are for channels to which the file gives none. They are the first of CHANNEL_COLORS
	// in engine/crates/lens-core/src/color/mod.rs.
	lensFirstColors = [lensThumbnailChannels]string{"#1e90ff", "#00ff66", "#ff3b3b"}
)

// lensColor is red, green and blue, from 0 to 1.
type lensColor [3]float64

// lensColorOf reads "#rrggbb", and is black without it.
func lensColorOf(text string) (parts lensColor) {
	code, _ := strconv.ParseUint(strings.TrimPrefix(text, "#"), 16, 24)
	for i := range parts {
		parts[i] = float64(code>>(16-8*i)&255) / 255
	}
	return parts
}

func (parts lensColor) isGray() bool { return parts[0] == parts[1] && parts[1] == parts[2] }

// inPicture has 8 bits for each part. More light than a screen can give is as bright as it can be.
func (parts lensColor) inPicture() color.RGBA64 {
	part := func(i int) uint16 { return 0x101 * uint16(255*min(parts[i], 1)+0.5) }
	return color.RGBA64{R: part(0), G: part(1), B: part(2), A: math.MaxUint16}
}

// lensLight is what a channel adds to a small picture.
type lensLight struct {
	channel int
	color   lensColor
	values  []float64 // of the slice as it is stored, NaN where there is none
	// low and high are the smallest and the largest value, and then what is black and what is brightest.
	low, high float64
	// isInverted means that the smallest one is the brightest.
	isInverted bool
}

// thumbnail draws a slice across an axis, as large as a small picture may be: the first of those to look at in
// which there is something to see. If there is none, the first one has to do. So it has if the others cannot be
// read, such as those further in front in a packed file.
func (picture *lensPicture) thumbnail(
	ctx context.Context, across int, convention lensConvention,
) (first image.Image, frames lensFrames, err error) {
	level, places, err := picture.thumbnailLevel(across)
	if err != nil {
		return nil, frames, err
	}
	screen := picture.facts.Space.onScreen(across, convention)
	for i, place := range places {
		at := [5]int64{}
		at[4-across] = place
		lights, isEmpty, err := picture.look(ctx, level, at)
		switch {
		case i == 0 && err != nil:
			return nil, frames, err
		case i > 0 && (err != nil || isEmpty):
			continue
		}
		// An empty one is drawn right away as well, so that its values are gone before the next slice is read.
		picture.setWindows(lights)
		drawn := picture.inProportion(drawLights(lights, level.shape, screen), screen)
		if !isEmpty {
			return drawn, picture.framesLike(lights, across), nil
		}
		first, frames = drawn, picture.framesLike(lights, across)
	}
	return first, frames, ctx.Err()
}

// lensFrames is what lists let people move through: the slices of a file or, if there is only one, its time
// points. All of them are as bright as the small picture that is there first, so that nothing flickers.
type lensFrames struct {
	Count int64
	// Windows are what is black and what is brightest in the channels that are shown.
	Windows [lensThumbnailChannels][2]float64
}

func (picture *lensPicture) framesLike(lights []*lensLight, across int) lensFrames {
	frames, shape := lensFrames{Count: 1}, picture.grids[0].shape
	if across == 2 {
		frames.Count = shape[2]
		if shape[2] == 1 {
			frames.Count = shape[0]
		}
	}
	for i, light := range lights {
		frames.Windows[i] = [2]float64{light.low, light.high}
	}
	return frames
}

// keepBehind puts the frames behind the small picture, so that both are kept as one.
func (frames lensFrames) keepBehind(body []byte) ([]byte, error) {
	return binary.Append(slices.Grow(body, binary.Size(frames)), binary.LittleEndian, frames)
}

// lensFramesBehind takes apart what keepBehind has made.
func lensFramesBehind(kept []byte) (body []byte, frames lensFrames, err error) {
	at := len(kept) - binary.Size(frames)
	_, err = binary.Decode(kept[at:], binary.LittleEndian, &frames)
	return kept[:at:at], frames, err
}

// frame draws one of the frames, as large as the small picture that is there first.
func (picture *lensPicture) frame(ctx context.Context, number int64, frames lensFrames) (image.Image, error) {
	level, _, err := picture.thumbnailLevel(2)
	if err != nil {
		return nil, err
	}
	at := [5]int64{0: number}
	if depth := picture.grids[0].shape[2]; depth > 1 {
		at = [5]int64{2: number * level.shape[2] / depth} // A level of the file may have fewer slices.
	}
	lights, _, err := picture.look(ctx, level, at)
	if err != nil {
		return nil, err
	}
	for i, light := range lights {
		light.low, light.high = frames.Windows[i][0], frames.Windows[i][1]
	}
	screen := picture.facts.Space.onScreen(2, lensAsStored)
	return picture.inProportion(drawLights(lights, level.shape, screen), screen), nil
}

// thumbnailLevel is made for a small picture alone, of the coarsest level in the file that is large enough.
// places are the slices of it to look at, the one in the middle first. The error says that a slice has more
// than may be read.
func (picture *lensPicture) thumbnailLevel(across int) (level lensLevel, places []int64, err error) {
	sliceOf := func(grid lensGrid) [5]int64 {
		grid.shape[0], grid.shape[1], grid.shape[4-across] = 1, 1, 1
		return grid.shape
	}
	level = lensLevel{lensGrid: picture.grids[0], rule: lensRuleFor(picture.facts.Semantics)}
	for i, grid := range picture.grids {
		if slice := sliceOf(grid); slices.Max(slice[:]) >= thumbnailMaxDimension {
			level.lensGrid, level.stored = grid, i
		}
	}
	slice, channels := sliceOf(level.lensGrid), int64(len(picture.lights()))
	bytes, ok := lensProduct(channels, slice[2], slice[3], slice[4], picture.number.Bytes())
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

// look reads the slice that begins at a sample. It is empty if none of the channels that are shown has two
// different values.
func (picture *lensPicture) look(
	ctx context.Context, level lensLevel, at [5]int64,
) (lights []*lensLight, isEmpty bool, err error) {
	lights, isEmpty = picture.lights(), true
	for _, light := range lights {
		if err := picture.fill(ctx, light, level, at); err != nil {
			return nil, false, err
		}
		isEmpty = isEmpty && light.low >= light.high
	}
	return lights, isEmpty, nil
}

// lights are the channels that a small picture shows: the first three that have a colour. A white one stands
// for light that went through the sample, and would hide the others. If there is nothing else, it is the first
// channel alone, in white.
func (picture *lensPicture) lights() (lights []*lensLight) {
	count, isColor, unused := int(picture.grids[0].shape[1]), picture.isColorPicture(), lensFirstColors[:]
	for channel := 0; channel < count && len(lights) < lensThumbnailChannels; channel++ {
		facts := picture.factsOf(channel)
		text := facts.Color
		switch {
		case isColor:
			text = lensPureColors[channel]
		case text == "" && count > 1:
			text, unused = unused[0], unused[1:]
		}
		if color := lensColorOf(text); !color.isGray() {
			lights = append(lights, &lensLight{channel: channel, color: color, isInverted: facts.Inverted})
		}
	}
	if len(lights) == 0 {
		lights = []*lensLight{{color: lensColor{1, 1, 1}, isInverted: picture.factsOf(0).Inverted}}
	}
	return lights
}

// isColorPicture reports whether the channels are red, green and blue. Many programs store a colour picture
// as three channels of 8 bits, without a word about it. As in the engine, their names may speak against it,
// and so may colours in the file: others, or any at all in a stack or beside a contrast.
func (picture *lensPicture) isColorPicture() bool {
	meaning := picture.facts.Semantics
	if meaning == lensColour || meaning == lensLabels {
		return meaning == lensColour
	}
	shape := picture.grids[0].shape
	if shape[1] != lensThumbnailChannels || picture.number != samples.Uint8 {
		return false
	}
	mayBePhoto := meaning == "" && shape[2] == 1
	var names [lensThumbnailChannels]string
	for i, pure := range lensPureColors {
		facts := picture.factsOf(i)
		if facts.Color != "" && !(mayBePhoto && facts.Color == pure) {
			return false
		}
		names[i] = facts.Name
	}
	return areRedGreenAndBlue(names)
}

// fill reads the slice of a channel that begins at a sample.
func (picture *lensPicture) fill(ctx context.Context, light *lensLight, level lensLevel, at [5]int64) error {
	size := level.chunk // This is a slice of all channels at all time points.
	at[1], size[0], size[1] = int64(light.channel), 1, 1
	raw := make([]byte, lensBoxSize(size)*picture.number.Bytes())
	err := picture.reduce(ctx, level, at, size, raw)
	isAbsent := errors.Is(err, errLensAbsent)
	if err != nil && !isAbsent {
		return err
	}
	light.values, light.low, light.high = make([]float64, lensBoxSize(size)), math.Inf(1), math.Inf(-1)
	picture.number.Decode(light.values, raw)
	facts, noData := picture.factsOf(light.channel), picture.facts.NoData
	for i, number := range light.values {
		value := facts.valueOf(number)
		if isAbsent || noData != nil && number == *noData || !numberIsFinite(value) {
			light.values[i] = math.NaN()
			continue
		}
		light.values[i] = value
		light.low, light.high = min(light.low, value), max(light.high, value)
	}
	return nil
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

// setWindows says what is black and what is as bright as can be.
func (picture *lensPicture) setWindows(lights []*lensLight) {
	lowest, highest := 0.0, 0.0
	for _, light := range lights {
		lowest, highest = min(lowest, light.low), max(highest, light.high)
	}
	isColor := picture.isColorPicture()
	for _, light := range lights {
		facts := picture.factsOf(light.channel)
		switch {
		case picture.facts.Semantics == lensLabels:
			light.low = 0 // The interface has no window for labels either, whatever the file says.
		case facts.Window != nil:
			light.low, light.high = facts.Window[0], facts.Window[1]
		case isColor && picture.number != samples.Uint8:
			light.low, light.high = lowest, highest // With one for each of them, grey would not be grey.
		case picture.isSurelyCT(light):
			light.low, light.high = 0, 80 // The interface shows the brain first.
		case isColor, light.low >= light.high:
			// A photo looks as it is. Where nothing differs, the interface takes all that the type can hold as
			// well. Here that begins with 0, so that a slice without anything in it is black in every type.
			light.low, light.high = facts.valueOf(0), facts.valueOf(lensLargest(picture.number))
		default:
			light.leaveOutFew()
		}
	}
}

// leaveOutFew keeps single samples from deciding what is brightest. Beside a broken pixel everything else would be
// dark, and a whole channel could be missing from the picture.
func (light *lensLight) leaveOutFew() {
	step := len(light.values)/lensContrastSamples | 1 // An odd one does not come by the same columns in every row.
	taken := make([]float64, 0, len(light.values)/step+1)
	for i := 0; i < len(light.values); i += step {
		if !math.IsNaN(light.values[i]) {
			taken = append(taken, light.values[i])
		}
	}
	if len(taken) < lensContrastRest {
		return
	}
	slices.Sort(taken)
	rest := len(taken) / lensContrastRest
	// If nearly all are the same, the few others are what there is to see.
	if low, high := taken[rest], taken[len(taken)-1-rest]; low < high {
		light.low, light.high = low, high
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
	return picture.isWhole(light.channel) || 100*air >= len(light.values)
}

// isWhole reports whether the values of a channel are whole numbers.
func (picture *lensPicture) isWhole(channel int) bool {
	facts := picture.factsOf(channel)
	zero, one := facts.valueOf(0), facts.valueOf(1)
	return !picture.number.IsFloat() && zero == math.Trunc(zero) && one == math.Trunc(one)
}

// drawLights adds the channels up. The picture has a pixel for each sample.
func drawLights(lights []*lensLight, shape [5]int64, screen lensScreen) image.Image {
	right, down := screen.right.axis, screen.down.axis
	width, height := int(shape[4-right]), int(shape[4-down])
	// The samples lie in rows of the axis with the lower number.
	stepRight, stepDown := 1, width
	if right > down {
		stepRight, stepDown = height, 1
	}
	drawn := newThumbnail(image.Rect(0, 0, width, height), len(lights) == 1 && lights[0].color.isGray())
	for i := range width * height {
		x, y := i%width, i/width
		if screen.right.isMirrored {
			x = width - 1 - x
		}
		if screen.down.isMirrored {
			y = height - 1 - y
		}
		var sum lensColor
		for _, light := range lights {
			brightness := light.brightness(x*stepRight + y*stepDown)
			for part, share := range light.color {
				sum[part] += brightness * share
			}
		}
		drawn.SetRGBA64(i%width, i/width, sum.inPicture())
	}
	return drawn
}

// newThumbnail is an empty picture. One without colours becomes a smaller PNG.
func newThumbnail(size image.Rectangle, isGray bool) xdraw.RGBA64Image {
	if isGray {
		return image.NewGray(size)
	}
	return image.NewRGBA(size)
}

// brightness is from 0 to 1. Where there is no value it is dark.
func (light *lensLight) brightness(at int) float64 {
	shown := (light.values[at] - light.low) / (light.high - light.low)
	switch {
	case math.IsNaN(shown):
		return 0 // There is no value, or no room between black and white.
	case light.isInverted:
		shown = 1 - shown
	}
	return max(min(shown, 1), 0)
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
	_, isGray := slice.(*image.Gray)
	target := newThumbnail(size, isGray)
	scaler.Scale(target, size, slice, slice.Bounds(), xdraw.Src, nil)
	return target
}
