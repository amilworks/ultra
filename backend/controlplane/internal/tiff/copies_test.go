package tiff

import (
	"bytes"
	"context"
	"fmt"
	"image"
	"image/jpeg"
	"io"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// drawn is a picture of which a test makes pages.
type drawn struct {
	width, height int
	samples       []float64
}

// draw makes a picture that has structure everywhere, with samples from 20 to 235. Each number gives another
// one.
func draw(width, height int, number uint64) drawn {
	random := rand.New(rand.NewPCG(number, 0))
	made := drawn{width, height, make([]float64, width*height)}
	for i := range made.samples {
		made.samples[i] = 128 + 4*random.Float64()
	}
	for range 8 {
		phase, direction := 7*random.Float64(), 7*random.Float64()
		step := 0.1 + 0.4*random.Float64()
		for i := range made.samples {
			x, y := float64(i%width), float64(i/width)
			made.samples[i] += 13 * math.Sin(phase+step*(x*math.Cos(direction)+y*math.Sin(direction)))
		}
	}
	return made
}

// drawFew makes a picture of zeros with a one here and there, like single photons.
func drawFew(width, height int, number uint64) drawn {
	random := rand.New(rand.NewPCG(number, 0))
	made := drawn{width, height, make([]float64, width*height)}
	for i := range made.samples {
		if random.Float64() < 0.2 {
			made.samples[i] = 1
		}
	}
	return made
}

// noisy makes a picture of nothing but noise.
func noisy(width, height int, mean, spread float64) drawn {
	random := rand.New(rand.NewPCG(1, 0))
	made := drawn{width, height, make([]float64, width*height)}
	for i := range made.samples {
		made.samples[i] = min(max(mean+spread*random.NormFloat64(), 0), 255)
	}
	return made
}

// changed returns another picture that has something else in the place of every sample.
func (drawn drawn) changed(change func(sample float64) float64) drawn {
	changed := drawn
	changed.samples = make([]float64, len(drawn.samples))
	for i, sample := range drawn.samples {
		changed.samples[i] = change(sample)
	}
	return changed
}

// marked returns the picture with a bar on it.
func (drawn drawn) marked(bar area, level float64) drawn {
	marked := drawn.changed(func(sample float64) float64 { return sample })
	for i := range bar.width * bar.height {
		marked.samples[(bar.y+i/bar.width)*int64(drawn.width)+bar.x+i%bar.width] = level
	}
	return marked
}

// only returns the picture with nothing around an area.
func (drawn drawn) only(part area) drawn {
	empty := drawn.changed(func(float64) float64 { return 0 })
	for y := part.y; y < part.y+part.height; y++ {
		start := y*int64(drawn.width) + part.x
		copy(empty.samples[start:start+part.width], drawn.samples[start:])
	}
	return empty
}

// cut returns the upper left part of the picture.
func (drawn drawn) cut(width, height int) drawn {
	cut := drawn
	cut.width, cut.height, cut.samples = width, height, nil
	for y := range height {
		cut.samples = append(cut.samples, drawn.samples[y*drawn.width:][:width]...)
	}
	return cut
}

// smaller makes one sample of a square of samples, which it gets row by row.
func (drawn drawn) smaller(factor int, make func(covered []float64) float64) drawn {
	smaller := drawn
	smaller.width, smaller.height, smaller.samples = drawn.width/factor, drawn.height/factor, nil
	for i := range smaller.width * smaller.height {
		var covered []float64
		for j := range factor * factor {
			x, y := i%smaller.width*factor+j%factor, i/smaller.width*factor+j/factor
			covered = append(covered, drawn.samples[y*drawn.width+x])
		}
		smaller.samples = append(smaller.samples, make(covered))
	}
	return smaller
}

// filtered makes one sample of four and of those around them. The weights are for the rows and for the columns, with
// the four in the middle.
func (drawn drawn) filtered(weights ...float64) drawn {
	filtered := drawn
	filtered.width, filtered.height, filtered.samples = drawn.width/2, drawn.height/2, nil
	for i := range filtered.width * filtered.height {
		left, top, sum := i%filtered.width*2+1-len(weights)/2, i/filtered.width*2+1-len(weights)/2, 0.0
		for v, down := range weights {
			for u, across := range weights {
				x, y := min(max(left+u, 0), drawn.width-1), min(max(top+v, 0), drawn.height-1)
				sum += down * across * drawn.samples[y*drawn.width+x]
			}
		}
		filtered.samples = append(filtered.samples, sum)
	}
	return filtered
}

func average(covered []float64) float64 {
	sum := 0.0
	for _, sample := range covered {
		sum += sample
	}
	return sum / float64(len(covered))
}

func first(covered []float64) float64  { return covered[0] }
func middle(covered []float64) float64 { return covered[len(covered)/2] }
func last(covered []float64) float64   { return covered[len(covered)-1] }

func half(drawn drawn) drawn { return drawn.smaller(2, average) }

// page makes a page of it, in a single strip.
func (drawn drawn) page() sheet { return drawn.pageOf(samples.Uint8) }

func (drawn drawn) pageOf(number samples.Number) sheet {
	var strip []byte
	for _, sample := range drawn.samples {
		switch number {
		case samples.Float32:
			strip = little.AppendUint32(strip, math.Float32bits(float32(sample)))
		case samples.Uint16:
			strip = little.AppendUint16(strip, uint16(math.Round(sample)))
		default:
			strip = append(strip, byte(math.Round(sample)))
		}
	}
	format := uint16(1)
	if number.IsFloat() {
		format = 3
	}
	page := grey(drawn.width, make([]byte, len(drawn.samples))...).with(map[uint16]any{
		tagBits: uint16(8 * number.Bytes()), tagFormat: format,
	})
	page.blocks = [][]byte{strip}
	return page
}

// inJPEG makes a page that is packed as JPEG.
func (drawn drawn) inJPEG(t *testing.T, quality int) sheet {
	return drawn.page().packedBy(jpegCompressed, func(raw []byte) []byte {
		var stream bytes.Buffer
		picture := &image.Gray{Pix: raw, Stride: drawn.width, Rect: image.Rect(0, 0, drawn.width, drawn.height)}
		if err := jpeg.Encode(&stream, picture, &jpeg.Options{Quality: quality}); err != nil {
			t.Fatal(err)
		}
		return stream.Bytes()
	})
}

// mixed makes a page of several pictures, which are its channels. Three are red, green and blue.
func mixed(channels ...drawn) sheet {
	var strip []byte
	for i := range channels[0].samples {
		for _, channel := range channels {
			strip = append(strip, byte(math.Round(channel.samples[i])))
		}
	}
	page := channels[0].page().with(map[uint16]any{tagSamples: uint16(len(channels))})
	if len(channels) == 3 {
		page.tags[tagPhotometric] = uint16(rgb)
	}
	page.blocks = [][]byte{strip}
	return page
}

// packedBy packs the only strip of a page.
func (page sheet) packedBy(compression uint16, pack func([]byte) []byte) sheet {
	page = page.with(map[uint16]any{tagCompression: compression})
	page.blocks = [][]byte{pack(page.blocks[0])}
	return page
}

// asArray describes a page the way tifffile does if nobody tells it anything.
func (page sheet) asArray() sheet {
	return page.described(fmt.Sprintf(`{"shape": [%d, %d]}`, page.tags[tagHeight], page.tags[tagWidth]))
}

// widths returns the width of every level of every picture.
func widths(t testing.TB, file []byte) (widths [][]int64) {
	t.Helper()
	for _, picture := range opened(t, file).Pictures {
		var levels []int64
		for _, level := range picture.Levels {
			levels = append(levels, level.Width)
		}
		widths = append(widths, levels)
	}
	return widths
}

// These filters show something of the samples beside the four, and the last two go beyond the lowest and the highest.
var (
	blur    = []float64{1. / 16, 4. / 16, 6. / 16, 4. / 16, 1. / 16, 0}
	bicubic = []float64{-3. / 256, -9. / 256, 29. / 256, 111. / 256, 111. / 256, 29. / 256, -9. / 256, -3. / 256}
	sharpen = []float64{-0.1, 0.1, 0.5, 0.5, 0.1, -0.1}
)

var (
	oneOf96  = [][]int64{{96, 48}}
	twoOf96  = [][]int64{{96}, {48}}
	scene    = draw(96, 80, 1)
	halfOf96 = half(scene)
)

func TestALevelInStripsIsFoundByItsSamples(t *testing.T) {
	toLZW := func(page sheet) sheet { return page.packedBy(lzwCompressed, packLZW) }
	green, blue := draw(96, 80, 2), draw(96, 80, 3)
	brighter := scene.changed(func(sample float64) float64 { return 250 * sample })
	few := drawFew(96, 80, 1)
	inTheMiddle := draw(384, 320, 1).only(area{128, 106, 128, 106})
	larger := draw(98, 82, 1)
	edges := scene.changed(func(sample float64) float64 {
		if sample > 128 {
			return 200
		}
		return 50
	})
	for name, test := range map[string]struct {
		pages []sheet
		want  []int64
	}{
		"averages":          {[]sheet{scene.page(), halfOf96.page()}, []int64{96, 48}},
		"one of four":       {[]sheet{scene.page(), scene.smaller(2, first).page()}, []int64{96, 48}},
		"the middle one":    {[]sheet{scene.page(), scene.smaller(3, middle).page()}, []int64{96, 32}},
		"a third":           {[]sheet{scene.page(), scene.smaller(3, average).page()}, []int64{96, 32}},
		"a quarter":         {[]sheet{scene.page(), scene.smaller(4, average).page()}, []int64{96, 24}},
		"several":           {[]sheet{scene.page(), halfOf96.page(), half(halfOf96).page()}, []int64{96, 48, 24}},
		"in LZW":            {[]sheet{toLZW(scene.page()), toLZW(halfOf96.page())}, []int64{96, 48}},
		"in JPEG":           {[]sheet{scene.inJPEG(t, 85), halfOf96.inJPEG(t, 85)}, []int64{96, 48}},
		"only one in JPEG":  {[]sheet{scene.page(), halfOf96.inJPEG(t, 85)}, []int64{96, 48}},
		"in colours":        {[]sheet{mixed(scene, green, blue), mixed(halfOf96, half(green), half(blue))}, []int64{96, 48}},
		"in the middle":     {[]sheet{inTheMiddle.page(), half(inTheMiddle).page()}, []int64{384, 192}},
		"rounded up":        {[]sheet{larger.cut(97, 81).page(), half(larger).page()}, []int64{97, 49}},
		"blurred":           {[]sheet{edges.page(), edges.filtered(blur...).page()}, []int64{96, 48}},
		"bicubic":           {[]sheet{edges.page(), edges.filtered(bicubic...).page()}, []int64{96, 48}},
		"sharpened":         {[]sheet{edges.page(), edges.filtered(sharpen...).page()}, []int64{96, 48}},
		"zeros and ones":    {[]sheet{few.page(), few.smaller(2, first).page()}, []int64{96, 48}},
		"averages of these": {[]sheet{few.page(), few.smaller(2, average).page()}, []int64{96, 48}},
		"16 bits": {
			[]sheet{brighter.pageOf(samples.Uint16), half(brighter).pageOf(samples.Uint16)}, []int64{96, 48},
		},
		"floating point": {
			[]sheet{scene.pageOf(samples.Float32), halfOf96.pageOf(samples.Float32)}, []int64{96, 48},
		},
	} {
		is(t, name+": the widths", widths(t, plain.file(test.pages...)), [][]int64{test.want})
	}
}

func TestAPictureThatOnlyHasTheSizeOfALevelStaysAPicture(t *testing.T) {
	mask := halfOf96.changed(func(sample float64) float64 {
		if sample > 150 {
			return 255
		}
		return 0
	}).page()
	another := draw(48, 40, 2).page()
	for name, page := range map[string]sheet{
		"a mask":               mask,
		"another scene":        another,
		"half the exposure":    halfOf96.changed(func(sample float64) float64 { return sample / 2 }).page(),
		"exposed a bit longer": halfOf96.changed(func(sample float64) float64 { return 1.05 * sample }).page(),
		"a bit darker":         halfOf96.changed(func(sample float64) float64 { return sample - 4 }).page(),
		"the negative":         halfOf96.changed(func(sample float64) float64 { return 255 - sample }).page(),
	} {
		is(t, name+": the widths", widths(t, plain.file(scene.page(), page)), twoOf96)
	}
	is(t, "a mask in tiles: the widths", widths(t, slide(scene.page(), mask)), twoOf96)
	is(t, "another scene in tiles: the widths", widths(t, slide(scene.page(), another)), twoOf96)
}

// Rounding changes a sample by up to a half. Between 0 and 1 that is all that there is.
func TestPicturesOfZerosAndOnesAreNotAllAlike(t *testing.T) {
	one, another := drawFew(96, 80, 1), drawFew(96, 80, 2)
	for name, file := range map[string][]byte{
		"another scene":                  plain.file(one.page(), drawFew(48, 40, 2).page()),
		"averages of another scene":      plain.file(one.page(), another.smaller(2, average).page()),
		"something behind an empty page": plain.file(flat(96, 80, 0), drawFew(48, 40, 1).page()),
		"half the exposure": plain.file(
			one.changed(func(sample float64) float64 { return 2 * sample }).page(), one.smaller(2, first).page()),
	} {
		is(t, name+": the widths", widths(t, file), twoOf96)
	}
}

func TestWithoutStructureTheFormDecides(t *testing.T) {
	for name, pages := range map[string][]sheet{
		"all is the same":  {flat(96, 80, 7), flat(48, 40, 7)},
		"one is brighter":  {flat(96, 80, 7), flat(48, 40, 200)},
		"only one is flat": {scene.page(), flat(48, 40, 7)},
	} {
		is(t, name+", in strips: the widths", widths(t, plain.file(pages...)), twoOf96)
		is(t, name+", in tiles: the widths", widths(t, slide(pages...)), oneOf96)
	}
	corner := draw(384, 320, 1).only(area{0, 0, 48, 48}) // Of all places that are looked at, two show it.
	is(t, "something in a corner: the widths", widths(t, plain.file(corner.page(), half(corner).page())),
		[][]int64{{384}, {192}})
}

// In these ways the samples become others than an average, but they stay between the lowest and the highest.
func TestCopiesMadeInAnUnusualWayAreLevelsInTiles(t *testing.T) {
	bright, faint := noisy(96, 80, 128, 20), noisy(96, 80, 101, 4)
	is(t, "the widths with the largest of each square",
		widths(t, slide(bright.page(), bright.smaller(2, slices.Max).page())), oneOf96)
	is(t, "the widths with single samples of a picture in JPEG",
		widths(t, slide(faint.inJPEG(t, 50), faint.smaller(2, first).page())), oneOf96)
}

func TestABlackBorderDoesNotDecide(t *testing.T) {
	picture, another := draw(192, 160, 1).only(area{48, 40, 96, 80}), draw(96, 80, 2).only(area{24, 20, 48, 40})
	is(t, "the widths of a copy", widths(t, plain.file(picture.page(), half(picture).page())), [][]int64{{192, 96}})
	is(t, "the widths of another scene", widths(t, plain.file(picture.page(), another.page())), [][]int64{{192}, {96}})
}

func TestACopyWithSomethingDrawnOnItIsAPicture(t *testing.T) {
	photo, green, blue := draw(600, 480, 1), draw(600, 480, 2), draw(600, 480, 3)
	bar, line := area{180, 210, 100, 6}, area{40, 90, 60, 1}
	apart, together := [][]int64{{600}, {300}}, [][]int64{{600, 300}}
	for name, pages := range map[string][]sheet{
		"a scale bar":   {photo.page(), half(photo).marked(bar, 255).page()},
		"a dark line":   {photo.page(), half(photo).marked(line, 0).page()},
		"in one colour": {mixed(photo, green, blue), mixed(half(photo), half(green), half(blue).marked(bar, 255))},
		"on one slice": {
			photo.page(), green.page(), blue.page(),
			half(photo).page(), half(green).page(), half(blue).marked(bar, 255).page(),
		},
	} {
		is(t, name+": the widths", widths(t, plain.file(pages...)), apart)
	}
	copied, marked := half(photo).page(), half(photo).marked(bar, 255).page()
	is(t, "the widths of arrays", widths(t, plain.file(photo.page().asArray(), marked.asArray())), apart)
	is(t, "the widths of a copy with nothing on it", widths(t, plain.file(photo.page(), copied)), together)
	is(t, "the widths in tiles", widths(t, slide(photo.page(), marked)), together)
}

func TestTheWholeCopyIsSearched(t *testing.T) {
	high, wide := draw(240, 800, 1), noisy(2*maxBand+200, 64, 128, 20)
	for y := int64(0); y < 400; y += placeSide {
		marked := half(high).marked(area{7 * y % 100, y + 7, 20, 2}, 255)
		is(t, fmt.Sprintf("the widths with a bar at %d", y), widths(t, plain.file(high.page(), marked.page())),
			[][]int64{{240}, {120}})
	}
	marked := half(wide).marked(area{maxBand + 60, 20, 20, 2}, 255)
	is(t, "the widths with a bar at the right", widths(t, plain.file(wide.page(), marked.page())),
		[][]int64{{2*maxBand + 200}, {maxBand + 100}})
}

func TestANarrowCopyIsSearchedInFewCalls(t *testing.T) {
	picture := noisy(4, 60_000, 128, 20)
	file := plain.file(picture.page(), half(picture).page())
	source := &watched{ReaderAt: bytes.NewReader(file), end: int64(len(file))}
	made, err := Open(t.Context(), source, source.end)
	is(t, "the error", err, nil)
	is(t, "the number of pictures", len(made.Pictures), 1)
	if source.calls > 200 || source.bytes > 2*len(file) {
		t.Errorf("%d bytes are read in %d calls", source.bytes, source.calls)
	}
}

func TestManyChannelsAreSearchedInSmallParts(t *testing.T) {
	channel := noisy(1024, 96, 128, 20)
	channels, halves := slices.Repeat([]drawn{channel}, 64), slices.Repeat([]drawn{half(channel)}, 64)
	halves[40] = halves[40].marked(area{0, 20, 512, 1}, 255)
	made, compare := comparing(t, mixed(channels...), mixed(halves...))
	// All channels have more in the whole width, and in the rows of two places.
	made.bytes = maxCompared - 64*atPlaces - 3<<19
	is(t, "the answer", compare(false), isOther)

	// Of so many channels, a band holds a single place.
	channels, halves = slices.Repeat([]drawn{scene}, 1000), slices.Repeat([]drawn{halfOf96}, 1000)
	halves[999] = halfOf96.marked(area{40, 34, 5, 2}, 255)
	_, compare = comparing(t, mixed(channels...), mixed(halves...))
	is(t, "the answer with a thousand channels", compare(false), isOther)
}

func TestAFewOddSamplesAreNotDrawn(t *testing.T) {
	photo, narrow := draw(600, 480, 1), draw(64, 480, 1)
	across, down := half(photo), half(narrow)
	for at := int64(10); at < 240; at += placeSide {
		across, down = across.marked(area{at, 210, 1, 1}, 255), down.marked(area{20, at, 1, 1}, 255)
	}
	for name, test := range map[string]struct {
		picture, smaller drawn
		want             [][]int64
	}{
		"seven in a row":        {photo, half(photo).marked(area{176, 210, 7, 1}, 255), [][]int64{{600, 300}}},
		"eight in a row":        {photo, half(photo).marked(area{176, 210, 8, 1}, 255), [][]int64{{600}, {300}}},
		"some side by side":     {photo, across, [][]int64{{600, 300}}},
		"some below each other": {narrow, down, [][]int64{{64, 32}}},
	} {
		is(t, name+": the widths", widths(t, plain.file(test.picture.page(), test.smaller.page())), test.want)
	}
}

func TestAPlaceWithoutAValueDoesNotHideACopy(t *testing.T) {
	at := -1
	picture := scene.changed(func(sample float64) float64 {
		at++
		if at%2 == 0 && at/scene.width%2 == 0 {
			return math.NaN()
		}
		return sample
	})
	file := plain.file(picture.pageOf(samples.Float32), picture.smaller(2, last).pageOf(samples.Float32))
	is(t, "the widths", widths(t, file), oneOf96)
	nowhere := scene.changed(func(float64) float64 { return math.NaN() })
	file = slide(nowhere.pageOf(samples.Float32), halfOf96.pageOf(samples.Float32))
	is(t, "the widths if there is no value at all", widths(t, file), oneOf96)
	var found evidence
	found.add([]float64{1, 2}, slices.Repeat([]float64{math.NaN()}, 8), area{width: 2, height: 1}, 2, 0.25, noise{})
	is(t, "what a place without a value shows", found, evidence{})
}

// bytesRead tells how much is read of a file when it is opened, or only described.
func bytesRead(t *testing.T, file []byte, open func(context.Context, io.ReaderAt, int64) (*File, error)) int {
	t.Helper()
	source := &watched{ReaderAt: bytes.NewReader(file), end: int64(len(file))}
	if _, err := open(t.Context(), source, source.end); err != nil {
		t.Fatal(err)
	}
	return source.bytes
}

func TestPagesThatSayWhatTheyAreAreNotCompared(t *testing.T) {
	above := scene.page()
	above.children = []sheet{halfOf96.page()}
	files := map[string][]byte{
		"a directory below":     plain.file(above),
		"a size that is no fit": plain.file(scene.page(), draw(40, 40, 1).page()),
	}
	for name, tags := range map[string]map[uint16]any{
		"a level":                      {tagSubfileType: uint32(1)},
		"a level in the older way":     {tagOldSubfileType: uint16(2)},
		"a page of several":            {tagSubfileType: uint32(2)},
		"a page in the older way":      {tagOldSubfileType: uint16(3)},
		"a page with a number":         {tagPageNumber: []uint16{1, 2}},
		"a mask":                       {tagSubfileType: uint32(4)},
		"a level that tifffile writes": {tagSubfileType: uint32(1), tagDescription: `{"shape": [40, 48]}`},
	} {
		files[name] = plain.file(scene.page().asArray(), halfOf96.page().with(tags))
		files[name+" in tiles"] = slide(scene.page(), halfOf96.page().with(tags))
	}
	for name, file := range files {
		if read, needed := bytesRead(t, file, Open), bytesRead(t, file, Describe); read != needed {
			t.Errorf("%s: %d bytes are read, and %d are needed", name, read, needed)
		}
	}
	file := plain.file(scene.page(), halfOf96.page())
	if read, needed := bytesRead(t, file, Open), bytesRead(t, file, Describe); read <= needed {
		t.Errorf("pages that say nothing: %d bytes are read", read)
	}
}

func TestComparingStopsAtItsLimit(t *testing.T) {
	const width, height = 4096, 2080
	if 8*width*height <= maxCompared {
		t.Fatal("the strip is too small")
	}
	// Whoever unpacks the strip finds nothing in it, but has read it and has taken memory for all samples.
	strip, tags := make([]byte, 1<<20), map[uint16]any{tagBits: uint16(64), tagFormat: uint16(3)}
	large := packed(width, height, deflateCompressed, strip, tags)
	small := packed(width/4, height/4, uncompressed, nil, tags)
	random, samples := rand.New(rand.NewPCG(1, 2)), []byte(nil)
	for range width / 4 * height / 4 {
		samples = little.AppendUint64(samples, math.Float64bits(random.Float64()))
	}
	small.blocks = [][]byte{samples}
	for name, test := range map[string]struct {
		file []byte
		want [][]int64
	}{
		"in strips": {plain.file(large, small), [][]int64{{width}, {width / 4}}},
		"in tiles":  {slide(large, small), [][]int64{{width, width / 4}}},
	} {
		is(t, name+": the widths", widths(t, test.file), test.want)
		var read int
		taken := allocated(func() { read = bytesRead(t, test.file, Open) })
		if read > len(strip)/2 || taken > int64(len(strip)) {
			t.Errorf("%s: %d bytes were read, and %d taken", name, read, taken)
		}
	}
}

// atPlaces is what it takes to compare pages of 8 bits at some places, if a sample covers four.
const atPlaces = comparedPlaces * (placeSide*placeSide + 4*placeSide*placeSide)

// comparing returns the comparison of a file with two pages, and a function that compares them.
func comparing(t *testing.T, fine, coarse sheet) (*comparison, func(hasForm bool) likeness) {
	t.Helper()
	file := plain.file(fine, coarse)
	parser := newParser(t.Context(), &File{size: int64(len(file))}, bytes.NewReader(file))
	at, err := parser.header()
	is(t, "the error", err, nil)
	pages, err := parser.pages(at)
	is(t, "the error", err, nil)
	return parser.comparison(), func(hasForm bool) likeness {
		answer, err := parser.comparison().likeness([]*page{&pages[0]}, []*page{&pages[1]}, 2, hasForm)
		is(t, "the error", err, nil)
		return answer
	}
}

func TestAFileHasOneLimitForAllItsPages(t *testing.T) {
	made, compare := comparing(t,
		scene.page().packedBy(deflateCompressed, deflated), halfOf96.page().packedBy(deflateCompressed, deflated))
	is(t, "the answer", compare(true), isCopy)
	is(t, "what was unpacked and compared", made.bytes, int64(96*80+48*40+atPlaces))
	// Strips that are kept cost nothing to unpack, but to compare them again does.
	made.bytes = maxCompared - atPlaces
	is(t, "the answer just below the limit", compare(false), isCopy)
	is(t, "the answer above it", compare(false), unknown)
	made.bytes = maxCompared - atPlaces - 100
	is(t, "the answer if there is too little left for a search", compare(false), isCopy)
}

func TestASearchLeavesAQuarterForTheNextCopies(t *testing.T) {
	picture := draw(600, 1600, 1)
	made, compare := comparing(t, picture.page(), half(picture).page())
	is(t, "the answer", compare(false), isCopy)
	// Each of the 50 bands is read once, and of the larger page also what belongs to the rows beside them.
	is(t, "what was compared", made.bytes, int64(atPlaces+300*800+(50*18-2)*2*600))

	const left = 1_000_000
	made.bytes = maxCompared - atPlaces - left
	is(t, "the answer after a part of the search", compare(false), isCopy)
	if rest := maxCompared - made.bytes; rest > left/4 || rest < left/5 {
		t.Errorf("%d bytes of %d are left", rest, left)
	}
	made, compare = comparing(t, picture.page(), half(picture).marked(area{140, 640, 4, 80}, 255).page())
	made.bytes = maxCompared - atPlaces - left
	is(t, "the answer with something in the lower half", compare(false), isOther)
}

func TestADamagedStripLeavesTheQuestionOpen(t *testing.T) {
	cut := func(raw []byte) []byte { strip := deflated(raw); return strip[:len(strip)/2] }
	for name, pages := range map[string][]sheet{
		"the larger page":  {scene.page().packedBy(deflateCompressed, cut), halfOf96.page()},
		"the smaller page": {scene.page(), halfOf96.page().packedBy(deflateCompressed, cut)},
	} {
		is(t, name+", in strips: the widths", widths(t, plain.file(pages...)), twoOf96)
		is(t, name+", in tiles: the widths", widths(t, slide(pages...)), oneOf96)
	}
	noise := noisy(1024, 1600, 128, 20)
	page := noise.page().with(map[uint16]any{tagCompression: uint16(deflateCompressed), tagRowsPerStrip: uint32(64)})
	page.blocks = nil
	for strip := range slices.Chunk(noise.page().blocks[0], 64*1024) {
		page.blocks = append(page.blocks, deflated(strip))
	}
	is(t, "the widths of many strips", widths(t, plain.file(page, half(noise).page())), [][]int64{{1024, 512}})
	page.blocks[0] = page.blocks[0][:1000] // None of the places lies in it, but the search gets to it.
	is(t, "the widths if the first one is damaged", widths(t, plain.file(page, half(noise).page())),
		[][]int64{{1024}, {512}})
}

func TestSlicesAreComparedWithTheirOwnCopies(t *testing.T) {
	var a, b [3]sheet
	for i := range a {
		slice := draw(96, 80, uint64(i+1))
		a[i], b[i] = slice.page(), slice.smaller(2, average).page()
	}
	for name, test := range map[string]struct {
		pages []sheet
		want  [][]int64
	}{
		"beside each other": {[]sheet{a[0], b[0], a[1], b[1], a[2], b[2]}, oneOf96},
		"behind each other": {[]sheet{a[0], a[1], a[2], b[0], b[1], b[2]}, oneOf96},
		"in another order":  {[]sheet{a[0], a[1], a[2], b[2], b[0], b[1]}, twoOf96},
		"two exchanged":     {[]sheet{a[0], a[1], a[2], b[0], b[2], b[1]}, twoOf96},
	} {
		is(t, name+": the widths", widths(t, plain.file(test.pages...)), test.want)
		is(t, name+", in tiles: the widths", widths(t, slide(test.pages...)), test.want)
	}
	var empty, copied []sheet // the first four slices of eight, each with the smaller one behind it
	for i := range uint64(4) {
		slice := draw(96, 80, i)
		empty, copied = append(empty, flat(96, 80, 0), flat(48, 40, 0)), append(copied, slice.page(), half(slice).page())
	}
	for i := range uint64(4) {
		others := []sheet{draw(96, 80, 4+i).page(), half(draw(96, 80, 8+i)).page()}
		empty, copied = append(empty, others...), append(copied, others...)
	}
	is(t, "the widths of other scenes behind empty slices", widths(t, slide(empty...)), twoOf96)
	is(t, "the widths of other scenes behind copies", widths(t, plain.file(copied...)), twoOf96)
}

func TestADescribedArrayNeedsAClearCopy(t *testing.T) {
	array, half := scene.page().asArray(), halfOf96.page().asArray()
	is(t, "the widths of a copy", widths(t, plain.file(array, half)), oneOf96)
	is(t, "the widths if there is nothing to compare",
		widths(t, slide(flat(96, 80, 7).asArray(), flat(48, 40, 7).asArray())), twoOf96)
	is(t, "the widths of another scene", widths(t, slide(array, draw(48, 40, 2).page().asArray())), twoOf96)

	// Only the first plane of the second array has a page. The others follow it.
	several := halfOf96.page().described(`{"shape": [3, 40, 48], "truncated": true}`)
	several.tags[tagStripBytes] = uint32(len(several.blocks[0]))
	several.blocks = [][]byte{bytes.Repeat(several.blocks[0], 3)}
	pictures := opened(t, plain.file(array, several)).Pictures
	is(t, "the number of pictures", len(pictures), 2)
	is(t, "the size of the second", pictures[1].Size, [5]int64{1, 1, 3, 40, 48})
}

// compared has the widths of all levels in the files that testdata/make.py writes for these tests.
var compared = map[string][][]int64{
	"copies":       {{96, 48, 24}},
	"copies-stack": {{72, 24}},
	"copies-none":  {{64}, {32}, {32}},
}

func TestTheCopiesThatTifffileWritesAreFound(t *testing.T) {
	for name, want := range compared {
		is(t, name+": the widths", widths(t, testFile(t, name)), want)
	}
}
