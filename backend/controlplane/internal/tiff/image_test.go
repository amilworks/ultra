package tiff

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"image/color"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	xtiff "golang.org/x/image/tiff"
)

// inGo says what Go has for files that testdata/make.py writes: the type of a pixel, and how many samples of the
// file are in it.
var inGo = map[string]struct {
	model   color.Model
	samples int
	// isOnlyOurs means that golang.org/x/image/tiff refuses the file, or shears its tiles.
	isOnlyOurs bool
}{
	"strips-u1-lzw-2":    {model: color.GrayModel, samples: 1},
	"strips-u2-packbits": {model: color.Gray16Model, samples: 1},
	"strips-bool":        {model: color.GrayModel, samples: 1},
	"strips-bool-lzw":    {model: color.GrayModel, samples: 1},
	"rgb":                {model: color.RGBAModel, samples: 3},
	"rgb-apart":          {model: color.RGBA64Model, samples: 3, isOnlyOurs: true},
	"rgba":               {model: color.NRGBAModel, samples: 4},
	"rgba-u2":            {model: color.RGBA64Model, samples: 4},
	"tiles-bool":         {model: color.GrayModel, samples: 1, isOnlyOurs: true},
	"tiles-u1-deflate":   {model: color.GrayModel, samples: 1, isOnlyOurs: true},
	"tiles-u1-zstd-big":  {model: color.GrayModel, samples: 1, isOnlyOurs: true},
	"tiles-palette":      {model: color.RGBAModel, samples: 3, isOnlyOurs: true},
	"rgb-u2":             {model: color.RGBA64Model, samples: 3, isOnlyOurs: true},
}

// pixelOf makes a pixel of Go. Without an opacity it is opaque.
func pixelOf(model color.Model, samples ...uint16) color.Color {
	if len(samples) == 3 {
		samples = append(samples, 0xffff)
	}
	switch model {
	case color.GrayModel:
		return color.Gray{Y: uint8(samples[0])}
	case color.Gray16Model:
		return color.Gray16{Y: samples[0]}
	case color.RGBAModel:
		return color.RGBA{R: uint8(samples[0]), G: uint8(samples[1]), B: uint8(samples[2]), A: uint8(samples[3])}
	case color.RGBA64Model:
		return color.RGBA64{R: samples[0], G: samples[1], B: samples[2], A: samples[3]}
	case color.NRGBAModel:
		return color.NRGBA{R: uint8(samples[0]), G: uint8(samples[1]), B: uint8(samples[2]), A: uint8(samples[3])}
	}
	return color.NRGBA64{R: samples[0], G: samples[1], B: samples[2], A: samples[3]}
}

// decoded decodes a page that has to be in order, and compares it with what ImageConfig says about it.
func decoded(t testing.TB, file []byte, number int) image.Image {
	t.Helper()
	config, err := ImageConfig(context.Background(), bytes.NewReader(file), int64(len(file)), number)
	if err != nil {
		t.Fatal(err)
	}
	picture, err := Image(context.Background(), bytes.NewReader(file), int64(len(file)), number)
	if err != nil {
		t.Fatal(err)
	}
	is(t, "the size", picture.Bounds(), image.Rect(0, 0, config.Width, config.Height))
	if picture.ColorModel() != config.ColorModel {
		t.Fatalf("it has pixels like %T, and others were announced", picture.At(0, 0))
	}
	return picture
}

func TestAPictureOfGoHasTheSamplesOfTheFile(t *testing.T) {
	for name, of := range inGo {
		picture, count := decoded(t, testFile(t, name), 0), written[name].count
		if count == nil {
			count = varied
		}
		size := written[name].levels[0]
		is(t, name+": the size", picture.Bounds(), image.Rect(0, 0, int(size[4]), int(size[3])))
		for y := range size[3] {
			for x := range size[4] {
				samples := make([]uint16, of.samples)
				for c := range samples {
					samples[c] = uint16(count(0, int64(c), 0, y, x))
					if strings.Contains(name, "bool") {
						samples[c] *= 255
					}
				}
				what := fmt.Sprintf("%s: pixel %d of row %d", name, x, y)
				is(t, what, picture.At(int(x), int(y)), pixelOf(of.model, samples...))
			}
		}
	}
}

func TestItIsTheSameAsGoReadsWhereGoIsRight(t *testing.T) {
	for name, of := range inGo {
		if of.isOnlyOurs {
			continue
		}
		file := testFile(t, name)
		theirs, err := xtiff.Decode(bytes.NewReader(file))
		if err != nil {
			t.Fatal(name, err)
		}
		is(t, name, decoded(t, file, 0), theirs)
	}
}

func TestTilesOverTheEdgeAreNotSheared(t *testing.T) {
	shades := make([]uint16, 3*256)
	for i := range shades {
		shades[i] = uint16(i%256) * 257
	}
	const most = 0xffff
	white, black := color.RGBA{R: 255, G: 255, B: 255, A: 255}, color.RGBA{A: 255}
	wideWhite, wideBlack := color.RGBA64{R: most, G: most, B: most, A: most}, color.RGBA64{A: most}
	for name, test := range map[string]struct {
		bits, samples, photometric uint16
		first, second              color.Color
	}{
		"single bits":                 {1, 1, blackIsZero, color.Gray{Y: 255}, color.Gray{}},
		"gray of 8 bits":              {8, 1, blackIsZero, color.Gray{Y: 255}, color.Gray{}},
		"gray of 16 bits":             {16, 1, blackIsZero, color.Gray16{Y: most}, color.Gray16{}},
		"a palette":                   {8, 1, palette, white, black},
		"colours of 8 bits":           {8, 3, rgb, white, black},
		"colours of 16 bits":          {16, 3, rgb, wideWhite, wideBlack},
		"colours that are multiplied": {8, 4, rgb, white, color.RGBA{}},
		"the same with 16 bits":       {16, 4, rgb, wideWhite, color.RGBA64{}},
	} {
		// The page is a pixel wider than a tile. In the second tile that pixel is white in the first row and
		// black in the second one, and what lies beside it is something else.
		pixel := max(int(test.bits*test.samples)/8, 1)
		row := 16 * int(test.bits*test.samples) / 8
		tile := bytes.Repeat([]byte{0xaa}, 16*row)
		copy(tile, bytes.Repeat([]byte{0xff}, pixel))
		copy(tile[row:], make([]byte, pixel))
		page := grey(17, make([]byte, 2*17)...).with(map[uint16]any{
			tagTileWidth: uint32(16), tagTileHeight: uint32(16),
			tagBits: test.bits, tagSamples: test.samples, tagPhotometric: test.photometric,
			tagColorMap: shades, tagExtraSamples: uint16(multipliedOpacity),
		})
		page.blocks = [][]byte{nil, tile}
		picture := decoded(t, plain.file(page), 0)
		is(t, name+": the end of the first row", picture.At(16, 0), test.first)
		is(t, name+": the end of the second row", picture.At(16, 1), test.second)
	}
}

func TestTheOpacityStays(t *testing.T) {
	for name, test := range map[string]struct {
		extra        any
		narrow, wide color.Color
	}{
		"the colours are multiplied by it": {
			uint16(multipliedOpacity), color.RGBA{R: 1, G: 2, B: 3, A: 4}, color.RGBA64{R: 1, G: 2, B: 3, A: 4},
		},
		"the colours are as they were": {
			uint16(plainOpacity), color.NRGBA{R: 1, G: 2, B: 3, A: 4}, color.NRGBA64{R: 1, G: 2, B: 3, A: 4},
		},
		// Nothing is made of such samples.
		"it is something else": {
			uint16(0), color.RGBA{R: 1, G: 2, B: 3, A: 0xff}, color.RGBA64{R: 1, G: 2, B: 3, A: 0xffff},
		},
		"the page does not say what it is": {
			nil, color.RGBA{R: 1, G: 2, B: 3, A: 0xff}, color.RGBA64{R: 1, G: 2, B: 3, A: 0xffff},
		},
	} {
		narrow := pixel(rgb, 1, 2, 3, 4).with(map[uint16]any{tagExtraSamples: test.extra})
		wide := narrow.with(map[uint16]any{tagBits: uint16(16)})
		wide.blocks = [][]byte{words(little, 1, 2, 3, 4)}
		apart := narrow.with(map[uint16]any{tagPlanar: uint16(2)})
		apart.blocks = [][]byte{{1}, {2}, {3}, {4}}
		is(t, name+": 8 bits", decoded(t, plain.file(narrow), 0).At(0, 0), test.narrow)
		is(t, name+": 8 bits, apart", decoded(t, plain.file(apart), 0).At(0, 0), test.narrow)
		is(t, name+": 16 bits", decoded(t, plain.file(wide), 0).At(0, 0), test.wide)
	}
	// Go has no gray with an opacity.
	gray := pixel(blackIsZero, 7, 0).with(map[uint16]any{tagExtraSamples: uint16(plainOpacity)})
	is(t, "gray", decoded(t, plain.file(gray), 0).At(0, 0), color.Color(color.Gray{Y: 7}))
}

func TestZeroCanBeWhite(t *testing.T) {
	page := grey(2, 0, 10).with(map[uint16]any{tagPhotometric: uint16(whiteIsZero)})
	is(t, "8 bits", decoded(t, plain.file(page), 0).(*image.Gray).Pix, []byte{255, 245})
	page.blocks = [][]byte{{0b01000000}}
	page = page.with(map[uint16]any{tagBits: uint16(1)})
	is(t, "single bits", decoded(t, plain.file(page), 0).(*image.Gray).Pix, []byte{255, 0})
	page.blocks = [][]byte{words(little, 0, 0x1234)}
	page = page.with(map[uint16]any{tagBits: uint16(16)})
	is(t, "16 bits", decoded(t, plain.file(page), 0).(*image.Gray16).Pix, []byte{0xff, 0xff, 0xed, 0xcb})
}

func TestAPaletteGivesAPictureItsColours(t *testing.T) {
	// Of 16 bits the upper 8 are kept.
	of := func(count int) []uint16 {
		colors := make([]uint16, 3*count)
		colors[0], colors[1] = 0xffff, 0x1280
		colors[count], colors[count+1] = 0x2010, 0x34ff
		colors[2*count], colors[2*count+1] = 0, 0x5601
		return colors
	}
	want := []byte{0xff, 0x20, 0, 0xff, 0x12, 0x34, 0x56, 0xff}
	page := grey(2, 0, 1).with(map[uint16]any{tagPhotometric: uint16(palette), tagColorMap: of(256)})
	is(t, "8 bits", decoded(t, plain.file(page), 0).(*image.RGBA).Pix, want)
	page.blocks = [][]byte{{0b01000000}}
	page = page.with(map[uint16]any{tagBits: uint16(1), tagColorMap: of(2)})
	is(t, "single bits", decoded(t, plain.file(page), 0).(*image.RGBA).Pix, want)
}

// undecoded returns why a page is no picture of Go.
func undecoded(t testing.TB, file []byte, number int) error {
	t.Helper()
	_, err := Image(context.Background(), bytes.NewReader(file), int64(len(file)), number)
	_, announced := ImageConfig(context.Background(), bytes.NewReader(file), int64(len(file)), number)
	is(t, "what ImageConfig says", fmt.Sprint(announced), fmt.Sprint(err))
	return err
}

func TestNumbersThatGoHasNoPictureForAreRefused(t *testing.T) {
	files := map[string][]byte{
		"two channels":                       plain.file(pixel(blackIsZero, 1, 2)),
		"three channels":                     plain.file(pixel(blackIsZero, 1, 2, 3)),
		"three channels in which 0 is white": plain.file(pixel(whiteIsZero, 1, 2, 3)),
		"four channels":                      plain.file(pixel(blackIsZero, 1, 2, 3, 4)),
		"colours and two more":               plain.file(pixel(rgb, 1, 2, 3, 4, 5)),
	}
	for _, name := range []string{
		"tiles-i1", "strips-i2-big", "tiles-u4-deflate-2", "tiles-u8-old-deflate", "strips-i8-zstd",
		"strips-f2-big", "strips-f4-deflate-3", "tiles-f8-lzw-3", "five",
	} {
		files[name] = testFile(t, name)
	}
	for name, file := range files {
		if err := undecoded(t, file, 0); !errors.Is(err, ErrUnsupported) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestColoursThatDoNotSayHowManySamplesTheyHaveAreRefused(t *testing.T) {
	page := pixel(rgb, 1, 2, 3).with(map[uint16]any{tagBits: []uint16{8, 8, 8}, tagSamples: nil})
	if err := undecoded(t, plain.file(page), 0); !errors.Is(err, ErrUnsupported) {
		t.Error(err)
	}
}

func TestAPictureIsOnlyAnnouncedIfItsStripsCanBeRead(t *testing.T) {
	// Only the strip says that it has fewer samples of green and blue than of red.
	page := jpegPage(rgb, evenly(t, 16, 16, orange))
	if err := undecoded(t, plain.file(page), 0); !errors.Is(err, ErrUnsupported) {
		t.Error(err)
	}
}

func TestAPageHasANumber(t *testing.T) {
	broken := grey(1, 1).with(map[uint16]any{tagWidth: uint32(0)})
	file := plain.file(grey(1, 7), broken, grey(1, 8, 9))
	is(t, "the first page", decoded(t, file, 0).(*image.Gray).Pix, []byte{7})
	is(t, "the last page", decoded(t, file, 2).(*image.Gray).Pix, []byte{8, 9})
	for _, number := range []int{-1, 1, 3, maxPages + 1} {
		if err := undecoded(t, file, number); !errors.Is(err, ErrDamaged) {
			t.Errorf("page %d: %v", number, err)
		}
	}
	file = plain.file(grey(1, 7), grey(1, 8))
	directory := directoryOf(file, 1)
	copy(directory[len(directory)-4:], file[4:8]) // The last page is followed by the first one.
	if err := undecoded(t, file, maxPages); !errors.Is(err, ErrDamaged) {
		t.Errorf("a page of a circle: %v", err)
	}
}

func TestEveryStripOfAPictureIsUnpackedOnce(t *testing.T) {
	const width, height = 10, 700
	random := rand.New(rand.NewPCG(1, 2))
	samples := make([]byte, width*height)
	for i := range samples {
		samples[i] = byte(random.Uint32())
	}
	for _, rows := range []int{1, 100, 300, height} {
		page := grey(width, samples...).with(map[uint16]any{
			tagRowsPerStrip: uint32(rows), tagCompression: uint16(deflateCompressed),
		})
		page.blocks = nil
		strips := 0
		for strip := range slices.Chunk(samples, rows*width) {
			page.blocks = append(page.blocks, deflated(strip))
			strips += len(page.blocks[len(page.blocks)-1])
		}
		file := plain.file(page)
		is(t, "the picture", decoded(t, file, 0).(*image.Gray).Pix, samples)
		source := &watched{ReaderAt: bytes.NewReader(file), end: int64(8 + strips)}
		if _, err := Image(context.Background(), source, int64(len(file)), 0); err != nil {
			t.Fatal(err)
		}
		// The place of the first page is read with some of the bytes behind it.
		is(t, fmt.Sprintf("what is read of strips with %d rows", rows), source.bytes, windowBytes+strips)
	}
}

func TestAPictureNeedsLittleMoreMemoryThanItsPixels(t *testing.T) {
	page := grey(2048, 0).with(map[uint16]any{
		tagHeight: uint32(2048), tagBits: uint16(16), tagSamples: uint16(4), tagPhotometric: uint16(rgb),
	})
	page.blocks = [][]byte{nil}
	file := plain.file(page)
	if used := allocated(func() { decoded(t, file, 0) }); used > 2048*2048*8*5/4 {
		t.Errorf("%d bytes were allocated", used)
	}
}

func TestOnlyRowsThatWereReadAreWritten(t *testing.T) {
	const rows = 300 // of a strip, which are more than are decoded at once
	page := pixel(rgb, 1, 2, 3).with(map[uint16]any{tagHeight: uint32(3 * rows), tagRowsPerStrip: uint32(rows)})
	strip := make([]byte, 3*rows)
	for name, test := range map[string]struct {
		strips  [][]byte
		written int // rows
	}{
		"the first strip is too short": {[][]byte{strip[1:], strip, strip}, 0},
		"the last strip is too short":  {[][]byte{strip, strip, strip[1:]}, 2 * imageRows},
	} {
		page.blocks = test.strips
		file := plain.file(page)
		wanted, err := openImage(context.Background(), bytes.NewReader(file), int64(len(file)), 0)
		if err != nil {
			t.Fatal(err)
		}
		pixels := bytes.Repeat([]byte{7}, 4*3*rows)
		if err := wanted.decode(context.Background(), pixels); !errors.Is(err, ErrDamaged) {
			t.Errorf("%s: %v", name, err)
		}
		if rest := pixels[4*test.written:]; !bytes.Equal(rest, bytes.Repeat([]byte{7}, len(rest))) {
			t.Errorf("%s: more than %d rows were written", name, test.written)
		}
	}
}

func TestAPictureHasNoMoreThan64Megapixels(t *testing.T) {
	page := grey(8192, 0).with(map[uint16]any{tagHeight: uint32(8192)})
	page.blocks = [][]byte{nil}
	file := plain.file(page)
	if _, err := ImageConfig(context.Background(), bytes.NewReader(file), int64(len(file)), 0); err != nil {
		t.Errorf("with 64 megapixels: %v", err)
	}
	file = plain.file(page.with(map[uint16]any{tagHeight: uint32(8193)}))
	used := allocated(func() {
		if err := undecoded(t, file, 0); !errors.Is(err, ErrArea) {
			t.Errorf("with more: %v", err)
		}
	})
	if used > 1<<20 {
		t.Errorf("%d bytes were allocated for a picture that is refused", used)
	}
}
