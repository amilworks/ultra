package tiff

import (
	"encoding/binary"
	"math"
	"slices"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

func TestDifferencesAreAddedUpInEveryRow(t *testing.T) {
	order := binary.BigEndian
	for name, test := range map[string]struct {
		bits   uint16
		raw    []byte
		want   []byte
		pixels map[uint16]any
	}{
		"8 bits":  {8, []byte{250, 10, 1, 5, 1, 255}, []byte{250, 4, 5, 5, 6, 5}, nil},
		"16 bits": {16, words(order, 0xfffe, 3, 1, 5, 1, 0xffff), words(little, 0xfffe, 1, 2, 5, 6, 5), nil},
		"32 bits": {32, words(order, 0, 1, 0, 0xffff, 0, 2, 0, 5, 0xffff, 0xffff, 0, 0),
			words(little, 1, 0, 0, 1, 2, 1, 5, 0, 4, 0, 4, 0), nil},
		"64 bits": {64, words(order, 0, 0, 0, 1, 0, 0, 0xffff, 0xffff, 0, 0, 0, 2, 0, 0, 0, 5, 0xffff, 0xffff, 0xffff, 0xffff, 0, 0, 0, 0),
			words(little, 1, 0, 0, 0, 0, 0, 1, 0, 2, 0, 1, 0, 5, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0), nil},
		// Their bits are added up like those of whole numbers: 1.0 is 3c00, 2.0 is 4000 and -2.0 is c000.
		"floating point numbers of 16 bits": {16, words(order, 0x3c00, 0x0400, 0x8000, 0xc100, 0x3f00, 0x7bff),
			floats(1, 2, -2, -2.5, 0, 65504), map[uint16]any{tagFormat: uint16(3)}},
		"two channels": {8, []byte{10, 20, 1, 2, 1, 2, 30, 40, 1, 1, 0, 0},
			[]byte{10, 11, 12, 30, 31, 31, 20, 22, 24, 40, 41, 41}, map[uint16]any{tagSamples: uint16(2)}},
	} {
		page := packed(3, 2, deflateCompressed, deflated(test.raw), map[uint16]any{tagBits: test.bits, tagPredictor: uint16(2)})
		picture := only(t, form{order: order}.file(page.with(test.pixels)))
		is(t, name, all(t, picture, 0), test.want)
	}
}

func words(order binary.AppendByteOrder, numbers ...uint16) []byte {
	var raw []byte
	for _, number := range numbers {
		raw = order.AppendUint16(raw, number)
	}
	return raw
}

func floats(numbers ...float32) []byte {
	var raw []byte
	for _, number := range numbers {
		raw = little.AppendUint32(raw, math.Float32bits(number))
	}
	return raw
}

func TestFloatingPointNumbersAreJoined(t *testing.T) {
	// The first bytes of all numbers come first, then the second ones and so on, each as the
	// difference to the one before.
	for bits, joined := range map[uint16][]byte{
		16: {0x3c, 0xc1, 0, 0},                   // 1.0 is 3c 00 and -2.5 is c1 00.
		32: {0x3f, 0xc0, 0x80, 0x20, 0, 0, 0, 0}, // 1.0 is 3f 80 00 00 and -2.5 is c0 20 00 00.
	} {
		differences := slices.Clone(joined)
		for i := len(joined) - 1; i > 0; i-- {
			differences[i] -= joined[i-1]
		}
		for name, form := range forms {
			page := packed(2, 1, deflateCompressed, deflated(differences), map[uint16]any{
				tagBits: bits, tagFormat: uint16(3), tagPredictor: uint16(3),
			})
			is(t, name, all(t, only(t, form.file(page)), 0), floats(1, -2.5))
		}
	}
}

func TestEachFloatingPointNumberOf16BitsStaysTheSame(t *testing.T) {
	var raw []byte
	for bits := range 1 << 16 {
		raw = little.AppendUint16(raw, uint16(bits))
	}
	page := grey(1<<8, make([]byte, 1<<16)...).with(map[uint16]any{tagBits: uint16(16), tagFormat: uint16(3)})
	page.blocks = [][]byte{raw}
	picture := only(t, plain.file(page))
	is(t, "the kind of number", picture.Number, samples.Float32)
	ready := all(t, picture, 0)
	for bits := range 1 << 16 {
		exponent, fraction := bits>>10&31, float64(bits&1023)
		want := math.Ldexp(1024+fraction, exponent-25)
		switch {
		case exponent == 0:
			want = math.Ldexp(fraction, -24)
		case exponent == 31 && fraction == 0:
			want = math.Inf(1)
		case exponent == 31:
			want = math.NaN()
		}
		if bits>>15 == 1 {
			want = -want // also a zero
		}
		got := math.Float32frombits(little.Uint32(ready[4*bits:]))
		areNumbers := !math.IsNaN(want) || !math.IsNaN(float64(got))
		if areNumbers && math.Float32bits(got) != math.Float32bits(float32(want)) {
			t.Fatalf("%#04x is %v, not %v", bits, got, want)
		}
	}
}

func TestSingleBitsBecomeZerosAndOnes(t *testing.T) {
	// Rows of 10 bits begin with a new byte.
	page := grey(10, make([]byte, 20)...).with(map[uint16]any{tagBits: uint16(1)})
	page.blocks = [][]byte{{0b10110000, 0b01111111, 0b00000001, 0b10000000}}
	picture := only(t, plain.file(page))
	is(t, "the samples", all(t, picture, 0), []byte{1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0})
	samples, err := box(picture, 0, [5]int64{0, 0, 0, 1, 7}, [5]int64{1, 1, 1, 1, 2})
	if err != nil {
		t.Fatal(err)
	}
	is(t, "samples of two bytes", samples, []byte{1, 1})
}

func TestPixelsOfThreeBitsMayBeginWithinAByte(t *testing.T) {
	page := grey(9, make([]byte, 9)...).with(map[uint16]any{tagBits: uint16(1), tagSamples: uint16(3)})
	page.blocks = [][]byte{bits(3, 0b100, 0b010, 0b001, 0b110, 0b011, 0b101, 0b111, 0b000, 0b110)}
	picture := only(t, plain.file(page))
	is(t, "the samples", all(t, picture, 0), []byte{
		1, 0, 0, 1, 0, 1, 1, 0, 1,
		0, 1, 0, 1, 1, 0, 1, 0, 1,
		0, 0, 1, 0, 1, 1, 1, 0, 0,
	})
	for x := range int64(9) {
		samples, err := box(picture, 0, [5]int64{0, 0, 0, 0, x}, [5]int64{1, 3, 1, 1, 1})
		if err != nil {
			t.Fatal(err)
		}
		whole := all(t, picture, 0)
		is(t, "a single pixel", samples, []byte{whole[x], whole[9+x], whole[18+x]})
	}
}

func TestSamplesOfAllSizesAreTurnedRound(t *testing.T) {
	stored := []byte{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}
	for size, want := range map[int][]byte{
		1: stored,
		2: {2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15},
		4: {4, 3, 2, 1, 8, 7, 6, 5, 12, 11, 10, 9, 16, 15, 14, 13},
		8: {8, 7, 6, 5, 4, 3, 2, 1, 16, 15, 14, 13, 12, 11, 10, 9},
	} {
		page := grey(1, make([]byte, 16/size)...).with(map[uint16]any{tagBits: uint16(8 * size)})
		page.blocks = [][]byte{stored}
		is(t, "the samples", all(t, only(t, forms["big-endian"].file(page)), 0), want)
	}
}

func TestSamplesOfAllSizesMayLieSideBySide(t *testing.T) {
	stored := []byte{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32}
	for size, want := range map[int][]byte{ // the first two samples of the first channel, and of the second one
		1: {1, 3, 2, 4},
		2: {1, 2, 5, 6, 3, 4, 7, 8},
		4: {1, 2, 3, 4, 9, 10, 11, 12, 5, 6, 7, 8, 13, 14, 15, 16},
		8: {1, 2, 3, 4, 5, 6, 7, 8, 17, 18, 19, 20, 21, 22, 23, 24, 9, 10, 11, 12, 13, 14, 15, 16, 25, 26, 27, 28, 29, 30, 31, 32},
	} {
		page := grey(2, 0, 0).with(map[uint16]any{tagBits: uint16(8 * size), tagSamples: uint16(2)})
		page.blocks = [][]byte{stored}
		is(t, "the samples", all(t, only(t, plain.file(page)), 0), want)
	}
}

func TestAPaletteGivesColours(t *testing.T) {
	// 0 is red, 1 is a dark green and 2 is grey. The largest number is 65535.
	colors := make([]uint16, 3*256)
	copy(colors, []uint16{0xffff, 0, 0x8012})
	copy(colors[256:], []uint16{0, 0x4012, 0x8012})
	copy(colors[512:], []uint16{0, 0, 0x8012})
	page := grey(3, 0, 1, 2).with(map[uint16]any{tagPhotometric: uint16(palette), tagColorMap: colors})
	want := []byte{255, 0, 128, 0, 64, 128, 0, 0, 128}
	picture := only(t, plain.file(page))
	is(t, "whether there are colours", picture.IsColor, true)
	is(t, "the colours", all(t, picture, 0), want)
	inRows := grey(1, 0, 1, 2).with(page.tags).with(map[uint16]any{tagWidth: uint32(1), tagHeight: uint32(3)})
	is(t, "the colours of three rows", all(t, only(t, plain.file(inRows)), 0), want)

	// Some programs only use the lower 8 bits.
	for i := range colors {
		colors[i] >>= 8
	}
	is(t, "the colours of a palette with 8 bits", all(t, only(t, plain.file(page)), 0), want)

	many := make([]uint16, 3<<16)
	many[258], many[1<<16+258], many[2<<16+258] = 0x1000, 0x2000, 0x3000
	large := grey(2, 0, 0).with(map[uint16]any{tagBits: uint16(16), tagPhotometric: uint16(palette), tagColorMap: many})
	large.blocks = [][]byte{{2, 1, 2, 1}}
	is(t, "the colours of numbers with 16 bits", all(t, only(t, plain.file(large)), 0), []byte{16, 16, 32, 32, 48, 48})

	page.blocks = [][]byte{nil}
	is(t, "the colour of a strip that was never written", all(t, only(t, plain.file(page)), 0), []byte{255, 255, 255, 0, 0, 0, 0, 0, 0})
}

func TestPalettesOfSeveralChannelsAreIgnored(t *testing.T) {
	colors := slices.Repeat([]uint16{0x1000}, 3*256)
	page := func(sample byte) sheet {
		return grey(1, sample).with(map[uint16]any{tagPhotometric: uint16(palette), tagColorMap: colors})
	}
	picture := only(t, plain.file(page(5).described("ImageJ=1.53t\nimages=2\nchannels=2\n"), page(6)))
	is(t, "the size", picture.Size, [5]int64{1, 2, 1, 1, 1})
	is(t, "the kind of number", picture.Number, samples.Uint8)
	is(t, "the samples", all(t, picture, 0), []byte{5, 6})
	is(t, "the notes", picture.Notes, []string{"photometric:palette-ignored"})

	large := page(0).with(map[uint16]any{tagBits: uint16(16), tagColorMap: make([]uint16, 3<<16)})
	large.blocks = [][]byte{{2, 1}}
	picture = only(t, plain.file(large.described("ImageJ=1.53t\nimages=2\nchannels=2\n"), large))
	is(t, "the samples with 16 bits", all(t, picture, 0), []byte{2, 1, 2, 1})
}

func TestColoursThatAreNotPackedBecomeRedGreenAndBlue(t *testing.T) {
	picture := only(t, plain.file(pixel(yCbCr, 76, 85, 255).with(usualYCbCr)))
	is(t, "whether there are colours", picture.IsColor, true)
	is(t, "the colours", all(t, picture, 0), []byte{254, 0, 0})
}
