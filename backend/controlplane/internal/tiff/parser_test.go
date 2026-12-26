package tiff

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
)

func TestNumbersAreReadInEveryKind(t *testing.T) {
	raw := []byte{0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8}
	const none = -1                              // it does not fit, or is no whole number
	for kind, want := range map[uint16][2]int64{ // little-endian and big-endian
		1: {0xf1, 0xf1}, 2: {none, none}, 3: {0xf2f1, 0xf1f2}, 4: {0xf4f3f2f1, 0xf1f2f3f4}, 5: {none, none},
		6: {-0x0f, -0x0f}, 7: {0xf1, 0xf1}, 8: {-0x0d0f, -0x0e0e}, 9: {-0x0b0c0d0f, -0x0e0d0c0c},
		10: {none, none}, 11: {none, none}, 12: {none, none}, 13: {0xf4f3f2f1, 0xf1f2f3f4}, 16: {none, none},
		17: {-0x0708090a0b0c0d0f, -0x0e0d0c0b0a090808}, 18: {none, none},
	} {
		for i, order := range []binary.ByteOrder{binary.LittleEndian, binary.BigEndian} {
			number, err := wholeNumber(order, kind, raw)
			if want[i] == none {
				if !errors.Is(err, ErrDamaged) {
					t.Errorf("kind %d gives %d and %v", kind, number, err)
				}
			} else if number != want[i] || err != nil {
				t.Errorf("kind %d is %#x, not %#x, and %v", kind, number, want[i], err)
			}
		}
	}
	for _, kind := range []uint16{16, 17, 18} {
		number, err := wholeNumber(binary.BigEndian, kind, []byte{0x7f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff})
		if number != math.MaxInt64 || err != nil {
			t.Errorf("the largest number of kind %d is %d, and %v", kind, number, err)
		}
	}
}

func TestTheValuesOfATagLieSideBySide(t *testing.T) {
	for kind, size := range map[uint16]int{1: 1, 3: 2, 4: 4, 6: 1, 7: 1, 8: 2, 9: 4, 13: 4, 16: 8, 17: 8, 18: 8} {
		raw := make([]byte, 3*size)
		raw[size], raw[2*size] = 1, 2
		file := &File{order: binary.LittleEndian, size: int64(len(raw))}
		numbers, err := newParser(context.Background(), file, bytes.NewReader(raw)).numbers(entry{kind: kind, count: 3}, 1, 2)
		if err != nil {
			t.Fatal(err)
		}
		is(t, fmt.Sprint("the second and the third value of kind ", kind), numbers, []int64{1, 2})
	}
}

func TestAProductThatDoesNotFitIsNoticed(t *testing.T) {
	for _, test := range []struct {
		factors []int64
		want    int64
		fits    bool
	}{
		{nil, 1, true},
		{[]int64{3, 4, 5}, 60, true},
		{[]int64{3, 0, 5}, 0, true},
		{[]int64{math.MaxInt64 / 7, 7}, math.MaxInt64, true}, // it is a multiple of 7
		{[]int64{1 << 31, 1 << 31, 2}, 0, false},
		{[]int64{-3, -4}, 0, false},
	} {
		got, fits := product(test.factors...)
		if got != test.want || fits != test.fits {
			t.Errorf("%v: %d, %v", test.factors, got, fits)
		}
	}
}

func TestPagesSideBySideAreReadWithFewCalls(t *testing.T) {
	pages := make([]sheet, 1000)
	for i := range pages {
		pages[i] = grey(1, 7)
	}
	file := plain.file(pages...)
	source := &watched{ReaderAt: bytes.NewReader(file), end: int64(len(file))}
	if _, err := Open(context.Background(), source, int64(len(file))); err != nil {
		t.Fatal(err)
	}
	if most := len(file)/windowBytes + 5; source.calls > most+most/10 {
		t.Errorf("%d bytes were read with %d calls", len(file), source.calls)
	}
}

// failing is a disk that cannot be read once.
type failing struct {
	io.ReaderAt
	calls, bad int // how many there were, and which one fails
}

var errDisk = &os.PathError{Op: "read", Path: "file", Err: os.ErrClosed}

func (failing *failing) ReadAt(buffer []byte, at int64) (int, error) {
	failing.calls++
	if failing.calls == failing.bad {
		return 0, errDisk
	}
	return failing.ReaderAt.ReadAt(buffer, at)
}

// openAndRead does everything that can be done with a file.
func openAndRead(source io.ReaderAt, size int64) error {
	made, err := Open(context.Background(), source, size)
	if err != nil {
		return err
	}
	for _, picture := range made.Pictures {
		for level, shape := range picture.Levels {
			size := picture.Size
			size[3], size[4] = shape.Height, shape.Width
			if _, err := box(picture, level, [5]int64{}, size); err != nil {
				return err
			}
		}
	}
	if _, err = Image(context.Background(), source, size, 0); !errors.Is(err, ErrUnsupported) {
		return err
	}
	return nil // Go has no picture for channels that are no colours.
}

func TestEachErrorOfTheDiskIsPassedOn(t *testing.T) {
	three := func(tags map[uint16]any) sheet {
		page := grey(1, 0).with(map[uint16]any{
			tagSamples: uint16(3), tagBits: []uint16{8, 8, 8}, tagFormat: []uint16{1, 1, 1},
		}).with(tags)
		page.blocks = [][]byte{{1, 2, 3}}
		return page
	}
	apart := three(map[uint16]any{tagPlanar: uint16(2)})
	apart.blocks = [][]byte{{1}, {2}, {3}}
	inStrips := packed(1, 3, packBitsCompressed, nil, map[uint16]any{tagRowsPerStrip: uint32(1)})
	inStrips.blocks = [][]byte{{0, 1}, {0, 2}, {0, 3}}
	withLevels := flat(4, 4, 1)
	withLevels.children = []sheet{flat(2, 2, 2), packed(1, 1, lzwCompressed, packLZW([]byte{3}), nil)}
	followed := grey(1, 1).described("ImageJ=1.53t\nimages=3\nslices=3\nunit=um\n").with(map[uint16]any{
		tagXResolution: [2]uint32{1, 1}, tagYResolution: [2]uint32{1, 1}, tagStripBytes: uint32(1),
	})
	followed.blocks = [][]byte{{1, 2, 3}}
	stack := slices.Repeat([]sheet{grey(1, 1)}, 8)
	stack[0] = stack[0].described(unnamed(8)).with(tagsOfImageJ(part{"rang", [][]byte{make([]byte, 8*16)}}))
	stream := evenly(t, 16, 16, orange)
	frame := bytes.Index(stream, []byte{0xff, jpegFirstFrame})
	for name, pages := range map[string][]sheet{
		"strips":        {inStrips},
		"channels":      {apart},
		"levels":        {withLevels},
		"a palette":     {grey(1, 1).with(map[uint16]any{tagPhotometric: uint16(palette), tagColorMap: make([]uint16, 3*256)})},
		"other colours": {three(usualYCbCr)},
		"JPEG": {jpegPage(yCbCr, append([]byte{0xff, jpegStart}, stream[frame:]...)).
			with(map[uint16]any{tagJPEGTables: append(bytes.Clone(stream[:frame]), 0xff, jpegEnd)})},
		"OME-XML": {grey(1, 1).described(ome(`SizeX="1" SizeY="1" SizeT="1" SizeC="1" SizeZ="2" DimensionOrder="XYZCT"`,
			`<TiffData/>`+strings.Repeat("<Plane/>", longestTag/4))), grey(1, 2)},
		"OME-XML that begins with notes": {grey(1, 1).described(strings.Replace(
			ome(`SizeX="1" SizeY="1" SizeT="1" SizeC="1" SizeZ="1" DimensionOrder="XYZCT"`, `<TiffData/>`),
			"<Image", strings.Repeat("<Note/>", longestTag/4)+"<Image", 1))},
		"ImageJ":    {followed},
		"unnamed":   stack,
		"FluoView":  {grey(1, 1).with(map[uint16]any{tagFluoView: plain.fluoView(ofAPixel()...)})},
		"tifffile":  {grey(1, 1).described(`{"shape": [1, 1]}`), grey(1, 2).described(`{"shape": [1, 1]}`)},
		"any texts": {grey(1, 1).described("a text"), grey(1, 2).described("another one")},
		"copies":    {draw(40, 40, 1).page(), half(draw(40, 40, 1)).page()},
		"arrays":    {draw(40, 40, 1).page().asArray(), half(draw(40, 40, 1)).page().asArray()},
	} {
		file := form{order: binary.LittleEndian, gap: 2 * windowBytes}.file(pages...) // so that each part needs a call
		for bad := 1; ; bad++ {
			source := &failing{ReaderAt: bytes.NewReader(file), bad: bad}
			err := openAndRead(source, int64(len(file)))
			if source.calls < bad {
				if err != nil {
					t.Errorf("%s: %v", name, err)
				}
				if bad < 5 {
					t.Errorf("%s: there were only %d calls", name, source.calls)
				}
				break
			}
			var failure *os.PathError
			if !errors.Is(err, os.ErrClosed) || !errors.As(err, &failure) || failure != errDisk {
				t.Errorf("%s: after an error of call %d: %v", name, bad, err)
			}
		}
	}
}
