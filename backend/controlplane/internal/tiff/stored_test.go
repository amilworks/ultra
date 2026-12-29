package tiff

import (
	"bytes"
	"context"
	"encoding/binary"
	"io"
	"testing"
)

// watched counts what is read of the first part of a file.
type watched struct {
	io.ReaderAt
	end                   int64 // of this part
	calls, bytes, largest int
}

func (watched *watched) ReadAt(buffer []byte, at int64) (int, error) {
	if at < watched.end {
		watched.calls++
		watched.bytes += len(buffer)
		watched.largest = max(watched.largest, len(buffer))
	}
	return watched.ReaderAt.ReadAt(buffer, at)
}

// watch writes a page and reads a box of it. It counts what is read of its strips or tiles, which
// lie at the beginning of the file.
func watch(t *testing.T, form form, page sheet, first, size [5]int64, blocks Blocks) ([]byte, *watched) {
	t.Helper()
	file := form.file(page)
	source := &watched{ReaderAt: bytes.NewReader(file), end: 8}
	for _, block := range page.blocks {
		source.end += int64(form.gap + len(block))
	}
	picture := only(t, file).From(source)
	into := make([]byte, size[0]*size[1]*size[2]*size[3]*size[4]*picture.Number.Bytes())
	if err := picture.Read(context.Background(), 0, first, size, into, blocks); err != nil {
		t.Fatal(err)
	}
	return into, source
}

func TestOnlyTheRowsOfABoxAreRead(t *testing.T) {
	for width, want := range map[int]watched{
		1000:        {calls: 1, bytes: 9*1000 + 10}, // the rest of short rows is read with them
		10 + maxGap: {calls: 1, bytes: 9*(10+maxGap) + 10},
		11 + maxGap: {calls: 10, bytes: 10 * 10},
	} {
		samples := make([]byte, width*20)
		for i := range samples {
			samples[i] = byte(i % 251)
		}
		into, source := watch(t, plain, grey(width, samples...), [5]int64{0, 0, 0, 5, 704}, [5]int64{1, 1, 1, 10, 10}, nil)
		for i, sample := range into {
			if want := byte(((5+i/10)*width + 704 + i%10) % 251); sample != want {
				t.Fatalf("sample %d is %d, not %d", i, sample, want)
			}
		}
		if source.calls != want.calls || source.bytes != want.bytes {
			t.Errorf("%d wide: %d bytes were read with %d calls", width, source.bytes, source.calls)
		}
	}
}

func TestFloatsOf16BitsAreReadInTheirOwnSize(t *testing.T) {
	// They take half as much room in the file as in the box.
	const width = maxGap // so that what lies between the parts of two rows is not read
	page := grey(width, make([]byte, 20*width)...).with(map[uint16]any{tagBits: uint16(16), tagFormat: uint16(3)})
	page.blocks = [][]byte{nil}
	for i := range 20 * width {
		page.blocks[0] = little.AppendUint16(page.blocks[0], uint16(i%1021)) // steps of 1/2^24
	}
	into, source := watch(t, plain, page, [5]int64{0, 0, 0, 5, 704}, [5]int64{1, 1, 1, 10, 10}, nil)
	var want []byte
	for i := range 100 {
		want = append(want, floats(float32(((5+i/10)*width+704+i%10)%1021)/(1<<24))...)
	}
	is(t, "the samples", into, want)
	is(t, "the number of calls", source.calls, 10)
	is(t, "the number of bytes that were read", source.bytes, 10*20)
}

func TestOnlyTheRowsOfATileAreRead(t *testing.T) {
	page := grey(32, make([]byte, 32*16)...).with(map[uint16]any{tagTileWidth: uint32(16), tagTileHeight: uint32(16)})
	page.blocks = [][]byte{make([]byte, 256), make([]byte, 256)}
	for i := range page.blocks[1] {
		page.blocks[1][i] = byte(i)
	}
	into, source := watch(t, plain, page, [5]int64{0, 0, 0, 3, 24}, [5]int64{1, 1, 1, 2, 4}, nil)
	is(t, "the samples", into, []byte{56, 57, 58, 59, 72, 73, 74, 75})
	is(t, "the number of bytes that were read", source.bytes, 16+4)
}

func TestAFewColumnsOfManyPlanesNeedLittleMemory(t *testing.T) {
	const planes, rows, width = 100, 256, 512
	pages := make([]sheet, planes)
	for z := range pages {
		pages[z] = grey(width, make([]byte, rows*width)...).with(map[uint16]any{tagBits: uint16(16)})
		pages[z].blocks = [][]byte{bytes.Repeat([]byte{byte(z), 1}, rows*width)}
	}
	picture := only(t, form{order: binary.BigEndian}.file(pages...))
	var got []byte
	used := allocated(func() {
		var err error
		if got, err = box(picture, 0, [5]int64{4: 77}, [5]int64{1, 1, planes, rows, 3}); err != nil {
			t.Fatal(err)
		}
	})
	for i := range planes * rows * 3 {
		if sample := little.Uint16(got[2*i:]); sample != uint16(i/(rows*3)<<8+1) {
			t.Fatalf("sample %d is %d", i, sample)
		}
	}
	if used > 2_000_000 { // These planes have 26 MB.
		t.Errorf("%d bytes were allocated", used)
	}
}

func TestStripsSideBySideAreReadAtOnce(t *testing.T) {
	const rows = 600
	page := grey(100, make([]byte, 100*rows)...).with(map[uint16]any{tagRowsPerStrip: uint32(1)})
	page.blocks = make([][]byte, rows)
	for y := range page.blocks {
		page.blocks[y] = bytes.Repeat([]byte{byte(y)}, 100)
	}
	kept := &kept{}
	into, source := watch(t, plain, page, [5]int64{0, 0, 0, 0, 25}, [5]int64{1, 1, 1, rows, 50}, kept)
	for i, sample := range into {
		if sample != byte(i/50) {
			t.Fatalf("a sample of row %d is %d", i/50, sample)
		}
	}
	is(t, "the number of calls", source.calls, 1)
	is(t, "the number of strips that are kept", kept.made, 0)
}

func TestALargeStripIsReadInParts(t *testing.T) {
	const width, rows = 1000, 2500
	samples := make([]byte, width*rows)
	for i := range samples {
		samples[i] = byte(i / width)
	}
	into, source := watch(t, plain, grey(width, samples...), [5]int64{}, [5]int64{1, 1, 1, rows, width}, nil)
	is(t, "whether all samples are right", bytes.Equal(into, samples), true)
	if source.calls != 3 || source.largest > maxRead {
		t.Errorf("there were %d calls, the largest for %d bytes", source.calls, source.largest)
	}
}
