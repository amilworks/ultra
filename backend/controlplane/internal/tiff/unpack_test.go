package tiff

import (
	"bytes"
	"compress/zlib"
	"context"
	"errors"
	"runtime"
	"testing"

	"github.com/klauspost/compress/zstd"
)

// packed makes a page with a single strip of packed samples.
func packed(width, height int, compression uint16, strip []byte, tags map[uint16]any) sheet {
	page := grey(width, make([]byte, width*height)...).with(map[uint16]any{tagCompression: compression})
	page.blocks = [][]byte{strip}
	return page.with(tags)
}

func deflated(raw []byte) []byte {
	var strip bytes.Buffer
	writer := zlib.NewWriter(&strip)
	_, _ = writer.Write(raw)
	_ = writer.Close()
	return strip.Bytes()
}

func zstandard(t *testing.T, raw []byte) []byte {
	encoder, err := zstd.NewWriter(nil)
	if err != nil {
		t.Fatal(err)
	}
	return encoder.EncodeAll(raw, nil)
}

// lzwExample are the codes of the example in the standard, 9 bits each: begin, 7, the 258th
// string, 8, 8 and 258 again, 6, 6, end. They stand for 7 7 7 8 8 7 7 6 6.
var lzwExample = bits(9, 256, 7, 258, 8, 8, 258, 6, 6, 257)

// bits writes numbers of some bits one behind the other, the highest bit first.
func bits(length int, numbers ...int) []byte {
	var written []byte
	count := 0
	for _, number := range numbers {
		for bit := length - 1; bit >= 0; bit-- {
			if count%8 == 0 {
				written = append(written, 0)
			}
			written[count/8] |= byte(number>>bit&1) << (7 - count%8)
			count++
		}
	}
	return written
}

func TestEachPackingIsUndone(t *testing.T) {
	want := []byte{7, 7, 7, 8, 8, 7, 7, 6, 6}
	for name, page := range map[string]sheet{
		"LZW":         packed(3, 3, lzwCompressed, lzwExample, nil),
		"Deflate":     packed(3, 3, deflateCompressed, deflated(want), nil),
		"old Deflate": packed(3, 3, oldDeflateCompressed, deflated(want), nil),
		// Three times 7, nothing, and then six bytes as they are.
		"PackBits":  packed(3, 3, packBitsCompressed, []byte{0xfe, 7, 0x80, 5, 8, 8, 7, 7, 6, 6}, nil),
		"Zstandard": packed(3, 3, zstdCompressed, zstandard(t, want), nil),
	} {
		is(t, name, all(t, only(t, plain.file(page)), 0), want)
	}
}

func TestABlockThatCannotBeUnpackedIsDamaged(t *testing.T) {
	samples := bytes.Repeat([]byte{1, 2, 3, 4, 5}, 20)
	checksum := deflated(samples)
	checksum[len(checksum)-1] ^= 1
	for name, page := range map[string]sheet{
		"half of LZW":      packed(3, 3, lzwCompressed, lzwExample[:5], nil),
		"a byte of LZW":    packed(3, 3, lzwCompressed, []byte{0}, nil),
		"half of Deflate":  packed(10, 10, deflateCompressed, deflated(samples)[:10], nil),
		"a wrong checksum": packed(10, 10, deflateCompressed, checksum, nil),
		"a wrong checksum of a tile that reaches over the edge": packed(3, 3, deflateCompressed, checksum,
			map[uint16]any{tagTileWidth: uint32(10), tagTileHeight: uint32(10)}),
		"no Deflate":                packed(10, 10, deflateCompressed, samples, nil),
		"half of PackBits":          packed(3, 3, packBitsCompressed, []byte{0xfe, 7, 5, 8, 8}, nil),
		"PackBits with too little":  packed(3, 3, packBitsCompressed, []byte{0xfe, 7}, nil),
		"half of Zstandard":         packed(10, 10, zstdCompressed, zstandard(t, samples)[:10], nil),
		"Zstandard with too little": packed(10, 11, zstdCompressed, zstandard(t, samples), nil),
		"Zstandard with too much":   packed(1, 1, zstdCompressed, zstandard(t, make([]byte, 1<<20)), nil),
		"far too little":            packed(30_000, 10_000, deflateCompressed, deflated(nil), nil),
	} {
		picture := only(t, plain.file(page))
		if _, err := box(picture, 0, [5]int64{}, [5]int64{1, 1, 1, 1, 1}); !errors.Is(err, ErrDamaged) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestAStripThatUnpacksToAnotherSizeIsDamaged(t *testing.T) {
	// The strips have four rows of 10 samples, and the last one only two that belong to the page.
	rows := func(count, width int) []byte {
		samples := make([]byte, count*width)
		for i := range samples {
			samples[i] = byte(i/width + 1)
		}
		return samples
	}
	for name, pack := range map[string]struct {
		compression uint16
		pack        func(raw []byte) []byte
	}{
		"LZW": {lzwCompressed, func(raw []byte) []byte {
			codes := []int{256}
			for _, sample := range raw {
				codes = append(codes, int(sample))
			}
			return bits(9, append(codes, 257)...)
		}},
		"Deflate": {deflateCompressed, deflated},
		"PackBits": {packBitsCompressed, func(raw []byte) []byte {
			return append([]byte{byte(len(raw) - 1)}, raw...)
		}},
		"Zstandard": {zstdCompressed, func(raw []byte) []byte { return zstandard(t, raw) }},
	} {
		for _, test := range []struct{ width, first, last int }{
			{10, 4, 2}, {10, 4, 4}, // some programs fill the last strip up
			{9, 4, 2}, {11, 4, 2}, {10, 5, 2}, {10, 3, 2}, {10, 4, 3}, {10, 4, 5}, {10, 4, 1},
		} {
			page := packed(10, 6, pack.compression, nil, map[uint16]any{tagRowsPerStrip: uint32(4)})
			page.blocks = [][]byte{pack.pack(rows(test.first, test.width)), pack.pack(rows(test.last, test.width))}
			picture := only(t, plain.file(page))
			samples, err := box(picture, 0, [5]int64{}, picture.Size)
			if test.width == 10 && test.first == 4 && (test.last == 2 || test.last == 4) {
				is(t, name+": the error", err, nil)
				is(t, name+": the samples", samples, append(rows(4, 10), rows(2, 10)...))
			} else if !errors.Is(err, ErrDamaged) {
				t.Errorf("%s with %d and %d rows of %d samples: %v", name, test.first, test.last, test.width, err)
			}
		}
	}
	// Data that is filled up to an even length may look like one more sample.
	picture := only(t, plain.file(packed(3, 1, packBitsCompressed, []byte{0xfe, 7, 0, 0}, nil)))
	is(t, "the samples of a strip with two more bytes", all(t, picture, 0), []byte{7, 7, 7})
	for _, last := range [][]byte{{0xff, 8, 0, 0}, {0xfd, 8, 0, 0}} { // of two rows, or of all four
		page := packed(1, 6, packBitsCompressed, nil, map[uint16]any{tagRowsPerStrip: uint32(4)})
		page.blocks = [][]byte{{0xfd, 7}, last}
		is(t, "the samples if that is the last strip", all(t, only(t, plain.file(page)), 0), []byte{7, 7, 7, 7, 8, 8})
	}
}

func TestAFileDoesNotHoldOnToWhatItHasUnpacked(t *testing.T) {
	samples := make([]byte, 1<<22)
	for i := range samples {
		samples[i] = byte(i * i >> 8)
	}
	picture := only(t, plain.file(packed(1<<11, 1<<11, zstdCompressed, zstandard(t, samples), nil)))
	before := inUse()
	for range 4 {
		all(t, picture, 0)
	}
	if more := inUse() - before; more > 1<<20 {
		t.Errorf("%d bytes more are in use", more)
	}
	runtime.KeepAlive(picture)
}

func TestTheOlderLZWIsRefused(t *testing.T) {
	older := []byte{0, 15, 2, 3} // It begins with the lowest bit of the first code, which is 256.
	page := packed(3, 3, lzwCompressed, older, nil)
	file := plain.file(page)
	if _, err := Open(context.Background(), bytes.NewReader(file), int64(len(file))); !errors.Is(err, ErrUnsupported) {
		t.Errorf("opened with %v", err)
	}
	// If the first strip was never written, or lies behind the end, nobody knows it before it is read.
	page.blocks = [][]byte{nil, older}
	page = page.with(map[uint16]any{tagRowsPerStrip: uint32(2)})
	behind := plain.file(packed(3, 3, lzwCompressed, older, nil))
	little.PutUint32(entryOf(t, behind, 0, tagStripOffsets)[8:], uint32(len(behind)))
	for name, test := range map[string]struct {
		file []byte
		want error
	}{"no first strip": {plain.file(page), ErrUnsupported}, "behind the end": {behind, ErrDamaged}} {
		picture := only(t, test.file)
		if _, err := box(picture, 0, [5]int64{}, picture.Size); !errors.Is(err, test.want) {
			t.Errorf("%s: %v", name, err)
		}
	}
}
