package tiff

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"testing"
)

func TestTilesReachOverTheEdge(t *testing.T) {
	// 3 x 3 samples in tiles of 2 x 2. What lies behind the edge is 99.
	page := grey(3, make([]byte, 9)...).with(map[uint16]any{tagTileWidth: uint32(2), tagTileHeight: uint32(2)})
	page.blocks = [][]byte{{1, 2, 4, 5}, {3, 99, 6, 99}, {7, 8, 99, 99}, {9, 99, 99, 99}}
	is(t, "the samples", all(t, only(t, plain.file(page)), 0), []byte{1, 2, 3, 4, 5, 6, 7, 8, 9})
}

func TestTheLastStripIsShorter(t *testing.T) {
	page := grey(1, 1, 2, 3).with(map[uint16]any{tagRowsPerStrip: uint32(2)})
	page.blocks = [][]byte{{1, 2}, {3}}
	is(t, "the samples", all(t, only(t, plain.file(page)), 0), []byte{1, 2, 3})

	// Some programs pack rows that do not exist.
	page.tags[tagCompression] = uint16(packBitsCompressed)
	page.blocks = [][]byte{{1, 1, 2}, {1, 3, 99}}
	is(t, "the unpacked samples", all(t, only(t, plain.file(page)), 0), []byte{1, 2, 3})
}

func TestAStripMayBeLongerThanItsRows(t *testing.T) {
	page := grey(1, 1, 2, 3, 4).with(map[uint16]any{tagRowsPerStrip: uint32(2)})
	page.blocks = [][]byte{{1, 2, 99}, {3, 4, 99}}
	is(t, "the samples", all(t, only(t, plain.file(page)), 0), []byte{1, 2, 3, 4})
}

func TestChannelsCanLieApart(t *testing.T) {
	page := grey(1, 0, 0).with(map[uint16]any{tagSamples: uint16(2), tagPlanar: uint16(2), tagRowsPerStrip: uint32(1)})
	page.blocks = [][]byte{{1}, {2}, {11}, {12}}
	picture := only(t, plain.file(page))
	is(t, "the size", picture.Size, [5]int64{1, 2, 1, 2, 1})
	is(t, "the samples", all(t, picture, 0), []byte{1, 2, 11, 12})
	samples, err := box(picture, 0, [5]int64{0, 1, 0, 1, 0}, [5]int64{1, 1, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	is(t, "the last sample", samples, []byte{12})
}

func TestABlockThatWasNeverWrittenIsZero(t *testing.T) {
	for _, compression := range []uint16{uncompressed, lzwCompressed} {
		page := grey(2, 0, 0, 0, 0).with(map[uint16]any{tagRowsPerStrip: uint32(1), tagCompression: compression})
		page.blocks = [][]byte{nil, nil}
		is(t, "the samples", all(t, only(t, plain.file(page)), 0), []byte{0, 0, 0, 0})
	}
	page := grey(2, 0, 0, 0, 0).with(map[uint16]any{tagRowsPerStrip: uint32(1)})
	page.blocks = [][]byte{nil, {7, 8}}
	is(t, "the samples if one strip is there", all(t, only(t, plain.file(page)), 0), []byte{0, 0, 7, 8})
	// Some programs write only that a strip has a length, others only that it has a place.
	for _, tags := range []map[uint16]any{
		{tagStripOffsets: uint32(0), tagStripBytes: uint32(2)}, {tagStripOffsets: uint32(0), tagStripBytes: nil},
		{tagStripBytes: uint32(0), tagCompression: uint16(lzwCompressed)},
	} {
		is(t, fmt.Sprint("the samples with ", tags), all(t, only(t, plain.file(grey(2, 7, 8).with(tags))), 0), []byte{0, 0})
	}
}

func TestLengthsMayBeMissingIfNothingIsPacked(t *testing.T) {
	page := grey(1, 1, 2, 3).with(map[uint16]any{tagRowsPerStrip: uint32(2)})
	page.blocks = [][]byte{{1, 2}, {3}}
	for name, lengths := range map[string]any{"no lengths": nil, "lengths of 0": []uint32{0, 0}} {
		page := page.with(map[uint16]any{tagStripBytes: lengths})
		is(t, "the samples with "+name, all(t, only(t, plain.file(page)), 0), []byte{1, 2, 3})
	}

	file := plain.file(page.with(map[uint16]any{tagStripBytes: nil, tagCompression: uint16(lzwCompressed)}))
	if _, err := Open(context.Background(), bytes.NewReader(file), int64(len(file))); !errors.Is(err, ErrDamaged) {
		t.Errorf("packed strips without lengths: %v", err)
	}
}

func TestABlockThatIsNotInTheFileIsDamaged(t *testing.T) {
	for name, tags := range map[string]map[uint16]any{
		"behind the end":              {tagStripOffsets: uint32(1 << 30)},
		"across the end":              {tagStripOffsets: uint32(150)},
		"before the beginning":        {tagStripOffsets: int32(-8)},
		"shorter than its samples":    {tagStripBytes: uint32(99)},
		"packed, and behind the end":  {tagStripOffsets: uint32(1 << 30), tagCompression: uint16(lzwCompressed)},
		"packed, and longer than all": {tagStripBytes: uint32(1 << 30), tagCompression: uint16(lzwCompressed)},
		"that of the second channel": {tagSamples: uint16(2), tagPlanar: uint16(2),
			tagStripOffsets: []uint32{8, 1 << 30}, tagStripBytes: []uint32{100, 100}},
	} {
		picture := only(t, plain.file(flat(10, 10, 1).with(tags)))
		if _, err := box(picture, 0, [5]int64{}, picture.Size); !errors.Is(err, ErrDamaged) {
			t.Errorf("%s: %v", name, err)
		}
	}
}
