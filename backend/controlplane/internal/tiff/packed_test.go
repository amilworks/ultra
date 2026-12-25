package tiff

import (
	"bytes"
	"context"
	"errors"
	"testing"
)

func TestOnlyTheBlocksOfABoxAreUnpacked(t *testing.T) {
	// 4 x 4 tiles of 2 x 2 samples, each with its number.
	page := grey(8, make([]byte, 64)...).with(map[uint16]any{
		tagTileWidth: uint32(2), tagTileHeight: uint32(2), tagCompression: uint16(packBitsCompressed),
	})
	page.blocks = make([][]byte, 16)
	for i := range page.blocks {
		page.blocks[i] = []byte{0xfd, byte(i)} // four times
	}
	picture, kept := only(t, plain.file(page)), &kept{}
	into := make([]byte, 4)
	for range 2 {
		if err := picture.Read(context.Background(), 0, [5]int64{0, 0, 0, 3, 3}, [5]int64{1, 1, 1, 2, 2}, into, kept); err != nil {
			t.Fatal(err)
		}
		is(t, "the samples", into, []byte{5, 6, 9, 10})
		is(t, "the number of unpacked tiles", kept.made, 4)
	}
}

func TestPackedStripsThatLieCloseTogetherAreReadAtOnce(t *testing.T) {
	for name, test := range map[string]struct {
		length, gap int // of the strips, of which there are eight
		calls       int
	}{
		"side by side":                       {100, 0, 1},
		"with small gaps":                    {100, maxGap, 1},
		"with large gaps":                    {100, maxGap + 1, 8},
		"that are as much as can be at once": {maxRead / 4, 0, 2},
		"that are a bit more":                {maxRead/4 + 1, 0, 3},
	} {
		page := packed(100, 8, packBitsCompressed, nil, map[uint16]any{tagRowsPerStrip: uint32(1)})
		page.blocks = make([][]byte, 8)
		for y := range page.blocks {
			// What comes behind the row stands for nothing.
			page.blocks[y] = append([]byte{0x9d, byte(y)}, bytes.Repeat([]byte{0x80}, test.length-2)...)
		}
		form := plain
		form.gap = test.gap
		into, source := watch(t, form, page, [5]int64{}, [5]int64{1, 1, 1, 8, 100}, &kept{})
		for i, sample := range into {
			if sample != byte(i/100) {
				t.Fatalf("%s: a sample of row %d is %d", name, i/100, sample)
			}
		}
		if source.calls != test.calls || source.largest > maxRead {
			t.Errorf("strips %s were read with %d calls, the largest for %d bytes", name, source.calls, source.largest)
		}
	}
}

func TestStripsInAnotherOrderAreReadOneByOne(t *testing.T) {
	page := packed(1, 3, packBitsCompressed, nil, map[uint16]any{tagRowsPerStrip: uint32(1)})
	page.blocks = [][]byte{{0, 3}, {0, 2}, {0, 1}}
	file := plain.file(page)
	table := file[little.Uint32(entryOf(t, file, 0, tagStripOffsets)[8:]):]
	first, last := little.Uint32(table), little.Uint32(table[8:])
	little.PutUint32(table, last)
	little.PutUint32(table[8:], first)
	is(t, "the samples", all(t, only(t, file), 0), []byte{1, 2, 3})
}

func TestNoMoreIsReadThanAPackedStripCanNeed(t *testing.T) {
	// PackBits can make samples a bit longer. The file claims far more.
	const rows = maxRead / 128
	row := append([]byte{127}, bytes.Repeat([]byte{7}, 128)...)
	strip := append(bytes.Repeat(row, rows), bytes.Repeat([]byte{0x80}, 5*maxRead)...)
	page := packed(128, rows, packBitsCompressed, strip, nil)
	into, source := watch(t, plain, page, [5]int64{}, [5]int64{1, 1, 1, rows, 128}, &kept{})
	is(t, "whether all samples are right", bytes.Equal(into, bytes.Repeat([]byte{7}, maxRead)), true)
	if source.largest > 3*maxRead {
		t.Errorf("%d bytes were read at once", source.largest)
	}
}

// full is a store that takes nothing.
type full struct{}

var errFull = errors.New("full")

func (full) Get(context.Context, BlockKey, int64, func(context.Context) ([]byte, error)) ([]byte, error) {
	return nil, errFull
}

// wrong is a store that has mixed something up.
type wrong struct{}

func (wrong) Get(context.Context, BlockKey, int64, func(context.Context) ([]byte, error)) ([]byte, error) {
	return []byte{1}, nil
}

func TestErrorsOfTheKeptBlocksArePassedOn(t *testing.T) {
	picture := only(t, plain.file(packed(2, 1, packBitsCompressed, []byte{0xff, 7}, nil)))
	into := make([]byte, 2)
	if err := picture.Read(context.Background(), 0, [5]int64{}, picture.Size, into, full{}); err != errFull {
		t.Errorf("if there is no room: %v", err)
	}
	if err := picture.Read(context.Background(), 0, [5]int64{}, picture.Size, into, wrong{}); err == nil {
		t.Error("a block of another size is taken")
	}
}

func TestBlocksOfAllPagesAndChannelsHaveTheirOwnKeys(t *testing.T) {
	page := func(first, second byte) sheet {
		page := packed(1, 1, packBitsCompressed, nil, map[uint16]any{tagSamples: uint16(2), tagPlanar: uint16(2)})
		page.blocks = [][]byte{{0, first}, {0, second}}
		return page
	}
	picture, kept := only(t, plain.file(page(1, 2), page(3, 4))), &kept{}
	into := make([]byte, 4)
	if err := picture.Read(context.Background(), 0, [5]int64{}, picture.Size, into, kept); err != nil {
		t.Fatal(err)
	}
	is(t, "the samples", into, []byte{1, 3, 2, 4})
	is(t, "the number of blocks", len(kept.blocks), 4)
}
