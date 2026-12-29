package tiff

import (
	"context"
	"errors"
	"math/rand/v2"
	"slices"
	"testing"
)

// inRows makes a page with one packed strip for each row, as many programs do. With several
// channels, each has rows of its own.
func inRows(width, height, channels int) (page sheet, samples []byte) {
	random := rand.New(rand.NewPCG(uint64(width), uint64(height)))
	samples = make([]byte, width*height*channels)
	for i := range samples {
		samples[i] = byte(random.UintN(20))
	}
	page = grey(width, make([]byte, width*height)...).with(map[uint16]any{
		tagRowsPerStrip: uint32(1), tagCompression: uint16(deflateCompressed),
		tagSamples: uint16(channels), tagPlanar: uint16(2),
		tagBits: slices.Repeat([]uint16{8}, channels),
	})
	page.blocks = nil
	for row := range slices.Chunk(samples, width) {
		page.blocks = append(page.blocks, deflated(row))
	}
	return page, samples
}

// rows reads whole rows of the first page and remembers what was unpacked for them.
func rows(t *testing.T, picture *Picture, kept *kept, channel, first, count int) []byte {
	t.Helper()
	into := make([]byte, int64(count)*picture.Size[4])
	box := [5]int64{1, 1, 1, int64(count), picture.Size[4]}
	err := picture.Read(context.Background(), 0, [5]int64{0, int64(channel), 0, int64(first), 0}, box, into, kept)
	if err != nil {
		t.Fatal(err)
	}
	return into
}

func TestSmallStripsAreUnpackedTogether(t *testing.T) {
	const width, height = 100, 3000
	const together = minKept / width
	page, samples := inRows(width, height, 1)
	picture, kept := only(t, plain.file(page)), &kept{}
	place := func(group int64) BlockKey {
		for key := range kept.blocks {
			if key.index == group*together {
				return key
			}
		}
		t.Fatalf("group %d is not kept: %d are", group, len(kept.blocks))
		return BlockKey{}
	}

	// A row in the middle brings its group, and no other row of the group brings anything.
	is(t, "a row", rows(t, picture, kept, 0, 1500, 1), samples[1500*width:1501*width])
	is(t, "the number of groups", kept.made, 1)
	is(t, "the bytes of a group", len(kept.blocks[place(2)]), together*width)
	for _, row := range []int{2 * together, 3*together - 1} {
		is(t, "a row", rows(t, picture, kept, 0, row, 1), samples[row*width:(row+1)*width])
	}
	is(t, "the number of groups", kept.made, 1)

	// The last group is shorter.
	is(t, "all rows", rows(t, picture, kept, 0, 0, height), samples)
	is(t, "the number of groups", kept.made, 5)
	is(t, "the bytes of the last group", len(kept.blocks[place(4)]), (height-4*together)*width)
	is(t, "what is best read at once", picture.Levels, []Level{{
		Width: width, Height: height,
		BlockWidth: width, BlockHeight: together, BlockBytes: together * width, IsPacked: true,
	}})

	page, _ = inRows(10, 40, 1)
	is(t, "the whole of a small page", only(t, plain.file(page)).Levels,
		[]Level{{Width: 10, Height: 40, BlockWidth: 10, BlockHeight: 40, BlockBytes: 400, IsPacked: true}})
	page, _ = inRows(10, 40, 3)
	is(t, "one of its channels", only(t, plain.file(page)).Levels[0].BlockBytes, int64(400))
}

func TestVeryShortStripsAreNotAllUnpackedTogether(t *testing.T) {
	page, samples := inRows(1, 5000, 1)
	picture, kept := only(t, plain.file(page)), &kept{}
	is(t, "all rows", rows(t, picture, kept, 0, 0, 5000), samples)
	is(t, "the number of groups", kept.made, 5000/maxRun+1)
}

func TestLongStripsStayOnTheirOwn(t *testing.T) {
	page, samples := inRows(minKept/2+1, 6, 1)
	picture, kept := only(t, plain.file(page)), &kept{}
	is(t, "all rows", rows(t, picture, kept, 0, 0, 6), samples)
	is(t, "the number of strips", kept.made, 6)
}

func TestAStripThatWasNeverWrittenIsEmptyInItsGroup(t *testing.T) {
	const width, height = 10, 40
	page, samples := inRows(width, height, 1)
	for _, row := range []int{0, 17, 18, height - 1} {
		page.blocks[row] = nil
		clear(samples[row*width : (row+1)*width])
	}
	picture, kept := only(t, plain.file(page)), &kept{}
	is(t, "all rows", rows(t, picture, kept, 0, 0, height), samples)
	is(t, "the number of groups", kept.made, 1)

	// Where 0 is white, nothing is white too.
	page = page.with(map[uint16]any{tagPhotometric: uint16(whiteIsZero)})
	is(t, "all rows of a negative", rows(t, only(t, plain.file(page)), kept, 0, 0, height), samples)
}

func TestEveryChannelHasGroupsOfItsOwn(t *testing.T) {
	const width, height = 100, 1000
	page, samples := inRows(width, height, 3)
	picture, kept := only(t, plain.file(page)), &kept{}
	is(t, "the number of channels", picture.Size[1], int64(3))
	is(t, "the last row of a channel", rows(t, picture, kept, 1, height-1, 1),
		samples[(2*height-1)*width:2*height*width])
	is(t, "the number of groups", kept.made, 1)
	is(t, "the rows of the last channel", rows(t, picture, kept, 2, 0, height), samples[2*height*width:])
	is(t, "the number of groups", kept.made, 3)
}

func TestADamagedStripSpoilsItsGroupAndNoOther(t *testing.T) {
	const width, height = 100, 3000
	page, samples := inRows(width, height, 1)
	page.blocks[1400] = []byte("this is not a packed row")
	picture, kept := only(t, plain.file(page)), &kept{}
	is(t, "a row of another group", rows(t, picture, kept, 0, 10, 1), samples[10*width:11*width])
	into, one := make([]byte, width), [5]int64{1, 1, 1, 1, width}
	if err := picture.Read(context.Background(), 0, [5]int64{0, 0, 0, 1400, 0}, one, into, kept); !errors.Is(err, ErrDamaged) {
		t.Errorf("a damaged row: %v", err)
	}
}

func TestAnyBoxOfSmallStripsIsPartOfTheWhole(t *testing.T) {
	const width, height = 211, 1723
	page, samples := inRows(width, height, 1)
	picture, kept := only(t, plain.file(page)), &kept{}
	random := rand.New(rand.NewPCG(1, 2))
	for range 300 {
		y, x := random.IntN(height), random.IntN(width)
		high, wide := 1+random.IntN(height-y), 1+random.IntN(width-x)
		into := make([]byte, high*wide)
		first, size := [5]int64{3: int64(y), 4: int64(x)}, [5]int64{1, 1, 1, int64(high), int64(wide)}
		if err := picture.Read(context.Background(), 0, first, size, into, kept); err != nil {
			t.Fatal(err)
		}
		for row := range high {
			start := (y+row)*width + x
			is(t, "a row of a box", into[row*wide:(row+1)*wide], samples[start:start+wide])
		}
	}
	// 300 boxes of all sizes, and each group was unpacked once.
	is(t, "the number of groups", kept.made, 6)
}
