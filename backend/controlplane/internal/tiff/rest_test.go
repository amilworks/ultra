package tiff

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"
)

func TestASliceComesFromItsOwnPage(t *testing.T) {
	picture := only(t, plain.file(flat(3, 2, 5), flat(3, 2, 9), flat(3, 2, 7)))
	is(t, "the size", picture.Size, [5]int64{1, 1, 3, 2, 3})
	is(t, "the slices", firsts(t, picture), []byte{5, 9, 7})
	is(t, "the notes", len(picture.Notes), 0)
}

func TestPagesOfOtherKindsArePicturesOfTheirOwn(t *testing.T) {
	signed := flat(4, 4, 3).with(map[uint16]any{tagFormat: uint16(2)})
	negative := flat(4, 4, 5).with(map[uint16]any{tagPhotometric: uint16(whiteIsZero)})
	pictures := opened(t, plain.file(flat(4, 4, 1), flat(5, 4, 2), signed, flat(4, 4, 4), negative)).Pictures
	is(t, "the number of pictures", len(pictures), 4)
	is(t, "the slices of the first", firsts(t, pictures[0]), []byte{1, 4})
	is(t, "the slices of the second", firsts(t, pictures[1]), []byte{2})
	is(t, "the slices of the third", firsts(t, pictures[2]), []byte{3})
	is(t, "the slices of the fourth", firsts(t, pictures[3]), []byte{5})
}

// sizes returns the width and height of each level, and the first sample.
func sizes(t *testing.T, picture *Picture) [][3]int64 {
	t.Helper()
	var sizes [][3]int64
	for i, level := range picture.Levels {
		sizes = append(sizes, [3]int64{level.Width, level.Height, int64(all(t, picture, i)[0])})
	}
	return sizes
}

// slide writes pages in tiles. Only there a page without a mark may be a level.
func slide(pages ...sheet) []byte {
	for i := range pages {
		pages[i] = pages[i].inTile()
	}
	return plain.file(pages...)
}

func TestPagesThatGetSmallerByAWholeFactorAreLevels(t *testing.T) {
	file := slide(flat(96, 50, 1), flat(48, 25, 2), flat(16, 9, 3), flat(4, 2, 4))
	is(t, "the levels", sizes(t, only(t, file)), [][3]int64{{96, 50, 1}, {48, 25, 2}, {16, 9, 3}, {4, 2, 4}})
	// The shorter side says little about the factor.
	is(t, "the levels of a narrow picture", sizes(t, only(t, slide(flat(3, 100, 1), flat(1, 25, 2)))),
		[][3]int64{{3, 100, 1}, {1, 25, 2}})
	is(t, "the levels of a single column", sizes(t, only(t, slide(flat(1, 8, 1), flat(1, 4, 2)))),
		[][3]int64{{1, 8, 1}, {1, 4, 2}})
	is(t, "the levels of a single row", sizes(t, only(t, slide(flat(8, 1, 1), flat(4, 1, 2)))),
		[][3]int64{{8, 1, 1}, {4, 1, 2}})
	pictures := opened(t, slide(flat(8, 8, 1), flat(5, 4, 9), flat(4, 4, 2))).Pictures
	is(t, "the number of pictures", len(pictures), 2)
	is(t, "the levels if there is another page between them", sizes(t, pictures[0]), [][3]int64{{8, 8, 1}, {4, 4, 2}})
}

func TestAPictureOfHalfTheSizeStaysAPicture(t *testing.T) {
	large, small := flat(8, 8, 1), flat(4, 4, 2)
	for name, file := range map[string][]byte{
		"in strips":                 plain.file(large, small),
		"the larger one in a tile":  plain.file(large.inTile(), small),
		"the smaller one in a tile": plain.file(large, small.inTile()),
		"a page of several":         slide(large, small.with(map[uint16]any{tagSubfileType: uint32(2)})),
		"a page in the older way":   slide(large, small.with(map[uint16]any{tagOldSubfileType: uint16(3)})),
		"a page with a number":      slide(large, small.with(map[uint16]any{tagPageNumber: []uint16{1, 2}})),
	} {
		pictures := opened(t, file).Pictures
		if len(pictures) != 2 {
			t.Errorf("%s: there are %d pictures", name, len(pictures))
			continue
		}
		is(t, name+": the first", sizes(t, pictures[0]), [][3]int64{{8, 8, 1}})
		is(t, name+": the second", sizes(t, pictures[1]), [][3]int64{{4, 4, 2}})
	}
	whole := small.with(map[uint16]any{tagSubfileType: uint32(0)}) // which is what no mark means as well
	is(t, "the levels if nothing speaks against it", sizes(t, only(t, slide(large, whole))), [][3]int64{{8, 8, 1}, {4, 4, 2}})
}

func TestALevelIsWhatAWholeFactorMakesOfAPicture(t *testing.T) {
	// Rounded up and down in turns, 59 becomes 30, 15 and 8, and 56 becomes 28, 14 and 7.
	file := slide(flat(59, 56, 1), flat(30, 28, 2), flat(15, 14, 3), flat(8, 7, 4))
	is(t, "the levels", sizes(t, only(t, file)), [][3]int64{{59, 56, 1}, {30, 28, 2}, {15, 14, 3}, {8, 7, 4}})

	isRounded := func(fine, coarse, factor int64) bool { return coarse == fine/factor || coarse == ceil(fine, factor) }
	const largest = 20
	for i := range largest * largest * largest * largest {
		width, height := int64(i%largest+1), int64(i/largest%largest+1)
		coarser := shape{width: int64(i/largest/largest%largest + 1), height: int64(i/largest/largest/largest + 1)}
		for _, most := range []int64{4, 2 * largest} {
			want := false
			for factor := int64(2); factor <= most; factor++ {
				want = want || (isRounded(width, coarser.width, factor) && isRounded(height, coarser.height, factor))
			}
			if got := isCoarser(shape{width: width, height: height}, coarser, most); got != want {
				t.Fatalf("%d x %d as a level of %d x %d with factors up to %d: %v",
					coarser.width, coarser.height, width, height, most, got)
			}
		}
	}
	is(t, "whether pages of another kind are levels",
		isCoarser(shape{width: 4, height: 4}, shape{width: 2, height: 2, kind: kind{channels: 3}}, 4), false)
}

func TestOnlyPagesWithAMarkMayBeLevelsWithAnotherStep(t *testing.T) {
	for name, mark := range map[string]map[uint16]any{
		"the mark":       {tagSubfileType: uint32(1)},
		"the older mark": {tagOldSubfileType: uint16(2)},
	} {
		is(t, "a level of a fifth of the size with "+name,
			sizes(t, only(t, plain.file(flat(100, 50, 1), flat(20, 10, 2).with(mark)))),
			[][3]int64{{100, 50, 1}, {20, 10, 2}})
	}
	for name, page := range map[string]sheet{
		"a fifth of the size":                flat(20, 10, 2),
		"another factor along x":             flat(40, 17, 2),
		"another factor along y":             flat(50, 10, 2),
		"no whole factor":                    flat(66, 33, 2),
		"a mark, and another factor along y": flat(50, 10, 2).reduced(),
		"a mark, and no whole factor":        flat(66, 33, 2).reduced(),
	} {
		if pictures := opened(t, slide(flat(100, 50, 1), page)).Pictures; len(pictures) != 2 {
			t.Errorf("%s: there are %d pictures", name, len(pictures))
		}
	}
	pictures := opened(t, slide(flat(8, 8, 1), flat(4, 4, 2), flat(4, 4, 3).reduced())).Pictures
	is(t, "the number of pictures if one level is there twice", len(pictures), 2)
	is(t, "the levels of the first", sizes(t, pictures[0]), [][3]int64{{8, 8, 1}, {4, 4, 2}})
}

func TestEachSliceHasItsOwnLevel(t *testing.T) {
	want := [][3]int64{{8, 8, 1}, {4, 4, 11}}
	for name, file := range map[string][]byte{
		"beside its slice": slide(flat(8, 8, 1), flat(4, 4, 11), flat(8, 8, 2), flat(4, 4, 12)),
		"behind all slices": plain.file(
			flat(8, 8, 1), flat(8, 8, 2), flat(4, 4, 11).reduced(), flat(4, 4, 12).reduced()),
	} {
		picture := only(t, file)
		is(t, name+": the levels", sizes(t, picture), want)
		samples, err := box(picture, 1, [5]int64{0, 0, 1, 3, 3}, [5]int64{1, 1, 1, 1, 1})
		if err != nil {
			t.Fatal(err)
		}
		is(t, name+": the second slice at the coarser level", samples, []byte{12})
	}
	for name, file := range map[string][]byte{
		"without a mark they can as well be two stacks": slide(flat(8, 8, 1), flat(8, 8, 2), flat(4, 4, 11), flat(4, 4, 12)),
		"a slice has none":               plain.file(flat(8, 8, 1), flat(8, 8, 2), flat(4, 4, 11).reduced()),
		"a level comes before its slice": plain.file(flat(8, 8, 1), flat(4, 4, 11).reduced(), flat(4, 4, 12).reduced(), flat(8, 8, 2)),
	} {
		is(t, name+": the number of pictures", len(opened(t, file).Pictures), 2)
	}
}

func TestLevelsBelongToThePagesAndNotToTheirPlaceInADescription(t *testing.T) {
	description := ome(`SizeX="8" SizeY="8" SizeT="1" SizeC="1" SizeZ="2" DimensionOrder="XYZCT"`,
		`<TiffData IFD="1" FirstZ="0" PlaneCount="1"/><TiffData IFD="0" FirstZ="1" PlaneCount="1"/>`)
	picture := only(t, plain.file(flat(8, 8, 1).described(description), flat(8, 8, 2),
		flat(4, 4, 11).reduced(), flat(4, 4, 12).reduced()))
	is(t, "the slices", firsts(t, picture), []byte{2, 1})
	is(t, "the levels", sizes(t, picture), [][3]int64{{8, 8, 2}, {4, 4, 12}})
}

func TestLevelsLieInDirectoriesBelowThePages(t *testing.T) {
	page := func(sample byte, children ...sheet) sheet {
		page := flat(8, 4, sample)
		page.children = children
		return page
	}
	picture := only(t, plain.file(
		page(1, flat(4, 2, 11), flat(2, 1, 21)), page(2, flat(4, 2, 12), flat(2, 1, 22))))
	is(t, "the levels", sizes(t, picture), [][3]int64{{8, 4, 1}, {4, 2, 11}, {2, 1, 21}})
	is(t, "all of the coarsest level", all(t, picture, 2), []byte{21, 21, 22, 22})
	is(t, "the levels if one is there twice",
		sizes(t, only(t, plain.file(page(1, flat(4, 2, 11), flat(4, 2, 12), flat(2, 1, 21))))),
		[][3]int64{{8, 4, 1}, {4, 2, 11}, {2, 1, 21}})

	unread := map[uint16]any{tagCompression: uint16(6)}
	for name, file := range map[string][]byte{
		"a slice has none":          plain.file(page(1, flat(4, 2, 11)), page(2)),
		"it is of another kind":     plain.file(page(1, flat(4, 2, 11).with(map[uint16]any{tagFormat: uint16(2)}))),
		"it is as large":            plain.file(page(1, flat(8, 4, 11))),
		"it cannot be read":         plain.file(page(1, flat(4, 2, 11).with(unread))),
		"its place is not in there": plain.file(flat(8, 4, 1).with(map[uint16]any{tagChildren: uint32(1 << 30)})),
		"its place is below 0":      plain.file(flat(8, 4, 1).with(map[uint16]any{tagChildren: int32(-8)})),
	} {
		is(t, name+": the number of levels", len(only(t, file).Levels), 1)
	}

	// Only the levels of the first slice are looked at when a file is opened.
	for name, test := range map[string]struct {
		level sheet
		want  error
	}{
		"is smaller":     {flat(4, 1, 12), ErrDamaged},
		"cannot be read": {flat(4, 2, 12).with(unread), ErrUnsupported},
		"is a mask":      {flat(4, 2, 12).with(map[uint16]any{tagSubfileType: uint32(4)}), ErrDamaged},
	} {
		picture = only(t, plain.file(page(1, flat(4, 2, 11)), page(2, test.level)))
		if _, err := box(picture, 1, [5]int64{0, 0, 1, 0, 0}, [5]int64{1, 1, 1, 1, 1}); !errors.Is(err, test.want) {
			t.Errorf("a level that %s, unlike that of the other slice: %v", name, err)
		}
	}
}

func TestFarTooManyPicturesAreRefused(t *testing.T) {
	many := func(count int, tags func(i int) map[uint16]any) []byte {
		page := grey(1, 0)
		page.blocks = [][]byte{nil}
		pages := make([]sheet, count)
		for i := range pages {
			pages[i] = page.with(tags(i))
		}
		return plain.file(pages...)
	}
	for word, file := range map[string][]byte{
		// Each of them is stored in strips of another height.
		"kinds of pages": many(maxPictures+1, func(i int) map[uint16]any {
			return map[uint16]any{tagHeight: uint32(2 * maxPictures), tagRowsPerStrip: uint32(i + 1)}
		}),
		// Two of a size are not alike if one of them has a mark.
		"pictures": many(maxPictures+2, func(i int) map[uint16]any {
			return map[uint16]any{tagWidth: uint32(i/2 + 1), tagSubfileType: uint32(i % 2)}
		}),
	} {
		_, err := Open(context.Background(), bytes.NewReader(file), int64(len(file)))
		if !errors.Is(err, ErrUnsupported) || !strings.HasSuffix(err.Error(), "10000 "+word) {
			t.Errorf("%s: %v", word, err)
		}
	}
	// The mark of the first page counts for nothing, and so not as a kind of its own either.
	kinds := many(maxPictures, func(i int) map[uint16]any {
		if i == 0 {
			return map[uint16]any{tagSubfileType: uint32(4)}
		}
		return map[uint16]any{tagWidth: uint32(i + 1)}
	})
	if _, err := Open(context.Background(), bytes.NewReader(kinds), int64(len(kinds))); err != nil {
		t.Errorf("as many kinds as may be: %v", err)
	}
	// If each page is an array, the pictures are counted while they are put together. So most of
	// the pages are read only once.
	arrays := many(3*maxPictures, func(int) map[uint16]any {
		return map[uint16]any{tagDescription: `{"shape": [1, 1]}`}
	})
	source := &watched{ReaderAt: bytes.NewReader(arrays), end: int64(len(arrays))}
	_, err := Open(context.Background(), source, source.end)
	if !errors.Is(err, ErrUnsupported) || !strings.HasSuffix(err.Error(), "10000 pictures") {
		t.Errorf("arrays: %v", err)
	}
	if source.bytes > 2*len(arrays) {
		t.Errorf("%d bytes were read of a file with %d", source.bytes, len(arrays))
	}
}

func TestAStackThatIsTooLargeToCountIsRefused(t *testing.T) {
	page := grey(1, 0).with(map[uint16]any{tagWidth: uint32(1 << 28), tagHeight: uint32(1 << 28)})
	page.blocks = [][]byte{nil}
	pages := make([]sheet, 1<<8) // together 2^64 samples
	for i := range pages {
		pages[i] = page
	}
	file := plain.file(pages...)
	if _, err := Open(context.Background(), bytes.NewReader(file), int64(len(file))); !errors.Is(err, ErrUnsupported) {
		t.Error(err)
	}
	is(t, "the size of a stack that is not", only(t, plain.file(pages[:1<<6]...)).Size, [5]int64{1, 1, 1 << 6, 1 << 28, 1 << 28})
}

func TestAPageThatCannotBeReadIsLeftOut(t *testing.T) {
	strange := flat(8, 4, 1).with(map[uint16]any{tagBits: uint16(12)})
	flatter, narrower := flat(8, 4, 2).with(map[uint16]any{tagHeight: nil}), flat(8, 4, 3).with(map[uint16]any{tagWidth: nil})
	pictures := opened(t, plain.file(flat(8, 4, 1), strange, flatter, narrower, flat(7, 5, 4))).Pictures
	is(t, "the number of pictures", len(pictures), 2)
	is(t, "the size", pictures[0].Size, [5]int64{1, 1, 1, 4, 8})
	is(t, "the notes", pictures[0].Notes, []string{"pages:ignored"})
	is(t, "the size of the picture behind them", pictures[1].Size, [5]int64{1, 1, 1, 5, 7})

	file := plain.file(strange, flat(8, 4, 1))
	if _, err := Open(context.Background(), bytes.NewReader(file), int64(len(file))); !errors.Is(err, ErrUnsupported) {
		t.Errorf("if it is the first page: %v", err)
	}
}

func TestALevelThatCannotBeReadIsLeftOut(t *testing.T) {
	unread := map[uint16]any{tagCompression: uint16(50001)}
	withLevelsBelow := func(first sheet) []sheet {
		page := flat(8, 8, 1)
		page.children = []sheet{first, flat(2, 2, 3)}
		return []sheet{page}
	}
	for name, test := range map[string]struct {
		pages  []sheet
		levels [][3]int64
	}{
		"a page of its own": {
			[]sheet{flat(8, 8, 1), flat(4, 4, 2).reduced().with(unread), flat(2, 2, 3).reduced()},
			[][3]int64{{8, 8, 1}, {2, 2, 3}},
		},
		"a directory below one": {withLevelsBelow(flat(4, 4, 2).with(unread)), [][3]int64{{8, 8, 1}, {2, 2, 3}}},
		"a directory of which only the samples say so": {
			withLevelsBelow(packed(4, 4, lzwCompressed, []byte{0, 15, 2, 3}, nil)), // of before 1992
			[][3]int64{{8, 8, 1}, {2, 2, 3}},
		},
		"a mask below a page": {
			withLevelsBelow(flat(4, 4, 2).with(map[uint16]any{tagSubfileType: uint32(4 | 1)})),
			[][3]int64{{8, 8, 1}, {2, 2, 3}},
		},
		"a directory that is not in the file": {
			[]sheet{flat(8, 8, 1).with(map[uint16]any{tagChildren: uint32(1 << 30)})}, [][3]int64{{8, 8, 1}},
		},
		"one of its pages": {
			[]sheet{flat(8, 8, 1), flat(8, 8, 2), flat(4, 4, 11).reduced(), flat(4, 4, 12).reduced().with(unread)},
			[][3]int64{{8, 8, 1}},
		},
	} {
		picture := only(t, plain.file(test.pages...))
		is(t, name+": the levels", sizes(t, picture), test.levels)
		is(t, name+": the notes", picture.Notes, []string{"pages:ignored"})
	}
}

// The palette of a page counts for nothing if the page beside it has none.
func TestALevelWithOtherChannelsIsLeftOut(t *testing.T) {
	inRGB := func(size int, sample byte) sheet {
		return flat(3*size, size, sample).with(map[uint16]any{
			tagWidth: uint32(size), tagSamples: uint16(3), tagPhotometric: uint16(rgb),
		})
	}
	withPalette := func(size int, sample byte) sheet {
		return flat(size, size, sample).with(map[uint16]any{
			tagPhotometric: uint16(palette), tagColorMap: make([]uint16, 3*256),
		})
	}
	for name, pages := range map[string][]sheet{
		"on all of its pages": {
			inRGB(4, 10).described(`{"shape": [2, 4, 4, 3]}`), inRGB(4, 11),
			withPalette(2, 20).reduced().described(`{"shape": [2, 2, 2]}`), flat(2, 2, 21).reduced(),
		},
		"on its second page": {
			withPalette(4, 10).described(`{"shape": [2, 4, 4]}`), flat(4, 4, 11),
			withPalette(2, 20).reduced(), inRGB(2, 21).reduced(),
		},
	} {
		picture := only(t, plain.file(pages...))
		is(t, name+": the levels", sizes(t, picture), [][3]int64{{4, 4, 10}})
		is(t, name+": the notes", picture.Notes, []string{"photometric:palette-ignored", "pages:ignored"})
	}
}

func TestALevelThatCannotBeReadTakesNoPageOfItsKindAway(t *testing.T) {
	above := flat(8, 8, 1)
	above.children = []sheet{packed(4, 4, lzwCompressed, []byte{0, 15, 2, 3}, nil)} // of before 1992
	alike := packed(4, 4, lzwCompressed, packLZW(bytes.Repeat([]byte{2}, 4*4)), nil)
	for name, test := range map[string]struct {
		pages   []sheet
		samples []byte
	}{
		"in front of it": {[]sheet{alike, above}, []byte{2, 1}},
		"behind it":      {[]sheet{above, alike}, []byte{1, 2}},
	} {
		pictures := opened(t, plain.file(test.pages...)).Pictures
		is(t, name+": the number of pictures", len(pictures), 2)
		is(t, name+": their samples", []byte{all(t, pictures[0], 0)[0], all(t, pictures[1], 0)[0]}, test.samples)
	}
}

func TestOnlyTheFirstStripOfAKindIsLookedInto(t *testing.T) {
	for _, kind := range []uint32{0, 4} { // the mark of a mask on the first page counts for nothing
		strip := packed(4, 4, lzwCompressed, make([]byte, firstBlockBytes), nil)
		strip = strip.with(map[uint16]any{tagSubfileType: kind})
		pages := []sheet{strip, strip}
		for size := 8; size < 20; size += 4 { // each is a picture of its own
			above := flat(size, size, 1)
			above.children = []sheet{strip}
			pages = append(pages, above)
		}
		file := plain.file(pages...)
		source := &watched{ReaderAt: bytes.NewReader(file), end: int64(len(file))}
		if _, err := Open(context.Background(), source, source.end); err != nil {
			t.Fatal(err)
		}
		if source.bytes < firstBlockBytes || source.bytes > 2*firstBlockBytes {
			t.Errorf("kind %d: %d bytes were read of strips with %d", kind, source.bytes, firstBlockBytes)
		}
	}
}

func TestAMaskIsNeitherASliceNorAPicture(t *testing.T) {
	picture, overview := flat(8, 8, 1), flat(4, 4, 2).reduced()
	for form, tags := range map[string]struct {
		kind        uint32
		photometric uint16
	}{
		"as the standard asks for":     {4, mask},
		"only by the kind of the page": {4, blackIsZero},
		"only by what its samples are": {0, mask},
	} {
		maskOf := func(size int, isReduced uint32) sheet {
			return flat(size, size, 1).with(map[uint16]any{
				tagBits: uint16(1), tagSubfileType: tags.kind | isReduced, tagPhotometric: tags.photometric,
			})
		}
		for name, pages := range map[string][]sheet{
			"behind all others":       {picture, overview, maskOf(8, 0)},
			"with more pixels":        {picture, overview, maskOf(16, 0)},
			"with an overview before": {picture, maskOf(8, 0), maskOf(4, 1), overview},
			"with an overview behind": {picture, maskOf(8, 0), overview, maskOf(4, 1)},
		} {
			file := plain.file(pages...)
			made, err := Open(context.Background(), bytes.NewReader(file), int64(len(file)))
			if err != nil || len(made.Pictures) != 1 || made.Pictures[0].Size[2] != 1 {
				t.Errorf("a mask %s, %s, is not left out: %v", form, name, err)
				continue
			}
			is(t, "the levels", sizes(t, made.Pictures[0]), [][3]int64{{8, 8, 1}, {4, 4, 2}})
			is(t, "the notes", made.Pictures[0].Notes, []string{"pages:ignored"})
		}
	}
}

// The first page has none before it that it could be the mask of. So the mark means something else.
func TestPagesThatAreAllMarkedAsMasksAreSlices(t *testing.T) {
	var pages []sheet
	for i := range 3 {
		pages = append(pages, flat(8, 8, byte(i+1)).with(map[uint16]any{tagSubfileType: uint32(4)}),
			flat(4, 4, byte(i+4)).with(map[uint16]any{tagSubfileType: uint32(4 | 1)}))
	}
	picture := only(t, plain.file(pages...))
	is(t, "the size", picture.Size, [5]int64{1, 1, 3, 8, 8})
	is(t, "the levels", sizes(t, picture), [][3]int64{{8, 8, 1}, {4, 4, 4}})
	is(t, "the number of notes", len(picture.Notes), 0)
}

func TestTheMarkOfAMaskCountsForNothingIfTheFirstPageHasIt(t *testing.T) {
	var pages []sheet
	for _, kind := range []uint32{4, 0} { // the second page does not have the mark, but its level does
		above := flat(8, 8, 1).with(map[uint16]any{tagSubfileType: kind})
		above.children = []sheet{flat(4, 4, 2).with(map[uint16]any{tagSubfileType: uint32(4 | 1)})}
		pages = append(pages, above)
	}
	picture := only(t, plain.file(pages...))
	is(t, "the size", picture.Size, [5]int64{1, 1, 2, 8, 8})
	is(t, "the levels", sizes(t, picture), [][3]int64{{8, 8, 1}, {4, 4, 2}})
	is(t, "the number of notes", len(picture.Notes), 0)
}

// imageOf describes some pages as the slices of an image, in OME-XML.
func imageOf(size, first, count int) string {
	return fmt.Sprintf(`<Image><Pixels SizeX="%d" SizeY="%[1]d" SizeT="1" SizeC="1" SizeZ="%[3]d" DimensionOrder="XYZCT">`+
		`<TiffData IFD="%[2]d" PlaneCount="%[3]d"/></Pixels></Image>`, size, first, count)
}

// Whoever has written a description knows better than a single bit what the pages are.
func TestAPageThatIsDescribedIsNoMask(t *testing.T) {
	for _, marked := range []int{0, 1, 2} {
		described := func(description string) []*Picture {
			pages := []sheet{grey(1, 0), grey(1, 1), grey(1, 2)}
			pages[marked] = pages[marked].with(map[uint16]any{tagSubfileType: uint32(4)})
			pages[0] = pages[0].described(description)
			return opened(t, plain.file(pages...)).Pictures
		}
		for name, description := range map[string]string{
			"ImageJ": "ImageJ=1.53t\nimages=3\nslices=3\n",
			"OME":    `<OME>` + imageOf(1, 0, 3) + `</OME>`,
		} {
			pictures := described(description)
			is(t, name+": the number of pictures", len(pictures), 1)
			is(t, name+": the planes", firsts(t, pictures[0]), []byte{0, 1, 2})
			is(t, name+": the number of notes", len(pictures[0].Notes), 0)
		}
		pictures := described(`<OME>` + imageOf(1, 0, 1) + imageOf(1, 1, 2) + `</OME>`)
		is(t, "the number of pictures", len(pictures), 2)
		is(t, "the planes of the second", firsts(t, pictures[1]), []byte{1, 2})
	}
}

// A level of the mask may be as large as one of the picture.
func TestAPictureAndItsMaskKeepTheirOwnLevels(t *testing.T) {
	marked := func(size int, sample byte, kind uint32) sheet {
		return flat(size, size, sample).with(map[uint16]any{tagSubfileType: kind})
	}
	array := func(size int, sample byte, kind uint32) sheet {
		return marked(size, sample, kind).described(fmt.Sprintf(`{"shape": [%d, %[1]d]}`, size))
	}
	above := func(level, page sheet) sheet {
		page.children = []sheet{level}
		return page
	}
	first, second := marked(8, 1, 0).described(`<OME>`+imageOf(8, 0, 1)+imageOf(8, 1, 1)+`</OME>`), marked(8, 2, 4)
	for name, test := range map[string]struct {
		pages  []sheet
		ofMask [][3]int64
	}{
		"behind images": {[]sheet{first, second, marked(4, 3, 1)}, [][3]int64{{8, 8, 2}}},
		"below images": {
			[]sheet{above(marked(4, 3, 1), first), above(marked(4, 4, 4|1), second)}, [][3]int64{{8, 8, 2}, {4, 4, 4}},
		},
		"behind arrays": {
			[]sheet{array(8, 1, 0), array(8, 2, 4), array(4, 3, 1), array(4, 4, 4|1)}, [][3]int64{{8, 8, 2}, {4, 4, 4}},
		},
		"a small mask behind arrays": {[]sheet{array(8, 1, 0), array(4, 3, 1), array(2, 4, 4|1)}, [][3]int64{{2, 2, 4}}},
		"below images, without the mark": {
			[]sheet{above(marked(4, 3, 1), first), above(marked(4, 4, 1), second)},
			[][3]int64{{8, 8, 2}, {4, 4, 4}},
		},
	} {
		pictures := opened(t, plain.file(test.pages...)).Pictures
		is(t, name+": the levels of the picture", sizes(t, pictures[0]), [][3]int64{{8, 8, 1}, {4, 4, 3}})
		is(t, name+": the levels of the mask", sizes(t, pictures[1]), test.ofMask)
		is(t, name+": the number of notes", len(pictures[0].Notes)+len(pictures[1].Notes), 0)
	}
}

// Without it nothing of the picture is missing, however large it is.
func TestADescribedMaskThatCannotBeReadIsLeftOut(t *testing.T) {
	large := flat(8, 8, 2).with(map[uint16]any{tagSubfileType: uint32(4), tagPhotometric: uint16(mask)})
	first := flat(4, 4, 1).described(`<OME>` + imageOf(4, 0, 1) + imageOf(8, 1, 2) + `</OME>`)
	picture := only(t, plain.file(first, large, large))
	is(t, "the levels", sizes(t, picture), [][3]int64{{4, 4, 1}})
	is(t, "the notes", picture.Notes, []string{"pages:ignored"})
}

func TestPagesWithASizeBelowZeroAreLeftOut(t *testing.T) {
	file := plain.file(flat(4, 4, 1), flat(4, 8, 1), flat(4, 2, 1), flat(4, 3, 1))
	for page, tag := range map[int]uint16{1: tagWidth, 2: tagHeight} {
		size := entryOf(t, file, page, tag)
		little.PutUint16(size[2:], 9) // a number with a sign
		little.PutUint32(size[8:], math.MaxUint32)
	}
	for _, tag := range []uint16{tagWidth, tagHeight} {
		size := entryOf(t, file, 3, tag)
		little.PutUint16(size[2:], 9)
		little.PutUint32(size[8:], math.MaxUint32-50) // together they are more than those of the first
	}
	picture := only(t, file)
	is(t, "the size", picture.Size, [5]int64{1, 1, 1, 4, 4})
	is(t, "the notes", picture.Notes, []string{"pages:ignored"})
}

func TestABrokenPageDoesNotMoveTheSlicesBehindIt(t *testing.T) {
	broken := flat(3, 2, 6).with(map[uint16]any{tagStripOffsets: nil})
	picture := only(t, plain.file(flat(3, 2, 5), broken, flat(3, 2, 7)))
	is(t, "the size", picture.Size, [5]int64{1, 1, 3, 2, 3})
	for z, want := range []byte{5, 0, 7} {
		samples, err := box(picture, 0, [5]int64{0, 0, int64(z), 0, 0}, [5]int64{1, 1, 1, 1, 1})
		if want == 0 {
			if !errors.Is(err, ErrDamaged) {
				t.Errorf("the broken page: %v", err)
			}
		} else if err != nil || samples[0] != want {
			t.Errorf("slice %d: %v, %v", z, samples, err)
		}
	}
}

func TestALabelIsNotShownInPlaceOfThePicture(t *testing.T) {
	unknown := map[uint16]any{tagCompression: uint16(33005)}
	for name, test := range map[string]struct {
		pages []sheet
		want  error // or nil if the rest is shown
	}{
		"the picture comes first":  {[]sheet{flat(40, 30, 1).with(unknown), flat(6, 5, 2)}, ErrUnsupported},
		"the picture comes later":  {[]sheet{flat(6, 5, 2), flat(40, 30, 1).with(unknown)}, ErrUnsupported},
		"the picture is damaged":   {[]sheet{flat(6, 5, 2), flat(40, 30, 1).with(map[uint16]any{tagStripOffsets: nil})}, ErrDamaged},
		"the label cannot be read": {[]sheet{flat(40, 30, 1), flat(6, 5, 2).with(unknown)}, nil},
		"the overview is as large": {[]sheet{flat(40, 30, 1), flat(30, 40, 2).with(unknown)}, nil},
		"a page without a size":    {[]sheet{flat(6, 5, 2), flat(40, 30, 1).with(map[uint16]any{tagWidth: uint32(0)})}, nil},
		"a mask lies in front of the picture in its image": {[]sheet{
			flat(4, 4, 2).described(`<OME>` + imageOf(4, 0, 1) + imageOf(8, 1, 2) + `</OME>`),
			flat(8, 8, 1).with(map[uint16]any{tagPhotometric: uint16(mask)}), flat(8, 8, 3),
		}, ErrUnsupported},
	} {
		file := plain.file(test.pages...)
		made, err := Open(context.Background(), bytes.NewReader(file), int64(len(file)))
		if !errors.Is(err, test.want) {
			t.Errorf("%s: got the error %v", name, err)
		}
		if err == nil {
			is(t, name+": the notes", made.Pictures[0].Notes, []string{"pages:ignored"})
		}
	}
}
