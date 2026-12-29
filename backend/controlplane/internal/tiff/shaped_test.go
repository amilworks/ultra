package tiff

import (
	"slices"
	"strings"
	"testing"
)

func TestAxesOfAnArrayAreTakenByTheirNames(t *testing.T) {
	picture := only(t, counted(12, `{"shape": [2, 3, 2, 1, 1], "axes": "CTZYX", "name": "cells"}`))
	is(t, "the size", picture.Size, [5]int64{3, 2, 2, 1, 1})
	is(t, "the planes", firsts(t, picture), []byte{0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11})
	is(t, "the name", picture.Name, "cells")
	is(t, "the notes", len(picture.Notes), 0)
}

func TestAxesWithoutNamesAreSlicesThenChannelsThenTimePoints(t *testing.T) {
	guessed := []string{"axis:as-channels"}
	for shape, want := range map[string]struct {
		size  [5]int64
		notes []string
	}{
		`[12, 1, 1]`:             {[5]int64{1, 1, 12, 1, 1}, nil},
		`[3, 4, 1, 1]`:           {[5]int64{1, 3, 4, 1, 1}, guessed},
		`[2, 3, 2, 1, 1]`:        {[5]int64{2, 3, 2, 1, 1}, guessed},
		`[2, 1, 1, 3, 2, 1, 1]`:  {[5]int64{2, 3, 2, 1, 1}, guessed},
		`[1, 1, 12, 1, 1, 1, 1]`: {[5]int64{1, 1, 12, 1, 1}, nil},
	} {
		picture := only(t, counted(12, `{"shape": `+shape+`}`))
		is(t, shape+": the size", picture.Size, want.size)
		is(t, shape+": the planes", all(t, picture, 0), []byte{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11})
		is(t, shape+": the notes", picture.Notes, want.notes)
	}
}

func TestAnAxisWithAnUnknownNameGetsTheOneThatIsLeft(t *testing.T) {
	picture := only(t, counted(6, `{"shape": [3, 2, 1, 1], "axes": "ZQYX"}`))
	is(t, "the size", picture.Size, [5]int64{1, 2, 3, 1, 1})
	is(t, "the planes", firsts(t, picture), []byte{0, 2, 4, 1, 3, 5})
	is(t, "the notes", picture.Notes, []string{"axis:as-channels"})
	picture = only(t, counted(6, `{"shape": [3, 2, 1, 1], "axes": "QZYX"}`))
	is(t, "the size if the name is of another axis", picture.Size, [5]int64{1, 3, 2, 1, 1})
	// An axis with a single slice does not take the name.
	picture = only(t, counted(6, `{"shape": [1, 6, 1, 1], "axes": "ZQYX"}`))
	is(t, "the size with a single slice", picture.Size, [5]int64{1, 1, 6, 1, 1})
}

func TestEachArrayIsAPicture(t *testing.T) {
	pictures := opened(t, plain.file(
		grey(1, 0).described(`{"shape": [2, 1, 1]}`), grey(1, 1),
		grey(1, 2).described("a text of the user"), grey(1, 3),
	)).Pictures
	is(t, "the number of pictures if one page has no array", len(pictures), 2)
	is(t, "the rest", firsts(t, pictures[1]), []byte{2, 3})

	pictures = opened(t, plain.file(
		grey(1, 0).described(`{"shape": [2, 1, 1]}`), grey(1, 1),
		grey(2, 2, 2).described(`{"shape": [1, 2]}`),
		grey(1, 3).described(`{"shape": [2, 1, 1]}`), grey(1, 4),
	)).Pictures
	is(t, "the number of pictures", len(pictures), 3)
	is(t, "the first", firsts(t, pictures[0]), []byte{0, 1})
	is(t, "the second", firsts(t, pictures[1]), []byte{2})
	is(t, "the third", firsts(t, pictures[2]), []byte{3, 4})

	array := grey(1, 0).described(`{"shape": [1, 1]}`)
	pictures = opened(t, plain.file(array, array, array)).Pictures
	is(t, "the number of pictures that are alike", len(pictures), 3)
	is(t, "the notes", len(pictures[2].Notes), 0)

	pictures = opened(t, plain.file(array, grey(2, 1, 1).described(`{"shape": [7, 1, 2]}`))).Pictures
	is(t, "the number of pictures if one cannot be there", len(pictures), 2)
	is(t, "the notes", pictures[1].Notes, []string{"metadata:ignored"})
}

func TestAnArrayEndsWhereTheNextOneBegins(t *testing.T) {
	// tifffile writes this for single bits, although each plane has its page.
	form := plain
	form.gap = 100
	picture := only(t, form.file(grey(1, 1).described(`{"shape": [2, 1, 1], "truncated": true}`), grey(1, 2)))
	is(t, "the planes that have pages", firsts(t, picture), []byte{1, 2})
	is(t, "the notes", len(picture.Notes), 0)

	pictures := opened(t, plain.file(
		grey(1, 1).described(`{"shape": [2, 1, 1], "axes": "CYX"}`), grey(1, 2), grey(1, 3),
		grey(1, 4).described(`{"shape": [1, 1]}`))).Pictures
	is(t, "the number of pictures if a page belongs to no array", len(pictures), 3)
	is(t, "the size of the first", pictures[0].Size, [5]int64{1, 2, 1, 1, 1})
	is(t, "the second", firsts(t, pictures[1]), []byte{4})
	is(t, "the page that is left", firsts(t, pictures[2]), []byte{3})

	pictures = opened(t, plain.file(grey(1, 1).described(`{"shape": [3, 1, 1]}`), grey(1, 2),
		grey(1, 3).described(`{"shape": [1, 1]}`))).Pictures
	is(t, "the notes if an array has too few pages", pictures[0].Notes, []string{"metadata:ignored"})

	// Behind the only sample of the first array is the directory of the second.
	file := plain.file(grey(1, 1).described(`{"shape": [2, 1, 1]}`), grey(1, 2).described(`{"shape": [1, 1]}`))
	directory := directoryOf(file, 0)
	little.PutUint32(entryOf(t, file, 0, tagStripOffsets)[8:], little.Uint32(directory[len(directory)-4:])-1)
	is(t, "the notes if a plane would lie in it", opened(t, file).Pictures[0].Notes, []string{"metadata:ignored"})
}

func TestAnArrayWithAMarkIsALevel(t *testing.T) {
	array := func(width int, sample byte, shape string) sheet {
		return flat(width, width, sample).described(`{"shape": [` + shape + `]}`)
	}
	file := plain.file(array(8, 1, "2, 8, 8"), flat(8, 8, 2),
		array(4, 3, "2, 4, 4").reduced(), flat(4, 4, 4).reduced(),
		array(1, 5, "2, 1, 1").reduced(), flat(1, 1, 6).reduced())
	picture := only(t, file)
	is(t, "the levels", sizes(t, picture), [][3]int64{{8, 8, 1}, {4, 4, 3}, {1, 1, 5}})
	samples, err := box(picture, 2, [5]int64{0, 0, 1}, [5]int64{1, 1, 1, 1, 1})
	is(t, "the error", err, nil)
	is(t, "the second slice of the last level", samples, []byte{6})
	is(t, "the notes", len(picture.Notes), 0)

	pictures := opened(t, plain.file(array(8, 1, "8, 8"), array(5, 2, "5, 5").reduced(), array(4, 3, "4, 4"))).Pictures
	is(t, "the number of pictures if a mark is wrong or missing", len(pictures), 3)
}

func TestTheDescriptionOfAnArrayMayComeSecond(t *testing.T) {
	const other = 271 // a tag for a text, which becomes a second description
	page := grey(1, 0).described("a text of the user").with(map[uint16]any{other: `{"shape": [2, 1, 1], "axes": "CYX"}`})
	file := plain.file(page, grey(1, 1), page, grey(1, 3))
	for _, i := range []int{0, 2} {
		little.PutUint16(entryOf(t, file, i, other), tagDescription)
	}
	pictures := opened(t, file).Pictures
	is(t, "the number of pictures", len(pictures), 2)
	is(t, "the size of the first", pictures[0].Size, [5]int64{1, 2, 1, 1, 1})
	is(t, "the size of the second", pictures[1].Size, [5]int64{1, 2, 1, 1, 1})
}

func TestTheSameDescriptionIsNotReadAgainAndAgain(t *testing.T) {
	array := func(text string) sheet { return grey(1, 0).described(text) }
	long := `{"shape": [1, 1], "note": "` + strings.Repeat("a", 1000) + `"}`
	file := plain.file(array(long), array("12345"), array("12345"), array("12345"))
	is(t, "the notes", len(opened(t, file).Pictures[0].Notes), 0)
	for i := 1; i < 4; i++ {
		copy(entryOf(t, file, i, tagDescription), entryOf(t, file, 0, tagDescription))
	}
	is(t, "the notes if all pages have the same text", opened(t, file).Pictures[0].Notes, []string{"metadata:ignored"})

	text := func(length int) string {
		return `{"shape": [2, 1, 1], "axes": "CYX", "note": "` + strings.Repeat("a", length) + `"}`
	}
	is(t, "the size with a long text", only(t, counted(2, text(1<<20))).Size, [5]int64{1, 2, 1, 1, 1})
	is(t, "the size with one that is far too long", only(t, counted(2, text(maxShaped))).Size, [5]int64{1, 1, 2, 1, 1})
}

func TestAnArrayWithASinglePlaneMayBePacked(t *testing.T) {
	page := packed(2, 1, packBitsCompressed, []byte{0xff, 7}, nil).described(`{"shape": [1, 2], "name": "cells"}`)
	picture := only(t, plain.file(page))
	is(t, "the name", picture.Name, "cells")
	is(t, "the notes", len(picture.Notes), 0)
	is(t, "the samples", all(t, picture, 0), []byte{7, 7})
}

func TestAnArrayThatCannotBeInThePagesIsIgnored(t *testing.T) {
	for name, description := range map[string]string{
		"more planes than pages":  `{"shape": [5, 1, 1]}`,
		"pages of another size":   `{"shape": [4, 2, 1]}`,
		"an axis twice":           `{"shape": [2, 2, 1, 1], "axes": "ZZYX"}`,
		"four axes beside a page": `{"shape": [2, 2, 2, 2, 1, 1]}`,
		"no planes":               `{"shape": [0, 1, 1]}`,
		"fewer planes than none":  `{"shape": [-4, 1, 1]}`,
		"far too many":            `{"shape": [4294967296, 4294967296, 1, 1]}`,
		"no shape":                `{"shape": null}`,
		"no whole numbers":        `{"shape": [4.5, 1, 1]}`,
		"half a text":             `{"shape": [4, 1, 1]`,
	} {
		picture := only(t, counted(4, description))
		if picture.Size != [5]int64{1, 1, 4, 1, 1} || !slices.Equal(picture.Notes, []string{"metadata:ignored"}) {
			t.Errorf("%s: the size is %v and the notes are %v", name, picture.Size, picture.Notes)
		}
	}
	page := grey(1, 5).described(`{"shape": [3, 1, 1], "truncated": true}`)
	page.blocks = [][]byte{{5, 6, 7}}
	page.tags[tagStripBytes] = uint32(1)
	is(t, "an array with one page", firsts(t, opened(t, plain.file(page, page)).Pictures[1]), []byte{5, 6, 7})

	pictures := opened(t, plain.file(grey(1, 0).described(`{"shape": [2, 1, 1]}`), grey(2, 1, 1))).Pictures
	is(t, "the number of pictures if the second page is larger", len(pictures), 2)
	is(t, "the notes", pictures[0].Notes, []string{"metadata:ignored"})
}

func TestTheSamplesOfAPixelAreNoAxisOfTheirOwn(t *testing.T) {
	beside := plain.file(pixel(rgb, 1, 2, 3).described(`{"shape": [2, 1, 1, 3]}`), pixel(rgb, 4, 5, 6))
	apart := pixel(rgb).with(map[uint16]any{tagSamples: uint16(3), tagPlanar: uint16(2)}).described(`{"shape": [2, 3, 1, 1]}`)
	apart.blocks = [][]byte{{1}, {2}, {3}}
	second := apart.with(map[uint16]any{tagDescription: nil})
	second.blocks = [][]byte{{4}, {5}, {6}}
	for name, file := range map[string][]byte{"beside each other": beside, "apart": plain.file(apart, second)} {
		picture := only(t, file)
		is(t, name+": the size", picture.Size, [5]int64{1, 3, 2, 1, 1})
		is(t, name+": the planes", firsts(t, picture), []byte{1, 4, 2, 5, 3, 6})
		is(t, name+": the notes", len(picture.Notes), 0)
	}
	for _, page := range []sheet{
		pixel(blackIsZero, 1, 2).described(`{"shape": [1, 1, 2]}`),
		pixel(blackIsZero, 1).described(`{"shape": [1, 1, 1], "axes": "YXS"}`),
	} {
		is(t, "the notes with fewer samples", len(only(t, plain.file(page)).Notes), 0)
	}
}
