package tiff

import (
	"bytes"
	"fmt"
	"slices"
	"strings"
	"testing"
)

func TestImageJCountsChannelsThenSlicesThenTimePoints(t *testing.T) {
	picture := only(t, counted(24, "ImageJ=1.53t\nimages=24\nchannels=2\nslices=3\nframes=4\nhyperstack=true\nmode=composite\n"))
	is(t, "the size", picture.Size, [5]int64{4, 2, 3, 1, 1})
	is(t, "the first planes", firsts(t, picture)[:9], []byte{0, 2, 4, 1, 3, 5, 6, 8, 10})
	is(t, "the notes", len(picture.Notes), 0)

	picture = only(t, counted(24, "ImageJ=1.53t\nimages=24\nchannels=2\nslices=3\nframes=4\norder=zct\n"))
	is(t, "the first planes in another order", firsts(t, picture)[:9], []byte{0, 1, 2, 3, 4, 5, 6, 7, 8})

	picture = only(t, counted(3, "ImageJ=1.53t\nimages=3\n"))
	is(t, "the size without a word about axes", picture.Size, [5]int64{1, 1, 3, 1, 1})
	is(t, "the notes", len(picture.Notes), 0)
}

// This is what tifffile writes for an array if nobody says what its axes are.
func unnamed(count int) string {
	return fmt.Sprintf("ImageJ=1.11a\nimages=%d\nchannels=%[1]d\nhyperstack=true\nmode=grayscale\nspacing=0.5\nunit=um\n", count)
}

func TestManyChannelsWithADistanceAreSlices(t *testing.T) {
	apart := &Spacing{[3]float64{0, 0, 0.5}, [3]string{"", "", "micrometer"}}
	for name, lines := range map[string]string{
		"as tifffile writes them": "",
		"from top to bottom":      "spacing=-0.5\n",
		"in another order":        "order=zct\n",
		"without a mode":          "mode=\n",
		"that say it themselves":  "slices=1\nframes=1\n",
	} {
		picture := only(t, counted(8, unnamed(8)+lines))
		is(t, name+": the size", picture.Size, [5]int64{1, 1, 8, 1, 1})
		is(t, name+": the planes", firsts(t, picture), []byte{0, 1, 2, 3, 4, 5, 6, 7})
		is(t, name+": the distance", picture.Spacing, apart)
		is(t, name+": the notes", picture.Notes, []string{"axis:as-depth"})
	}

	followed := grey(1, 0).described(unnamed(8) + "min=2\nmax=6\n").with(map[uint16]any{tagStripBytes: uint32(1)})
	followed.blocks = [][]byte{{0, 1, 2, 3, 4, 5, 6, 7}}
	picture := only(t, plain.file(followed))
	is(t, "the size if they follow the only page", picture.Size, [5]int64{1, 1, 8, 1, 1})
	is(t, "the planes if they follow the only page", firsts(t, picture), []byte{0, 1, 2, 3, 4, 5, 6, 7})
	is(t, "the range of all of them", picture.Channels, []Channel{{Range: [2]float64{2, 6}}})

	pages := make([]sheet, 8)
	for i := range pages {
		pages[i] = pixel(rgb, byte(i), byte(i+10), byte(i+20))
	}
	pages[0] = pages[0].described(unnamed(8))
	picture = only(t, plain.file(pages...))
	is(t, "the size of slices in colours", picture.Size, [5]int64{1, 3, 8, 1, 1})
	is(t, "whether they have colours", picture.IsColor, true)
	is(t, "the green of the slices", firsts(t, picture)[8:16], []byte{10, 11, 12, 13, 14, 15, 16, 17})
}

func TestChannelsThatMayBeMeantStayChannels(t *testing.T) {
	for name, test := range map[string]struct {
		count int
		lines string
		size  [3]int64
	}{
		"as many as ImageJ shows":      {7, unnamed(7), [3]int64{1, 7, 1}},
		"without a distance":           {8, strings.Replace(unnamed(8), "spacing=0.5\n", "", 1), [3]int64{1, 8, 1}},
		"with a distance of nothing":   {8, unnamed(8) + "spacing=0\n", [3]int64{1, 8, 1}},
		"with a distance that is none": {8, unnamed(8) + "spacing=NaN\n", [3]int64{1, 8, 1}},
		"with one that never ends":     {8, unnamed(8) + "spacing=1e999\n", [3]int64{1, 8, 1}},
		"in colours":                   {8, unnamed(8) + "mode=color\n", [3]int64{1, 8, 1}},
		"all in one":                   {8, unnamed(8) + "mode=composite\n", [3]int64{1, 8, 1}},
		"in slices":                    {16, unnamed(16) + "channels=8\nslices=2\n", [3]int64{1, 8, 2}},
		"at several times":             {16, unnamed(16) + "channels=8\nframes=2\n", [3]int64{2, 8, 1}},
		"with fewer images":            {8, unnamed(8) + "images=4\n", [3]int64{1, 8, 1}},
		"in slices nobody counted":     {16, unnamed(8) + "slices=2\n", [3]int64{1, 8, 2}},
		"at times nobody counted":      {16, unnamed(8) + "frames=2\n", [3]int64{2, 8, 1}},
	} {
		picture := only(t, counted(test.count, test.lines))
		is(t, name+": the size", [3]int64(picture.Size[:3]), test.size)
		is(t, name+": the notes", len(picture.Notes), 0)
	}
	// Here they are the samples of a pixel.
	page := pixel(blackIsZero, 1, 2, 3, 4, 5, 6, 7, 8).described(unnamed(8))
	picture := only(t, plain.file(page))
	is(t, "the size of a single page", picture.Size, [5]int64{1, 8, 1, 1, 1})
	is(t, "its notes", len(picture.Notes), 0)
}

func TestAnImageJDescriptionThatCannotBeTrueIsIgnored(t *testing.T) {
	for name, description := range map[string]string{
		"more planes than pages":  "ImageJ=1.53t\nimages=6\nslices=6\n",
		"fewer planes than pages": "ImageJ=1.53t\nimages=3\nslices=3\n",
		"no number":               "ImageJ=1.53t\nimages=4\nslices=four\n",
		"fewer than no slices":    "ImageJ=1.53t\nimages=4\nslices=-4\nchannels=-1\n",
		"far too many":            "ImageJ=1.53t\nimages=4\nslices=4294967296\nchannels=4294967296\n",
		"an unknown order":        "ImageJ=1.53t\nimages=4\nslices=4\norder=xyz\n",
		"channels without pages":  unnamed(8),
		"far too many channels":   "ImageJ=1.11a\nimages=9223372036854775807\nchannels=9223372036854775807\nspacing=0.5\n",
		"fewer than no channels":  "ImageJ=1.11a\nimages=-8\nchannels=-8\nspacing=0.5\n",
	} {
		picture := only(t, counted(4, description))
		if picture.Size != [5]int64{1, 1, 4, 1, 1} || !slices.Equal(picture.Notes, []string{"metadata:ignored"}) {
			t.Errorf("%s: the size is %v and the notes are %v", name, picture.Size, picture.Notes)
		}
	}
}

func TestPlanesWithoutPagesLieWhereNothingElseIs(t *testing.T) {
	form := plain
	form.gap = 2 // between the description and the directory
	write := func(start, count int) []byte {
		page := grey(1, 0).described(fmt.Sprintf("ImageJ=1.53t\nimages=%03d\n", count))
		page.blocks = nil
		page.tags[tagStripOffsets], page.tags[tagStripBytes] = uint32(start), uint32(1)
		return form.file(page)
	}
	file := write(8, 1)
	directory := int(little.Uint32(file[4:]))
	for name, test := range map[string]struct {
		start, count int
		want         []byte
	}{
		"between them":                         {directory - 2, 2, []byte{0, 0}},
		"that begin in the description":        {directory - 3, 2, []byte{0}},
		"that end in the directory":            {directory - 2, 3, []byte{0}},
		"that have both of them in the middle": {1, len(file) - 1, []byte{'I'}},
	} {
		is(t, "the planes "+name, firsts(t, only(t, write(test.start, test.count))), test.want)
	}
}

func TestPlanesCanFollowTheOnlyPage(t *testing.T) {
	description := "ImageJ=1.53t\nimages=4\nslices=4\n"
	page := grey(1, 10, 11).described(description)
	page.blocks = [][]byte{{10, 11, 20, 21, 30, 31, 40, 41}}
	page.tags[tagStripBytes] = uint32(2)
	picture := only(t, plain.file(page))
	is(t, "the size", picture.Size, [5]int64{1, 1, 4, 2, 1})
	is(t, "the planes", all(t, picture, 0), []byte{10, 11, 20, 21, 30, 31, 40, 41})
	is(t, "the notes", len(picture.Notes), 0)
	picture = only(t, plain.file(page.with(map[uint16]any{tagStripBytes: nil})))
	is(t, "the planes behind a strip without a length", all(t, picture, 0), []byte{10, 11, 20, 21, 30, 31, 40, 41})
	picture = only(t, plain.file(page.described("ImageJ=1.53t\nimages=3\n")))
	is(t, "the planes without a word about axes", all(t, picture, 0), []byte{10, 11, 20, 21, 30, 31})

	inStrips := grey(1, 10, 11).described(description).with(map[uint16]any{tagRowsPerStrip: uint32(1)})
	inStrips.blocks = [][]byte{{10}, {11, 20, 21, 30, 31, 40, 41}}
	inStrips.tags[tagStripBytes] = []uint32{1, 1}
	is(t, "the planes of a page in strips", all(t, only(t, plain.file(inStrips)), 0), []byte{10, 11, 20, 21, 30, 31, 40, 41})

	long := grey(1, make([]byte, maxRun+500)...).described("ImageJ=1.53t\nimages=2\nslices=2\n").
		with(map[uint16]any{tagRowsPerStrip: uint32(1)})
	long.blocks = make([][]byte, maxRun+500)
	for i := range long.blocks {
		long.blocks[i] = []byte{byte(i)}
	}
	long.tags[tagStripBytes] = slices.Repeat([]uint32{1}, maxRun+500)
	long.blocks[maxRun+499] = append(long.blocks[maxRun+499], bytes.Repeat([]byte{7}, maxRun+500)...)
	is(t, "the second plane of a page in many strips", firsts(t, only(t, plain.file(long))), []byte{0, 7})

	coloured := pixel(rgb, 1, 2, 3, 4, 5, 6).described("ImageJ=1.53t\nimages=2\nslices=2\n").
		with(map[uint16]any{tagSamples: uint16(3), tagStripBytes: uint32(3)})
	is(t, "the planes of a page with colours", firsts(t, only(t, plain.file(coloured))), []byte{1, 4, 2, 5, 3, 6})
	coloured = coloured.with(map[uint16]any{tagPlanar: uint16(2), tagStripBytes: []uint32{1, 1, 1}})
	coloured.blocks = [][]byte{{1}, {2}, {3, 4, 5, 6}}
	is(t, "the planes of a page with its channels apart", firsts(t, only(t, plain.file(coloured))), []byte{1, 4, 2, 5, 3, 6})

	// Three channels, each of which has three samples in a pixel.
	many := pixel(rgb, 1, 2, 3, 4, 5, 6, 7, 8, 9).described("ImageJ=1.53t\nimages=3\nchannels=3\n").
		with(map[uint16]any{tagSamples: uint16(3), tagStripBytes: uint32(3)})
	is(t, "the channels of pages with colours", firsts(t, only(t, plain.file(many))), []byte{1, 2, 3, 4, 5, 6, 7, 8, 9})
	many = many.described("ImageJ=1.53t\nimages=9\nchannels=3\nslices=3\n")
	is(t, "the planes if colours count as channels", firsts(t, only(t, plain.file(many))), []byte{1, 4, 7, 2, 5, 8, 3, 6, 9})

	for name, page := range map[string]sheet{
		"packed":                           page.with(map[uint16]any{tagCompression: uint16(packBitsCompressed)}),
		"more than the file has":           grey(1, 10, 11).described("ImageJ=1.53t\nimages=4000\nslices=4000\n"),
		"counted in two ways":              page.described("ImageJ=1.53t\nimages=2\nslices=4\n"),
		"behind a strip of another length": page.with(map[uint16]any{tagStripBytes: uint32(3)}),
		"behind strips that are apart": func() sheet {
			page := inStrips.with(nil)
			page.blocks = [][]byte{{10, 0}, {11, 20, 21, 30, 31, 40, 41}}
			return page
		}(),
		"behind a strip that was never written": func() sheet {
			page := page.with(map[uint16]any{tagStripBytes: nil})
			page.blocks = [][]byte{nil}
			return page
		}(),
		"where the page itself is": grey(1, 10, 11).described(description + strings.Repeat("a", 100)),
	} {
		picture := only(t, plain.file(page))
		if picture.Size[2] != 1 || !slices.Equal(picture.Notes, []string{"metadata:ignored"}) {
			t.Errorf("%s: the size is %v and the notes are %v", name, picture.Size, picture.Notes)
		}
	}
}

func TestPlanesWithoutAPageHaveNoLevels(t *testing.T) {
	page := grey(2, 1, 2, 3, 4, 5, 6, 7, 8).with(map[uint16]any{tagHeight: uint32(2), tagStripBytes: uint32(4)})
	page.children = []sheet{grey(1, 7)}
	is(t, "the number of levels of a page", len(only(t, plain.file(page)).Levels), 2)
	picture := only(t, plain.file(page.described("ImageJ=1.53t\nimages=2\nslices=2\n")))
	is(t, "the number of levels if a plane follows it", len(picture.Levels), 1)
	is(t, "the planes", all(t, picture, 0), []byte{1, 2, 3, 4, 5, 6, 7, 8})
}

func TestPlanesMayFollowUpToTheEndOfTheFile(t *testing.T) {
	file := plain.file(grey(1, 0).described("ImageJ=1.53t\nimages=4\nslices=4\n"))
	little.PutUint32(entryOf(t, file, 0, tagStripOffsets)[8:], uint32(len(file)))
	file = append(file, 1, 2, 3, 4)
	is(t, "the planes", all(t, only(t, file), 0), []byte{1, 2, 3, 4})
	is(t, "the notes if one is not there", only(t, file[:len(file)-1]).Notes, []string{"metadata:ignored"})
}

func TestImageJMayCountTheSamplesOfAPixelAsChannels(t *testing.T) {
	lines := "ImageJ=1.53t\nimages=2\nchannels=3\nslices=2\n"
	picture := only(t, plain.file(pixel(rgb, 1, 2, 3).described(lines), pixel(rgb, 4, 5, 6)))
	is(t, "the size", picture.Size, [5]int64{1, 3, 2, 1, 1})
	is(t, "the planes", firsts(t, picture), []byte{1, 4, 2, 5, 3, 6})
	is(t, "the notes", len(picture.Notes), 0)

	apart := pixel(rgb).with(map[uint16]any{tagSamples: uint16(3), tagPlanar: uint16(2)})
	apart.blocks = [][]byte{{1}, {2}, {3}}
	picture = only(t, plain.file(apart.described("ImageJ=1.53t\nimages=3\nchannels=3\n")))
	is(t, "the size if they are apart", picture.Size, [5]int64{1, 3, 1, 1, 1})
	is(t, "the notes", len(picture.Notes), 0)

	// Here they are really channels, each with a page of three samples.
	picture = only(t, plain.file(pixel(rgb, 1, 2, 3).described("ImageJ=1.53t\nimages=3\nchannels=3\n"), pixel(rgb, 4, 5, 6), pixel(rgb, 7, 8, 9)))
	is(t, "the size of three pages", picture.Size, [5]int64{1, 9, 1, 1, 1})
	picture = only(t, plain.file(grey(1, 1).described("ImageJ=1.53t\nimages=2\nslices=2\n"), grey(1, 2)))
	is(t, "the size without colours", picture.Size, [5]int64{1, 1, 2, 1, 1})
}

func TestImageJPixelsAreAsLargeAsTheResolutionSays(t *testing.T) {
	resolution := map[uint16]any{tagXResolution: [2]uint32{4, 1}, tagYResolution: [2]uint32{10, 5}}
	oblong := map[uint16]any{
		tagXResolution: [2]uint32{4, 1}, tagYResolution: [2]uint32{10, 5}, tagResolutionUnit: uint16(1),
	}
	inCentimetres := map[uint16]any{
		tagXResolution: [2]uint32{40_000, 1}, tagYResolution: [2]uint32{20_000, 1}, tagResolutionUnit: uint16(3),
	}
	inInches := map[uint16]any{
		tagXResolution: [2]uint32{4, 1}, tagYResolution: [2]uint32{10, 5}, tagResolutionUnit: uint16(2),
	}
	forPrint := map[uint16]any{
		tagXResolution: [2]uint32{300, 1}, tagYResolution: [2]uint32{300, 1}, tagResolutionUnit: uint16(2),
	}
	for name, test := range map[string]struct {
		tags  map[uint16]any
		lines string
		want  *Spacing
	}{
		"in micrometres": {resolution, "unit=micron\nspacing=0.7\n",
			&Spacing{[3]float64{0.25, 0.5, 0.7}, [3]string{"micrometer", "micrometer", "micrometer"}}},
		"with a sign for the direction": {resolution, "unit=\\u00B5m\nspacing=-0.7\n",
			&Spacing{[3]float64{0.25, 0.5, 0.7}, [3]string{"micrometer", "micrometer", "micrometer"}}},
		"with several units": {resolution, "unit=um\nyunit=nm\nzunit=mm\nspacing=2\n",
			&Spacing{[3]float64{0.25, 0.5, 2}, [3]string{"micrometer", "nanometer", "millimeter"}}},
		"with a resolution for a centimetre": {inCentimetres, "unit=um\n",
			&Spacing{[3]float64{0.25, 0.5, 0}, [3]string{"micrometer", "micrometer", ""}}},
		"with a resolution for a centimetre, and depth": {inCentimetres, "unit=um\nspacing=2\n",
			&Spacing{[3]float64{0.25, 0.5, 2}, [3]string{"micrometer", "micrometer", "micrometer"}}},
		"with a resolution for a centimetre, and in nanometres": {inCentimetres, "unit=nm\n",
			&Spacing{[3]float64{0.000025, 0.00005, 0}, [3]string{"nanometer", "nanometer", ""}}},
		// macOS turns centimetres into inches when it saves a file again. Where ImageJ gave no unit it
		// writes an inch too, and leaves the number.
		"in centimetres, with a resolution for an inch": {inInches, "unit=cm\nspacing=2\n",
			&Spacing{[3]float64{0.635, 1.27, 2}, [3]string{"centimeter", "centimeter", "centimeter"}}},
		"in inches, with a resolution for a centimetre": {map[uint16]any{
			tagXResolution: [2]uint32{100 << 14, 254}, tagYResolution: [2]uint32{50 << 14, 254},
			tagResolutionUnit: uint16(3),
		}, "unit=inch\n", &Spacing{[3]float64{1.0 / (1 << 14), 2.0 / (1 << 14), 0}, [3]string{"inch", "inch", ""}}},
		"in micrometres, with a resolution for an inch": {inInches, "unit=um\n",
			&Spacing{[3]float64{0.25, 0.5, 0}, [3]string{"micrometer", "micrometer", ""}}},
		"in micrometres, for a print": {forPrint, "unit=um\nspacing=2\n",
			&Spacing{[3]float64{0, 0, 2}, [3]string{"", "", "micrometer"}}},
		"in centimetres, for a print": {forPrint, "unit=cm\n", nil},
		"in inches, for a print":      {forPrint, "unit=inch\n", nil},
		"in inches, finer than a print": {map[uint16]any{
			tagXResolution: [2]uint32{4096, 1}, tagYResolution: [2]uint32{8192, 1}, tagResolutionUnit: uint16(2),
		}, "unit=inch\nspacing=0.25\n",
			&Spacing{[3]float64{1.0 / 4096, 1.0 / 8192, 0.25}, [3]string{"inch", "inch", "inch"}}},
		"in centimetres, finer than a print": {map[uint16]any{
			tagXResolution: [2]uint32{4096, 1}, tagYResolution: [2]uint32{4096, 1}, tagResolutionUnit: uint16(2),
		}, "unit=cm\n", &Spacing{[3]float64{2.54 / 4096, 2.54 / 4096, 0}, [3]string{"centimeter", "centimeter", ""}}},
		"with an inch along y": {resolution, "unit=um\nyunit=\"\n",
			&Spacing{[3]float64{0.25, 0, 0}, [3]string{"micrometer", "", ""}}},
		"with a resolution that is no fraction": {map[uint16]any{tagXResolution: uint32(4), tagYResolution: []uint32{5, 6}}, "unit=um\n", nil},
		"without a unit":                        {nil, "spacing=4\n", &Spacing{Step: [3]float64{1, 1, 4}}},
		"in pixels":                             {nil, "unit=pixel\nspacing=0.5\n", &Spacing{Step: [3]float64{1, 1, 0.5}}},
		"in pixels, and on paper":               {resolution, "unit=pixel\nspacing=2\n", &Spacing{Step: [3]float64{1, 1, 2}}},
		"in oblong pixels":                      {oblong, "unit=Pixels\nspacing=2\n", &Spacing{Step: [3]float64{0.25, 0.5, 2}}},
		"in pixels that are cubes":              {nil, "unit=pixel\nspacing=1\n", nil},
		"in a unit that is not known":           {oblong, "unit=furlong\nspacing=2\n", nil},
		"without resolution":                    {nil, "unit=um\n", nil},
	} {
		page := grey(1, 1).with(test.tags).described("ImageJ=1.53t\n" + test.lines)
		is(t, name, only(t, plain.file(page)).Spacing, test.want)
	}
	made := grey(1, 1).with(forPrint).described("ImageJ=1.53t\nunit=um\n")
	is(t, "the notes of a picture for a print", only(t, plain.file(made)).Notes, []string{"space:ignored"})
	// Elsewhere the resolution is about printing.
	is(t, "without ImageJ", only(t, plain.file(grey(1, 1).with(resolution))).Spacing, (*Spacing)(nil))
}

// ImageJ takes the inch from any file with dots per inch, and most of those are about paper.
func TestAnInchOfImageJCountsLikeThatOfThePage(t *testing.T) {
	for dots, isMeasured := range map[uint32]bool{
		0: false, 1: false, 72: false, 300: false, 2400: false, 2540: false, 2541: true, 50_800: true,
	} {
		for unit, resolution := range map[uint16][2]uint32{
			perNothing: {dots, 1}, perInch: {dots, 1}, perCentimetre: {100 * dots, 254},
		} {
			name := fmt.Sprintf("%d dots per inch, with the unit %d", dots, unit)
			page := grey(1, 1).with(map[uint16]any{
				tagXResolution: resolution, tagYResolution: resolution, tagResolutionUnit: unit,
			})
			is(t, name+": whether the page has a distance",
				only(t, plain.file(page)).Spacing != nil, isMeasured && unit != perNothing)
			picture := only(t, plain.file(page.described("ImageJ=1.53t\nunit=inch\n")))
			is(t, name+": whether ImageJ has one", picture.Spacing != nil, isMeasured)
			is(t, name+": whether nothing is said", len(picture.Notes) == 0, isMeasured)
		}
	}
	// It is the coarser distance that shows what a resolution is about.
	page := grey(1, 1).described("ImageJ=1.53t\nunit=inch\n").with(map[uint16]any{
		tagXResolution: [2]uint32{50_800, 1}, tagYResolution: [2]uint32{72, 1}, tagResolutionUnit: uint16(2),
	})
	is(t, "the distances if only one is fine", only(t, plain.file(page)).Spacing, (*Spacing)(nil))
}

// A resolution in centimetres may come from a program that has turned dots per inch into it, or from
// somebody with a ruler.
func TestACentimetreOfImageJCountsUnlessItIsAnInch(t *testing.T) {
	for name, test := range map[string]struct {
		x, y       [2]uint32
		unit       uint16
		isMeasured bool
	}{
		"72 dots per inch":              {[2]uint32{7200, 254}, [2]uint32{7200, 254}, perCentimetre, false},
		"300 dots per inch":             {[2]uint32{30000, 254}, [2]uint32{30000, 254}, perCentimetre, false},
		"300 dots per inch, rounded":    {[2]uint32{118, 1}, [2]uint32{118, 1}, perCentimetre, false},
		"200 and 100 dots per inch":     {[2]uint32{20000, 254}, [2]uint32{10000, 254}, perCentimetre, false},
		"nearly 300 dots per inch":      {[2]uint32{1177, 10}, [2]uint32{1177, 10}, perCentimetre, true},
		"100 samples in a centimetre":   {[2]uint32{100, 1}, [2]uint32{100, 1}, perCentimetre, true},
		"300 dots per inch only across": {[2]uint32{30000, 254}, [2]uint32{100, 1}, perCentimetre, true},
		// Whoever wrote this did not take it from the page.
		"without a unit in the page": {[2]uint32{30000, 254}, [2]uint32{30000, 254}, perNothing, true},
	} {
		tags := map[uint16]any{tagXResolution: test.x, tagYResolution: test.y, tagResolutionUnit: test.unit}
		page := grey(1, 1).described("ImageJ=1.53t\nimages=2\nslices=2\nunit=cm\nspacing=0.5\n").with(tags)
		picture := only(t, plain.file(page, grey(1, 2)))
		is(t, name+": whether there is a distance", picture.Spacing != nil, test.isMeasured)
		is(t, name+": whether nothing is said", len(picture.Notes) == 0, test.isMeasured)
		if test.isMeasured {
			is(t, name+": the unit", picture.Spacing.Unit, [3]string{"centimeter", "centimeter", "centimeter"})
		}
		page = page.described("ImageJ=1.53t\nimages=2\nslices=2\nunit=cm\nzunit=um\nspacing=0.5\n")
		is(t, name+": the distance of slices in another unit",
			only(t, plain.file(page, grey(1, 2))).Spacing.Step[2], 0.5)
	}
}

func TestSlicesHaveNoDistanceInTheInchesOfAPrint(t *testing.T) {
	for lines, want := range map[string]*Spacing{
		"unit=inch\n":                          nil,
		"unit=inch\nspacing=0.5\n":             nil,
		"unit=inch\nspacing=-0.5\n":            nil,
		"unit=Inches\nzunit=in\nspacing=0.5\n": nil,
		// This one somebody has chosen.
		"unit=inch\nzunit=um\nspacing=0.5\n": {[3]float64{0, 0, 0.5}, [3]string{"", "", "micrometer"}},
	} {
		pages := []sheet{grey(1, 1), grey(1, 2)}
		pages[0] = pages[0].described("ImageJ=1.53t\nimages=2\nslices=2\n" + lines).with(map[uint16]any{
			tagXResolution: [2]uint32{72, 1}, tagYResolution: [2]uint32{72, 1}, tagResolutionUnit: uint16(2),
		})
		picture := only(t, plain.file(pages...))
		is(t, lines, picture.Spacing, want)
		is(t, lines+": the notes", picture.Notes, []string{"space:ignored"})
	}
}

// ImageJ writes the distance of the planes only if it is not 1.
func TestImageJPlanesAreOneUnitApartUnlessItSaysMore(t *testing.T) {
	apart := func(z float64, unit string) *Spacing {
		return &Spacing{[3]float64{0.25, 0.5, z}, [3]string{"micrometer", "micrometer", unit}}
	}
	for lines, want := range map[string]*Spacing{
		"slices=4\nunit=micron\n":              apart(1, "micrometer"),
		"unit=micron\n":                        apart(1, "micrometer"), // Without a word about axes they are slices.
		"slices=2\nframes=2\nunit=micron\n":    apart(1, "micrometer"),
		"slices=4\nunit=micron\nzunit=nm\n":    apart(1, "nanometer"),
		"slices=4\nunit=micron\nspacing=0.7\n": apart(0.7, "micrometer"),
		"slices=4\nunit=micron\nspacing=?\n":   apart(0, ""),
		"frames=4\nunit=micron\n":              apart(0, ""),
		"channels=4\nunit=micron\n":            apart(0, ""),
		"slices=4\nunit=pixel\n":               nil,
	} {
		pages := []sheet{grey(1, 1), grey(1, 2), grey(1, 3), grey(1, 4)}
		pages[0] = pages[0].described("ImageJ=1.53t\nimages=4\n" + lines).
			with(map[uint16]any{tagXResolution: [2]uint32{4, 1}, tagYResolution: [2]uint32{2, 1}})
		is(t, lines, only(t, plain.file(pages...)).Spacing, want)
	}
}

func TestImageJGivesTheTimeBetweenFrames(t *testing.T) {
	picture := only(t, counted(4, "ImageJ=1.53t\nimages=4\nframes=4\nfinterval=0.5\n"))
	is(t, "the interval", picture.Interval, &Interval{0.5, "second"})
	picture = only(t, counted(4, "ImageJ=1.53t\nimages=4\nframes=4\nfinterval=2\ntunit=min\n"))
	is(t, "the interval in minutes", picture.Interval, &Interval{2, "minute"})
}

func TestImageJSaysWhatASampleStandsFor(t *testing.T) {
	const signed = "cf=0\nc0=-32768.0\nc1=1.0\nvunit=Gray Value\n"
	for lines, want := range map[string]*Scale{
		signed: {Slope: 1, Intercept: -32768},
		"cf=0\nc0=-273.15\nc1=4.0E-2\nvunit=\\u00B0C\nzeroclip=false\n": {Slope: 0.04, Intercept: -273.15, Unit: "\u00b0C"},
		"cf=0\nc0=0.0\nc1=-1.0\n": {Slope: -1},
		"cf=0\nvunit=counts\n":    {Slope: 1, Unit: "counts"},
		"vunit=counts\n":          {Slope: 1, Unit: "counts"},
		// These say nothing.
		"cf=0\nc0=0.0\nc1=1.0\nvunit=Gray Value\n":       nil,
		"cf=0\nvunit=Gray Value\n":                       nil,
		"cf=20\nvunit=Gray Value\n":                      nil,
		"vunit=" + strings.Repeat("m", maxUnit+1) + "\n": nil,
		"": nil,
	} {
		picture := only(t, counted(2, "ImageJ=1.53t\nimages=2\n"+lines))
		is(t, "the scale of "+lines, picture.Scale, want)
		is(t, "the notes", len(picture.Notes), 0)
	}
	for name, lines := range map[string]string{
		"a curve":                 "cf=3\nc0=1.0\nc1=2.0\nc2=3.0\nvunit=OD\n",
		"optical density":         "cf=21\nvunit=Uncalibrated OD\n",
		"a line that ends at 0":   "cf=0\nc0=-10.0\nc1=1.0\nzeroclip=true\n",
		"a flat line":             "cf=0\nc0=-10.0\nc1=0.0\n",
		"a line without a slope":  "cf=0\nc0=-10.0\n",
		"a slope without a limit": "cf=0\nc0=1.0\nc1=Infinity\n",
		"a start that is none":    "cf=0\nc0=NaN\nc1=1.0\n",
	} {
		picture := only(t, counted(1, "ImageJ=1.53t\nimages=1\n"+lines))
		is(t, "the scale of "+name, picture.Scale, (*Scale)(nil))
		is(t, "the notes of "+name, picture.Notes, []string{"values:calibration-ignored"})
	}

	// ImageJ moves samples with a sign up before it looks at the line.
	page := grey(1, 0, 0).described("ImageJ=1.53t\nimages=1\n" + signed).
		with(map[uint16]any{tagHeight: uint32(1), tagBits: uint16(16), tagFormat: uint16(2)})
	is(t, "the scale of samples with a sign", only(t, plain.file(page)).Scale, (*Scale)(nil))
	coloured := pixel(rgb, 1, 2, 3).described("ImageJ=1.53t\nimages=1\n" + signed)
	is(t, "the scale of colours", only(t, plain.file(coloured)).Scale, (*Scale)(nil))
}
