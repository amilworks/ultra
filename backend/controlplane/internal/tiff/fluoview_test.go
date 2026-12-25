package tiff

import (
	"math"
	"slices"
	"strings"
	"testing"
)

// along is an axis of FluoView without a distance.
func along(name string, count int64) fluoViewAxis { return fluoViewAxis{name: name, count: count} }

// ofAPixel begins the axes of a page with a single pixel.
func ofAPixel(axes ...fluoViewAxis) []fluoViewAxis {
	return append([]fluoViewAxis{along("X ", 1), along("Y ", 1)}, axes...)
}

// fluoView is the header of FluoView for up to ten axes.
func (form form) fluoView(axes ...fluoViewAxis) []byte {
	header := make([]byte, 284)
	text := func(text string, bytes int) {
		header = append(append(header, text...), make([]byte, bytes-len(text))...)
	}
	for len(axes) < 10 {
		axes = append(axes, along("", 1))
	}
	for _, axis := range axes {
		text(axis.name, 16)
		header = form.order.AppendUint32(header, uint32(axis.count))
		header = form.order.AppendUint64(header, math.Float64bits(-9)) // where the first one lies
		header = form.order.AppendUint64(header, math.Float64bits(axis.step))
		text(axis.unit, 64)
	}
	return header
}

// ofFluoView makes a file with a header and pages of one pixel, which have the samples 0, 1, 2 and so on.
func (form form) ofFluoView(pages int, header []byte) []byte {
	sheets := make([]sheet, pages)
	for i := range sheets {
		sheets[i] = grey(1, byte(i))
	}
	sheets[0] = sheets[0].with(map[uint16]any{tagFluoView: header})
	return form.file(sheets...)
}

func TestPagesOfFluoViewRunThroughOneAxisAfterTheOther(t *testing.T) {
	for name, test := range map[string]struct {
		axes   []fluoViewAxis
		size   [3]int64 // t c z
		planes []byte   // in this order
	}{
		"slices, then channels": {
			ofAPixel(along("Z ", 3), along("Ch", 2)), [3]int64{1, 2, 3}, []byte{0, 1, 2, 3, 4, 5},
		},
		"channels, then slices": {
			ofAPixel(along("Ch", 2), along("Z ", 3)), [3]int64{1, 2, 3}, []byte{0, 2, 4, 1, 3, 5},
		},
		"slices, time points and channels": {
			ofAPixel(along("Z", 2), along("T", 3), along("Ch", 2)),
			[3]int64{3, 2, 2}, []byte{0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11},
		},
		"other names": {
			ofAPixel(along("Wavelength", 2), along("Time", 3)), [3]int64{3, 2, 1}, []byte{0, 1, 2, 3, 4, 5},
		},
		"axes that are not used": {
			ofAPixel(along("T", 1), along("Z", 2), along("XY", 1), along("", 0), along("Event", -5), along("Ch", 2)),
			[3]int64{1, 2, 2}, []byte{0, 1, 2, 3},
		},
		"a single page": {ofAPixel(), [3]int64{1, 1, 1}, []byte{0}},
	} {
		for how, form := range forms {
			picture := only(t, form.ofFluoView(len(test.planes), form.fluoView(test.axes...)))
			is(t, name+", "+how+": the size", [3]int64(picture.Size[:3]), test.size)
			is(t, name+", "+how+": the planes", firsts(t, picture), test.planes)
			is(t, name+", "+how+": the notes", len(picture.Notes), 0)
		}
	}
}

func TestFluoViewSaysHowFarThingsLieApart(t *testing.T) {
	const um = "micrometer"
	fine := map[uint16]any{
		tagXResolution: [2]uint32{20_000, 1}, tagYResolution: [2]uint32{20_000, 1}, tagResolutionUnit: uint16(3),
	}
	for name, test := range map[string]struct {
		steps    [4]float64 // along x, y and z, and between time points
		units    [4]string
		tags     map[uint16]any
		want     *Spacing
		interval *Interval
		notes    []string
	}{
		"in several units": {
			[4]float64{0.25, 0.5, 700, 2.5}, [4]string{"um", "\xb5m", "nm ", "s"}, fine,
			&Spacing{[3]float64{0.25, 0.5, 700}, [3]string{um, um, "nanometer"}}, &Interval{2.5, "second"}, nil,
		},
		"from the top to the bottom": {
			[4]float64{0.25, 0.25, -2}, [4]string{"microns", "microns", "microns"}, nil,
			&Spacing{[3]float64{0.25, 0.25, 2}, [3]string{um, um, um}}, nil, nil,
		},
		"with numbers that are no distances": {
			[4]float64{0, math.NaN(), math.Inf(1), math.Inf(1)}, [4]string{"um", "um", "um", "s"}, nil, nil, nil, nil,
		},
		"where only the page says it": {
			[4]float64{}, [4]string{}, fine, &Spacing{[3]float64{0.5, 0.5, 0}, [3]string{um, um, ""}}, nil, nil,
		},
		"in units that nobody knows": {
			[4]float64{1, 1, 1, 1}, [4]string{"furlong", "furlong", "furlong", "furlong"}, fine,
			nil, nil, []string{"space:ignored"},
		},
		"in units without an end": {
			[4]float64{0.25, 0.25}, [4]string{strings.Repeat("m", 64), "um" + strings.Repeat(" ", 62)}, nil,
			&Spacing{[3]float64{0, 0.25, 0}, [3]string{"", um, ""}}, nil, []string{"space:ignored"},
		},
	} {
		axes := ofAPixel(along("Z"+strings.Repeat(" ", 15), 2), along("T", 2))
		for i := range axes {
			axes[i].step, axes[i].unit = test.steps[i], test.units[i]
		}
		pages := []sheet{grey(1, 0), grey(1, 1), grey(1, 2), grey(1, 3)}
		pages[0] = pages[0].with(test.tags).with(map[uint16]any{tagFluoView: plain.fluoView(axes...)})
		picture := only(t, plain.file(pages...))
		is(t, name+": the size", picture.Size, [5]int64{2, 1, 2, 1, 1})
		is(t, name+": the distances", picture.Spacing, test.want)
		is(t, name+": the time between them", picture.Interval, test.interval)
		is(t, name+": the notes", picture.Notes, test.notes)
	}
}

func TestAHeaderOfFluoViewThatCannotBeTrueIsIgnored(t *testing.T) {
	good := plain.fluoView(ofAPixel(along("Z", 2), along("Ch", 2))...)
	is(t, "the size of one that is true", only(t, plain.ofFluoView(4, good)).Size, [5]int64{1, 2, 2, 1, 1})
	broken := map[string][]byte{
		"a byte less than usual": good[:len(good)-1],
		"nothing about the axes": good[:200],
		"next to nothing":        {0},
	}
	for name, axes := range map[string][]fluoViewAxis{
		"more planes than pages":  ofAPixel(along("Z", 5)),
		"fewer planes than pages": ofAPixel(along("Z", 3)),
		"no planes":               ofAPixel(along("Z", 0)),
		"fewer planes than none":  ofAPixel(along("Z", -4)),
		"two sizes below zero":    ofAPixel(along("Z", -2), along("Ch", -2)),
		// Their product is 4 if only its lowest 64 bits count.
		"far too many planes":     ofAPixel(along("Z", 2147418113), along("T", 429509837), along("Ch", 20)),
		"an axis twice":           ofAPixel(along("Z", 2), along("Z", 2)),
		"an axis by two names":    ofAPixel(along("T", 2), along("Time", 2)),
		"places of the stage":     ofAPixel(along("Z", 2), along("XY", 2)),
		"an axis without a name":  ofAPixel(along("Z", 2), along("", 2)),
		"a name without an end":   ofAPixel(along(strings.Repeat("Z", 16), 4)),
		"a wider page":            {along("X", 2), along("Y", 1), along("Z", 4)},
		"a higher page":           {along("X", 1), along("Y", 2), along("Z", 4)},
		"no axis along a row":     {along("T", 1), along("Y", 1), along("Z", 4)},
		"no axis along a column":  {along("X", 1), along("T", 1), along("Z", 4)},
		"a page without a height": {along("X", 1), along("Z", 4)},
	} {
		broken[name] = plain.fluoView(axes...)
	}
	for name, header := range broken {
		picture := only(t, plain.ofFluoView(4, header))
		is(t, name+": the size", picture.Size, [5]int64{1, 1, 4, 1, 1})
		is(t, name+": the planes", firsts(t, picture), []byte{0, 1, 2, 3})
		is(t, name+": the notes", picture.Notes, []string{"metadata:ignored"})
	}

	file := plain.ofFluoView(4, good)
	little.PutUint32(entryOf(t, file, 0, tagFluoView)[8:], uint32(len(file)-len(good)+1))
	is(t, "the notes if the header is not in the file", only(t, file).Notes, []string{"metadata:ignored"})

	first := grey(1, 1).with(map[uint16]any{tagFluoView: plain.fluoView(ofAPixel(along("Z", 2))...)})
	pictures := opened(t, plain.file(first, grey(2, 1, 1))).Pictures
	is(t, "the number of pictures if the second page is larger", len(pictures), 2)
	is(t, "the notes of the first", pictures[0].Notes, []string{"metadata:ignored"})

	// The planes of ImageJ may lie behind the only page, but not those of FluoView.
	page := grey(1, 0).with(map[uint16]any{tagStripBytes: uint32(1), tagFluoView: good})
	page.blocks = [][]byte{{0, 1, 2, 3}}
	is(t, "the size of a single page", only(t, plain.file(page)).Size, [5]int64{1, 1, 1, 1, 1})
}

func TestATextAboutThePagesGoesBeforeTheHeaderOfFluoView(t *testing.T) {
	for text, want := range map[string][5]int64{
		ome(twoByTwo, `<TiffData/>`):              {1, 2, 2, 1, 1},
		"[Acquisition Parameters]\r\nDwell=2.0\r": {1, 1, 4, 1, 1},
	} {
		pages := slices.Repeat([]sheet{grey(1, 1)}, 4)
		pages[0] = pages[0].described(text).with(map[uint16]any{tagFluoView: plain.fluoView(ofAPixel(along("Z", 4))...)})
		picture := only(t, plain.file(pages...))
		is(t, "the size", picture.Size, want)
		is(t, "the notes", len(picture.Notes), 0)
	}
}
