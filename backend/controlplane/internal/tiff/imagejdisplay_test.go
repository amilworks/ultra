package tiff

import (
	"fmt"
	"math"
	"slices"
	"testing"
)

func TestTheDisplayOfImageJ(t *testing.T) {
	picture := only(t, testFile(t, "imagej-display"))
	is(t, "the channels", picture.Channels, []Channel{
		{Color: "#0000ff", Range: [2]float64{100, 3000}},
		{Color: "#00ff00", Range: [2]float64{200.5, 2500}},
		{Color: "#ffffff", Range: [2]float64{0, 4095}},
		{}, // It has several colours, and a range that is none.
	})
	is(t, "the notes", picture.Notes, []string{"photometric:palette-ignored"})
	is(t, "the spacing", picture.Spacing, &Spacing{Step: [3]float64{1, 1, 4}})
}

func TestTheDisplayRangeOfASingleChannel(t *testing.T) {
	for name, test := range map[string]struct {
		lines  string
		format uint16
		want   []Channel
	}{
		"without a sign": {"min=100.0\nmax=900.5\n", 1, []Channel{{Range: [2]float64{100, 900.5}}}},
		"with a sign":    {"min=32000\nmax=33000\n", 2, []Channel{{Range: [2]float64{-768, 232}}}},
		"of one number":  {"min=5\nmax=5\n", 1, nil},
		"that is none":   {"min=-Infinity\nmax=NaN\n", 1, nil},
	} {
		page := grey(1, 1, 2).with(map[uint16]any{tagBits: uint16(16), tagHeight: uint32(1), tagFormat: test.format})
		is(t, name, only(t, plain.file(page.described("ImageJ=1.53t\n"+test.lines))).Channels, test.want)
	}
}

// partsOfImageJ are the two tags that ImageJ writes for the palettes and ranges of two channels.
func partsOfImageJ() (lengths []uint32, parts []byte) {
	parts = []byte("JIJI" + "stul\x02\x00\x00\x00" + "gnar\x01\x00\x00\x00")
	lengths = []uint32{uint32(len(parts)), imageJPalette, imageJPalette, 32}
	for _, brightest := range [][3]int{{0, 0, 255}, {0, 255, 0}} {
		for _, most := range brightest {
			for i := range 256 {
				parts = append(parts, byte(i*most/255))
			}
		}
	}
	for _, limit := range []uint64{0, 0x4059000000000000, 0, 0x4069000000000000} { // 0, 100, 0, 200
		parts = little.AppendUint64(parts, limit)
	}
	return lengths, parts
}

// part is a kind of thing that ImageJ has in its tag, by a name of four letters.
type part struct {
	name   string
	values [][]byte
}

// tagsOfImageJ are the two tags that ImageJ writes for some parts.
func tagsOfImageJ(parts ...part) map[uint16]any {
	lengths, list, values := []uint32{0}, []byte("JIJI"), []byte(nil)
	for _, part := range parts {
		name := []byte(part.name)
		slices.Reverse(name)
		list = little.AppendUint32(append(list, name...), uint32(len(part.values)))
		for _, value := range part.values {
			lengths = append(lengths, uint32(len(value)))
			values = append(values, value...)
		}
	}
	lengths[0] = uint32(len(list))
	return map[uint16]any{tagImageJLengths: lengths, tagImageJParts: append(list, values...)}
}

func TestWhatImageJHasAboutAChannelMakesItOne(t *testing.T) {
	const count = 8
	ranges := func(last float64) part {
		var limits []byte
		for i := range count {
			most := 200.0
			if i == count-1 {
				most = last
			}
			limits = little.AppendUint64(little.AppendUint64(limits, 0), math.Float64bits(most))
		}
		return part{"rang", [][]byte{limits}}
	}
	labels := make([][]byte, count)
	named := slices.Clone(labels)
	named[3] = []byte("G\x00F\x00P\x00")
	for name, test := range map[string]struct {
		parts   []part
		isDepth bool
	}{
		"nothing":                 {nil, true},
		"notes about the picture": {[]part{{"info", [][]byte{[]byte("a\x00")}}}, true},
		// ImageJ writes this for every picture with channels.
		"one range for all":         {[]part{ranges(200)}, true},
		"names that are empty":      {[]part{{"labl", labels}, ranges(200)}, true},
		"a range of its own":        {[]part{ranges(300)}, false},
		"a name":                    {[]part{{"labl", named}, ranges(200)}, false},
		"palettes":                  {[]part{{"luts", slices.Repeat([][]byte{make([]byte, imageJPalette)}, count)}}, false},
		"a name behind other parts": {[]part{{"info", [][]byte{nil, make([]byte, 1<<10)}}, {"labl", named}}, false},
		"ranges for fewer channels": {[]part{{"rang", [][]byte{ranges(300).values[0][16:]}}}, true},
	} {
		pages := make([]sheet, count)
		for i := range pages {
			pages[i] = grey(1, byte(i))
		}
		pages[0] = pages[0].described(unnamed(count)).with(tagsOfImageJ(test.parts...))
		picture := only(t, plain.file(pages...))
		is(t, name+": whether they are slices", picture.Size == [5]int64{1, 1, count, 1, 1}, test.isDepth)
		is(t, name+": the planes", firsts(t, picture), []byte{0, 1, 2, 3, 4, 5, 6, 7})

		// What a tag says that is cut short is not known.
		tags := tagsOfImageJ(append(test.parts, part{"last", [][]byte{{1, 2}}})...)
		tags[tagImageJParts] = tags[tagImageJParts].([]byte)[:len(tags[tagImageJParts].([]byte))-1]
		pages[0] = pages[0].with(tags)
		is(t, name+", cut short: the size", only(t, plain.file(pages...)).Size, [5]int64{1, 1, count, 1, 1})
	}
}

func TestChannelsWithoutPagesNeedLittleMemory(t *testing.T) {
	const count = maxImageJParts + 1
	ranges := make([]byte, 16*count)
	for lines, size := range map[string][5]int64{
		"":              {1, count, 1, 1, 1},
		"spacing=0.5\n": {1, 1, count, 1, 1},
	} {
		text := fmt.Sprintf("ImageJ=1.53t\nimages=%d\nchannels=%[1]d\n", count)
		page := grey(1, 0).described(text + lines).with(tagsOfImageJ(part{"rang", [][]byte{ranges}}))
		page.tags[tagStripBytes], page.blocks = uint32(1), [][]byte{make([]byte, count)}
		file := plain.file(page)
		used := allocated(func() { is(t, "the size", only(t, file).Size, size) })
		if used > 1<<20 {
			t.Errorf("%d bytes were allocated for a picture of the size %v", used, size)
		}
	}
}

func TestPartsOfImageJThatAreNotAsExpectedAreMissing(t *testing.T) {
	want := []Channel{{Color: "#0000ff", Range: [2]float64{0, 100}}, {Color: "#00ff00", Range: [2]float64{0, 200}}}
	for name, test := range map[string]struct {
		change func(lengths []uint32, parts []byte) ([]uint32, []byte)
		want   []Channel
	}{
		"as they are": {func(lengths []uint32, parts []byte) ([]uint32, []byte) { return lengths, parts }, want},
		"with another name": {func(lengths []uint32, parts []byte) ([]uint32, []byte) {
			return lengths, append([]byte("XXXX"), parts[4:]...)
		}, nil},
		"cut short": {func(lengths []uint32, parts []byte) ([]uint32, []byte) {
			return lengths, parts[:len(parts)-1]
		}, nil},
		"with too few lengths": {func(lengths []uint32, parts []byte) ([]uint32, []byte) {
			return lengths[:3], parts
		}, nil},
		"with a list that is not there": {func(lengths []uint32, parts []byte) ([]uint32, []byte) {
			lengths[0] = 1 << 30
			return lengths, parts
		}, nil},
		"with a list of another length": {func(lengths []uint32, parts []byte) ([]uint32, []byte) {
			lengths[0]--
			return lengths, parts
		}, nil},
		"with a palette for one channel only": {func(lengths []uint32, parts []byte) ([]uint32, []byte) {
			parts[8] = 1
			return slices.Delete(lengths, 1, 2), slices.Delete(parts, 20, 20+imageJPalette)
		}, []Channel{{Range: [2]float64{0, 100}}, {Range: [2]float64{0, 200}}}},
		"with ranges for one channel only": {func(lengths []uint32, parts []byte) ([]uint32, []byte) {
			lengths[3] = 16
			return lengths, parts
		}, []Channel{{Color: "#0000ff"}, {Color: "#00ff00"}}},
	} {
		lengths, parts := test.change(partsOfImageJ())
		first := grey(1, 1).described("ImageJ=1.53t\nimages=2\nchannels=2\n").
			with(map[uint16]any{tagImageJLengths: lengths, tagImageJParts: parts})
		picture := only(t, plain.file(first, grey(1, 2)))
		is(t, name, picture.Channels, test.want)
		is(t, name+": the size", picture.Size, [5]int64{1, 2, 1, 1, 1})
	}
}
