package tiff

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// How programs write the parts of a colour that go from 0 to 255.
var (
	asImageJ = func(part float64) uint16 { return uint16(part) << 8 }
	rounded  = func(part float64) uint16 { return uint16(math.Round(part)) * 257 }
	in16Bits = func(part float64) uint16 { return uint16(math.Round(part * 257)) }
	in8Bits  = func(part float64) uint16 { return uint16(part) }
)

// shades is a palette from black to a colour.
func shades(count int, color [3]float64, write func(float64) uint16) []uint16 {
	colors := make([]uint16, 0, 3*count)
	for _, most := range color {
		for i := range count {
			colors = append(colors, write(most*float64(i)/float64(count-1)))
		}
	}
	return colors
}

func turned(colors []uint16) []uint16 {
	colors = slices.Clone(colors)
	for part := range slices.Chunk(colors, len(colors)/3) {
		slices.Reverse(part)
	}
	return colors
}

func TestShadesOfOneColourAreTheColourOfAChannel(t *testing.T) {
	green, orange, grey8 := [3]float64{0, 255, 0}, [3]float64{255, 140, 26}, [3]float64{255, 255, 255}
	for name, test := range map[string]struct {
		palette    []uint16
		color      string
		isNegative bool
	}{
		"green of ImageJ":   {shades(256, green, asImageJ), "#00ff00", false},
		"orange of ImageJ":  {shades(256, orange, asImageJ), "#ff8c1a", false},
		"orange, rounded":   {shades(256, orange, rounded), "#ff8c1a", false},
		"orange in 16 bits": {shades(256, orange, in16Bits), "#ff8c1a", false},
		"orange in 8 bits":  {shades(256, orange, in8Bits), "#ff8c1a", false},
		"a dark green":      {shades(256, [3]float64{0, 90, 0}, asImageJ), "#005a00", false},
		"green, turned":     {turned(shades(256, green, asImageJ)), "#00ff00", true},
		"grey":              {shades(256, grey8, asImageJ), "", false},
		"grey, turned":      {turned(shades(256, grey8, rounded)), "", true},
	} {
		page := grey(3, 7, 0, 255).with(map[uint16]any{tagPhotometric: uint16(palette), tagColorMap: test.palette})
		picture := only(t, plain.file(page))
		is(t, name+": the samples", all(t, picture, 0), []byte{7, 0, 255})
		is(t, name+": the number of channels", picture.Size[1], int64(1))
		is(t, name+": whether there are colours", picture.IsColor, false)
		is(t, name+": whether 0 is bright", picture.IsNegative, test.isNegative)
		is(t, name+": the notes", len(picture.Notes), 0)
		var channels []Channel
		if test.color != "" {
			channels = []Channel{{Color: test.color}}
		}
		is(t, name+": the channel", picture.Channels, channels)
	}

	large := grey(1, 0).with(map[uint16]any{
		tagBits: uint16(16), tagPhotometric: uint16(palette), tagColorMap: shades(1<<16, orange, in16Bits),
	})
	large.blocks = [][]byte{{2, 1}}
	picture := only(t, plain.file(large))
	is(t, "the kind of number", picture.Number, samples.Uint16)
	is(t, "the number", all(t, picture, 0), []byte{2, 1})
	is(t, "its colour", picture.Channels, []Channel{{Color: "#ff8c1a"}})
}

func TestTheColourInTheDescriptionComesFirst(t *testing.T) {
	page := grey(1, 5).with(map[uint16]any{
		tagPhotometric: uint16(palette), tagColorMap: shades(256, [3]float64{0, 255, 0}, asImageJ),
	})
	for channel, want := range map[string]Channel{
		`<Channel Name="DAPI"/>`:                  {Name: "DAPI", Color: "#00ff00"},
		`<Channel Name="DAPI" Color="65535"/>`:    {Name: "DAPI", Color: "#0000ff"},
		`<Channel Name="DAPI" Color="nonsense"/>`: {Name: "DAPI", Color: "#00ff00"},
	} {
		text := ome(`SizeX="1" SizeY="1" SizeZ="1" SizeC="1" SizeT="1" DimensionOrder="XYZCT" Type="uint8"`, channel+"<TiffData/>")
		picture := only(t, plain.file(page.described(text)))
		is(t, "the channel", picture.Channels, []Channel{want})
	}
}

func TestADamagedPaletteIsFoundWhenThePictureIsRead(t *testing.T) {
	page := grey(1, 5).with(map[uint16]any{tagPhotometric: uint16(palette), tagColorMap: make([]uint16, 3*256)})
	file := plain.file(page)
	// The palette is the last thing in the file besides the directory. Here it begins behind it.
	entry := bytes.Index(file, []byte{0x40, 0x01, 3, 0, 0, 3, 0, 0})
	binary.LittleEndian.PutUint32(file[entry+8:], uint32(len(file)))
	picture := only(t, file)
	if _, err := box(picture, 0, [5]int64{}, [5]int64{1, 1, 1, 1, 1}); !errors.Is(err, ErrDamaged) {
		t.Errorf("got the error %v", err)
	}
}

func TestAStackHasTheColourOfAllItsPages(t *testing.T) {
	red, blue := [3]float64{255, 0, 0}, [3]float64{0, 0, 255}
	page := func(sample byte, palettes []uint16) sheet {
		return grey(1, sample).with(map[uint16]any{tagPhotometric: uint16(3), tagColorMap: palettes})
	}
	colours := shades(256, red, asImageJ)
	colours[100] = 0
	for name, test := range map[string]struct {
		second   []uint16
		channels []Channel
		notes    []string
	}{
		"the same":       {shades(256, red, asImageJ), []Channel{{Color: "#ff0000"}}, nil},
		"another colour": {shades(256, blue, asImageJ), nil, []string{"photometric:palette-ignored"}},
		"several":        {colours, nil, []string{"photometric:palette-ignored"}},
	} {
		first := page(5, shades(256, red, asImageJ)).described("ImageJ=1.53t\nimages=2\nslices=2\n")
		picture := only(t, plain.file(first, page(6, test.second)))
		is(t, name+": the size", picture.Size, [5]int64{1, 1, 2, 1, 1})
		is(t, name+": the samples", all(t, picture, 0), []byte{5, 6})
		is(t, name+": the channel", picture.Channels, test.channels)
		is(t, name+": the notes", picture.Notes, test.notes)
	}
}

// coloured makes a page with a single number, for which a palette has a colour.
func coloured(number byte, colors []uint16) sheet {
	return grey(1, number).with(map[uint16]any{tagPhotometric: uint16(palette), tagColorMap: colors})
}

// inSlices describes some slices in every way in which a file can.
func inSlices(count int) map[string]string {
	return map[string]string{
		"OME": ome(fmt.Sprintf(`SizeX="1" SizeY="1" SizeT="1" SizeC="1" SizeZ="%d" DimensionOrder="XYZCT"`, count),
			`<TiffData/>`),
		"ImageJ":   fmt.Sprintf("ImageJ=1.53t\nimages=%d\nslices=%[1]d\n", count),
		"tifffile": fmt.Sprintf(`{"shape": [%d, 1, 1]}`, count),
	}
}

func TestPagesThatDifferOnlyInAPaletteBelongTogether(t *testing.T) {
	green := shades(256, [3]float64{0, 255, 0}, asImageJ)
	several := slices.Clone(green)
	several[100] = 0xff00
	for form, description := range inSlices(3) {
		for name, pages := range map[string][3]sheet{
			"the first is grey": {grey(1, 5), coloured(6, green), coloured(7, green)},
			"the last is grey":  {coloured(5, green), coloured(6, green), grey(1, 7)},
			"one has colours":   {coloured(5, several), grey(1, 6), coloured(7, green)},
		} {
			picture := only(t, plain.file(pages[0].described(description), pages[1], pages[2]))
			is(t, form+", "+name+": the size", picture.Size, [5]int64{1, 1, 3, 1, 1})
			is(t, form+", "+name+": the samples", all(t, picture, 0), []byte{5, 6, 7})
			is(t, form+", "+name+": the channel", len(picture.Channels), 0)
			is(t, form+", "+name+": the notes", picture.Notes, []string{"photometric:palette-ignored"})
		}

		// What else is different still counts.
		for name, pages := range map[string][2]sheet{
			"0 is white":    {grey(1, 5).with(map[uint16]any{tagPhotometric: uint16(whiteIsZero)}), coloured(6, green)},
			"with a sign":   {grey(1, 5).with(map[uint16]any{tagFormat: uint16(2)}), coloured(6, green)},
			"another size":  {grey(2, 5, 5), coloured(6, green)},
			"other colours": {pixel(rgb, 1, 2, 3), coloured(6, green)},
			"more bits": {grey(1, 5), coloured(6, shades(1<<16, [3]float64{0, 255, 0}, in16Bits)).
				with(map[uint16]any{tagBits: uint16(16)})},
		} {
			pictures := opened(t, plain.file(pages[0].described(inSlices(2)[form]), pages[1])).Pictures
			is(t, form+", "+name+": the notes", pictures[0].Notes, []string{"metadata:ignored"})
		}
	}

	pictures := opened(t, plain.file(grey(1, 5), coloured(6, green))).Pictures
	is(t, "the number of pictures without a description", len(pictures), 2)
	is(t, "the channel of the first", len(pictures[0].Channels), 0)
	is(t, "the channel of the second", pictures[1].Channels, []Channel{{Color: "#00ff00"}})
	is(t, "the notes", len(pictures[0].Notes)+len(pictures[1].Notes), 0)
}

// Bio-Formats gives a palette only to the channels that have a colour. OME-XML has their colours too.
func TestChannelsWithAndWithoutAPaletteAreAPicture(t *testing.T) {
	page := func(number byte, colors any) sheet {
		page := grey(1, 0).with(map[uint16]any{tagBits: uint16(16), tagColorMap: colors})
		page.blocks = [][]byte{{number, 1}}
		if colors != nil {
			page.tags[tagPhotometric] = uint16(palette)
		}
		return page
	}
	green, red := shades(1<<16, [3]float64{54, 255, 0}, in16Bits), shades(1<<16, [3]float64{255, 0, 0}, in16Bits)
	description := ome(`SizeX="1" SizeY="1" SizeT="1" SizeC="3" SizeZ="2" DimensionOrder="XYCZT" Type="uint16"`,
		`<Channel Name="405"/><Channel Name="488" Color="922681599"/><Channel Name="640" Color="-16776961"/><TiffData/>`)
	picture := only(t, plain.file(page(1, nil).described(description), page(2, green), page(3, red),
		page(4, nil), page(5, green), page(6, red)))
	is(t, "the size", picture.Size, [5]int64{1, 3, 2, 1, 1})
	is(t, "the kind of number", picture.Number, samples.Uint16)
	is(t, "the samples", all(t, picture, 0), []byte{1, 1, 4, 1, 2, 1, 5, 1, 3, 1, 6, 1})
	is(t, "the channels", picture.Channels,
		[]Channel{{Name: "405"}, {Name: "488", Color: "#36ff00"}, {Name: "640", Color: "#ff0000"}})
	is(t, "the notes", picture.Notes, []string{"photometric:palette-ignored"})
}

func TestTheLevelsOfAPageAreNumbersIfThePageIs(t *testing.T) {
	green := shades(256, [3]float64{0, 255, 0}, asImageJ)
	page := func(number byte, colors any) sheet {
		page, level := flat(4, 4, number), flat(2, 2, number+10)
		if colors != nil {
			tags := map[uint16]any{tagPhotometric: uint16(palette), tagColorMap: colors}
			page, level = page.with(tags), level.with(tags)
		}
		page.children = []sheet{level}
		return page
	}
	description := ome(`SizeX="4" SizeY="4" SizeT="1" SizeC="1" SizeZ="2" DimensionOrder="XYZCT"`, `<TiffData/>`)
	picture := only(t, plain.file(page(1, nil).described(description), page(2, green)))
	is(t, "the levels if one page has a palette", sizes(t, picture), [][3]int64{{4, 4, 1}, {2, 2, 11}})
	is(t, "the coarser level", all(t, picture, 1), []byte{11, 11, 11, 11, 12, 12, 12, 12})

	picture = only(t, plain.file(page(1, green)))
	is(t, "the levels in shades of a colour", sizes(t, picture), [][3]int64{{4, 4, 1}, {2, 2, 11}})
	is(t, "the channel", picture.Channels, []Channel{{Color: "#00ff00"}})
	picture = only(t, plain.file(page(1, turned(green))))
	is(t, "the levels in shades that are turned", sizes(t, picture), [][3]int64{{4, 4, 1}, {2, 2, 11}})
	is(t, "whether 0 is bright", picture.IsNegative, true)

	several := slices.Repeat([]uint16{0x1000}, 3*256)
	several[11] = 0x2000
	picture = only(t, plain.file(page(1, several)))
	is(t, "the levels in colours", sizes(t, picture), [][3]int64{{4, 4, 16}, {2, 2, 32}})
}

func TestLevelsThatArePagesAreNumbersIfTheFinestPagesAre(t *testing.T) {
	green := map[uint16]any{tagPhotometric: uint16(palette), tagColorMap: shades(256, [3]float64{0, 255, 0}, asImageJ)}
	picture := only(t, plain.file(flat(4, 4, 1).with(green), flat(2, 2, 11).with(green).reduced()))
	is(t, "the levels in shades of a colour", sizes(t, picture), [][3]int64{{4, 4, 1}, {2, 2, 11}})
	is(t, "the channel", picture.Channels, []Channel{{Color: "#00ff00"}})

	description := ome(`SizeX="4" SizeY="4" SizeT="1" SizeC="1" SizeZ="2" DimensionOrder="XYZCT"`, `<TiffData/>`)
	picture = only(t, plain.file(flat(4, 4, 1).with(green).described(description), flat(4, 4, 2),
		flat(2, 2, 11).with(green).reduced(), flat(2, 2, 12).with(green).reduced()))
	is(t, "the levels if one page has no palette", sizes(t, picture), [][3]int64{{4, 4, 1}, {2, 2, 11}})
	is(t, "the coarser level", all(t, picture, 1), []byte{11, 11, 11, 11, 12, 12, 12, 12})
}

// What is kept of a level for one page must not be taken for what another page shows of it.
func TestPagesMayShareALevelAndShowItDifferently(t *testing.T) {
	colors := shades(256, [3]float64{0, 255, 0}, asImageJ)
	colors[5] = 200 << 8
	withPalette := func(page sheet) sheet {
		return page.with(map[uint16]any{tagPhotometric: uint16(palette), tagColorMap: colors})
	}
	level := withPalette(packed(2, 2, 8, deflated([]byte{5, 5, 5, 5}), nil))
	numbers, inColor := []byte{5, 5, 5, 5}, []byte{200, 200, 200, 200, 5, 5, 5, 5, 0, 0, 0, 0}
	for name, test := range map[string]struct {
		first, second sheet
		want          [2][]byte
	}{
		"numbers, then colours": {flat(4, 4, 1), withPalette(flat(4, 4, 1)), [2][]byte{numbers, inColor}},
		"colours, then numbers": {withPalette(flat(4, 4, 1)), flat(4, 4, 1), [2][]byte{inColor, numbers}},
	} {
		// Where the level lies does not depend on what follows.
		test.first.children = []sheet{level}
		place := plain.order.Uint32(entryOf(t, plain.file(test.first), 0, tagChildren)[8:])
		pages := plain.file(test.first, test.second.with(map[uint16]any{tagChildren: place}))
		blocks := &kept{}
		for i, picture := range opened(t, pages).Pictures {
			got, size := make([]byte, len(test.want[i])), picture.Size
			size[3], size[4] = 2, 2
			if err := picture.Read(context.Background(), 1, [5]int64{}, size, got, blocks); err != nil {
				t.Errorf("%s: picture %d: %v", name, i, err)
			}
			is(t, fmt.Sprintf("%s: picture %d", name, i), got, test.want[i])
		}
		is(t, name+": how many blocks were unpacked", blocks.made, 2)
	}
}

func TestPagesThatAreAlikeOnlyInTheirColoursKeepThem(t *testing.T) {
	red := shades(256, [3]float64{255, 0, 0}, asImageJ)
	fine := coloured(0, shades(1<<16, [3]float64{255, 0, 0}, in16Bits)).with(map[uint16]any{tagBits: uint16(16)})
	fine.blocks = [][]byte{{0, 100}}
	for name, test := range map[string]struct {
		pages [2]sheet
		want  []byte
	}{
		"a palette, then colours":      {[2]sheet{coloured(200, red), pixel(rgb, 1, 2, 3)}, []byte{200, 1, 0, 2, 0, 3}},
		"colours, then a palette":      {[2]sheet{pixel(rgb, 1, 2, 3), coloured(200, red)}, []byte{1, 200, 2, 0, 3, 0}},
		"palettes of 8 and of 16 bits": {[2]sheet{coloured(200, red), fine}, []byte{200, 100, 0, 0, 0, 0}},
	} {
		picture := only(t, plain.file(test.pages[0], test.pages[1]))
		is(t, name+": the size", picture.Size, [5]int64{1, 3, 2, 1, 1})
		is(t, name+": whether there are colours", picture.IsColor, true)
		is(t, name+": the colours", all(t, picture, 0), test.want)
		is(t, name+": the notes", len(picture.Notes), 0)
	}
}

func TestABrokenPaletteOnlySpoilsItsOwnPage(t *testing.T) {
	for form, description := range inSlices(3) {
		picture := only(t, plain.file(grey(1, 5).described(description), coloured(6, make([]uint16, 3)), grey(1, 7)))
		is(t, form+": the size", picture.Size, [5]int64{1, 1, 3, 1, 1})
		for z, want := range []byte{5, 0, 7} {
			samples, err := box(picture, 0, [5]int64{0, 0, int64(z), 0, 0}, [5]int64{1, 1, 1, 1, 1})
			if want == 0 {
				if !errors.Is(err, ErrDamaged) {
					t.Errorf("%s: the broken page: %v", form, err)
				}
			} else if err != nil || samples[0] != want {
				t.Errorf("%s: slice %d: %v, %v", form, z, samples, err)
			}
		}
	}
}

func TestOtherPalettesStayColours(t *testing.T) {
	ramp := shades(256, [3]float64{255, 255, 255}, asImageJ)
	changed := func(place int, value uint16) []uint16 {
		colors := slices.Clone(ramp)
		colors[place] = value
		return colors
	}
	for name, colors := range map[string][]uint16{
		"nothing is black":        changed(0, 0x4000),
		"nothing is dark":         changed(255, 0x4000),
		"one shade is too bright": changed(100, 102<<8),
		"all are black":           make([]uint16, 3*256),
		"none is":                 slices.Repeat([]uint16{0x1000}, 3*256),
		"two colours": slices.Concat(
			shades(256, [3]float64{255, 0, 0}, asImageJ)[:256], turned(ramp)[:256], make([]uint16, 256)),
	} {
		page := grey(1, 100).with(map[uint16]any{tagPhotometric: uint16(palette), tagColorMap: colors})
		picture := only(t, plain.file(page))
		is(t, name+": whether there are colours", picture.IsColor, true)
		want := []byte{byte(colors[100] >> 8), byte(colors[256+100] >> 8), byte(colors[512+100] >> 8)}
		is(t, name+": the colour", all(t, picture, 0), want)
	}
	page := grey(1, 100).with(map[uint16]any{tagPhotometric: uint16(palette), tagColorMap: changed(100, 101<<8)})
	is(t, "one shade is a little brighter: whether there are colours", only(t, plain.file(page)).IsColor, false)
}
