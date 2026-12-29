package microscope

import (
	"bytes"
	"errors"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// varied gives every sample of the files in testdata a number of its own, as make.py does.
func varied(number samples.Number, t, c, z, y, x int64) int64 {
	count := x + 50*y + 3000*z + 20000*c + 90000*t
	if number == samples.Uint8 {
		return count % 251
	}
	return count % 65521
}

// expected returns a box of these numbers as Read should give it.
func expected(number samples.Number, first, size [5]int64) []byte {
	var box []byte
	for t := range size[0] {
		for c := range size[1] {
			for z := range size[2] {
				for y := range size[3] {
					for x := range size[4] {
						count := varied(number, first[0]+t, first[1]+c, first[2]+z, first[3]+y, first[4]+x)
						switch number {
						case samples.Uint8:
							box = add(box, uint8(count))
						case samples.Uint16:
							box = add(box, uint16(count))
						default:
							box = add(box, float32(count))
						}
					}
				}
			}
		}
	}
	return box
}

func TestFilesOfPylibCZIrwHaveTheSamplesThatWereWritten(t *testing.T) {
	for name, want := range map[string]struct {
		size     [5]int64
		number   samples.Number
		isPacked bool
	}{
		"tiles":          {[5]int64{2, 2, 2, 21, 34}, samples.Uint16, false},
		"zstd-u1":        {[5]int64{1, 1, 3, 30, 40}, samples.Uint8, true},
		"zstd-header-f4": {[5]int64{1, 1, 3, 30, 40}, samples.Float32, true},
		"zstd-split-u2":  {[5]int64{1, 1, 3, 30, 40}, samples.Uint16, true},
		"colors-u1":      {[5]int64{1, 3, 1, 11, 13}, samples.Uint8, false},
		"colors-u2-zstd": {[5]int64{1, 3, 1, 11, 13}, samples.Uint16, true},
	} {
		t.Run(name, func(t *testing.T) {
			picture := only(t, testFile(t, name))
			is(t, "the size", picture.Size, want.size)
			is(t, "the kind of samples", picture.Number, want.number)
			is(t, "whether it is packed", picture.Levels[0].IsPacked, want.isPacked)
			is(t, "whether it has colours", picture.IsColor, strings.HasPrefix(name, "colors"))
			compare := func(first, size [5]int64) {
				t.Helper()
				got, err := box(picture, 0, first, size)
				if err != nil || !bytes.Equal(got, expected(want.number, first, size)) {
					t.Fatalf("%v of %v has other samples, %v", size, first, err)
				}
			}
			compare([5]int64{}, want.size)
			random := rand.New(rand.NewPCG(1, 2))
			for range 50 {
				var first, some [5]int64
				for axis, length := range want.size {
					first[axis] = random.Int64N(length)
					some[axis] = 1 + random.Int64N(length-first[axis])
				}
				compare(first, some)
			}
		})
	}
}

func TestScenesArePicturesOfTheirOwn(t *testing.T) {
	pictures := opened(t, testFile(t, "scenes"))
	is(t, "the number of pictures", len(pictures), 2)
	is(t, "the first name", pictures[0].Name, "Scene 1")
	is(t, "the second name", pictures[1].Name, "Scene 2")
	is(t, "the first size", pictures[0].Size, [5]int64{1, 1, 1, 7, 9})
	is(t, "the second size", pictures[1].Size, [5]int64{1, 1, 1, 5, 6})
	is(t, "the first scene", all(t, pictures[0], 0), expected(samples.Uint8, [5]int64{}, pictures[0].Size))
	is(t, "the second scene", all(t, pictures[1], 0), expected(samples.Uint8, [5]int64{1}, pictures[1].Size))
}

func TestPicturesOfACZIFileAreCalledAfterWhatDiffers(t *testing.T) {
	scenes := `<Information><Image><Dimensions><S><Scenes><Scene Index="0" Name="A1"/><Scene Index="1" Name=""/></Scenes></S></Dimensions></Image></Information>`
	at := func(place string) tile { return tile{at: place, width: 1, height: 1} }
	for name, test := range map[string]struct {
		tiles []tile
		names []string
	}{
		"one scene":            {[]tile{at("S0"), at("S0 Z1")}, []string{""}},
		"scenes":               {[]tile{at("S1"), at("S0"), at("S2")}, []string{"A1", "Scene 2", "Scene 3"}},
		"scenes and views":     {[]tile{at("S0 V0"), at("S0 V1"), at("S1 V0")}, []string{"A1, View 1", "A1, View 2", "Scene 2, View 1"}},
		"views of one scene":   {[]tile{at("S1 V4"), at("S1 V2")}, []string{"View 3", "View 5"}},
		"sides of the light":   {[]tile{at("I0"), at("I1")}, []string{"Illumination 1", "Illumination 2"}},
		"blocks and rotations": {[]tile{at("B0 R0"), at("B1 R1")}, []string{"Rotation 1, Block 1", "Rotation 2, Block 2"}},
	} {
		var names []string
		for _, picture := range opened(t, cziOf(scenes, test.tiles...)) {
			names = append(names, picture.Name)
		}
		is(t, name, names, test.names)
	}
}

func TestTheTileWithTheHighestNumberLiesOnTop(t *testing.T) {
	low := tile{x: 0, width: 3, height: 1}.filled(1)
	high := tile{x: 2, width: 3, height: 1}.filled(2)
	placed := func(tile tile, at string) tile { tile.at = at; return tile }
	for name, test := range map[string]struct {
		tiles []tile
		want  []byte
	}{
		"in their order":                {[]tile{placed(low, "M0"), placed(high, "M1")}, []byte{1, 1, 2, 2, 2}},
		"in another order":              {[]tile{placed(high, "M1"), placed(low, "M0")}, []byte{1, 1, 2, 2, 2}},
		"the other one on top":          {[]tile{placed(high, "M0"), placed(low, "M7")}, []byte{1, 1, 1, 2, 2}},
		"without numbers, the last one": {[]tile{high, low}, []byte{1, 1, 1, 2, 2}},
		"with numbers below zero":       {[]tile{placed(low, "M0"), placed(high, "M-1")}, []byte{1, 1, 1, 2, 2}},
	} {
		is(t, name, all(t, only(t, cziOf("", test.tiles...)), 0), test.want)
	}
}

func TestPlacesWithoutATileAreBlack(t *testing.T) {
	file := cziOf("",
		tile{at: "Z0", x: 0, y: 0, width: 2, height: 1}.filled(1), tile{at: "Z0", x: 3, y: 1, width: 1, height: 2}.filled(2),
		tile{at: "Z2", x: 1, y: 1, width: 1, height: 1}.filled(3),
	)
	picture := only(t, file)
	is(t, "the size", picture.Size, [5]int64{1, 1, 3, 3, 4})
	is(t, "the samples", all(t, picture, 0), []byte{
		1, 1, 0, 0, 0, 0, 0, 2, 0, 0, 0, 2,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
		0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0,
	})
	is(t, "whether there is a plane", [2]bool{picture.Has(0, 0, 0), picture.Has(0, 0, 1)}, [2]bool{true, false})
	_, err := box(picture, 0, [5]int64{}, picture.Size)
	is(t, "the error", err, ErrAbsent)
}

func TestPlanesOfACZIFileAreCountedFromTheFirst(t *testing.T) {
	var tiles []tile
	for i, at := range []string{"T3 C2 Z-1", "T4 C1 Z0", "T3 C1 Z-1", "T4 C2 Z0", "T3 C1 Z0", "T4 C1 Z-1", "T4 C2 Z-1", "T3 C2 Z0"} {
		tiles = append(tiles, tile{at: at, width: 1, height: 1}.filled(byte(i)))
	}
	picture := only(t, cziOf("", tiles...))
	is(t, "the size", picture.Size, [5]int64{2, 2, 2, 1, 1})
	is(t, "the planes", all(t, picture, 0), []byte{2, 4, 0, 7, 5, 1, 6, 3})
}

func TestCoarserLevelsOfACZIFile(t *testing.T) {
	fine := func(at string) tile { return tile{at: at, x: -5, y: 10, width: 9, height: 18}.filled(1) }
	coarse := func(at string, factor int, sample byte) tile {
		return tile{at: at, x: -5, y: 10, width: (9 + factor - 1) / factor, height: (18 + factor - 1) / factor, factor: factor}.filled(sample)
	}
	jpeg := coarse("", 2, 2)
	jpeg.compression = 1
	other := coarse("", 2, 2)
	other.pixel, other.samples = 1, make([]byte, 2*5*9)
	for name, test := range map[string]struct {
		tiles  []tile
		widths []int64
	}{
		"none":                     {[]tile{fine("")}, []int64{9}},
		"each half as large":       {[]tile{coarse("", 4, 3), fine(""), coarse("", 2, 2)}, []int64{9, 5, 3}},
		"each a third":             {[]tile{fine(""), coarse("", 3, 2), coarse("", 9, 3)}, []int64{9, 3, 1}},
		"in all planes":            {[]tile{fine("Z0"), fine("Z1"), coarse("Z0", 2, 2), coarse("Z1", 2, 2)}, []int64{9, 5}},
		"in one of two planes":     {[]tile{fine("Z0"), fine("Z1"), coarse("Z0", 2, 2)}, []int64{9}},
		"of planes that are not":   {[]tile{fine("Z0"), coarse("Z0", 2, 2), coarse("Z1", 2, 2)}, []int64{9}},
		"of a part of the picture": {[]tile{fine(""), {x: 5, y: 10, width: 4, height: 18}, coarse("", 2, 2)}, []int64{14}},
		"at any size":              {[]tile{fine(""), {x: -5, y: 10, width: 2, height: 4, factor: 5}}, []int64{9}},
		"with other samples":       {[]tile{fine(""), other}, []int64{9}},
	} {
		picture := only(t, cziOf("", test.tiles...))
		var widths []int64
		for level := range picture.Levels {
			widths = append(widths, picture.Levels[level].Width)
			samples := all(t, picture, level)
			if level > 0 && slices.ContainsFunc(samples, func(sample byte) bool { return sample != byte(level+1) }) {
				t.Fatalf("%s: level %d is %v", name, level, samples)
			}
		}
		is(t, name, widths, test.widths)
	}
	is(t, "a level that is packed in a way that is not read", errors.Is(refusal(cziOf("", fine(""), jpeg)), ErrUnsupported), true)
}

func TestTilesOfACoarserLevelLieWhereTheyBelong(t *testing.T) {
	file := cziOf("",
		tile{x: 0, width: 8, height: 2}.filled(9),
		tile{x: 0, width: 2, height: 1, factor: 2, samples: []byte{1, 2}},
		tile{x: 4, width: 2, height: 1, factor: 2, samples: []byte{3, 4}},
	)
	is(t, "the coarser level", all(t, only(t, file), 1), []byte{1, 2, 3, 4})
}

func TestWhatACZIFileSaysAboutItsPicture(t *testing.T) {
	const description = `<Information><Image><Dimensions>
		<Channels><Channel Id="Channel:0" Name="DAPI"><Color>#FF0080FF</Color></Channel>
		<Channel Id="Channel:1" Name="GFP"><Color>#FF00FF00</Color></Channel><Channel Id="Channel:2"/></Channels>
		<T><Positions><Interval><Increment>2.5</Increment></Interval></Positions></T></Dimensions></Image></Information>
		<Scaling><Items><Distance Id="X"><Value>2.5E-07</Value></Distance><Distance Id="Y"><Value>5e-07</Value></Distance>
		<Distance Id="Z"><Value>2E-06</Value></Distance></Items></Scaling>
		<DisplaySetting><Channels><Channel Id="Channel:1"><Color>#FF00FF40</Color></Channel>
		<Channel Id="Channel:2" Name="shown"><Color>red</Color></Channel></Channels></DisplaySetting>`
	one := func(at string) tile { return tile{at: at, width: 1, height: 1} }
	picture := only(t, cziOf(description, one("C0"), one("C1"), one("C2")))
	is(t, "the channels", picture.Channels, []tiff.Channel{
		{Name: "DAPI", Color: "#0080ff"}, {Name: "GFP", Color: "#00ff40"}, {Name: "shown"},
	})
	is(t, "the distances", *picture.Spacing, tiff.Spacing{
		Step: [3]float64{0.25, 0.5, 2}, Unit: [3]string{"micrometer", "micrometer", "micrometer"},
	})
	is(t, "the interval", *picture.Interval, tiff.Interval{Step: 2.5, Unit: "second"})
	is(t, "the notes", len(picture.Notes), 0)

	picture = only(t, cziOf(description, one("C1")))
	is(t, "a channel in the middle", picture.Channels, []tiff.Channel{{Name: "GFP", Color: "#00ff40"}})
	picture = only(t, cziOf(description, one("C2"), one("C3")))
	is(t, "channels that it does not list", len(picture.Channels), 0)
	picture = only(t, cziOf("<Experiment>\x01\x7f</Experiment>"+description, one("")))
	is(t, "the distances behind letters that XML does not know", picture.Spacing.Step, [3]float64{0.25, 0.5, 2})
	picture = only(t, cziOf("<Information><", one("")))
	is(t, "the notes of a broken description", picture.Notes, []string{"metadata:ignored"})
	picture = only(t, cziOf("", one("")))
	is(t, "what a file without a description says", []any{picture.Spacing, picture.Interval, len(picture.Notes)},
		[]any{(*tiff.Spacing)(nil), (*tiff.Interval)(nil), 0})
}

func TestCZIFilesThatAreNotRead(t *testing.T) {
	one := tile{width: 1, height: 1}
	with := func(change func(*tile)) []byte { other := one; change(&other); return cziOf("", one, other) }
	changed := func(at int, bytes ...byte) []byte { file := cziOf("", one); copy(file[at:], bytes); return file }
	entry := func(file []byte) int { return bytes.LastIndex(file, []byte("DV")) }
	inAnotherFile := cziOf("", one)
	inAnotherFile[entry(inAnotherFile)+14] = 1
	for name, test := range map[string]struct {
		file []byte
		want error
	}{
		"packed as JPEG":              {with(func(tile *tile) { tile.compression = 1 }), ErrUnsupported},
		"packed as JPEG XR":           {with(func(tile *tile) { tile.compression = 4 }), ErrUnsupported},
		"packed by a camera":          {with(func(tile *tile) { tile.compression = 1000 }), ErrUnsupported},
		"complex numbers":             {cziOf("", tile{width: 1, height: 1, pixel: 10}), ErrNumbers},
		"two kinds of samples":        {with(func(tile *tile) { tile.at, tile.pixel, tile.samples = "Z1", 1, make([]byte, 2) }), ErrNumbers},
		"pieces with depth":           {with(func(tile *tile) { tile.at, tile.depth = "Z0", 2 }), ErrUnsupported},
		"an axis that nobody knows":   {with(func(tile *tile) { tile.at = "Q1" }), ErrUnsupported},
		"only a coarser level":        {cziOf("", tile{width: 1, height: 1, factor: 2}), ErrUnsupported},
		"a part of several files":     {changed(segmentBytes+48, 1), ErrUnsupported},
		"pieces in another file":      {inAnotherFile, ErrUnsupported},
		"planes without an end":       {with(func(tile *tile) { tile.at = "T2147483647" }), ErrUnsupported},
		"a recording that broke off":  {changed(segmentBytes+52, make([]byte, 8)...), ErrDamaged},
		"without a piece":             {cziOf(""), ErrDamaged},
		"a directory somewhere else":  {changed(segmentBytes+52, 1), ErrDamaged},
		"a piece without a size":      {cziOf("", tile{width: 0, height: 1}), ErrDamaged},
		"fewer samples than it says":  {cziOf("", tile{width: 2, height: 2, samples: []byte{1, 2, 3}}), ErrDamaged},
		"samples that are not packed": {cziOf("", tile{width: 2, height: 2, compression: 5, samples: []byte{1, 2, 3}}), ErrDamaged},
		"packed without a header":     {cziOf("", tile{width: 2, height: 2, compression: 6, samples: []byte{9}}), ErrDamaged},
		"packed behind another one":   {cziOf("", tile{width: 2, height: 2, compression: 6, samples: []byte{3, 2, 0, 0}}), ErrUnsupported},
	} {
		if err := refusal(test.file); !errors.Is(err, test.want) {
			t.Errorf("%s: the error is %v, not %v", name, err, test.want)
		}
	}
}
