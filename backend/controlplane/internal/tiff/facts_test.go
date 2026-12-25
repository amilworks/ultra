package tiff

import (
	"fmt"
	"strings"
	"testing"
)

func TestAFileSaysWhichSampleStandsForNone(t *testing.T) {
	number := func(number float64) *float64 { return &number }
	for text, test := range map[string]struct {
		want  *float64
		notes []string
	}{
		"-9999":                   {number(-9999), nil},
		"0":                       {number(0), nil},
		" 255 ":                   {number(255), nil},
		"-3.4028234663852886e+38": {number(-3.4028234663852886e+38), nil},
		"nan":                     {nil, nil},
		"-inf":                    {nil, nil},
		"none":                    {nil, []string{"metadata:ignored"}},
	} {
		page := grey(1, 7).with(map[uint16]any{tagNoData: text})
		picture := only(t, plain.file(page, grey(1, 8)))
		is(t, text, picture.NoData, test.want)
		is(t, text+": the notes", picture.Notes, test.notes)
	}
	is(t, "without the tag", only(t, plain.file(grey(1, 7))).NoData, (*float64)(nil))
	// A floating point number of 16 bits has only three or four digits.
	for text, want := range map[string]*float64{
		"-9999": number(-10000), "0.1": number(0.0999755859375), "3e-8": number(1.0 / (1 << 24)), "0": number(0),
		"65519": number(65504), "65520": nil, "-3.4e38": nil,
	} {
		page := grey(1, 7).with(map[uint16]any{tagNoData: text, tagBits: uint16(16), tagFormat: uint16(3)})
		page.blocks = [][]byte{{0, 0}}
		is(t, text+" with 16 bits", only(t, plain.file(page)).NoData, want)
	}
	// A red of 0 is no missing colour.
	colours := pixel(rgb, 1, 2, 3).with(map[uint16]any{tagNoData: "0"})
	is(t, "of colours", only(t, plain.file(colours)).NoData, (*float64)(nil))
}

func TestGDALSaysWhatTheSamplesStandFor(t *testing.T) {
	item := func(sample int, role, value string) string {
		return fmt.Sprintf(`<Item name="%s" sample="%d" role="%s">%s</Item>`, strings.ToUpper(role), sample, role, value)
	}
	celsius := func(sample int) string {
		return item(sample, "scale", "0.1") + item(sample, "offset", "-273.15") + item(sample, "unittype", "&#176;C")
	}
	ignored := []string{"values:calibration-ignored"}
	one, two, grid := grey(1, 7), pixel(blackIsZero, 7, 8), pixel(rgb, 1, 2, 3)
	for name, test := range map[string]struct {
		page  sheet
		items string
		want  *Scale
		notes []string
	}{
		"a line and a unit": {one, celsius(0), &Scale{0.1, -273.15, "\u00b0C"}, nil},
		"only a scale":      {one, item(0, "scale", "1e-4"), &Scale{Slope: 1e-4}, nil},
		"only a unit":       {one, item(0, "unittype", "mGal"), &Scale{Slope: 1, Unit: "mGal"}, nil},
		"nothing":           {one, item(0, "scale", "1") + item(0, "offset", "0"), nil, nil},
		"other things":      {one, `<Item name="AREA">Area</Item><Item name="MEAN" sample="0">7.5</Item>`, nil, nil},
		"the same of both":  {two, celsius(1) + celsius(0), &Scale{0.1, -273.15, "\u00b0C"}, nil},
		"more of one":       {two, celsius(0), nil, ignored},
		"what is no number": {one, item(0, "scale", "2") + item(0, "offset", "none"), nil, ignored},
		"a scale of 0":      {one, item(0, "scale", "0"), nil, ignored},
		"an endless offset": {one, item(0, "offset", "inf"), nil, ignored},
		"half of a text":    {one, item(0, "scale", "0.1") + "<Item", nil, ignored},
		"something about a sample that is not there": {one, item(1, "scale", "2"), nil, nil},
		"a unit as long as a sentence":               {one, item(0, "unittype", strings.Repeat("m", 33)), nil, nil},
		"the brightness of colours":                  {grid, item(0, "scale", "2"), nil, nil},
	} {
		page := test.page.with(map[uint16]any{tagGDAL: "<GDALMetadata>\n" + test.items + "\n</GDALMetadata>\n"})
		picture := only(t, plain.file(page))
		is(t, name, picture.Scale, test.want)
		is(t, name+": the notes", picture.Notes, test.notes)
	}
	// Each page has a text of its own, and only the first one is read.
	page := one.with(map[uint16]any{tagGDAL: "<GDALMetadata>" + celsius(0) + "</GDALMetadata>"})
	stack := only(t, plain.file(page, page))
	is(t, "of a stack", stack.Scale, (*Scale)(nil))
	is(t, "of a stack: the notes", stack.Notes, ignored)
	known := page.described("ImageJ=1.53t\ncf=0\nc0=0\nc1=2\n")
	is(t, "if ImageJ says it too", only(t, plain.file(known)).Scale, &Scale{Slope: 2})
	// Else a small file could have the same text read a million times.
	long := one.with(map[uint16]any{tagGDAL: "<GDALMetadata>" + celsius(0) + strings.Repeat(" ", 1000) + "</GDALMetadata>"})
	file := plain.file(long, grey(1, 7, 8).with(map[uint16]any{tagGDAL: "12345"}))
	copy(entryOf(t, file, 1, tagGDAL), entryOf(t, file, 0, tagGDAL))
	pictures := opened(t, file).Pictures
	is(t, "of the first page with a text", pictures[0].Scale.Slope, 0.1)
	is(t, "of another page with the same one", pictures[1].Notes, ignored)
}

func TestSquareRootsOfAGelAreNoted(t *testing.T) {
	picture := only(t, plain.file(grey(1, 7).with(map[uint16]any{tagGel: uint32(2)})))
	is(t, "the note", picture.Notes, []string{"values:calibration-ignored"})
}

func TestDistancesOnAMapAreNoted(t *testing.T) {
	for name, page := range map[string]sheet{
		"a scale":     grey(1, 7).with(map[uint16]any{tagMapScale: make([]byte, 24)}),
		"a transform": grey(1, 7).with(map[uint16]any{tagMapTransform: make([]byte, 128)}),
		"of colours":  pixel(rgb, 1, 2, 3).with(map[uint16]any{tagMapScale: make([]byte, 24)}),
	} {
		picture := only(t, plain.file(page))
		is(t, name, picture.Notes, []string{"space:ignored"})
		is(t, name+": the spacing", picture.Spacing, (*Spacing)(nil))
	}
	known := grey(1, 7).with(map[uint16]any{tagMapScale: make([]byte, 24)}).
		described("ImageJ=1.53t\nunit=um\nspacing=2\n")
	is(t, "if there are others", len(only(t, plain.file(known)).Notes), 0)
}
