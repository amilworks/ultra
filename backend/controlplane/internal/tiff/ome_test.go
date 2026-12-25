package tiff

import (
	"errors"
	"fmt"
	"strings"
	"testing"
)

// ome describes one image, whose pages have the identifier "here".
func ome(pixels, inside string) string {
	return `<?xml version="1.0" encoding="UTF-8"?><!-- a comment --><OME UUID="here"><Image Name="cells"><Pixels ` +
		pixels + `>` + inside + `</Pixels></Image></OME>`
}

// counted makes pages of one pixel with the samples 0, 1, 2 and so on, and a description.
func counted(count int, description string) []byte {
	pages := make([]sheet, count)
	for i := range pages {
		pages[i] = grey(1, byte(i))
	}
	pages[0] = pages[0].described(description)
	return plain.file(pages...)
}

func TestOMEPlanesFollowTheOrderOfTheAxes(t *testing.T) {
	// How many pages further the next time point, channel and slice is.
	for order, step := range map[string][3]int{
		"XYZCT": {12, 4, 1}, "XYZTC": {4, 8, 1}, "XYCZT": {12, 1, 3},
		"XYCTZ": {3, 1, 6}, "XYTZC": {1, 8, 2}, "XYTCZ": {1, 2, 6},
	} {
		picture := only(t, counted(24, ome(
			`SizeX="1" SizeY="1" SizeT="2" SizeC="3" SizeZ="4" DimensionOrder="`+order+`"`, `<TiffData/>`)))
		is(t, order+": the size", picture.Size, [5]int64{2, 3, 4, 1, 1})
		var want []byte
		for time := range 2 {
			for c := range 3 {
				for z := range 4 {
					want = append(want, byte(time*step[0]+c*step[1]+z*step[2]))
				}
			}
		}
		is(t, order+": the planes", all(t, picture, 0), want)
		is(t, order+": the notes", len(picture.Notes), 0)
	}
}

const twoByTwo = `SizeX="1" SizeY="1" SizeT="1" SizeC="2" SizeZ="2" DimensionOrder="XYZCT"`

func TestOMEPlanesComeFromThePagesThatItNames(t *testing.T) {
	picture := only(t, counted(4, ome(twoByTwo, `
		<TiffData IFD="3" FirstZ="0" FirstC="0" PlaneCount="1"/>
		<TiffData IFD="0" FirstC="1" PlaneCount="2"><UUID FileName="a.tif">here</UUID></TiffData>
		<TiffData IFD="2" FirstZ="1"/>`)))
	is(t, "the size", picture.Size, [5]int64{1, 2, 2, 1, 1})
	is(t, "the planes", all(t, picture, 0), []byte{3, 2, 0, 1})
	is(t, "the notes", len(picture.Notes), 0)
}

func TestAPageWithoutACountIsOnePlaneUnlessItIsTheOnlyWord(t *testing.T) {
	for inside, want := range map[string][]byte{
		`<TiffData IFD="0"/>`:                                                           {0, 1, 2, 3},
		`<TiffData IFD="0" FirstC="1"/>`:                                                {0, 0, 0, 1}, // the first two are missing
		`<TiffData IFD="1"/>`:                                                           {1},          // there are not enough pages for all
		`<TiffData IFD="0"/><TiffData IFD="1" FirstZ="1"/>`:                             {0, 1},
		`<TiffData IFD="0" FirstC="1"/><TiffData IFD="2"/>`:                             {2, 0},
		`<TiffData IFD="1" PlaneCount="3"/>`:                                            {1, 2, 3, 0},
		`<TiffData IFD="1" NumPlanes="2"/><TiffData IFD="3" FirstC="1" NumPlanes="1"/>`: {1, 2, 3, 0},
	} {
		is(t, "the planes of "+inside, firsts(t, opened(t, counted(4, ome(twoByTwo, inside))).Pictures[0]), want)
	}
}

func TestPlanesInOtherFilesAreAbsent(t *testing.T) {
	picture := only(t, counted(2, ome(
		`SizeX="1" SizeY="1" SizeT="1" SizeC="2" SizeZ="3" DimensionOrder="XYZCT"`, `
		<TiffData IFD="0" FirstZ="0" PlaneCount="1"><UUID>elsewhere</UUID></TiffData>
		<TiffData IFD="0" FirstZ="1" PlaneCount="1"><UUID>here</UUID></TiffData>
		<TiffData IFD="1" FirstZ="0" FirstC="1" PlaneCount="1"><UUID>here</UUID></TiffData>
		<TiffData IFD="0" FirstZ="2" PlaneCount="1"><UUID>elsewhere</UUID></TiffData>`)))
	is(t, "the size", picture.Size, [5]int64{1, 2, 2, 1, 1})
	is(t, "the notes", picture.Notes, []string{"planes:elsewhere"})

	samples, err := box(picture, 0, [5]int64{}, picture.Size)
	if !errors.Is(err, ErrAbsent) {
		t.Errorf("a box with planes that are elsewhere: %v", err)
	}
	is(t, "what is read", samples, []byte{0, 0, 1, 0})

	for _, plane := range [][3]int64{{0, 0, 0}, {0, 0, 1}, {0, 1, 0}, {0, 1, 1}, {1, 0, 0}, {0, -1, 0}, {0, 0, 2}} {
		want := plane == [3]int64{0, 0, 1} || plane == [3]int64{0, 1, 0}
		is(t, "whether the plane is there", picture.Has(plane[0], plane[1], plane[2]), want)
	}
	if _, err := box(picture, 0, [5]int64{0, 1, 0, 0, 0}, [5]int64{1, 1, 1, 1, 1}); err != nil {
		t.Errorf("a box without such planes: %v", err)
	}
}

func TestPlanesWithoutAPageAreMissing(t *testing.T) {
	picture := only(t, counted(3, ome(twoByTwo, `
		<TiffData IFD="1" FirstZ="1" PlaneCount="1"/><TiffData IFD="0" FirstC="1" PlaneCount="1"/>
		<TiffData IFD="2" PlaneCount="1"/>`)))
	is(t, "the notes", picture.Notes, []string{"planes:missing"})
	is(t, "the planes", firsts(t, picture), []byte{2, 1, 0, 0})
	is(t, "whether the last one is there", picture.Has(0, 1, 1), false)
}

func TestAnOMEDescriptionThatCannotBeTrueIsIgnored(t *testing.T) {
	planes := func(size string) string { return `SizeX="1" SizeY="1" DimensionOrder="XYZCT" ` + size }
	four := planes(`SizeT="1" SizeC="1" SizeZ="4"`)
	for name, description := range map[string]string{
		"more planes than pages":            ome(planes(`SizeT="1" SizeC="1" SizeZ="5"`), `<TiffData/>`),
		"more planes than pages in a group": ome(four, `<TiffData PlaneCount="5"/>`),
		"more planes than there are":        ome(four, `<TiffData FirstZ="1" PlaneCount="4"/>`),
		"a page behind the last one":        ome(four, `<TiffData IFD="4" PlaneCount="1"/>`),
		"a slice behind the last one":       ome(four, `<TiffData FirstZ="4" PlaneCount="1"/>`),
		"a page for two planes":             ome(four, `<TiffData IFD="1" PlaneCount="1"/><TiffData IFD="1" FirstZ="1" PlaneCount="1"/>`),
		"two pages for a plane":             ome(four, `<TiffData IFD="1" PlaneCount="1"/><TiffData IFD="2" PlaneCount="1"/>`),
		"three samples in each pixel":       ome(planes(`SizeT="1" SizeC="1" SizeZ="4"`), `<Channel SamplesPerPixel="3"/><TiffData/>`),
		"an order without time":             ome(strings.Replace(four, "XYZCT", "XYZC", 1), `<TiffData/>`),
		"an order with an axis twice":       ome(strings.Replace(four, "XYZCT", "XYZCC", 1), `<TiffData/>`),
		"an order of other axes":            ome(strings.Replace(four, "XYZCT", "XYZCP", 1), `<TiffData/>`),
		"no slices":                         ome(planes(`SizeT="1" SizeC="1" SizeZ="0"`), `<TiffData/>`),
		"fewer slices than none":            ome(planes(`SizeT="1" SizeC="1" SizeZ="-4"`), `<TiffData/>`),
		"far too many slices":               ome(planes(`SizeT="1" SizeC="4294967296" SizeZ="4294967296"`), `<TiffData/>`),
		"far too many time points":          ome(planes(`SizeT="4294967296" SizeC="1" SizeZ="4294967296"`), `<TiffData/>`),
		"far too many of both":              ome(planes(`SizeT="4294967296" SizeC="4294967296" SizeZ="1"`), `<TiffData/>`),
		"no word about the pages":           ome(four, ``),
		"no image":                          `<OME></OME>`,
		"a second image without pages":      strings.Replace(ome(four, `<TiffData/>`), `</OME>`, `<Image><Pixels `+four+`><TiffData/></Pixels></Image></OME>`, 1),
		"a slice before the first one":      ome(four, `<TiffData FirstZ="-1" PlaneCount="1"/>`),
		"a slice behind those of a channel": ome(twoByTwo, `<TiffData FirstZ="2" PlaneCount="1"/>`),
		"a page that is no number":          ome(four, `<TiffData IFD="first" PlaneCount="1"/>`),
		"no word about time":                ome(planes(`SizeC="1" SizeZ="4"`), `<TiffData/>`),
		"no word about channels":            ome(planes(`SizeT="1" SizeZ="4"`), `<TiffData/>`),
		"no word about slices":              ome(planes(`SizeT="1" SizeC="1"`), `<TiffData/>`),
		"far too many channels":             ome(four, strings.Repeat(`<Channel/>`, maxPages+1)+`<TiffData/>`),
		"far too many images":               `<OME>` + strings.Repeat(`<Image/>`, maxPictures) + strings.TrimPrefix(ome(four, `<TiffData/>`), `<OME UUID="here">`),
		"an end that is missing":            strings.TrimSuffix(ome(four, `<TiffData/>`), `</OME>`),
		"ends in the wrong order":           strings.Replace(ome(four, `<TiffData/>`), `</Pixels></Image>`, `</Image></Pixels>`, 1),
		"files without an own name": strings.Replace(ome(four, `<TiffData IFD="0"><UUID>a</UUID></TiffData>
			<TiffData IFD="1" FirstZ="1"><UUID>b</UUID></TiffData>`), ` UUID="here"`, ``, 1),
	} {
		picture := only(t, counted(4, description))
		if picture.Size != [5]int64{1, 1, 4, 1, 1} || string(firsts(t, picture)) != "\x00\x01\x02\x03" {
			t.Errorf("%s: the size is %v", name, picture.Size)
		}
		if len(picture.Notes) != 1 || picture.Notes[0] != "metadata:ignored" {
			t.Errorf("%s: the notes are %v", name, picture.Notes)
		}
	}
}

func TestElementsWithoutAMeaningHereArePassedOver(t *testing.T) {
	picture := only(t, counted(4, `<OME UUID="here"><StructuredAnnotations/><ROI/><Instrument><Image/></Instrument>
		<Image Name="cells"><Description>Pixels</Description><Pixels `+twoByTwo+`><Plane SizeZ="9"/><Channel/>
		<TiffData IFD="0" PlaneCount="4"><Note>elsewhere</Note></TiffData></Pixels><ROIRef/></Image><Note/></OME>`))
	is(t, "the name", picture.Name, "cells")
	is(t, "the size", picture.Size, [5]int64{1, 2, 2, 1, 1})
	is(t, "the notes", len(picture.Notes), 0)
}

func TestWhatComesBehindTheImagesIsNotLookedAt(t *testing.T) {
	for _, name := range []string{"StructuredAnnotations", "ROI"} {
		description := strings.TrimSuffix(ome(twoByTwo, `<TiffData/>`), `</OME>`) + `<` + name + `><broken`
		is(t, "the notes", len(only(t, counted(4, description)).Notes), 0)
	}
}

func TestPlanesOfOneImageAreOfOneSize(t *testing.T) {
	description := ome(`SizeX="1" SizeY="1" SizeT="1" SizeC="1" SizeZ="2" DimensionOrder="XYZCT"`, `<TiffData/>`)
	pictures := opened(t, plain.file(grey(1, 1).described(description), grey(1, 2, 3))).Pictures
	is(t, "the number of pictures", len(pictures), 2)
	is(t, "the notes", pictures[0].Notes, []string{"metadata:ignored"})
}

func TestTheOnlyFileOfASetKnowsItselfWithoutAName(t *testing.T) {
	description := strings.Replace(ome(twoByTwo, `<TiffData><UUID>any</UUID></TiffData>`), ` UUID="here"`, ``, 1)
	picture := only(t, counted(4, description))
	is(t, "the size", picture.Size, [5]int64{1, 2, 2, 1, 1})
	is(t, "the notes", len(picture.Notes), 0)
}

func TestEachImageIsAPicture(t *testing.T) {
	image := func(name, first string) string {
		return `<Image Name="` + name + `"><Pixels ` + twoByTwo + `><TiffData IFD="` + first +
			`" PlaneCount="4"/></Pixels></Image>`
	}
	pictures := opened(t, counted(9, `<OME>`+image("a", "4")+image("b", "0")+`</OME>`)).Pictures
	is(t, "the number of pictures", len(pictures), 3)
	is(t, "the name of the first", pictures[0].Name, "a")
	is(t, "the planes of the first", firsts(t, pictures[0]), []byte{4, 5, 6, 7})
	is(t, "the name of the second", pictures[1].Name, "b")
	is(t, "the planes of the second", firsts(t, pictures[1]), []byte{0, 1, 2, 3})
	is(t, "the page that is left", firsts(t, pictures[2]), []byte{8})
}

// The text in the first page stays the same if somebody takes others out.
func TestAnImageThatDoesNotFitSpeaksAgainstAllOthers(t *testing.T) {
	image := func(name, page string) string {
		return `<Image Name="` + name + `"><Pixels SizeX="1" SizeY="1" SizeT="1" SizeC="1" SizeZ="1" DimensionOrder="XYZCT"
			PhysicalSizeX="0.5" PhysicalSizeY="0.5"><TiffData IFD="` + page + `" PlaneCount="1"/></Pixels></Image>`
	}
	description := `<OME>` + image("a", "0") + image("b", "1") + image("c", "2") + `</OME>`
	is(t, "the number of pictures", len(opened(t, counted(3, description)).Pictures), 3)
	// Without the page of b, that of c lies where the text says that b is.
	picture := only(t, plain.file(grey(1, 0).described(description), grey(1, 2)))
	is(t, "the planes", firsts(t, picture), []byte{0, 2})
	is(t, "the name", picture.Name, "")
	is(t, "whether there are distances", picture.Spacing != nil, false)
	is(t, "the notes", picture.Notes, []string{"metadata:ignored"})
}

// ofChannels describes an image with some channels.
func ofChannels(count, inside string) string {
	return ome(`SizeX="1" SizeY="1" SizeT="1" SizeC="`+count+`" SizeZ="1" DimensionOrder="XYCZT"`, inside)
}

func TestChannelsOfOnePageCountOneByOne(t *testing.T) {
	named := `<Channel Name="a"/><Channel Name="b"/><Channel Name="c"/>`
	picture := only(t, plain.file(pixel(rgb, 1, 2, 3).described(ofChannels("6", named+named+`<TiffData/>`)), pixel(rgb, 4, 5, 6)))
	is(t, "the size", picture.Size, [5]int64{1, 6, 1, 1, 1})
	is(t, "the channels", firsts(t, picture), []byte{1, 2, 3, 4, 5, 6})
	is(t, "their names", picture.Channels, []Channel{{Name: "a"}, {Name: "b"}, {Name: "c"}, {Name: "a"}, {Name: "b"}, {Name: "c"}})
	is(t, "whether they are red, green and blue", picture.IsColor, false)
	is(t, "the notes", len(picture.Notes), 0)
	samples, err := box(picture, 0, [5]int64{0, 2, 0, 0, 0}, [5]int64{1, 3, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	is(t, "channels of two pages", samples, []byte{3, 4, 5})

	for name, inside := range map[string]string{"one channel": `<Channel SamplesPerPixel="3"/>`, "three channels": named} {
		picture = only(t, plain.file(pixel(rgb, 1, 2, 3).described(ofChannels("3", inside+`<TiffData/>`))))
		is(t, "whether "+name+" of one page are red, green and blue", picture.IsColor, true)
		is(t, "what is said about them", len(picture.Channels), 0)
		is(t, "the notes", len(picture.Notes), 0)
	}
}

func TestChannelsOfOnePageAreAbsentTogether(t *testing.T) {
	picture := only(t, plain.file(pixel(rgb, 1, 2, 3).described(ome(
		`SizeX="1" SizeY="1" SizeT="1" SizeC="6" SizeZ="2" DimensionOrder="XYCZT"`,
		`<TiffData FirstZ="1" PlaneCount="1"/><TiffData FirstZ="1" FirstC="1" IFD="1" PlaneCount="1"/>
		<TiffData PlaneCount="1"><UUID>elsewhere</UUID></TiffData>`)), pixel(rgb, 4, 5, 6)))
	is(t, "the size", picture.Size, [5]int64{1, 6, 2, 1, 1})
	for c := range int64(6) {
		is(t, "whether a channel is there in the first slice", picture.Has(0, c, 0), false)
		is(t, "whether a channel is there in the second slice", picture.Has(0, c, 1), true)
	}
}

func TestNamesOfPagesAreNoNamesOfTheirSamples(t *testing.T) {
	named := `<Channel Name="a" SamplesPerPixel="2"/><Channel Name="b" SamplesPerPixel="2"/><Channel Name="c" SamplesPerPixel="2"/>`
	picture := only(t, plain.file(pixel(blackIsZero, 1, 2).described(ofChannels("6", named+`<TiffData IFD="0" PlaneCount="1"/>
		<TiffData FirstC="1" PlaneCount="2"><UUID>elsewhere</UUID></TiffData>`))))
	is(t, "the size", picture.Size, [5]int64{1, 2, 1, 1, 1})
	is(t, "the names", len(picture.Channels), 0)
	is(t, "the notes", picture.Notes, []string{"planes:elsewhere"})
}

func TestTheChannelsHaveToFillTheirPages(t *testing.T) {
	picture := only(t, plain.file(pixel(rgb, 1, 2, 3).described(ofChannels("4", `<TiffData/>`))))
	is(t, "the size", picture.Size, [5]int64{1, 3, 1, 1, 1})
	is(t, "the notes", picture.Notes, []string{"metadata:ignored"})

	broken := grey(1, 2).with(map[uint16]any{tagSamples: uint16(0)})
	picture = only(t, plain.file(grey(1, 1).described(ofChannels("1", `<TiffData IFD="1"/>`)), broken))
	is(t, "the size without a page that has no samples", picture.Size, [5]int64{1, 1, 1, 1, 1})
	is(t, "the notes", picture.Notes, []string{"metadata:ignored", "pages:ignored"})
}

func TestOMEDistancesHaveUnits(t *testing.T) {
	for name, test := range map[string]struct {
		attributes string
		spacing    *Spacing
		interval   *Interval
	}{
		"without units": {
			`PhysicalSizeX="0.25" PhysicalSizeY="0.5" PhysicalSizeZ="2" TimeIncrement="3"`,
			&Spacing{[3]float64{0.25, 0.5, 2}, [3]string{"micrometer", "micrometer", "micrometer"}},
			&Interval{3, "second"},
		},
		"with units": {
			`PhysicalSizeX="250" PhysicalSizeXUnit="nm" PhysicalSizeY="5E-4" PhysicalSizeYUnit="mm" ` +
				`PhysicalSizeZ="2" PhysicalSizeZUnit="&#181;m" TimeIncrement="3" TimeIncrementUnit="ms"`,
			&Spacing{[3]float64{250, 0.0005, 2}, [3]string{"nanometer", "millimeter", "micrometer"}},
			&Interval{3, "millisecond"},
		},
		"with units that say nothing": {
			`PhysicalSizeX="250" PhysicalSizeXUnit="reference frame" PhysicalSizeY="2" PhysicalSizeYUnit="reference frame" ` +
				`TimeIncrement="3" TimeIncrementUnit="frame"`, nil, nil,
		},
		"in pixels": {
			`PhysicalSizeX="1" PhysicalSizeXUnit="pixel" PhysicalSizeY="1" PhysicalSizeYUnit="pixel" ` +
				`PhysicalSizeZ="4" PhysicalSizeZUnit="pixel"`,
			&Spacing{Step: [3]float64{1, 1, 4}}, nil,
		},
		"in pixels and in millimetres": {
			`PhysicalSizeX="1" PhysicalSizeXUnit="pixel" PhysicalSizeY="1" PhysicalSizeYUnit="pixel" ` +
				`PhysicalSizeZ="4" PhysicalSizeZUnit="mm"`,
			&Spacing{[3]float64{0, 0, 4}, [3]string{"", "", "millimeter"}}, nil,
		},
		"that are no distances": {`PhysicalSizeX="0" PhysicalSizeY="-1" PhysicalSizeZ="NaN" TimeIncrement="INF"`, nil, nil},
		"of which one is known": {`PhysicalSizeZ="4"`, &Spacing{[3]float64{0, 0, 4}, [3]string{"", "", "micrometer"}}, nil},
	} {
		picture := only(t, counted(4, ome(twoByTwo+" "+test.attributes, `<TiffData/>`)))
		is(t, name+": the spacing", picture.Spacing, test.spacing)
		is(t, name+": the interval", picture.Interval, test.interval)
	}
}

func TestThePagesDecideAboutTheSizeAndTheType(t *testing.T) {
	picture := only(t, counted(4, ome(
		`SizeX="2" SizeY="1" SizeT="1" SizeC="2" SizeZ="2" DimensionOrder="XYZCT" PhysicalSizeX="1"`, `<TiffData/>`)))
	is(t, "the size", picture.Size, [5]int64{1, 2, 2, 1, 1})
	is(t, "the notes", picture.Notes, []string{"metadata:ignored"})
	if picture.Spacing != nil {
		t.Errorf("the distances belong to another size: %v", picture.Spacing)
	}
	for name, test := range map[string]struct {
		bits, format uint16
		isRight      bool
	}{
		"uint8": {8, 1, true}, "uint16": {8, 1, false}, "int16": {16, 2, true}, "bit": {1, 1, true},
		"float": {32, 3, true}, "double": {64, 3, true}, "Double": {32, 3, false}, "BIT": {8, 1, false},
	} {
		page := grey(1, 0).with(map[uint16]any{tagBits: test.bits, tagFormat: test.format}).
			described(ome(`SizeX="1" SizeY="1" SizeT="1" SizeC="1" SizeZ="1" DimensionOrder="XYZCT" Type="`+name+`"`, `<TiffData/>`))
		page.blocks = [][]byte{make([]byte, 8)}
		is(t, "whether the type "+name+" is right", len(only(t, plain.file(page)).Notes) == 0, test.isRight)
	}
	// The colours of a palette have 8 bits, whatever the numbers have.
	for bits, isRight := range map[uint16]bool{8: false, 16: true} {
		page := coloured(0, make([]uint16, 3<<bits)).with(map[uint16]any{tagBits: bits}).
			described(ome(`SizeX="1" SizeY="1" SizeT="1" SizeC="1" SizeZ="1" DimensionOrder="XYZCT" Type="uint16"`, `<TiffData/>`))
		page.blocks = [][]byte{{0, 0}}
		is(t, fmt.Sprintf("whether uint16 is right for a palette and %d bits", bits),
			len(only(t, plain.file(page)).Notes) == 0, isRight)
	}
	description := ome(strings.Replace(twoByTwo, `SizeX="1"`, ``, 1)+` Type="uint16"`, `<TiffData/>`)
	is(t, "the notes if both are wrong", only(t, counted(4, description)).Notes, []string{"metadata:ignored"})
}

func TestChannelsHaveNamesAndColours(t *testing.T) {
	for name, test := range map[string]struct {
		inside string
		want   []Channel
	}{
		"both": {
			`<Channel Name="DAPI" Color="65535"/><Channel Name="a &lt; b" Color="-16776961"/>`,
			[]Channel{{Name: "DAPI", Color: "#0000ff"}, {Name: "a < b", Color: "#ff0000"}},
		},
		"names":                  {`<Channel Name="DAPI"/><Channel Name="GFP" Color="-1"/>`, []Channel{{Name: "DAPI"}, {Name: "GFP"}}},
		"a colour":               {`<Channel Color="16711935"/><Channel Color="-1"/>`, []Channel{{Color: "#00ff00"}, {Color: "#ffffff"}}},
		"no colour":              {`<Channel Color="65535"/><Channel Color="red"/>`, []Channel{{Color: "#0000ff"}, {}}},
		"more than there are":    {`<Channel Name="DAPI"/><Channel Name="GFP"/><Channel Name="RFP"/>`, []Channel{{Name: "DAPI"}, {Name: "GFP"}}},
		"white is no choice":     {`<Channel Color="-1"/><Channel Color="-1"/>`, nil},
		"one is not described":   {`<Channel Name="DAPI"/>`, nil},
		"the identifiers only":   {`<Channel ID="Channel:0:0"/><Channel ID="Channel:0:1"/>`, nil},
		"in the older namespace": {`<OME:Channel Name="DAPI"/><OME:Channel Name="GFP"/>`, []Channel{{Name: "DAPI"}, {Name: "GFP"}}},
	} {
		is(t, name, only(t, counted(4, ome(twoByTwo, test.inside+`<TiffData/>`))).Channels, test.want)
	}
}
