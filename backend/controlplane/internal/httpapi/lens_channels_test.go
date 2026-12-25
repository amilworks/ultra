package httpapi

import (
	"bytes"
	"encoding/json"
	"slices"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// Scans of gels are often stored so that 0 is white. The numbers have to stay as they are.
func TestLensMarksAScanInWhichZeroIsWhite(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	for _, isNegative := range []bool{false, true} {
		page := newLensTestPage(40, 30)
		page.isNegative = isNegative
		id := server.upload("gel.tif", lensTestTIFF(page))
		document := server.document(id)
		group := document.Metadata["zarr.json"]
		if got := strings.Contains(group, `"inverted":true`); got != isNegative {
			t.Errorf("marked = %v, want %v: %s", got, isNegative, group)
		}
		if _, got := server.finest(id, document, 1); !bytes.Equal(got, page.samples) {
			t.Error("the samples are not those of the file")
		}
	}
}

// ImageJ stores numbers with a sign this way. Whoever reads a value has to get the same one.
func TestLensTellsWhatTheSamplesOfATIFFStandFor(t *testing.T) {
	for want, scale := range map[string]*tiff.Scale{
		`null`: nil,
		`[{"slope":1,"intercept":-32768},{"slope":1,"intercept":-32768}]`:                     {Slope: 1, Intercept: -32768},
		`[{"slope":-0.5,"intercept":0,"unit":"°C"},{"slope":-0.5,"intercept":0,"unit":"°C"}]`: {Slope: -0.5, Unit: "°C"},
	} {
		picture, err := lensTIFFPicture(&tiff.Picture{
			Size: [5]int64{1, 2, 1, 30, 40}, Number: samples.Uint16, Scale: scale,
			Levels: []tiff.Level{{Width: 40, Height: 30, BlockWidth: 40, BlockHeight: 30, BlockBytes: 2400}},
		})
		if err != nil {
			t.Fatal(err)
		}
		if got, err := json.Marshal(picture.facts.Channels); err != nil || string(got) != want {
			t.Errorf("the channels are %s, want %s", got, want)
		}
	}
}

// ImageJ writes down how it last showed a picture.
func TestLensShowsATIFFAsImageJDid(t *testing.T) {
	page := newLensTestPage(40, 30)
	page.texts = map[int]string{270: "ImageJ=1.54f\nmin=20.0\nmax=180.0\ncf=0\nc0=-10.0\nc1=0.5\nvunit=mV\n"}
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	document := server.document(server.upload("cells.tif", lensTestTIFF(page)))
	checkLensJSON(t, "channels", lensTestJSON(t, document.Ultra.Channels),
		`[{"window": [0, 80], "slope": 0.5, "intercept": -10, "unit": "mV"}]`)
}

func TestLensTakesOverWhatATIFFSays(t *testing.T) {
	part := &tiff.Picture{
		Name: "/home/somebody/cells.tif", Size: [5]int64{3, 4, 1, 100, 90}, Number: samples.Uint8,
		Levels:   []tiff.Level{{Width: 90, Height: 100, BlockWidth: 90, BlockHeight: 10, BlockBytes: 900}},
		Interval: &tiff.Interval{Step: 0.25, Unit: "second"},
		Channels: []tiff.Channel{
			{Name: `C:\Users\Somebody\DAPI.tif`, Color: "#0000ff"}, {Name: "GFP", Range: [2]float64{10, 200}}, {}, {},
		},
		Notes: make([]string, 1, 9),
	}
	picture, err := lensTIFFPicture(part)
	if err != nil {
		t.Fatal(err)
	}
	if picture.facts.Name != "cells.tif" || picture.facts.Semantics != "" {
		t.Errorf("name %q, meaning %q", picture.facts.Name, picture.facts.Semantics)
	}
	if want := (lensTime{Step: 0.25, Unit: "second"}); picture.facts.Time == nil || *picture.facts.Time != want {
		t.Errorf("time = %v", picture.facts.Time)
	}
	want := []lensNamedChannel{
		{Label: "DAPI.tif", Color: "0000ff"}, {Label: "GFP"}, {}, {},
	}
	if !slices.Equal(picture.channels, want) {
		t.Errorf("channels = %+v, want %+v", picture.channels, want)
	}
	checkLensJSON(t, "windows", lensTestJSON(t, picture.facts.Channels), `[{}, {"window": [10, 200]}, {}, {}]`)
	// All requests share what was read from the file.
	_ = append(picture.facts.Notes, "file:converted")
	if kept := part.Notes[:2][1]; kept != "" {
		t.Errorf("the note %q got into the list of the file", kept)
	}

	part.Size[1], part.IsColor, part.Channels = 3, true, nil
	picture, err = lensTIFFPicture(part)
	if err != nil {
		t.Fatal(err)
	}
	if picture.facts.Semantics != lensColour || picture.grids[0].chunk[1] != 3 || picture.channels != nil {
		t.Errorf("a photo has the meaning %q, chunks of %v and the channels %v",
			picture.facts.Semantics, picture.grids[0].chunk, picture.channels)
	}
}

func TestLensTakesAsManyLevelsOfATIFFAsTheReader(t *testing.T) {
	const edge = 1 << 18
	part := &tiff.Picture{Size: [5]int64{1, 1, 1, edge, edge}, Number: samples.Uint8}
	for i := range lensMaxLevels + 1 {
		size := int64(edge) >> i
		part.Levels = append(part.Levels, tiff.Level{
			Width: size, Height: size, BlockWidth: 256, BlockHeight: 256, BlockBytes: 1 << 16, IsPacked: true,
		})
	}
	for count, want := range map[int][]string{lensMaxLevels: nil, lensMaxLevels + 1: {"level:ignored:16"}} {
		part := *part
		part.Levels = part.Levels[:count]
		picture, err := lensTIFFPicture(&part)
		if err != nil {
			t.Fatal(err)
		}
		if len(picture.grids) != lensMaxLevels || !slices.Equal(picture.facts.Notes, want) {
			t.Errorf("of %d levels %d are used, with the notes %q", count, len(picture.grids), picture.facts.Notes)
		}
	}
}
