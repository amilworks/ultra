package httpapi

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// copied gives an upload the copy that the platform would have made of it.
func (server *lensTestServer) copied(id, reader, dtype string, info map[string]any, tiff []byte) {
	server.t.Helper()
	info["dtype"] = dtype
	record := uploadedResourceRecordForTest(server.t, server.memory, id)
	semantics, ok := viewerDerivativeSemantics(info)
	if !ok {
		server.t.Fatal("the description of the copy is not valid")
	}
	writeStrictDerivativeForTest(server.t, server.root, "", record, info,
		derivativeCapabilitiesForViewer(info, semantics), tiff)
	path := derivedPyramidManifestPath(server.root, id)
	text, err := os.ReadFile(path)
	if err != nil {
		server.t.Fatal(err)
	}
	var manifest derivativeManifest
	if err := json.Unmarshal(text, &manifest); err != nil {
		server.t.Fatal(err)
	}
	manifest.Producer.Reader = reader
	if text, err = json.Marshal(manifest); err != nil {
		server.t.Fatal(err)
	}
	server.writeFile(path, text)
}

// lensTestCopy is a copy of a file with two channels and three planes, and its description.
func lensTestCopy(t *testing.T) (info map[string]any, tiff []byte, values []uint16) {
	t.Helper()
	const width, height, depth, channels = 16, 8, 3, 2
	values = make([]uint16, width*height*depth*channels)
	for i := range values {
		values[i] = uint16(i * 40503 >> 3)
	}
	info = derivativeViewerInfoForTest(1, channels, depth, height, width, 512)
	info["channel_names"] = []any{"DAPI", "FITC"}
	info["physical_spacing"] = map[string]any{"x": 0.11, "y": 0.22, "z": 1.7}
	info["metadata"].(map[string]any)["spacing_units"] = map[string]any{"x": "um", "y": "um", "z": "um"}
	info["scene_count"], info["selected_scene_index"], info["selected_scene_id"] = 3, 1, "Scene1"
	return info, testOmeTIFFStackBytes(t, width, height, depth, channels, []string{"a", "b"}, values), values
}

func TestLensShowsTheCopyOfAFileFromAMicroscope(t *testing.T) {
	info, tiff, values := lensTestCopy(t)
	server := newLensTestServer(t, withLensTestFormats(lensFormatND2, lensFormatConverted))
	id := server.upload("cells.nd2", []byte("what a microscope wrote"))
	if got := server.answer(id, "lens"); got != `415 {"error":"lens_unsupported","reason":"format"}` {
		t.Fatalf("without a copy: %s", got)
	}
	server.copied(id, "bioio", "uint16", info, tiff)
	document := server.document(id)
	level, got := server.finest(id, document, 2)
	if want := [5]int64{1, 2, 3, 8, 16}; level.shape != want || level.number != "uint16" {
		t.Fatalf("level 0 has %v %s", level.shape, level.number)
	}
	for c := range 2 {
		for z := range 3 {
			for i := range 16 * 8 {
				value := binary.LittleEndian.Uint16(got[2*((c*3+z)*16*8+i):])
				if want := values[(z*2+c)*16*8+i]; value != want {
					t.Fatalf("channel %d, plane %d, sample %d = %d, want %d", c, z, i, value, want)
				}
			}
		}
	}
	// What the original said about itself, not what is left of it in the copy.
	if want := [5]float64{1, 1, 1.7, 0.22, 0.11}; level.scale != want {
		t.Errorf("scale = %v, want %v", level.scale, want)
	}
	if group := document.Metadata["zarr.json"]; !strings.Contains(group, `"unit":"micrometer"`) {
		t.Errorf("metadata = %s", group)
	}
	// The colours in the copy are those of the program that writes copies.
	checkLensJSON(t, "channels", lensTestJSON(t, document.Ultra.Channels), `[{"name": "DAPI"}, {"name": "FITC"}]`)
	if document.Ultra.Name != "cells.nd2" {
		t.Errorf("name = %q", document.Ultra.Name)
	}
	for _, note := range []string{"file:converted", "scene:2/3"} {
		if !slices.Contains(document.Ultra.Notes, note) {
			t.Errorf("notes = %q, want %q among them", document.Ultra.Notes, note)
		}
	}
	record := uploadedResourceRecordForTest(t, server.memory, id)
	if document.Store == lensStoreAddress(record.SHA256) {
		t.Error("the store names the content of the file, not of the copy")
	}
}

func TestLensShowsACopyWithFloatsOf16Bits(t *testing.T) {
	copied := lensTestPage{width: 2, height: 1, samples: []byte{0, 0x3c, 0, 0xc1}, isHalf: true}
	server := newLensTestServer(t, withLensTestFormats(lensFormatConverted))
	id := server.upload("cells.nd2", []byte("what a microscope wrote"))
	server.copied(id, "bioio", "float16", derivativeViewerInfoForTest(1, 1, 1, 1, 2, 512), lensTestTIFF(copied))
	level, got := server.finest(id, server.document(id), 4)
	if want := []byte{0, 0, 0x80, 0x3f, 0, 0, 0x20, 0xc0}; level.number != "float32" || !slices.Equal(got, want) {
		t.Errorf("the samples are %s % x, want % x", level.number, got, want)
	}
}

func TestLensShowsOnlyACopyThatHoldsTheFile(t *testing.T) {
	for name, change := range map[string]func(server *lensTestServer, id string, info map[string]any, tiff []byte){
		"with another number type": func(server *lensTestServer, id string, info map[string]any, tiff []byte) {
			server.copied(id, "bioio", "float32", info, tiff)
		},
		"with other sizes": func(server *lensTestServer, id string, info map[string]any, tiff []byte) {
			info["axis_sizes"].(map[string]any)["Z"] = 4
			server.copied(id, "bioio", "uint16", info, tiff)
		},
		"by a reader that is not trusted with these files": func(server *lensTestServer, id string, info map[string]any, tiff []byte) {
			server.copied(id, "libbioimage", "uint16", info, tiff)
		},
		"with a second picture": func(server *lensTestServer, id string, info map[string]any, tiff []byte) {
			page := lensTestPage{width: 16, height: 8, samples: make([]byte, 16*8)}
			info = derivativeViewerInfoForTest(1, 1, 1, 8, 16, 512)
			server.copied(id, "bioio", "uint8", info, lensTestTIFF(page, newLensTestPage(9, 7)))
		},
		"with changed bytes": func(server *lensTestServer, id string, info map[string]any, tiff []byte) {
			server.copied(id, "bioio", "uint16", info, tiff)
			record := uploadedResourceRecordForTest(server.t, server.memory, id)
			_, path, err := findLensCopy(server.root, record, uploadedSourcePathForTest(server.t, server.root, id))
			if err != nil {
				server.t.Fatal(err)
			}
			server.writeFile(path, append(slices.Clone(tiff[:len(tiff)-1]), tiff[len(tiff)-1]+1))
		},
	} {
		t.Run(name, func(t *testing.T) {
			info, tiff, _ := lensTestCopy(t)
			server := newLensTestServer(t, withLensTestFormats(lensFormatND2, lensFormatConverted))
			id := server.upload("cells.nd2", []byte("what a microscope wrote"))
			change(server, id, info, tiff)
			if got := server.answer(id, "lens"); got != `415 {"error":"lens_unsupported","reason":"format"}` {
				t.Errorf("answer = %s", got)
			}
		})
	}
}

func TestLensSaysOfACopyWhatIsKnownOfTheFile(t *testing.T) {
	none := [3]string{}
	for name, test := range map[string]struct {
		spacing, units map[string]any
		scale          [3]float64 // x y z
		want           [3]string
		isLeftOut      bool
	}{
		"in words": {
			map[string]any{"x": 0.1, "y": 0.2, "z": 1.5}, map[string]any{"x": "microns", "y": "Micron", "z": "\u00b5m"},
			[3]float64{0.1, 0.2, 1.5}, [3]string{"micrometer", "micrometer", "micrometer"}, false,
		},
		"in two units": {
			map[string]any{"x": 100.0, "y": 100.0, "z": 0.4}, map[string]any{"x": "nm", "y": "nm", "z": "\u03bcm"},
			[3]float64{100, 100, 0.4}, [3]string{"nanometer", "nanometer", "micrometer"}, false,
		},
		"in pixels": {
			map[string]any{"x": 1.0, "y": 1.0, "z": 4.0}, map[string]any{"x": "pixel", "y": "pixel", "z": "voxel"},
			[3]float64{1, 1, 4}, none, false,
		},
		"in a unit that nobody knows": {
			map[string]any{"x": 3.0, "y": 3.0, "z": 9.0}, map[string]any{"x": "furlong", "y": "furlong", "z": "furlong"},
			[3]float64{1, 1, 1}, none, true,
		},
	} {
		t.Run(name, func(t *testing.T) {
			info, tiff, _ := lensTestCopy(t)
			info["channel_names"] = []any{`C:\Users\Somebody\DAPI.tif`, "/home/somebody/GFP.tif"}
			info["physical_spacing"] = test.spacing
			info["metadata"].(map[string]any)["spacing_units"] = test.units
			server := newLensTestServer(t, withLensTestFormats(lensFormatConverted))
			id := server.upload("cells.nd2", []byte("what a microscope wrote"))
			server.copied(id, "bioio", "uint16", info, tiff)
			document := server.document(id)
			_, levels := server.levels(document)
			if got := [3]float64(levels[0].scale[2:]); got != [3]float64{test.scale[2], test.scale[1], test.scale[0]} {
				t.Errorf("scale = %v", got)
			}
			group := document.Metadata["zarr.json"]
			for axis, unit := range test.want {
				want := fmt.Sprintf(`{"name":"%c","type":"space"}`, "xyz"[axis])
				if unit != "" {
					want = fmt.Sprintf(`{"name":"%c","type":"space","unit":"%s"}`, "xyz"[axis], unit)
				}
				if !strings.Contains(group, want) {
					t.Errorf("the metadata lacks %s: %s", want, group)
				}
			}
			if got := slices.Contains(document.Ultra.Notes, "space:ignored"); got != test.isLeftOut {
				t.Errorf("notes = %q", document.Ultra.Notes)
			}
			checkLensJSON(t, "names without folders", lensTestJSON(t, document.Ultra.Channels),
				`[{"name": "DAPI.tif"}, {"name": "GFP.tif"}]`)
		})
	}
}

// lensTestPlaneCopy is a copy of a flat grey picture with a level that has other numbers than the picture.
func lensTestPlaneCopy(page lensTestPage) (info map[string]any, tiff []byte) {
	half := page
	half.width, half.height, half.isReduced = page.width/2, page.height/2, true
	half.samples = bytes.Repeat([]byte{255}, half.width*half.height)
	info = derivativeViewerInfoForTest(1, 1, 1, page.height, page.width, 512)
	return info, lensTestTIFF(page, half)
}

// The platform writes averages. Where labels are asked for, others are needed.
func TestLensSaysHowTheLevelsOfACopyWereMade(t *testing.T) {
	page := newLensTestPage(1200, 1000)
	info, tiff := lensTestPlaneCopy(page)
	server := newLensTestServer(t, withLensTestFormats(lensFormatConverted))
	id := server.upload("cells.nd2", []byte("what a microscope wrote"))
	server.copied(id, "bioio", "uint8", info, tiff)
	for semantics, want := range map[string]struct{ kind, path string }{"": {"mean", "1"}, "labels": {"mode", "mode/1"}} {
		kind, levels := server.levels(server.picture(id, "lens?semantics="+semantics))
		if kind != want.kind || len(levels) < 2 || levels[1].path != want.path {
			t.Errorf("%q: levels of the kind %q, %+v", semantics, kind, levels)
			continue
		}
		if want := [5]float64{0, 0, 0, 0.5, 0.5}; levels[1].translation != want {
			t.Errorf("%q: the first sample of level 1 lies at %v, want %v", semantics, levels[1].translation, want)
		}
	}
	// Of more than 4 GiB no levels are made. The reader knows that the averages are of no use to labels.
	large := lensTestPage{width: 70000, height: 62000, samples: []byte("a slide")}
	info = derivativeViewerInfoForTest(1, 1, 1, large.height, large.width, 512)
	tiff = lensTestTIFF(large, lensTestPage{width: 1094, height: 969, isReduced: true})
	id = server.upload("slide.nd2", []byte("what a microscope wrote about a slide"))
	server.copied(id, "bioio", "uint8", info, tiff)
	document := server.picture(id, "lens?semantics=labels")
	if kind, levels := server.levels(document); kind != "mean" || len(levels) != 2 || levels[1].path != "1" {
		t.Errorf("levels of the kind %q, %+v", kind, levels)
	}
	if !slices.Equal(document.Ultra.Notes, []string{"file:converted"}) {
		t.Errorf("notes = %q", document.Ultra.Notes)
	}
}

// The program that writes copies goes by the words in a file. Where these call the planes of a stack
// channels, it does so as well, and the engine shows them as depth all the same.
func TestLensShowsTheChannelsOfACopyAsDepthWhereItDoesInTheFile(t *testing.T) {
	const width, height, depth, jpeg2000 = 40, 30, 12, 33005
	values, coarse := lensTestSamples(depth*width*height), lensTestSamples(depth*width*height/4)
	var stack, fine, half []lensTestPage
	for z := range depth {
		page := lensTestPage{width: width, height: height, samples: values[z*width*height:][:width*height]}
		fine = append(fine, page)
		page.packing = jpeg2000
		stack = append(stack, page)
		half = append(half, lensTestPage{
			width: width / 2, height: height / 2, isReduced: true, samples: coarse[z*width*height/4:][:width*height/4],
		})
	}
	stack[0].texts = map[int]string{270: "ImageJ=1.11a\nimages=12\nchannels=12\nhyperstack=true\nmode=grayscale\nspacing=0.5\nunit=um\n"}
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF, lensFormatConverted))
	for name, size := range map[string]struct{ channels, slices int }{
		"a copy with channels": {depth, 1}, "a copy with slices": {1, depth},
	} {
		fine[0].texts = map[int]string{270: fmt.Sprintf(`<OME><Image><Pixels SizeX="40" SizeY="30" SizeZ="%d" SizeC="%d" SizeT="1" `+
			`Type="uint8" DimensionOrder="XYZCT"><TiffData/></Pixels></Image></OME>`, size.slices, size.channels)}
		id := server.upload("stack.tif", append(lensTestTIFF(stack...), name...))
		info := derivativeViewerInfoForTest(1, size.channels, size.slices, height, width, 512)
		server.copied(id, "libbioimage", "uint8", info, lensTestTIFF(slices.Concat(fine, half)...))
		document := server.document(id)
		if want := []string{"axis:as-depth", "file:converted"}; !slices.Equal(document.Ultra.Notes, want) {
			t.Errorf("%s: notes = %q, want %q", name, document.Ultra.Notes, want)
		}
		_, levels := server.levels(document)
		if len(levels) != 2 || levels[0].shape != [5]int64{1, 1, depth, height, width} ||
			levels[1].shape != [5]int64{1, 1, depth, height / 2, width / 2} || levels[0].scale[2] != 0.5 {
			t.Fatalf("%s: levels = %+v", name, levels)
		}
		for i, want := range [][]byte{values, coarse} {
			if !bytes.Equal(server.read(id, document, levels[i], 1), want) {
				t.Errorf("%s: level %d has other samples than the copy", name, i)
			}
		}
	}
}

// If the file itself says that its planes are depth, a copy with channels holds something else.
func TestLensRefusesACopyWithChannelsOfAFileWithDepth(t *testing.T) {
	const width, height, depth, jpeg2000 = 40, 30, 12, 33005
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF, lensFormatConverted))
	for name, size := range map[string]struct {
		channels, slices int
		isShown          bool
	}{"slices": {1, depth, true}, "channels": {depth, 1, false}} {
		stack := make([]lensTestPage, depth)
		for z := range stack {
			stack[z] = newLensTestPage(width, height)
		}
		stack[0].texts = map[int]string{270: fmt.Sprintf(`<OME><Image><Pixels SizeX="40" SizeY="30" SizeZ="%d" SizeC="%d" SizeT="1" `+
			`Type="uint8" DimensionOrder="XYZCT"><TiffData/></Pixels></Image></OME>`, size.slices, size.channels)}
		copied := lensTestTIFF(stack...)
		for z := range stack {
			stack[z].packing = jpeg2000
		}
		stack[0].texts = map[int]string{270: "ImageJ=1.11a\nimages=12\nslices=12\nspacing=0.5\nunit=um\n"}
		id := server.upload("stack.tif", append(lensTestTIFF(stack...), name...))
		info := derivativeViewerInfoForTest(1, size.channels, size.slices, height, width, 512)
		server.copied(id, "libbioimage", "uint8", info, copied)
		const refusal = `415 {"error":"lens_unsupported","reason":"format"}`
		if got := server.answer(id, "lens"); (got != refusal) != size.isShown {
			t.Errorf("a copy with %s: %.200s", name, got)
		}
	}
}

// Planes that lie far apart are not averaged, so few of them are unpacked at once. If the file says that
// they lie closer than the copy does, the levels need more than there is room for.
func TestLensChecksACopyWithTheDistancesOfTheFile(t *testing.T) {
	plane := lensBlock{4096, 4096, 1, 4096 * 4096 * 2}
	picture := &lensPicture{number: samples.Uint16, together: 1, spacing: [3]float64{1, 1, 40}, packed: &plane}
	picture.grids = []lensGrid{{[5]int64{1, 1, 32, 4096, 4096}, [5]int64{1, 1, 1, 512, 512}}}
	if err := picture.check(); err != nil {
		t.Fatal(err)
	}
	near := derivativeSpacing{Value: 1, Unit: "um"}
	err := picture.describe(derivativeSemantics{Spacing: derivativePhysicalSpacing{near, near, near}}, nil)
	if want := lensUnsupported(lensReasonNoCoarseLevel); err != want {
		t.Errorf("error = %v, want %v", err, want)
	}
}

// A TIFF is also shown through its copy if only the way it is cut is in the way. Then the engine knows
// itself what is in the file, and nothing of it may be missing because the copy says less.
func TestLensSaysOfACopyWhatTheTIFFSays(t *testing.T) {
	const width, height = 16000, 12000
	// All of it is one packed strip, which would have to stay in memory.
	scan := lensTestPage{width: width, height: height, samples: []byte("a scan"), isPacked: true, texts: map[int]string{
		270:   "ImageJ=1.54f\nunit=mm\nspacing=3.0\nmin=20.0\nmax=180.0\ncf=0\nc0=-1024.0\nc1=2.0\nvunit=HU\n",
		42113: "255",
	}}
	copied := lensTestPage{width: width, height: height, samples: []byte("its copy"), texts: map[int]string{
		270: `<OME><Image><Pixels SizeX="16000" SizeY="12000" SizeZ="1" SizeC="1" SizeT="1" Type="uint8" ` +
			`DimensionOrder="XYZCT"><Channel Name="Channel 1" Color="-16776961"/><TiffData/></Pixels></Image></OME>`,
	}}
	info := derivativeViewerInfoForTest(1, 1, 1, height, width, 512)
	info["channel_names"] = []any{"Channel 1"}
	info["physical_spacing"] = map[string]any{"x": 0.3528, "y": 0.3528, "z": 1.0}
	info["metadata"].(map[string]any)["spacing_units"] = map[string]any{"x": "mm", "y": "mm", "z": "voxel"}
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF, lensFormatConverted))
	open := func(copied lensTestPage, others ...lensTestPage) string {
		id := server.upload("scan.tif", lensTestTIFF(append([]lensTestPage{scan}, others...)...))
		level := lensTestPage{width: 1000, height: 750, isNegative: copied.isNegative, isReduced: true}
		server.copied(id, "libbioimage", "uint8", info, lensTestTIFF(copied, level))
		return id
	}
	document := server.document(open(copied))
	checkLensJSON(t, "the facts", lensTestJSON(t, document.Ultra), `{
		"name": "scan.tif", "no_data": 255, "notes": ["file:converted"],
		"channels": [{"window": [-984, -664], "slope": 2, "intercept": -1024, "unit": "HU"}]
	}`)
	if group := document.Metadata["zarr.json"]; strings.Contains(group, "0.3528") {
		t.Errorf("the platform and the copy say more than the file: %s", group)
	}
	// Nobody can tell which of two pictures the copy holds, so there is what the platform wrote down.
	other := lensTestPage{width: width, height: height, samples: []byte("another"), isPacked: true, isReduced: true}
	document = server.document(open(copied, other))
	if group := document.Metadata["zarr.json"]; strings.Contains(group, "0.3528") {
		t.Errorf("one of two pictures in the file: %s", group)
	}
	checkLensJSON(t, "channels of one of two", lensTestJSON(t, document.Ultra.Channels), `[{"name": "Channel 1"}]`)

	const refused = `415 {"error":"lens_unsupported","reason":"no_coarse_level"}`
	// Perhaps the numbers were turned round when 0 became black, and perhaps not.
	scan.isNegative = true
	if got := server.answer(open(copied), "lens"); got != refused {
		t.Errorf("a copy that is black where the file is white: %s", got)
	}
	copied.isNegative = true
	if document := server.document(open(copied)); !document.Ultra.Channels[0].Inverted {
		t.Errorf("a copy that is white where the file is: %s", lensTestJSON(t, document.Ultra))
	}
	// The platform and the engine do not agree on what is in this file.
	scan.width++
	if got := server.answer(open(copied), "lens"); got != refused {
		t.Errorf("a copy of something else: %s", got)
	}
}

// A TIFF says what it is however it is packed. The platform takes the resolution of a print for a distance,
// and knows less about the values than the file.
func TestLensSaysOfACopyWhatAFileSaysThatItCannotUnpack(t *testing.T) {
	const width, height, jpeg2000, lerc = 40, 30, 33005, 34887
	packed := func(packing int, texts map[int]string) lensTestPage {
		page := newLensTestPage(width, height)
		page.packing, page.texts = packing, texts
		return page
	}
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF, lensFormatJPEG, lensFormatConverted))
	upload := func(name string, file lensTestPage, distance float64) string {
		info := derivativeViewerInfoForTest(1, 1, 1, height, width, 512)
		info["physical_spacing"] = map[string]any{"x": distance, "y": distance, "z": 1.0}
		info["metadata"].(map[string]any)["spacing_units"] = map[string]any{"x": "um", "y": "um", "z": "voxel"}
		id := server.upload(name, lensTestTIFF(file))
		server.copied(id, "libbioimage", "uint8", info, lensTestTIFF(newLensTestPage(width, height)))
		return id
	}
	slide := packed(jpeg2000, map[int]string{270: "Aperio Image Library v11.2.1\r\n40x30 (256x256) J2K/KDU Q=70|MPP = 0.4990|"})
	unknown := packed(1, map[int]string{34412: "what only the maker of the microscope understands"})
	const screen = 352.8 // 72 dots in an inch
	for name, test := range map[string]struct {
		file     lensTestPage
		distance float64
		want     float64 // or 0 if there is none
	}{
		"slide.tif": {slide, screen, 0.499},
		"slide.svs": {slide, screen, 0.499},
		"plain.tif": {packed(jpeg2000, nil), screen, 0},
		"cells.tif": {unknown, screen, 0},
		"small.tif": {unknown, 0.25, 0.25},
		"photo.jpg": {unknown, screen, 0}, // One that is refused is shown like this too.
		"mouse.lsm": {unknown, 25, 25},    // Such files say nothing about prints.
	} {
		id := upload(name, test.file, test.distance)
		document := server.document(id)
		if _, got := server.finest(id, document, 1); !bytes.Equal(got, lensTestSamples(width*height)) {
			t.Errorf("%s: the samples are not those of the copy", name)
		}
		got := 0.0
		if strings.Contains(document.Metadata["zarr.json"], `{"name":"x","type":"space","unit":"micrometer"}`) {
			_, levels := server.levels(document)
			got = levels[0].scale[4]
		}
		if got != test.want {
			t.Errorf("%s: the distance is %v, not %v", name, got, test.want)
		}
	}

	document := server.document(upload("map.tif", packed(lerc, map[int]string{
		33550: "the size of a pixel on the map", 42113: "0",
		42112: `<GDALMetadata><Item sample="0" role="scale">0.01</Item><Item sample="0" role="unittype">K</Item></GDALMetadata>`,
	}), screen))
	checkLensJSON(t, "the facts of a map", lensTestJSON(t, document.Ultra), `{
		"name": "map.tif", "no_data": 0, "notes": ["space:ignored", "file:converted"],
		"channels": [{"slope": 0.01, "intercept": 0, "unit": "K"}]
	}`)

	scan := packed(jpeg2000, nil)
	scan.isNegative = true
	if got := server.answer(upload("scan.tif", scan, screen), "lens"); got != `415 {"error":"lens_unsupported","reason":"format"}` {
		t.Errorf("a copy that is black where the file is white: %s", got)
	}
	// What the pages of another format are is only known to the platform.
	server.document(upload("scan.ndpi", scan, 0.25))
}

func TestLensMarksACopyInWhichZeroIsWhite(t *testing.T) {
	page := newLensTestPage(40, 30)
	page.isNegative = true
	info, tiff := lensTestPlaneCopy(page)
	info["channel_names"] = []any{"X-ray"}
	server := newLensTestServer(t, withLensTestFormats(lensFormatConverted))
	id := server.upload("scan.nd2", []byte("what a microscope wrote"))
	server.copied(id, "bioio", "uint8", info, tiff)
	checkLensJSON(t, "channels", lensTestJSON(t, server.document(id).Ultra.Channels),
		`[{"name": "X-ray", "inverted": true}]`)
}

// TestLensShowsTheCopyOfAFileItCannotRead is about files of a format that the engine reads, of
// a kind that it does not.
func TestLensShowsTheCopyOfAFileItCannotRead(t *testing.T) {
	const damaged = `422 {"error":"lens_unreadable","reason":"damaged"}`
	unreadable := []byte("II*\x00 and something that is not a list of pages")
	info, tiff, _ := lensTestCopy(t)
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF, lensFormatConverted))
	id := server.upload("cells.tif", unreadable)
	if got := server.answer(id, "lens"); got != damaged {
		t.Fatalf("without a copy: %s", got)
	}
	server.copied(id, "libbioimage", "uint16", info, tiff)
	document := server.document(id)
	if !slices.Contains(document.Ultra.Notes, "file:converted") {
		t.Errorf("notes = %q", document.Ultra.Notes)
	}
	server.finest(id, document, 2)

	// A copy that is not of this file is no help. The user learns what is wrong with the file.
	info["axis_sizes"].(map[string]any)["Z"] = 4
	server.copied(id, "libbioimage", "uint16", info, tiff)
	if got := server.answer(id, "lens"); got != damaged {
		t.Errorf("with a copy of something else: %s", got)
	}

	// Whoever takes "converted" out of the list wants to see no copies at all.
	info, tiff, _ = lensTestCopy(t)
	server = newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	id = server.upload("cells.tif", unreadable)
	server.copied(id, "libbioimage", "uint16", info, tiff)
	if got := server.answer(id, "lens"); got != damaged {
		t.Errorf("with copies switched off: %s", got)
	}
}

// The copy of a photo that was cut off is as large as the whole photo, so nobody sees that a part is missing.
func TestLensSaysOfACopyThatItsFileIsDamaged(t *testing.T) {
	const width, height, jpeg2000 = 60, 45, 33005
	page := newLensTestPage(width, height)
	info, copied := lensTestPlaneCopy(page)
	figure, photo, scan := testPNGBytes(t, width, height), testJPEGBytes(t, width, height), lensTestTIFF(page)
	page.packing = jpeg2000
	server := newLensTestServer(t,
		withLensTestFormats(lensFormatTIFF, lensFormatPNG, lensFormatJPEG, lensFormatConverted))
	for name, test := range map[string]struct {
		content []byte
		want    []string
	}{
		"half of a photo":                {photo[:len(photo)/2], []string{"file:converted", "file:damaged"}},
		"a figure without its end":       {figure[:len(figure)-30], []string{"file:converted", "file:damaged"}},
		"a scan without its pages":       {scan[:20], []string{"file:converted", "file:damaged"}},
		"a scan packed in an unread way": {lensTestTIFF(page), []string{"file:converted"}},
		"a file of another kind":         {[]byte("GIF89a, or so"), []string{"file:converted"}},
		"a photo that needs no copy":     {photo, nil},
		"a figure that needs no copy":    {figure, nil},
		"a scan that needs no copy":      {scan, nil},
	} {
		id := server.upload("scan.tif", test.content)
		server.copied(id, "libbioimage", "uint8", info, copied)
		if notes := server.document(id).Ultra.Notes; !slices.Equal(notes, test.want) {
			t.Errorf("%s: notes = %q, want %q", name, notes, test.want)
		}
	}
}

// A disk that cannot be read for a moment says nothing about the file.
func TestLensAsksAgainForACopyThatCannotBeRead(t *testing.T) {
	info, tiff, _ := lensTestCopy(t)
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF, lensFormatConverted))
	vendor := server.upload("cells.nd2", []byte("what a microscope wrote"))
	server.copied(vendor, "bioio", "uint16", info, tiff)
	broken := server.upload("cells.tif", []byte("II*\x00 and something that is not a list of pages"))
	server.copied(broken, "libbioimage", "uint16", info, tiff)
	document := server.document(vendor)
	path := document.Store + "0/c/0/0/0/0/0"
	want := server.object(vendor, document, "0/c/0/0/0/0/0")

	copies := filepath.Join(server.root, resourceDerivedDir)
	if err := os.Rename(copies, copies+".away"); err != nil {
		t.Fatal(err)
	}
	server.writeFile(copies, nil) // Nothing can be opened in a file.
	for id, addresses := range map[string][]string{vendor: {"lens", path}, broken: {"lens"}} {
		for _, address := range addresses {
			if got := server.get(id, address); got.Code != http.StatusInternalServerError {
				t.Errorf("%s = %d %s, want 500", address, got.Code, got.Body)
			}
		}
	}
	var descriptor map[string]any
	log := lensTestLog(func() { _, descriptor = server.viewer(vendor) })
	checkLensJSON(t, "which viewer opens it meanwhile", lensTestJSON(t, descriptor["lens"]), lensTestNoFormat)
	if !strings.Contains(log, vendor) {
		t.Errorf("the log says nothing of it: %q", log)
	}
	if err := os.Remove(copies); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(copies+".away", copies); err != nil {
		t.Fatal(err)
	}
	server.document(broken)
	if got := server.object(vendor, server.document(vendor), "0/c/0/0/0/0/0"); !bytes.Equal(got, want) {
		t.Error("afterwards the file has other samples")
	}
}

// Which channels are on at first nobody has written down, so that is left to the reader. The copy has other
// names for them, and colours of its own.
func TestLensSaysOnlyTheNamesOfTheChannelsOfACopy(t *testing.T) {
	info := derivativeViewerInfoForTest(1, 5, 1, 8, 16, 512)
	tiff := testOmeTIFFStackBytes(t, 16, 8, 1, 5, []string{"a", "b", "c", "d", "e"}, make([]uint16, 16*8*5))
	server := newLensTestServer(t, withLensTestFormats(lensFormatConverted))
	for name, test := range map[string]struct {
		names []any
		want  string
	}{
		"names":              {[]any{"DAPI", "FITC", "Cy3"}, `[{"name": "DAPI"}, {"name": "FITC"}, {"name": "Cy3"}, {}, {}]`},
		"channels, no names": {nil, "null"},
	} {
		for len(test.names) < 5 {
			test.names = append(test.names, "")
		}
		info["channel_names"] = test.names
		id := server.upload("cells.nd2", []byte("what a microscope wrote"))
		server.copied(id, "bioio", "uint16", info, tiff)
		checkLensJSON(t, name, lensTestJSON(t, server.document(id).Ultra.Channels), test.want)
	}
}

// What is known of the file is said in place of what its copy says. Others use the list of the copy at the same
// time, so nothing of that may get into it.
func TestLensLeavesTheListOfACopyAsItIs(t *testing.T) {
	const width, height, depth, jpeg2000 = 40, 30, 12, 33005
	described, named, _ := lensTestCopy(t)
	pages := make([]lensTestPage, depth)
	for z := range pages {
		pages[z] = newLensTestPage(width, height)
	}
	pages[0].texts = map[int]string{270: `<OME><Image><Pixels SizeX="40" SizeY="30" SizeZ="1" SizeC="12" SizeT="1" ` +
		`Type="uint8" DimensionOrder="XYZCT"><TiffData/></Pixels></Image></OME>`}
	turned := lensTestTIFF(pages...)
	for z := range pages {
		pages[z].packing = jpeg2000
	}
	pages[0].texts = map[int]string{270: "ImageJ=1.11a\nimages=12\nchannels=12\nhyperstack=true\nmode=grayscale\n"}
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF, lensFormatConverted))
	for name, test := range map[string]struct {
		file, reader, number string
		content, copied      []byte
		info                 map[string]any
	}{
		"the names of its channels": {"cells.nd2", "bioio", "uint16", []byte("what a microscope wrote"), named, described},
		"its channels as depth": {
			"stack.tif", "libbioimage", "uint8", lensTestTIFF(pages...), turned,
			derivativeViewerInfoForTest(1, depth, 1, height, width, 512),
		},
	} {
		content, err := tiff.Open(t.Context(), bytes.NewReader(test.copied), int64(len(test.copied)))
		if err != nil {
			t.Fatal(err)
		}
		want := lensTestSaid(t, lensTIFFPictures(content).pictures)
		id := server.upload(test.file, test.content)
		server.copied(id, test.reader, test.number, test.info, test.copied)
		first := lensTestJSON(t, server.document(id))
		var requests sync.WaitGroup
		for range 8 {
			requests.Go(func() {
				if again := lensTestJSON(t, server.document(id)); again != first {
					t.Errorf("%s: the next answer is %s, the first was %s", name, again, first)
				}
			})
		}
		requests.Wait()
		if got := lensTestSaid(t, server.engine.layouts.kept[0].content.pictures); got != want {
			t.Errorf("%s: the list of the copy says\n%s, not\n%s", name, got, want)
		}
	}
}
