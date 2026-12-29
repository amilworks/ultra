package httpapi

import (
	"bytes"
	"compress/gzip"
	"errors"
	"fmt"
	"io"
	"os"
	pathpkg "path"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/hdf5/pictures"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// lensTestHDF5 is a file that the package pictures is tested with, too.
func lensTestHDF5(t *testing.T, name string) []byte {
	t.Helper()
	packed, err := os.Open(filepath.Join("..", "hdf5", "pictures", "testdata", name+".h5.gz"))
	if err != nil {
		t.Fatal(err)
	}
	defer packed.Close()
	unpacked, err := gzip.NewReader(packed)
	if err != nil {
		t.Fatal(err)
	}
	content, err := io.ReadAll(unpacked)
	if err != nil {
		t.Fatal(err)
	}
	return content
}

// lensTestHDF5Level has the samples of a level that is in the file, in the order in which a level is read.
func lensTestHDF5Level(t *testing.T, source io.ReaderAt, picture *pictures.Picture, level int) (all []byte) {
	t.Helper()
	size := picture.Size
	if level > 0 {
		size = picture.Coarser[level-1].Size
	}
	for c := range size[1] {
		for at := range size[0] {
			array, err := picture.Open(t.Context(), source, picture.Part(level, at, c), nil)
			if err != nil {
				t.Fatal(err)
			}
			volume := [5]int64{1, 1, size[2], size[3], size[4]}
			part := make([]byte, lensBoxSize(volume)*picture.Number.Bytes())
			if err := array.Read(t.Context(), source, [5]int64{at, c}, volume, part, nil); err != nil {
				t.Fatal(err)
			}
			all = append(all, part...)
		}
	}
	return all
}

func TestLensShowsThePicturesInAnHDF5File(t *testing.T) {
	for _, name := range []string{"cells.h5", "plane.h5", "arrays.h5", "marks.h5", "axes.h5", "maps.h5", "views.h5", "imaris.ims"} {
		t.Run(name, func(t *testing.T) {
			content := lensTestHDF5(t, strings.TrimSuffix(name, filepath.Ext(name)))
			source := bytes.NewReader(content)
			file, err := pictures.Open(t.Context(), source, source.Size())
			if err != nil {
				t.Fatal(err)
			}
			server := newLensTestServer(t, withLensTestFormats(lensFormatHDF5, lensFormatIMS))
			id := server.upload(name, content)
			for i, inFile := range file.Pictures {
				path, called := "lens", inFile.Name
				if len(file.Pictures) > 1 {
					path = fmt.Sprintf("lens?image=%d", i)
				} else if called == "" {
					called = name
				}
				document := server.picture(id, path)
				if len(file.Pictures) > 1 {
					if images := document.Ultra.Images; len(images) != len(file.Pictures) || images[i].Name != called {
						t.Fatalf("the list of pictures is %v", images)
					}
				}
				_, levels := server.levels(document)
				if finest := levels[0]; document.Ultra.Name != called || finest.shape != inFile.Size || finest.number != inFile.Number.String() {
					t.Fatalf("picture %d is %q, %v of %s", i, document.Ultra.Name, finest.shape, finest.number)
				}
				for number := range 1 + len(inFile.Coarser) {
					got := server.read(id, document, levels[number], inFile.Number.Bytes())
					if !bytes.Equal(got, lensTestHDF5Level(t, source, inFile, number)) {
						t.Errorf("level %d of %s has other samples than its file", number, called)
					}
				}
			}
		})
	}
}

func TestLensSaysWhatAnHDF5FileSays(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatHDF5, lensFormatIMS))
	type facts struct {
		semantics string
		scale     [3]float64 // z y x
		axes      string     // the units of the axes that have one
		time      *lensTime
		names     []string
		colors    []string
		windows   [][2]float64
		units     []string
		notes     []string
	}
	found := map[string]facts{}
	for _, name := range []string{"cells.h5", "arrays.h5", "marks.h5", "axes.h5", "maps.h5", "views.h5", "imaris.ims"} {
		id := server.upload(name, lensTestHDF5(t, strings.TrimSuffix(name, filepath.Ext(name))))
		images := server.document(id).Ultra.Images
		if images == nil {
			images = []lensImage{{Name: name}}
		}
		for i, image := range images {
			path := "lens"
			if len(images) > 1 {
				path = fmt.Sprintf("lens?image=%d", i)
			}
			document := server.picture(id, path)
			_, levels := server.levels(document)
			facts := facts{
				semantics: document.Ultra.Semantics, scale: [3]float64(levels[0].scale[2:]), time: document.Ultra.Time,
				notes: document.Ultra.Notes,
			}
			var group struct {
				Attributes struct {
					OME struct {
						Multiscales []struct{ Axes []struct{ Name, Unit string } }
					}
				}
			}
			server.parse(document, pathpkg.Join(document.Image, lensGroupFile), &group)
			isNamed := func(channel lensChannel) bool { return channel.Name != "" }
			for _, channel := range document.Ultra.Channels {
				if slices.ContainsFunc(document.Ultra.Channels, isNamed) {
					facts.names = append(facts.names, channel.Name)
				}
				if channel.Color != "" {
					facts.colors = append(facts.colors, channel.Color)
				}
				if channel.Window != nil {
					facts.windows = append(facts.windows, *channel.Window)
				}
				if channel.Unit != "" {
					facts.units = append(facts.units, channel.Unit)
				}
			}
			for _, axis := range group.Attributes.OME.Multiscales[0].Axes {
				if axis.Unit != "" {
					facts.axes += axis.Name + " " + axis.Unit + " "
				}
			}
			found[image.Name] = facts
		}
	}
	cells, unknown := [3]float64{2, 0.25, 0.5}, [3]float64{1, 1, 1}
	const allMicrometres = "z micrometer y micrometer x micrometer "
	for name, want := range map[string]facts{
		"IPFColor":           {semantics: lensColour, scale: cells},
		"FeatureIds":         {semantics: lensLabels, scale: cells},
		"EulerAngles":        {scale: cells, names: []string{"phi1", "Phi", "phi2"}},
		"Quats":              {scale: cells, names: []string{"q0", "q1", "q2", "q3"}},
		"Tensor":             {scale: cells},
		"scan/volume":        {scale: unknown},
		"scan/regions":       {semantics: lensLabels, scale: unknown},
		"scan/density":       {scale: unknown, units: []string{"HU"}},
		"photos/see through": {semantics: lensColour, scale: unknown, notes: []string{"channel:alpha-ignored"}},
		"photos/a flow":      {scale: unknown},
		"indexed":            {semantics: lensColour, scale: unknown},
		"mirrored":           {scale: unknown, notes: []string{"orientation:ignored"}},
		"a photo":            {scale: unknown}, // the one beside the maps
		"objects":            {semantics: lensLabels, scale: unknown},
		"in micrometres":     {scale: [3]float64{2, 0.5, 0.25}, axes: allMicrometres},
		"partly":             {scale: [3]float64{2, 2, 2}, axes: "z nanometer "},
		"without a unit":     {scale: [3]float64{4, 1, 1}},
		"film":               {scale: unknown, axes: "t minute ", time: &lensTime{Step: 1.5, Unit: "minute"}},
		"one/EBSD/Data/IQ":   {scale: [3]float64{0.25, 0.25, 0.5}, axes: "y micrometer x micrometer "},
		"one/EBSD/Data/Euler": {
			scale: [3]float64{0.25, 0.25, 0.5}, axes: "y micrometer x micrometer ", names: []string{"phi1", "Phi", "phi2"},
		},
		"s00": {scale: unknown, notes: []string{tiff.NotePages}},
		"imaris.ims": {
			scale: [3]float64{2, 0.5, 0.5}, axes: "t second " + allMicrometres, time: &lensTime{Step: 5.5, Unit: "second"},
			names: []string{"DAPI", "", "Grün", ""}, colors: []string{"#0000ff", "#ff8000"}, windows: [][2]float64{{100, 2000.5}},
		},
	} {
		if got := found[name]; !reflect.DeepEqual(got, want) {
			t.Errorf("%s: %+v, want %+v", name, got, want)
		}
	}
}

// A large recording has its coarser levels in the file. What is said about them has to fit those that the
// server computes of others: that they are averages, by how much they are smaller, and where they lie.
func TestLensUsesTheLevelsInAnHDF5File(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatHDF5, lensFormatIMS))
	for name, want := range map[string]struct {
		path          string
		scale, shift  [3][3]float64 // z y x of each level
		shapes, parts [3][5]int64
	}{
		"views.h5": {
			"lens?image=0", [3][3]float64{{1, 1, 1}, {1, 2, 2}, {2, 4, 4}}, [3][3]float64{{}, {0, 0.5, 0.5}, {0.5, 1.5, 1.5}},
			[3][5]int64{{3, 1, 6, 40, 50}, {3, 1, 6, 20, 25}, {3, 1, 3, 10, 12}}, [3][5]int64{{1, 1, 6, 40, 50}, {1, 1, 6, 20, 25}, {1, 1, 3, 10, 12}},
		},
		"imaris.ims": {
			"lens", [3][3]float64{{2, 0.5, 0.5}, {2, 1, 1}, {4, 2, 2}}, [3][3]float64{{}, {0, 0.25, 0.25}, {1, 0.75, 0.75}},
			[3][5]int64{{2, 4, 7, 45, 50}, {2, 4, 7, 22, 25}, {2, 4, 3, 11, 12}}, [3][5]int64{{1, 1, 7, 45, 50}, {1, 1, 7, 22, 25}, {1, 1, 3, 11, 12}},
		},
	} {
		id := server.upload(name, lensTestHDF5(t, strings.TrimSuffix(name, filepath.Ext(name))))
		document := server.picture(id, want.path)
		kind, levels := server.levels(document)
		if kind != "mean" || len(levels) != 3 {
			t.Fatalf("%s: the levels are %q, %+v", name, kind, levels)
		}
		for i, level := range levels {
			if scale := [3]float64(level.scale[2:]); scale != want.scale[i] || level.shape != want.shapes[i] || level.chunk != want.parts[i] {
				t.Errorf("%s: level %d is %+v", name, i, level)
			}
			if shift := [3]float64(level.translation[2:]); shift != want.shift[i] {
				t.Errorf("%s: level %d lies at %v, not %v", name, i, shift, want.shift[i])
			}
		}
	}
}

// Only what is in the file tells whether there is anything to see. If there is not, the interface opens the
// previous viewer at once.
func TestViewerLooksIntoAnHDF5File(t *testing.T) {
	cells := lensTestHDF5(t, "cells")
	const (
		asHDF5    = `{"supported": true, "format": "hdf5"}`
		asDamaged = `{"supported": false, "reason": "damaged"}`
	)
	for name, test := range map[string]struct {
		name, viewer, document string
		content                []byte
	}{
		"pictures":           {"scan.h5", asHDF5, "", cells},
		"another ending":     {"Scan.DREAM3D", asHDF5, "", cells},
		"one of a series":    {"scan.h5_12", asHDF5, "", cells},
		"only tables":        {"model.h5", lensTestNoFormat, `415 {"error":"lens_unsupported","reason":"format"}`, lensTestHDF5(t, "tables")},
		"an older format":    {"scan.hdf", lensTestNoFormat, `415 {"error":"lens_unsupported","reason":"format"}`, []byte("\x0e\x03\x13\x01 is HDF4")},
		"half of a file":     {"half.h5", asDamaged, `422 {"error":"lens_unreadable","reason":"damaged"}`, cells[:len(cells)/2]},
		"tables of cells":    {"cells.h5ad", lensTestNoFormat, `415 {"error":"lens_unsupported","reason":"format"}`, cells},
		"with another type":  {"scan.h5.txt", lensTestNoFormat, `415 {"error":"lens_unsupported","reason":"format"}`, cells},
		"nothing in it":      {"empty.h5", lensTestNoFormat, `415 {"error":"lens_unsupported","reason":"format"}`, []byte("\n")},
		"what others packed": {"scan.h5.gz", lensTestNoFormat, `415 {"error":"lens_unsupported","reason":"format"}`, cells},
	} {
		server := newLensTestServer(t, withLensTestFormats(lensFormats...))
		id := server.upload(test.name, test.content)
		_, descriptor := server.viewer(id)
		checkLensJSON(t, name, lensTestJSON(t, descriptor["lens"]), test.viewer)
		if test.document == "" {
			server.document(id)
		} else if got := server.answer(id, "lens"); got != test.document {
			t.Errorf("%s: %s, want %s", name, got, test.document)
		}
	}

	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF, lensFormatConverted))
	_, descriptor := server.viewer(server.upload("scan.h5", cells))
	checkLensJSON(t, "switched off", lensTestJSON(t, descriptor["lens"]), lensTestDisabled)
}

func TestLensLeavesOutArraysThatAreTooLarge(t *testing.T) {
	plain, long := [5]int64{1, 1, 1, 100, 100}, [5]int64{1, 1, 1, 100, lensMaxAxis + 1}
	many, packed := [5]int64{1, lensMaxChannels + 1, 1, 8, 8}, [5]int64{1, 1, 1025, 1024, 1024}
	cubes := &pictures.Block{Channels: 1, Depth: 64, Height: 64, Width: 64, Bytes: 64 * 64 * 64}
	for name, test := range map[string]struct {
		pictures     []*pictures.Picture
		isIncomplete bool
		shown        []string
		refusal      string
	}{
		"nothing wrong":         {[]*pictures.Picture{{Size: plain}, {Size: plain}}, false, []string{"0", "1"}, ""},
		"some cannot be read":   {[]*pictures.Picture{{Size: plain}, {Size: plain}}, true, []string{"0", "1"}, ""},
		"too long":              {[]*pictures.Picture{{Size: plain}, {Size: long}, {Size: plain}}, false, []string{"0", "2"}, ""},
		"too many channels":     {[]*pictures.Picture{{Size: plain}, {Size: many, Unit: "HU"}}, false, []string{"0"}, ""},
		"too much to unpack":    {[]*pictures.Picture{{Size: plain}, {Size: packed, Block: cubes}}, false, []string{"0"}, ""},
		"not too much to read":  {[]*pictures.Picture{{Size: plain}, {Size: packed}}, false, []string{"0", "1"}, ""},
		"the first is too long": {[]*pictures.Picture{{Size: long}, {Size: plain}}, false, nil, lensReasonFormat},
		"the first is too much": {[]*pictures.Picture{{Size: packed, Block: cubes}, {Size: plain}}, false, nil, lensReasonNoCoarseLevel},
		"a block is too large": {[]*pictures.Picture{{Size: plain, Block: &pictures.Block{
			Channels: 1, Depth: 1, Height: 100, Width: 2 << 20, Bytes: 200 << 20,
		}}}, false, nil, lensReasonNoCoarseLevel},
		"a block of a coarser level is too large": {[]*pictures.Picture{{Size: plain, Coarser: []pictures.Level{{
			Size: [5]int64{1, 1, 1, 50, 50}, Scale: [3]float64{2, 2, 1},
			Block: &pictures.Block{Channels: 1, Depth: 1, Height: 100, Width: 2 << 20, Bytes: 200 << 20},
		}}}}, false, nil, lensReasonNoCoarseLevel},
		// Each of the colours is in blocks of its own, so there are three times as many.
		"blocks of single colours": {[]*pictures.Picture{{Size: [5]int64{1, 3, 1, 100, 100}, IsColor: true, Block: &pictures.Block{
			Channels: 1, Depth: 1, Height: 100, Width: 600 << 10, Bytes: 100 * 600 << 10,
		}}}, false, nil, lensReasonNoCoarseLevel},
	} {
		for i, picture := range test.pictures {
			picture.Name, picture.Number = fmt.Sprint(i), samples.Uint8
		}
		list := lensArrays(&pictures.File{Pictures: test.pictures, IsIncomplete: test.isIncomplete})
		var shown, inFile []string
		for i, picture := range list.pictures {
			shown, inFile = append(shown, picture.facts.Name), append(inFile, list.inFile[i].Name)
		}
		refusal := lensRefusal{}
		errors.As(list.refusal, &refusal)
		if !slices.Equal(shown, test.shown) || !slices.Equal(inFile, test.shown) || refusal.reason != test.refusal {
			t.Errorf("%s: shows %q, which are %q in the file, %v", name, shown, inFile, list.refusal)
			continue
		}
		if test.shown == nil {
			continue
		}
		isTold := slices.Contains(list.pictures[0].facts.Notes, tiff.NotePages)
		if wants := test.isIncomplete || len(test.shown) < len(test.pictures); isTold != wants {
			t.Errorf("%s: the notes are %q", name, list.pictures[0].facts.Notes)
		}
	}
}

// A piece is unpacked as a whole. If each plane in it did that again, a volume would take many times as long.
func TestLensKeepsThePiecesOfAnArray(t *testing.T) {
	content := lensTestHDF5(t, "stack")
	source := &lensTestCountedReads{ReaderAt: bytes.NewReader(content)}
	file, err := pictures.Open(t.Context(), source, int64(len(content)))
	if err != nil {
		t.Fatal(err)
	}
	engine := newLensEngine()
	picture := lensArrayFrom(source, engine.openArrays, lensPieces{engine, "a version"}, lensArrays(file), 0)
	if err := picture.open(t.Context()); err != nil {
		t.Fatal(err)
	}
	read := func(z int64) int {
		before := source.bytes
		sample := make([]byte, picture.number.Bytes())
		if err := picture.read(t.Context(), 0, [5]int64{0, 0, z, 0, 0}, [5]int64{1, 1, 1, 1, 1}, sample); err != nil {
			t.Fatal(err)
		}
		return source.bytes - before
	}
	if first, next := read(0), read(1); first == 0 || next != 0 {
		t.Errorf("a sample takes %d bytes of the file, and the one behind it %d", first, next)
	}
}

// What is unpacked for the small picture of a long list would push out what people look at.
func TestNothingIsKeptOfAnHDF5FileForASmallPicture(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatHDF5))
	uploads, err := os.OpenRoot(server.root)
	if err != nil {
		t.Fatal(err)
	}
	defer uploads.Close()
	path, err := filepath.Rel(server.root, server.stored(server.upload("stack.h5", lensTestHDF5(t, "stack"))))
	if err != nil {
		t.Fatal(err)
	}
	source := &lensSource{
		format: lensFormatHDF5, digest: "a digest", uploads: uploads, path: filepath.ToSlash(path), isForList: true,
	}
	file, err := server.engine.openFile(t.Context(), source)
	if err != nil {
		t.Fatal(err)
	}
	picture, err := file.picture(t.Context(), 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := picture.thumbnailPNG(t.Context(), 2, lensAsStored); err != nil {
		t.Fatal(err)
	}
	if err := file.close(); err != nil {
		t.Fatal(err)
	}
	server.engine.parts.Drop(func(key lensPartKey) bool {
		t.Errorf("a piece is kept: %+v", key)
		return false
	})
	if arrays, files := len(server.engine.openArrays.kept), len(server.engine.arrays.kept); arrays+files > 0 {
		t.Errorf("%d arrays of %d files are kept", arrays, files)
	}
}

func TestLensDescribesTheArraysOfAFileOnce(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormats...))
	id := server.upload("cells.h5", lensTestHDF5(t, "cells"))
	document := server.document(id)
	lensTestDescribedOnce(t, server, id, document, server.engine.arrays)
	isTold := false
	for i, image := range document.Ultra.Images {
		facts := server.picture(id, fmt.Sprintf("lens?image=%d&semantics=labels", i)).Ultra
		isTold = isTold || facts.Name == "FeatureIds" && facts.Semantics == lensLabels
		if facts.Name != image.Name {
			t.Errorf("%s has the name %q in the list", facts.Name, image.Name)
		}
	}
	if !isTold {
		t.Error("nobody says that the grains are labels")
	}
}

func TestLensCountsWhatItKeepsOfArrays(t *testing.T) {
	content := lensTestHDF5(t, "stack")
	file, err := pictures.Open(t.Context(), bytes.NewReader(content), int64(len(content)))
	if err != nil {
		t.Fatal(err)
	}
	array, err := file.Pictures[0].Open(t.Context(), bytes.NewReader(content), pictures.Part{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	list := lensArrays(file)
	var want int64
	for i, picture := range list.pictures {
		want += 4 + (file.Pictures[i].Memory()+picture.weight())/256
	}
	if got := lensArraysPlanes(list); got != want || got < 6*int64(len(list.pictures)) {
		t.Errorf("a list of %d arrays counts as %d planes, not %d", len(list.pictures), got, want)
	}
	if got, want := lensOpenArrayPlanes(array), 4+array.Memory()/256; got != want || got < 6 {
		t.Errorf("an array of which %d bytes are kept counts as %d planes, not %d", array.Memory(), got, want)
	}
}

// There can be hundreds of arrays, so nobody looks into all of them before the file opens. If the first is
// damaged, the previous viewer opens, which may show the others. Of another one it is said once somebody
// wants to see it.
func TestLensSaysThatAnArrayIsDamaged(t *testing.T) {
	content, listOfPieces := lensTestHDF5(t, "arrays"), []byte("TREE\x01")
	server := newLensTestServer(t, withLensTestFormats(lensFormatHDF5))
	damaged := func(at int) string {
		changed := bytes.Clone(content)
		changed[at] = 't'
		return server.upload("arrays.h5", changed)
	}
	const refusal = `422 {"error":"lens_unreadable","reason":"damaged"}`

	id := damaged(bytes.Index(content, listOfPieces))
	if got := server.answer(id, "lens"); got != refusal {
		t.Errorf("a file whose first array is damaged gives %s", got)
	}
	_, descriptor := server.viewer(id)
	checkLensJSON(t, "the first is damaged", lensTestJSON(t, descriptor["lens"]), `{"supported": false, "reason": "damaged"}`)

	id = damaged(bytes.LastIndex(content, listOfPieces))
	_, descriptor = server.viewer(id)
	checkLensJSON(t, "another is damaged", lensTestJSON(t, descriptor["lens"]), `{"supported": true, "format": "hdf5"}`)
	for i, image := range server.document(id).Ultra.Images {
		got := server.answer(id, fmt.Sprintf("lens?image=%d", i))
		if isDamaged := got == refusal; isDamaged != (image.Name == "photos/packed") {
			t.Errorf("%s gives %.80s", image.Name, got)
		}
	}
}
