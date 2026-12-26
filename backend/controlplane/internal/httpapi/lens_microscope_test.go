package httpapi

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"image"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/microscope"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// lensTestMicroscope is a file that the package microscope is tested with, too.
func lensTestMicroscope(t *testing.T, name string) []byte {
	t.Helper()
	content, err := os.ReadFile(filepath.Join("..", "microscope", "testdata", name))
	if err != nil {
		t.Fatal(err)
	}
	return content
}

// lensTestNumbered has the samples of these files, in which each has a number of its own. They are in the
// order in which a level is read, and begin at a time point.
func lensTestNumbered(number string, first int64, shape [5]int64) []byte {
	var made []byte
	for c := range shape[1] {
		for t := range shape[0] {
			for z := range shape[2] {
				for y := range shape[3] {
					for x := range shape[4] {
						count := x + 50*y + 3000*z + 20000*c + 90000*(first+t)
						if number == "uint8" {
							made = append(made, byte(count%251))
						} else {
							made = binary.LittleEndian.AppendUint16(made, uint16(count%65521))
						}
					}
				}
			}
		}
	}
	return made
}

func TestLensShowsTheFilesOfMicroscopes(t *testing.T) {
	type picture struct {
		name   string
		shape  [5]int64
		number string
		first  int64 // time point by which the samples are numbered
		scale  [3]float64
		labels []string
	}
	unknown := [3]float64{1, 1, 1}
	for name, want := range map[string][]picture{
		"tiles.czi":         {{"tiles.czi", [5]int64{2, 2, 2, 21, 34}, "uint16", 0, [3]float64{2, 0.5, 0.25}, []string{"DAPI", "GFP"}}},
		"zstd-split-u2.czi": {{"zstd-split-u2.czi", [5]int64{1, 1, 3, 30, 40}, "uint16", 0, unknown, nil}},
		"colors-u1.czi":     {{"colors-u1.czi", [5]int64{1, 3, 1, 11, 13}, "uint8", 0, unknown, nil}},
		"levels.czi":        {{"levels.czi", [5]int64{1, 1, 1, 20, 40}, "uint8", 0, unknown, nil}},
		"scenes.czi": {
			{"Scene 1", [5]int64{1, 1, 1, 7, 9}, "uint8", 0, unknown, nil},
			{"Scene 2", [5]int64{1, 1, 1, 5, 6}, "uint8", 1, unknown, nil},
		},
		"positions.nd2": {
			{"A1", [5]int64{1, 2, 3, 5, 7}, "uint16", 0, [3]float64{1.5, 0.65, 0.65}, []string{"DAPI", "GFP"}},
			{"B2", [5]int64{1, 2, 3, 5, 7}, "uint16", 1, [3]float64{1.5, 0.65, 0.65}, []string{"DAPI", "GFP"}},
		},
		"pictures.lif": {
			{"scan", [5]int64{1, 2, 2, 5, 7}, "uint8", 0, [3]float64{1e6, 1e6, 1e6}, nil},
			{"plate/waves", [5]int64{1, 4, 1, 5, 7}, "uint8", 1, [3]float64{1e6, 1e6, 1e6}, []string{"0 nm", "1000000000 nm"}},
		},
	} {
		t.Run(name, func(t *testing.T) {
			server := newLensTestServer(t, withLensTestFormats(lensFormatCZI, lensFormatND2, lensFormatLIF))
			id := server.upload(name, lensTestMicroscope(t, name))
			for i, want := range want {
				path := "lens"
				if i > 0 {
					path = fmt.Sprintf("lens?image=%d", i)
				}
				document := server.picture(id, path)
				level, got := server.finest(id, document, map[string]int64{"uint8": 1, "uint16": 2}[want.number])
				if level.shape != want.shape || level.number != want.number || document.Ultra.Name != want.name {
					t.Fatalf("picture %d is %q, %v of %s", i, document.Ultra.Name, level.shape, level.number)
				}
				if !bytes.Equal(got, lensTestNumbered(want.number, want.first, want.shape)) {
					t.Errorf("%s has other samples than its file", want.name)
				}
				if got := [3]float64(level.scale[2:]); got != want.scale {
					t.Errorf("%s: the distances are %v, not %v", want.name, got, want.scale)
				}
				for _, label := range want.labels {
					if !lensTestHasChannel(document, label) {
						t.Errorf("%s: no channel is called %q in %+v", want.name, label, document.Ultra.Channels)
					}
				}
				if isColor := document.Ultra.Semantics == lensColour; isColor != strings.HasPrefix(name, "colors") {
					t.Errorf("%s: the samples are said to be %q", want.name, document.Ultra.Semantics)
				}
				if len(document.Ultra.Notes) > 0 {
					t.Errorf("%s has the notes %q", want.name, document.Ultra.Notes)
				}
			}
		})
	}
}

func lensTestHasChannel(document lensDocument, name string) bool {
	return slices.ContainsFunc(document.Ultra.Channels, func(channel lensChannel) bool { return channel.Name == name })
}

func TestLensUsesTheLevelsInTheFileOfAMicroscope(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatCZI))
	id := server.upload("levels.czi", lensTestMicroscope(t, "levels.czi"))
	document := server.document(id)
	_, levels := server.levels(document)
	if len(levels) != 2 || levels[1].path != "1" || [2]float64(levels[1].scale[3:]) != [2]float64{2, 2} {
		t.Fatalf("the levels are %+v", levels)
	}
	if got := server.read(id, document, levels[1], 1); !bytes.Equal(got, lensTestNumbered("uint8", 1, [5]int64{1, 1, 1, 10, 20})) {
		t.Error("the coarser level has other samples than its file")
	}
	// Nobody knows how that level was made, and for labels that matters. So others are computed.
	// This picture is so small that there are none.
	if _, levels := server.levels(server.picture(id, "lens?semantics=labels")); len(levels) != 1 {
		t.Errorf("the levels of labels are %+v", levels)
	}
}

// An LSM file is a TIFF, and is read as one.
func TestLensOpensAnLSMFile(t *testing.T) {
	content, err := os.ReadFile("../tiff/testdata/lsm.tif")
	if err != nil {
		t.Fatal(err)
	}
	server := newLensTestServer(t, withLensTestFormats(lensFormatLSM))
	id := server.upload("cells.lsm", content)
	document := server.document(id)
	level, got := server.finest(id, document, 2)
	if level.number != "uint16" || int64(len(got)) != 2*lensBoxSize(level.shape) || level.shape[2] != 3 {
		t.Errorf("level 0 has %v %s", level.shape, level.number)
	}
	group := document.Metadata[lensGroupFile]
	if !lensTestHasChannel(document, "Ch1-T1") || !strings.Contains(group, `"unit":"micrometer"`) {
		t.Errorf("the metadata is that of any TIFF: %+v and %s", document.Ultra.Channels, group)
	}
}

// lensTestCountedReads counts what is read from a file.
type lensTestCountedReads struct {
	io.ReaderAt
	bytes int
}

func (file *lensTestCountedReads) ReadAt(into []byte, at int64) (int, error) {
	count, err := file.ReaderAt.ReadAt(into, at)
	file.bytes += count
	return count, err
}

// A piece that is packed is unpacked as a whole. If each chunk of it did that again, a mosaic would take
// many times as long. To keep track of a very small one takes more memory than is in it.
func TestLensKeepsThePiecesThatItUnpacked(t *testing.T) {
	for name, isKept := range map[string]bool{"zstd-header-f4.czi": true, "zstd-u1.czi": false} {
		content := lensTestMicroscope(t, name)
		source := &lensTestCountedReads{ReaderAt: bytes.NewReader(content)}
		file, err := microscope.Open(t.Context(), source, int64(len(content)))
		if err != nil {
			t.Fatal(err)
		}
		engine := newLensEngine()
		read := func(version string, x int64) int {
			before := source.bytes
			picture := engine.microscopePicture(source, version, lensMicroscopePictures(file), 0)
			sample := make([]byte, picture.number.Bytes())
			if err := picture.read(t.Context(), 0, [5]int64{0, 0, 0, 0, x}, [5]int64{1, 1, 1, 1, 1}, sample); err != nil {
				t.Fatal(err)
			}
			return source.bytes - before
		}
		first, again, other := read("a version", 0), read("a version", 1), read("another version", 1)
		if (again < first) != isKept || other != first {
			t.Errorf("%s: a sample takes %d bytes of the file, the next one %d, and one of another version %d",
				name, first, again, other)
		}
	}
}

// Its copy would come after a queue and a conversion. A list may have many of these files, so nothing is kept
// of them but the small pictures.
func TestTheFileOfAMicroscopeHasASmallPictureWithoutACopy(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatCZI, lensFormatND2, lensFormatLIF))
	for name, want := range map[string]image.Point{
		"positions.nd2":      image.Pt(7, 5),
		"pictures.lif":       image.Pt(7, 5),
		"tiles.czi":          image.Pt(34, 42), // The rows lie twice as far apart as the columns.
		"zstd-header-f4.czi": {},
	} {
		id := server.upload(name, lensTestMicroscope(t, name))
		drawn := server.thumbnail(id)
		if got := drawn.Bounds().Size(); got != want && want != (image.Point{}) {
			t.Errorf("%s: the small picture has %v pixels, want %v", name, got, want)
		}
		if colors := strings.Fields(lensTestColors(drawn))[1:]; slices.Max(colors) == slices.Min(colors) {
			t.Errorf("%s: there is nothing to see in it", name)
		}
	}
	if kept := len(server.engine.microscopes.kept); kept > 0 {
		t.Errorf("%d files are kept, which may push out those that people look at", kept)
	}
	server.engine.parts.Drop(func(key lensPartKey) bool {
		if strings.HasPrefix(key.path, lensPiece) {
			t.Errorf("a piece is kept: %+v", key)
		}
		return false
	})
}

func TestLensLeavesOutPicturesThatItCannotShow(t *testing.T) {
	const tooLong, tooMany = lensMaxAxis + 1, lensMaxChannels + 1
	plain, long, colorful := [5]int64{1, 1, 1, 100, 100}, [5]int64{1, 1, 1, 1, tooLong}, [5]int64{1, tooMany, 1, 1, 1}
	for name, test := range map[string]struct {
		sizes [][5]int64
		shown []string
	}{
		"nothing wrong":          {[][5]int64{plain, plain}, []string{"0", "1"}},
		"a small one at the end": {[][5]int64{plain, plain, colorful}, []string{"0", "1"}},
		"a small one in front":   {[][5]int64{colorful, plain}, []string{"1"}},
		"the largest":            {[][5]int64{plain, long}, nil},
		"the only one":           {[][5]int64{colorful}, nil},
	} {
		file := &microscope.File{}
		for i, size := range test.sizes {
			file.Pictures = append(file.Pictures, &microscope.Picture{Picture: tiff.Picture{
				Name: fmt.Sprint(i), Size: size, Number: samples.Uint8,
				Levels: []tiff.Level{{Width: size[4], Height: size[3], BlockWidth: size[4], BlockHeight: size[3]}},
			}})
		}
		list := lensMicroscopePictures(file)
		var shown, inFile []string
		for i, picture := range list.pictures {
			shown, inFile = append(shown, picture.facts.Name), append(inFile, list.inFile[i].Name)
		}
		if !slices.Equal(shown, test.shown) || !slices.Equal(inFile, test.shown) {
			t.Errorf("%s: shows %q, which are %q in the file, %v", name, shown, inFile, list.refusal)
		}
		if refusal := (lensRefusal{}); test.shown == nil && (!errors.As(list.refusal, &refusal) || refusal.reason != lensReasonFormat) {
			t.Errorf("%s: the error is %v", name, list.refusal)
		}
		if test.shown != nil && slices.Contains(list.pictures[0].facts.Notes, tiff.NotePages) != (len(test.shown) < len(test.sizes)) {
			t.Errorf("%s: the notes are %q", name, list.pictures[0].facts.Notes)
		}
	}
}

func TestLensSaysWhatIsWrongWithTheFileOfAMicroscope(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatCZI, lensFormatND2, lensFormatLIF))
	jpeg2000 := []byte("\x00\x00\x00\x0cjP  \r\n\x87\n, which is how the first ND2 files began")
	tiles := lensTestMicroscope(t, "tiles.czi")
	for name, test := range map[string]struct {
		content []byte
		want    string
	}{
		"cells.lif": {[]byte("what a microscope wrote"), `415 {"error":"lens_unsupported","reason":"format"}`},
		"old.nd2":   {jpeg2000, `415 {"error":"lens_unsupported","reason":"format"}`},
		"cut.czi":   {tiles[:len(tiles)/2], `422 {"error":"lens_unreadable","reason":"damaged"}`},
	} {
		if got := server.answer(server.upload(name, test.content), "lens"); got != test.want {
			t.Errorf("%s: %s, want %s", name, got, test.want)
		}
	}
}

// The copy was how all of these files were shown before. It still is for those that are not read here, and
// if somebody switches a format off.
func TestLensShowsTheCopyOfAFileOnlyIfItHasTo(t *testing.T) {
	info, copied, _ := lensTestCopy(t)
	ofCopy := []string{"file:converted", "scene:2/3"}
	ofDamaged := append(ofCopy[:2:2], "file:damaged")
	for format, recording := range map[string][]byte{
		lensFormatND2: lensTestMicroscope(t, "positions.nd2"),
		lensFormatIMS: lensTestHDF5(t, "imaris"),
	} {
		for name, test := range map[string]struct {
			formats []string
			content []byte
			hasCopy bool
			format  string // in the answer of the viewer
			notes   []string
		}{
			"a file that is read":        {lensFormats, recording, true, format, nil},
			"without a copy":             {lensFormats, recording, false, format, nil},
			"a file that is not read":    {lensFormats, []byte("what a microscope wrote"), true, format, ofCopy},
			"half of a file":             {lensFormats, recording[:len(recording)/2], true, format, ofDamaged},
			"switched off":               {[]string{lensFormatConverted}, recording, true, lensFormatConverted, ofCopy},
			"switched off, without copy": {[]string{lensFormatConverted}, recording, false, "", nil},
			"both switched off":          {[]string{lensFormatTIFF}, recording, true, "", nil},
		} {
			name = format + ", " + name
			server := newLensTestServer(t, withLensTestFormats(test.formats...))
			id := server.upload("cells."+format, test.content)
			if test.hasCopy {
				server.copied(id, "bioio", "uint16", info, copied)
			}
			_, descriptor := server.viewer(id)
			want := lensTestDisabled
			if test.format != "" {
				want = fmt.Sprintf(`{"supported": true, "format": %q}`, test.format)
			}
			checkLensJSON(t, name, lensTestJSON(t, descriptor["lens"]), want)
			if test.format == "" {
				continue
			}
			if notes := server.document(id).Ultra.Notes; !slices.Equal(notes, test.notes) {
				t.Errorf("%s: the notes are %q, not %q", name, notes, test.notes)
			}
		}
	}

	// The list of what is in a file can be in order although the samples cannot be found.
	server := newLensTestServer(t, withLensTestFormats(lensFormats...))
	id := server.upload("brain.ims", bytes.ReplaceAll(lensTestHDF5(t, "imaris"), []byte("TREE\x01"), []byte("tree\x01")))
	if got, want := server.answer(id, "lens"), `422 {"error":"lens_unreadable","reason":"damaged"}`; got != want {
		t.Errorf("without a copy a file with damaged samples gives %s, want %s", got, want)
	}
	server.copied(id, "imgcnv", "uint16", info, copied)
	if notes := server.document(id).Ultra.Notes; !slices.Equal(notes, ofDamaged) {
		t.Errorf("the copy of a file with damaged samples has the notes %q, not %q", notes, ofDamaged)
	}
}
