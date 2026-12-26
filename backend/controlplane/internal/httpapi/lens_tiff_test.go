package httpapi

import (
	"bytes"
	"compress/lzw"
	"compress/zlib"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"net/http"
	"os"
	"runtime"
	"runtime/debug"
	"slices"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// lensTestPage is a page of a TIFF: a plane of samples of one byte, in a single strip.
type lensTestPage struct {
	width, height int
	samples       []byte
	isNegative    bool
	isPacked      bool
	// isHalf means that the samples are floating point numbers of 16 bits.
	isHalf bool
	// packing is the number of a compression in which the samples are given.
	packing int
	// isReduced makes it a coarser level of the page before.
	isReduced bool
	// texts are the tags that have a text, such as 270 for a description.
	texts map[int]string
	// longs are the tags that have several numbers of 32 bits.
	longs map[int][]uint32
}

func newLensTestPage(width, height int) lensTestPage {
	return lensTestPage{width: width, height: height, samples: lensTestSamples(width * height)}
}

func lensTestZlib(content []byte) []byte {
	var packed bytes.Buffer
	writer := zlib.NewWriter(&packed)
	_, _ = writer.Write(content) // a buffer takes everything
	_ = writer.Close()
	return packed.Bytes()
}

// lensTestTIFF writes a TIFF without a word about what its pages mean.
func lensTestTIFF(pages ...lensTestPage) []byte {
	type field struct{ tag, kind, count, value int }
	const text, short, long = 2, 3, 4 // kinds of fields
	u16, u32 := binary.LittleEndian.AppendUint16, binary.LittleEndian.AppendUint32
	number := func(is bool, yes, no int) int {
		if is {
			return yes
		}
		return no
	}
	file := []byte{'I', 'I', 42, 0, 8, 0, 0, 0}
	for i, page := range pages {
		strip := page.samples
		if page.isPacked {
			strip = lensTestZlib(strip)
		}
		behind := len(file) + 2 + (11+len(page.texts)+len(page.longs))*12 + 4
		fields := []field{
			{254, long, 1, number(page.isReduced, 1, 0)},
			{256, long, 1, page.width},
			{257, long, 1, page.height},
			{258, short, 1, number(page.isHalf, 16, 8)}, // bits of a sample
			{259, short, 1, max(page.packing, number(page.isPacked, 8, 1))},
			{262, short, 1, number(page.isNegative, 0, 1)}, // the colour of 0
			{273, long, 1, behind},
			{277, short, 1, 1},
			{278, long, 1, page.height},
			{279, long, 1, len(strip)},
			{339, short, 1, number(page.isHalf, 3, 1)}, // the kind of number
		}
		content := slices.Clone(strip)
		for tag, value := range page.texts {
			value += "\x00"
			at := behind + len(content)
			if len(value) <= 4 {
				at = int(binary.LittleEndian.Uint32(append([]byte(value), 0, 0, 0)))
			} else {
				content = append(content, value...)
			}
			fields = append(fields, field{tag, text, len(value), at})
		}
		for tag, numbers := range page.longs {
			fields = append(fields, field{tag, long, len(numbers), behind + len(content)})
			for _, number := range numbers {
				content = u32(content, number)
			}
		}
		if len(content)%2 == 1 {
			content = append(content, 0)
		}
		slices.SortFunc(fields, func(a, b field) int { return a.tag - b.tag })
		file = u16(file, uint16(len(fields)))
		for _, field := range fields {
			file = u16(u16(file, uint16(field.tag)), uint16(field.kind))
			file = u32(u32(file, uint32(field.count)), uint32(field.value))
		}
		file = u32(file, uint32(number(i == len(pages)-1, 0, behind+len(content))))
		file = append(file, content...)
	}
	return file
}

func TestLensShowsATIFF(t *testing.T) {
	const width, height, depth, channels = 210, 150, 30, 2
	values := make([]uint16, width*height*depth*channels)
	for i := range values {
		values[i] = uint16(i * 40503 >> 3)
	}
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	id := server.upload("stack.ome.tif",
		testOmeTIFFStackBytes(t, width, height, depth, channels, []string{"DAPI", "GFP"}, values))
	document := server.document(id)
	level, got := server.finest(id, document, 2)
	if want := [5]int64{1, channels, depth, height, width}; level.shape != want || level.number != "uint16" {
		t.Fatalf("level 0 has %v %s, want %v uint16", level.shape, level.number, want)
	}
	for c := range channels {
		for z := range depth {
			// The file has the channels of a plane one after the other.
			page := values[(z*channels+c)*width*height:][:width*height]
			plane := got[(c*depth+z)*width*height*2:]
			for i, want := range page {
				if value := binary.LittleEndian.Uint16(plane[2*i:]); value != want {
					t.Fatalf("channel %d, plane %d, sample %d = %d, want %d", c, z, i, value, want)
				}
			}
		}
	}
	if want := [5]float64{1, 1, 1.25, 0.5, 0.5}; level.scale != want {
		t.Errorf("scale = %v, want %v", level.scale, want)
	}
	group := document.Metadata["zarr.json"]
	if want := `{"name":"z","type":"space","unit":"micrometer"}`; !strings.Contains(group, want) {
		t.Errorf("the metadata lacks %s: %s", want, group)
	}
	checkLensJSON(t, "channels", lensTestJSON(t, document.Ultra.Channels), `[{"name": "DAPI", "color": "#00ffff"}, {"name": "GFP", "color": "#00ffff"}]`)
}

func TestLensOpensThePicturesOfATIFF(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	slide, label := newLensTestPage(40, 30), newLensTestPage(20, 25)
	// As tifffile writes them. It gives a picture a name only if somebody has chosen one.
	slide.texts = map[int]string{270: `{"shape": [30, 40]}`}
	label.texts = map[int]string{270: `{"shape": [25, 20], "name": "Label"}`}
	id := server.upload("slide.tif", lensTestTIFF(slide, label))
	document := server.document(id)
	if want := []lensImage{{Path: "0"}, {Path: "1", Name: "Label"}}; !slices.Equal(document.Ultra.Images, want) {
		t.Fatalf("pictures = %+v, want %+v", document.Ultra.Images, want)
	}
	if other := server.picture(id, "lens?image=1"); document.Image != "0" || document.Ultra.Name != "slide.tif" ||
		other.Image != "1" || other.Ultra.Name != "Label" {
		t.Fatalf("picture %q is %q, and %q is %q", document.Image, document.Ultra.Name, other.Image, other.Ultra.Name)
	}
	for i, page := range []lensTestPage{slide, label} {
		document := server.picture(id, "lens?image="+document.Ultra.Images[i].Path)
		level, got := server.finest(id, document, 1)
		if want := [5]int64{1, 1, 1, int64(page.height), int64(page.width)}; level.shape != want {
			t.Errorf("picture %d has %v, want %v", i, level.shape, want)
		}
		if !bytes.Equal(got, page.samples) {
			t.Errorf("picture %d has other samples than its page", i)
		}
	}
	for _, image := range []string{"2", "01", "-1", "0/0", "1/", "/1", "one"} {
		if got := server.get(id, "lens?image="+image); got.Code != http.StatusNotFound {
			t.Errorf("image %q = %d %s, want 404", image, got.Code, got.Body)
		}
	}
	// Other programs find the pictures from the top of the store, as in one that bioformats2raw wrote.
	checkLensJSON(t, "the top of the store", string(server.object(id, document, "zarr.json")),
		`{"zarr_format": 3, "node_type": "group", "attributes": {"ome": {"version": "0.5", "bioformats2raw.layout": 3}}}`)
}

// The first page of a scan is the slide, the others are its label and an overview. If the slide cannot
// be shown, neither of them may be taken for it.
func TestLensDoesNotShowALabelInPlaceOfTheSlide(t *testing.T) {
	const tooLarge = `415 {"error":"lens_unsupported","reason":"no_coarse_level"}`
	// All of it is one packed strip, which would have to stay in memory. Nobody looks into it.
	slide := lensTestPage{width: 16000, height: 16000, samples: []byte("a slide"), isPacked: true}
	label := newLensTestPage(40, 30)
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF, lensFormatConverted))
	for name, pages := range map[string][]lensTestPage{
		"slide first": {slide, label}, "label first": {label, slide},
	} {
		id := server.upload("slide.tif", lensTestTIFF(pages...))
		if got := server.answer(id, "lens"); got != tooLarge {
			t.Errorf("%s: %s", name, got)
		}
		level := newLensTestPage(1000, 1000)
		level.isReduced = true
		copied := lensTestTIFF(lensTestPage{width: slide.width, height: slide.height, samples: []byte("its copy")}, level)
		server.copied(id, "libbioimage", "uint8", derivativeViewerInfoForTest(1, 1, 1, slide.height, slide.width, 512), copied)
		document := server.document(id)
		if !slices.Equal(document.Ultra.Notes, []string{"file:converted"}) {
			t.Errorf("%s: notes = %q", name, document.Ultra.Notes)
		}
		if got := server.object(id, document, "1/c/0/0/0/0/0"); !bytes.Equal(got, level.samples) {
			t.Errorf("%s: the samples are not those of the copy", name)
		}
	}
	// The other way round the file is shown, and says that something in it is not.
	picture := newLensTestPage(17000, 1)
	picture.height = 17000
	id := server.upload("slide.tif", lensTestTIFF(picture, slide))
	document := server.document(id)
	if document.Image != "" || !slices.Equal(document.Ultra.Notes, []string{"pages:ignored"}) {
		t.Errorf("image %q, notes %q", document.Image, document.Ultra.Notes)
	}
	// The others belong to the first one, however large they are.
	if got := server.answer(server.upload("slide.tif", lensTestTIFF(slide, picture)), "lens"); got != tooLarge {
		t.Errorf("with a larger picture behind the slide: %s", got)
	}
	// If some cannot be shown the largest of them counts, in whatever order they come.
	picture.width, picture.height = 14000, 14000
	small := lensTestPage{width: 12000, height: 12000, samples: []byte("a label"), isPacked: true}
	for _, pages := range [][]lensTestPage{{picture, small, slide}, {picture, slide, small}} {
		id := server.upload("slide.tif", lensTestTIFF(pages...))
		if got := server.answer(id, "lens"); got != tooLarge {
			t.Errorf("with a slide of %d x %d behind it: %s", slide.width, slide.height, got)
		}
	}
	// One reason to leave pages out is as good as two.
	unknown := newLensTestPage(8, 8)
	unknown.packing = 34712
	id = server.upload("slide.tif", lensTestTIFF(picture, small, unknown))
	if notes := server.document(id).Ultra.Notes; !slices.Equal(notes, []string{"pages:ignored"}) {
		t.Errorf("notes = %q", notes)
	}
}

// To unpack samples takes much longer than to read them, so a file may have less of those.
func TestLensRefusesLargeTIFFsSoonerIfTheyArePacked(t *testing.T) {
	for name, test := range map[string]struct {
		isPacked, hasLevel bool
		want               error
	}{
		"plain": {}, "packed": {isPacked: true, want: lensUnsupported(lensReasonNoCoarseLevel)},
		"packed, with a small level": {isPacked: true, hasLevel: true},
	} {
		level := tiff.Level{
			Width: 40_000, Height: 30_000, BlockWidth: 512, BlockHeight: 512, BlockBytes: 512 * 512, IsPacked: test.isPacked,
		}
		inFile := &tiff.Picture{Number: samples.Uint8, Size: [5]int64{1, 1, 1, 30_000, 40_000}, Levels: []tiff.Level{level}}
		if level.Width, level.Height = 1250, 938; test.hasLevel {
			inFile.Levels = append(inFile.Levels, level)
		}
		if _, err := lensTIFFPicture(inFile); !errors.Is(err, test.want) {
			t.Errorf("%s: %v, want %v", name, err, test.want)
		}
	}
}

// Which kind of LZW or JPEG a strip is stands only in the strip. If the first one is of a kind that
// nobody reads, all are, and the copy or the previous viewer helps.
func TestLensRefusesATIFFWhoseStripsNobodyReads(t *testing.T) {
	older := lensTestPage{width: 8, height: 8, packing: 5, samples: []byte("\x00\x01 from before 1992")}
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF, lensFormatConverted))
	id := server.upload("old.tif", lensTestTIFF(older))
	if got := server.answer(id, "lens"); got != `415 {"error":"lens_unsupported","reason":"format"}` {
		t.Errorf("without a copy: %s", got)
	}
	info, copied := lensTestPlaneCopy(newLensTestPage(8, 8))
	server.copied(id, "libbioimage", "uint8", info, copied)
	if notes := server.document(id).Ultra.Notes; !slices.Equal(notes, []string{"file:converted"}) {
		t.Errorf("with a copy: notes = %q", notes)
	}

	var strip bytes.Buffer
	writer := lzw.NewWriter(&strip, lzw.MSB, 8)
	_, _ = writer.Write(make([]byte, 64)) // a buffer takes everything
	_ = writer.Close()
	newer := lensTestPage{width: 8, height: 8, packing: 5, samples: strip.Bytes()}
	// If a later one is, the rest of the file may be all right.
	id = server.upload("both.tif", lensTestTIFF(newer, older))
	answer := server.get(id, server.document(id).Store+"0/c/0/0/0/0/0")
	if answer.Code != http.StatusUnprocessableEntity || !strings.Contains(answer.Body.String(), errLensPart.Error()) {
		t.Errorf("the part with an older strip = %d %s", answer.Code, answer.Body)
	}
}

// TestLensLosesOnlyTheDamagedPart gives a stack a plane that lies behind the end of the file.
func TestLensLosesOnlyTheDamagedPart(t *testing.T) {
	const edge = 1100 // so large that each plane has chunks of its own
	page := newLensTestPage(edge, edge)
	whole := lensTestTIFF(page, page, page)
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	id := server.upload("cut.tif", whole[:len(whole)-edge*edge/2])
	document := server.document(id)
	_, levels := server.levels(document)
	path := levels[0].path + "/c/0/0/"
	if got := server.object(id, document, path+"1/0/0"); len(got) == 0 {
		t.Error("a plane that is there has no samples")
	}
	last := server.get(id, document.Store+path+"2/2/2")
	if last.Code != http.StatusUnprocessableEntity {
		t.Errorf("the damaged part = %d %s, want 422", last.Code, last.Body)
	}
	if cache := last.Header().Get("Cache-Control"); cache != "no-store" {
		t.Errorf("Cache-Control of the damaged part = %q", cache)
	}
}

func TestLensRefusesATIFFWithEnormousPackedStrips(t *testing.T) {
	part := func(bytes int64) *tiff.Picture {
		return &tiff.Picture{
			Size: [5]int64{1, 1, 1, 100, 100}, Number: samples.Uint8,
			Levels: []tiff.Level{{
				Width: 100, Height: 100, BlockWidth: 100, BlockHeight: 100, BlockBytes: bytes, IsPacked: true,
			}},
		}
	}
	if _, err := lensTIFFPicture(part(lensMaxBlockBytes)); err != nil {
		t.Error(err)
	}
	var refusal lensRefusal
	if _, err := lensTIFFPicture(part(lensMaxBlockBytes + 1)); !errors.As(err, &refusal) {
		t.Errorf("got the error %v", err)
	}
	many := part(lensMaxBlockBytes + 1)
	many.Levels[0].IsPacked = false // It is read in parts, whatever its size.
	if _, err := lensTIFFPicture(many); err != nil {
		t.Error(err)
	}
}

// A file does not say how its levels were made. If they are averages, they have labels of things that
// are nowhere in the picture.
func TestLensMakesLevelsOfItsOwnForLabels(t *testing.T) {
	picture := newLensTestPage(1100, 900)
	for i := range picture.samples {
		picture.samples[i] = byte(i % 7 * 10)
	}
	mixed := lensTestPage{width: 550, height: 450, samples: bytes.Repeat([]byte{33}, 550*450), isReduced: true}
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	id := server.upload("mask.tif", lensTestTIFF(picture, mixed))

	document := server.document(id)
	kind, levels := server.levels(document)
	if kind != "" || len(levels) != 2 || levels[1].path != "1" || len(document.Ultra.Notes) != 0 {
		t.Fatalf("the levels of the file are %q %+v, notes %q", kind, levels, document.Ultra.Notes)
	}
	if got := server.read(id, document, levels[1], 1); !bytes.Equal(got, mixed.samples) {
		t.Error("the level has other samples than its page")
	}

	document = server.picture(id, "lens?semantics=labels")
	kind, levels = server.levels(document)
	if kind != "mode" || len(levels) < 2 || levels[1].path != "mode/1" || len(document.Ultra.Notes) != 0 {
		t.Fatalf("the levels for labels are %q %+v, notes %q", kind, levels, document.Ultra.Notes)
	}
	for _, label := range server.read(id, document, levels[1], 1) {
		if label%10 != 0 || label > 60 {
			t.Fatalf("a coarser level has the label %d, which is nowhere in the picture", label)
		}
	}

	// Of more than 4 GiB no levels are made. Those of the file are better than none.
	picture = newLensTestPage(70000, 1)
	picture.height = 62000
	id = server.upload("mask.tif", lensTestTIFF(picture, lensTestPage{width: 1094, height: 969, isReduced: true}))
	document = server.picture(id, "lens?semantics=labels")
	if kind, levels := server.levels(document); kind != "" || len(levels) != 2 || levels[1].path != "1" {
		t.Errorf("the levels are %q %+v", kind, levels)
	}
	if !slices.Contains(document.Ultra.Notes, "levels:unknown") {
		t.Errorf("notes = %q", document.Ultra.Notes)
	}
	if notes := server.document(id).Ultra.Notes; len(notes) != 0 {
		t.Errorf("notes = %q for what is no mask", notes)
	}
}

// The overviews of a map can be packed in another way than the map.
func TestLensMakesLevelsInPlaceOfThoseThatNobodyReads(t *testing.T) {
	picture, overview := newLensTestPage(1100, 900), newLensTestPage(550, 450)
	overview.isReduced, overview.packing = true, 50001
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	id, alone := server.upload("map.tif", lensTestTIFF(picture, overview)), server.upload("map.tif", lensTestTIFF(picture))
	document, want := server.document(id), server.document(alone)
	if notes := document.Ultra.Notes; !slices.Equal(notes, []string{"pages:ignored"}) {
		t.Errorf("notes = %q", notes)
	}
	kind, levels := server.levels(document)
	if wantKind, wantLevels := server.levels(want); kind != wantKind || !slices.Equal(levels, wantLevels) {
		t.Fatalf("the levels are %q %+v, and without the overview %q %+v", kind, levels, wantKind, wantLevels)
	}
	if !bytes.Equal(server.read(id, document, levels[1], 1), server.read(alone, want, levels[1], 1)) {
		t.Error("the coarser level has other samples than without the overview")
	}
}

// A picture says "no data" with a number of its own, such as the height of a map where nobody measured.
func TestLensLeavesNoDataOutOfTheLevels(t *testing.T) {
	const missing = 200
	page := newLensTestPage(1100, 900)
	for i := range page.samples {
		page.samples[i] = byte(i * 7919 % 100)
		if i/300%3 == 0 {
			page.samples[i] = missing
		}
	}
	page.texts = map[int]string{42113: fmt.Sprint(missing)}
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	id := server.upload("map.tif", lensTestTIFF(page))
	document := server.document(id)
	if code := document.Ultra.NoData; code == nil || *code != missing {
		t.Fatalf("no data = %v", code)
	}
	_, levels := server.levels(document)
	got := server.read(id, document, levels[1], 1)
	for at := range got {
		x, y := at%550, at/550
		sum, count := 0, 0
		for _, i := range [4]int{0, 1, 1100, 1101} {
			if value := page.samples[2*y*1100+2*x+i]; value != missing {
				sum, count = sum+int(value), count+1
			}
		}
		want := missing
		if count > 0 {
			want = (2*sum + count) / (2 * count)
		}
		if int(got[at]) != want {
			t.Fatalf("sample %d, %d = %d, want %d", x, y, got[at], want)
		}
	}
}

// A microscope that was stopped too early leaves a file with fewer planes than it announces.
func TestLensSaysWhichPlanesATIFFDoesNotHold(t *testing.T) {
	stack := func(edge int) (server *lensTestServer, id string, document lensDocument) {
		values := make([]uint16, edge*edge*3)
		for i := range values {
			values[i] = 7
		}
		file := testOmeTIFFStackBytes(t, edge, edge, 3, 1, []string{"a"}, values)
		// Nothing says any more where the plane in the middle is. Its page becomes a picture of its own.
		entry := []byte(`<TiffData IFD="1" FirstT="0" FirstZ="1" FirstC="0" PlaneCount="1"/>`)
		file = bytes.Replace(file, entry, bytes.Repeat([]byte(" "), len(entry)), 1)
		server = newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
		id = server.upload("cells.ome.tif", file)
		document = server.document(id)
		if document.Image != "0" || !slices.Contains(document.Ultra.Notes, "planes:missing") {
			t.Fatalf("image %q, notes %q", document.Image, document.Ultra.Notes)
		}
		return server, id, document
	}
	const small, large = 20, 400
	server, id, document := stack(small) // Its planes share a chunk.
	chunk := server.object(id, document, "0/0/c/0/0/0/0/0")
	for z, want := range []byte{7, 0, 7} {
		if plane := chunk[z*small*small*2:][:small*small*2]; !bytes.Equal(plane, bytes.Repeat([]byte{want, 0}, small*small)) {
			t.Errorf("plane %d is not %d everywhere", z, want)
		}
	}
	server, id, document = stack(large) // Each of its planes has a chunk of its own.
	server.object(id, document, "0/0/c/0/0/0/0/0")
	answer := server.get(id, document.Store+"0/0/c/0/0/1/0/0")
	if answer.Code != http.StatusNotFound || answer.Header().Get(lensStateHeader) != lensStateAbsent ||
		answer.Header().Get("Cache-Control") != lensImmutable {
		t.Errorf("the chunk that is not there = %d %v", answer.Code, answer.Header())
	}
}

func TestLensSaysWhyATIFFIsNotShown(t *testing.T) {
	for _, test := range []struct{ err, want error }{
		{tiff.ErrNumbers, lensUnsupported(lensReasonDataType)},
		{tiff.ErrBlocks, lensUnsupported(lensReasonNoCoarseLevel)},
		{tiff.ErrUnsupported, lensUnsupported(lensReasonFormat)},
		{tiff.ErrDamaged, lensUnreadable(lensReasonDamaged)},
		{tiff.ErrAbsent, errLensAbsent},
		{context.Canceled, context.Canceled},
	} {
		if got := lensTIFFError(fmt.Errorf("a strip: %w", test.err)); !errors.Is(got, test.want) {
			t.Errorf("%v = %v, want %v", test.err, got, test.want)
		}
	}
	// And what a file with such numbers gets as its answer.
	file := lensTestTIFF(newLensTestPage(40, 30))
	bits := []byte{2, 1, 3, 0, 1, 0, 0, 0} // the tag 258, one short number, before its value
	file[bytes.Index(file, bits)+len(bits)] = 12
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	if got := server.answer(server.upload("scan.tif", file), "lens"); got != `415 {"error":"lens_unsupported","reason":"data_type"}` {
		t.Errorf("samples of 12 bits: %s", got)
	}
}

func TestLensRefusesAFileThatClaimsAChannelForEachByte(t *testing.T) {
	const channels = 4 << 20
	page := newLensTestPage(1, 1)
	page.texts = map[int]string{270: fmt.Sprintf("ImageJ=1.54f\nimages=%[1]d\nchannels=%[1]d\nmode=composite\n", channels)}
	file := lensTestTIFF(page)
	place := []byte{0x11, 1, 4, 0, 1, 0, 0, 0} // the tag 273, one long number, before its value
	binary.LittleEndian.PutUint32(file[bytes.Index(file, place)+len(place):], uint32(len(file)))
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	id := server.upload("cells.tif", append(file, make([]byte, channels)...))
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	if got := server.answer(id, "lens"); got != `415 {"error":"lens_unsupported","reason":"format"}` {
		t.Errorf("four million channels: %s", got)
	}
	runtime.ReadMemStats(&after)
	if taken := int64(after.TotalAlloc - before.TotalAlloc); taken > 8<<20 {
		t.Errorf("it took %d bytes to refuse them", taken)
	}
}

func TestLensClosesTheFilesItOpened(t *testing.T) {
	defer debug.SetGCPercent(debug.SetGCPercent(-1)) // The collector closes what was forgotten.
	// A new file gets the lowest number that is free. Some lower ones may have been given back.
	highest := func() (number uintptr) {
		for range 8 {
			file, err := os.Open(os.DevNull)
			if err != nil {
				t.Fatal(err)
			}
			defer file.Close()
			number = max(number, file.Fd())
		}
		return number
	}
	server := newLensTestServer(t,
		withLensTestFormats(lensFormatTIFF, lensFormatPNG, lensFormatCZI, lensFormatConverted))
	id := server.upload("scan.tif", lensTestTIFF(newLensTestPage(60, 50)))
	photo := server.upload("figure.png", testPNGBytes(t, 60, 50))
	tiles := server.upload("tiles.czi", lensTestMicroscope(t, "tiles.czi"))
	cut := server.upload("cut.czi", lensTestMicroscope(t, "tiles.czi")[:900])
	broken := server.upload("broken.tif", []byte("II*\x00\xff\xff\xff\xff and no more"))
	switchedOff := server.upload("photo.tif", testJPEGBytes(t, 60, 50))
	other := server.upload("cells.nd2", []byte("what a microscope wrote"))
	info, copied, _ := lensTestCopy(t)
	server.copied(other, "bioio", "float32", info, copied)
	document, figure, mosaic := server.document(id), server.document(photo), server.document(tiles)
	for name, ask := range map[string]func(){
		"a document":                    func() { server.document(id) },
		"a chunk":                       func() { server.object(id, document, "0/c/0/0/0/0/0") },
		"a path that is spelled wrong":  func() { server.get(id, document.Store+"0//c") },
		"which viewer opens it":         func() { server.viewer(id) },
		"a refusal":                     func() { server.get(broken, "lens") },
		"a format that is switched off": func() { server.get(switchedOff, "lens") },
		"another copy":                  func() { server.get(other, "lens") },
		"a chunk of a figure":           func() { server.object(photo, figure, "0/c/0/0/0/0/0") },
		"a chunk of tiles":              func() { server.object(tiles, mosaic, "0/c/0/0/0/0/0") },
		"tiles without end":             func() { server.get(cut, "lens") },
	} {
		before := highest()
		for range 50 {
			ask()
		}
		if after := highest(); after > before+5 {
			t.Errorf("%s: about %d files stay open", name, after-before)
		}
	}
}
