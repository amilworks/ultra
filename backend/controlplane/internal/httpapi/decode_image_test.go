package httpapi

import (
	"bytes"
	"compress/zlib"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"hash/crc32"
	"image"
	"image/png"
	"maps"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// decodeTest is a server with a single upload.
type decodeTest struct {
	*testing.T
	router   http.Handler
	id, path string
}

func newDecodeTest(t *testing.T, file []byte) decodeTest {
	t.Helper()
	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{Version: "test-version", UploadRoot: uploadRoot})
	id := writeTestUploadFile(t, uploadRoot, "picture.tif", file)
	return decodeTest{t, router, id, filepath.Join(uploadRoot, id+"__picture.tif")}
}

func (test decodeTest) get(path string) *httptest.ResponseRecorder {
	test.Helper()
	answer := analysisAuthedGet(test.T, test.router, "/v2/uploads/"+test.id+path, "test-user", "test-org")
	if answer.Code != http.StatusOK {
		test.Fatalf("%s: status %d, %s", path, answer.Code, answer.Body)
	}
	return answer
}

// preview returns the pixels of a preview in gray.
func (test decodeTest) preview(query string) []byte {
	test.Helper()
	picture, err := png.Decode(test.get("/preview" + query).Body)
	if err != nil {
		test.Fatal(err)
	}
	gray, ok := picture.(*image.Gray)
	if !ok {
		test.Fatalf("the preview is a %T", picture)
	}
	return gray.Pix
}

// ofTifffile returns a file that testdata/make.py of the package tiff has written.
func ofTifffile(t *testing.T, name string) []byte {
	t.Helper()
	file, err := os.ReadFile("../tiff/testdata/" + name + ".tif")
	if err != nil {
		t.Fatal(err)
	}
	return file
}

// onePage returns a TIFF file with a page that has a single strip or tile. All numbers of the page have 32 bits.
func onePage(order binary.ByteOrder, block []byte, tags map[uint16]uint32) []byte {
	file := []byte{'I', 'I', 42, 0, 8, 0, 0, 0}
	if order == binary.BigEndian {
		file = []byte{'M', 'M', 0, 42, 0, 0, 0, 8}
	}
	behind := len(file) + 2 + 12*len(tags) + 4
	file = append(file, make([]byte, behind-len(file))...)
	order.PutUint16(file[8:], uint16(len(tags)))
	for i, tag := range slices.Sorted(maps.Keys(tags)) {
		number := tags[tag]
		switch tag {
		case 273, 324: // its place
			number = uint32(behind)
		case 279, 325: // its length
			number = uint32(len(block))
		}
		entry := file[10+12*i:]
		order.PutUint16(entry, tag)
		order.PutUint16(entry[2:], 4) // the kind of the number
		order.PutUint32(entry[4:], 1)
		order.PutUint32(entry[8:], number)
	}
	return append(file, block...)
}

// numbered has the samples of its files that have 8 bits.
func numbered(width, height int) []byte {
	var samples []byte
	for y := range height {
		for x := range width {
			samples = append(samples, byte(21*(x+50*y)))
		}
	}
	return samples
}

func TestOldLZWFilesHaveAPreview(t *testing.T) {
	// Of 254 different bytes the last one makes the codes longer. Old versions of libtiff wrote the mark behind
	// it with 9 bits nevertheless.
	samples, strip := make([]byte, 254), []byte(nil)
	bits, count := 0, 0
	write := func(code int) {
		for bits, count = bits<<9|code, count+9; count >= 8; count -= 8 {
			strip = append(strip, byte(bits>>(count-8)))
		}
		bits &= 1<<count - 1
	}
	write(256)
	for i := range samples {
		samples[i] = byte(i)
		write(i)
	}
	write(257)
	strip = append(strip, byte(bits<<(8-count)))
	test := newDecodeTest(t, lensTestTIFF(lensTestPage{width: 127, height: 2, samples: strip, packing: 5}))
	if got := test.preview(""); !bytes.Equal(got, samples) {
		t.Errorf("the preview has %v", got)
	}
	if _, err := prepareCaptionImageBase64(t.Context(), test.path, 100); err != nil {
		t.Errorf("for the model that describes it: %v", err)
	}
}

// testFaxes are the same picture of 20 x 6 pixels, which Pillow has written in all ways. In each row 5 white
// pixels are followed by 10 black ones, and each row lies 5 pixels further left than the one before.
var testFaxes = map[string]string{
	"group 3, 0 is white": "" +
		"SUkqACIAAAAAHAmAAmoTDABNTwIADgTAATUJhgAmp4EAAAkAAAEDAAEAAAAUAAAAAQEDAAEAAAAGAAAAAgEDAAEAAAABAAAA" +
		"AwEDAAEAAAADAAAABgEDAAEAAAAAAAAAEQEEAAEAAAAIAAAAFgEDAAEAAAAGAAAAFwEEAAEAAAAZAAAAHAEDAAEAAAABAAAA" +
		"AAAAAA==",
	"group 3, 0 is black": "" +
		"SUkqAB4AAAAAE1M5gAnPAAcM4AJqZzABOeAA4ZwACQAAAQMAAQAAABQAAAABAQMAAQAAAAYAAAACAQMAAQAAAAEAAAADAQMA" +
		"AQAAAAMAAAAGAQMAAQAAAAEAAAARAQQAAQAAAAgAAAAWAQMAAQAAAAYAAAAXAQQAAQAAABUAAAAcAQMAAQAAAAEAAAAAAAAA",
	"group 4, 0 is white": "" +
		"SUkqABoAAAA4Ek1CHDk8nAkmoQ4cnkAEAEAJAAABAwABAAAAFAAAAAEBAwABAAAABgAAAAIBAwABAAAAAQAAAAMBAwABAAAA" +
		"BAAAAAYBAwABAAAAAAAAABEBBAABAAAACAAAABYBAwABAAAABgAAABcBBAABAAAAEgAAABwBAwABAAAAAQAAAAAAAAA=",
	"group 4, 0 is black": "" +
		"SUkqABoAAAAmpk5icOcOTUycxOHOHABABAAJAAABAwABAAAAFAAAAAEBAwABAAAABgAAAAIBAwABAAAAAQAAAAMBAwABAAAA" +
		"BAAAAAYBAwABAAAAAQAAABEBBAABAAAACAAAABYBAwABAAAABgAAABcBBAABAAAAEQAAABwBAwABAAAAAQAAAAAAAAA=",
}

func testFax(t *testing.T, name string) []byte {
	t.Helper()
	file, err := base64.StdEncoding.DecodeString(testFaxes[name])
	if err != nil {
		t.Fatal(err)
	}
	return file
}

func TestFaxesHaveAPreviewStill(t *testing.T) {
	var want []byte
	for y := range 6 {
		for x := range 20 {
			want = append(want, 0)
			if (x/5+y)%3 == 0 {
				want[len(want)-1] = 255
			}
		}
	}
	files := map[string][]byte{}
	for name := range testFaxes {
		files[name] = testFax(t, name)
		// The place of the next page is the end of these files.
		files[name+", without the place of the next page"] = files[name][:len(files[name])-4]
	}
	files["numbers of 32 bits"] = onePage(binary.BigEndian, files["group 4, 0 is black"][8:25], map[uint16]uint32{
		256: 20, 257: 6, 258: 1, 259: 4, 262: 1, 273: 0, 278: 6, 279: 0,
	})
	for name, file := range files {
		if got := newDecodeTest(t, file).preview(""); !bytes.Equal(got, want) {
			t.Errorf("%s: the preview has %v", name, got)
		}
	}
}

func TestABigTIFFHasASizeAndAPreview(t *testing.T) {
	test := newDecodeTest(t, ofTifffile(t, "tiles-u1-zstd-big"))
	if got := test.preview(""); !bytes.Equal(got, numbered(19, 17)) {
		t.Errorf("the preview has %v", got)
	}
	size := uploadImageDescriptorForPath(test.path, "image/tiff")
	if size.Width != 19 || size.Height != 17 || size.ArrayDType != "uint8" || len(size.Warnings) > 0 {
		t.Errorf("it is described as %+v", size)
	}
	if err := validatePreviewSource(t.Context(), test.path); err != nil {
		t.Errorf("a preview is not offered: %v", err)
	}
}

func TestAHistogramCountsNoPadding(t *testing.T) {
	var got uploadHistogramResponse
	answer := newDecodeTest(t, ofTifffile(t, "tiles-u1-deflate")).get("/histogram?bins=256")
	if err := json.Unmarshal(answer.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	want := make([]int, 256)
	for _, sample := range numbered(19, 17) {
		want[sample]++
	}
	if got.Histogram.Min != 0 || got.Histogram.Max != 255 || !slices.Equal(got.Histogram.Bins, want) {
		t.Errorf("the histogram is %+v, not %v", got.Histogram, want)
	}
}

func TestDescriptorsOfFilesThatWorkedStayTheSame(t *testing.T) {
	type descriptor struct {
		width, height, channels int
		number                  string
	}
	for name, want := range map[string]descriptor{
		"strips-bool":         {21, 7, 1, "uint8"},
		"strips-u1-lzw-2":     {5, 7, 1, "uint8"},
		"strips-u2-packbits":  {5, 7, 1, "uint16"},
		"rgb":                 {35, 18, 3, "uint8"},
		"rgba":                {5, 7, 3, "uint8"},
		"rgba-u2":             {5, 7, 3, "uint16"},
		"rgb-u2":              {19, 17, 3, "uint16"},
		"tiles-palette":       {19, 17, 3, "uint16"}, // the colours of a palette have 16 bits
		"group 3, 0 is white": {20, 6, 1, "uint8"},
		"group 4, 0 is black": {20, 6, 1, "uint8"},
	} {
		file := testFax
		if testFaxes[name] == "" {
			file = ofTifffile
		}
		path := newDecodeTest(t, file(t, name)).path
		got := uploadImageDescriptorForPath(path, "image/tiff")
		if (descriptor{got.Width, got.Height, got.ChannelCount, got.ArrayDType}) != want || len(got.Warnings) > 0 {
			t.Errorf("%s is described as %+v", name, got)
		}
	}
}

func TestBothDecodersGiveThePageThatIsWanted(t *testing.T) {
	pages := make([]lensTestPage, 3)
	for z := range pages {
		pages[z] = lensTestPage{width: 2, height: 1, samples: []byte{byte(z), 7}, texts: map[int]string{}}
	}
	pages[0].texts[270] = `<OME><Image><Pixels DimensionOrder="XYZCT" Type="uint8" SizeX="2" SizeY="1" ` +
		`SizeZ="3" SizeC="1" SizeT="1"/></Image></OME>`
	pages[2].texts[34412] = "our own reader does not take pages with this tag"
	test := newDecodeTest(t, lensTestTIFF(pages...))
	for query, want := range map[string][]byte{"?z=0": {0, 7}, "?z=1": {1, 7}, "?z=2": {2, 7}} {
		if got := test.preview(query); !bytes.Equal(got, want) {
			t.Errorf("%s has %v, not %v", query, got, want)
		}
	}
}

func TestFilesWithSmallFaultsHaveAPreviewStill(t *testing.T) {
	page := lensTestPage{width: 2, height: 1, samples: []byte{1, 2, 3, 4, 5}, isPacked: true}
	if got := newDecodeTest(t, lensTestTIFF(page)).preview(""); !bytes.Equal(got, []byte{1, 2}) {
		t.Errorf("a strip with more than its samples: the preview has %v", got)
	}
	// The tag that says how many samples a pixel has becomes one that nobody knows.
	colors := ofTifffile(t, "rgba")
	without := bytes.Replace(colors, []byte{21, 1, 3, 0}, []byte{19, 1, 3, 0}, 1)
	want := newDecodeTest(t, colors).get("/preview").Body.Bytes()
	got := newDecodeTest(t, without).get("/preview").Body.Bytes()
	if bytes.Equal(without, colors) || !bytes.Equal(got, want) {
		t.Error("colours that do not say how many samples they have: the preview is another one")
	}
}

// decodeError returns what goes wrong when a file is decoded without a server.
func decodeError(ctx context.Context, t *testing.T, content []byte) error {
	t.Helper()
	path := filepath.Join(t.TempDir(), "picture.tif")
	if err := os.WriteFile(path, content, 0o600); err != nil {
		t.Fatal(err)
	}
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	_, err = decodeImage(ctx, file)
	return err
}

func TestNeitherDecoderTakesMoreThan64Megapixels(t *testing.T) {
	const width, height = 8192, 8193
	zeros := bytes.Repeat([]byte{0x81, 0}, width*height/128) // PackBits, with 128 of them in two bytes
	page := lensTestPage{width: width, height: height, samples: zeros, packing: 32773}
	if err := decodeError(t.Context(), t, lensTestTIFF(page)); !errors.Is(err, tiff.ErrUnsupported) {
		t.Errorf("a picture of %d x %d: %v", width, height, err)
	}
}

func TestNoMoreIsUnpackedThanAPictureNeeds(t *testing.T) {
	// The strip has far more samples than the picture, and the last of them cannot be unpacked.
	var strip bytes.Buffer
	writer := zlib.NewWriter(&strip)
	_, _ = writer.Write(append([]byte{1, 2}, make([]byte, 1<<16)...)) // a buffer takes everything
	_ = writer.Flush()
	strip.WriteString("no more of this kind")
	file := onePage(binary.LittleEndian, strip.Bytes(), map[uint16]uint32{
		256: 2, 257: 1, 258: 8, 259: 8, 262: 1, 273: 0, 278: math.MaxUint32, 279: 0, // all rows are in one strip
	})
	if got := newDecodeTest(t, file).preview(""); !bytes.Equal(got, []byte{1, 2}) {
		t.Errorf("the preview has %v", got)
	}
}

func TestATileHasNoMoreThan64Megapixels(t *testing.T) {
	const side = 8192
	row := lensTestZlib(make([]byte, 2*side)) // The picture has no other.
	tile := func(width uint32, more ...uint16) []byte {
		tags := map[uint16]uint32{
			256: 2, 257: 1, 258: 8, 259: 8, 262: 1, 322: width, 323: side, 324: 0, 325: 0,
		}
		for _, tag := range more {
			tags[tag] = 0
		}
		return onePage(binary.LittleEndian, row, tags)
	}
	if err := decodeError(t.Context(), t, tile(side)); err != nil {
		t.Errorf("with 64 megapixels: %v", err)
	}
	list := tile(side + 1)
	at := bytes.Index(list, []byte{66, 1, 4, 0, 1, 0, 0, 0}) // the width of the tile
	binary.LittleEndian.PutUint32(list[at+4:], 2)
	binary.LittleEndian.PutUint32(list[at+8:], uint32(at+12+8)) // where the height is
	binary.LittleEndian.PutUint32(list[at+12+8:], side+1)
	unknown := make([]uint16, 4096)
	for i := range unknown {
		unknown[i] = uint16(40000 + i)
	}
	for name, file := range map[string][]byte{
		"with more":                         tile(side + 1),
		"with a list as the width":          list,
		"with more tags than are looked at": tile(side+1, unknown...),
	} {
		if err := decodeError(t.Context(), t, file); err == nil {
			t.Errorf("%s it is unpacked", name)
		}
	}
}

func TestNoPreviewIsOfferedOfMoreThan64Megapixels(t *testing.T) {
	const width, height = 8192, 8193
	zeros := bytes.Repeat([]byte{0x81, 0}, width*height/128)
	page := lensTestPage{width: width, height: height, samples: zeros, packing: 32773}
	described := page
	described.texts = map[int]string{270: `<OME><Image><Pixels DimensionOrder="XYZCT" Type="uint8" SizeX="8192" ` +
		`SizeY="8193" SizeZ="1" SizeC="1" SizeT="1"/></Image></OME>`}
	for name, page := range map[string]lensTestPage{"a TIFF file": page, "an OME-TIFF file": described} {
		test := newDecodeTest(t, lensTestTIFF(page))
		if err := validatePreviewSource(t.Context(), test.path); !errors.Is(err, tiff.ErrArea) {
			t.Errorf("%s: %v", name, err)
		}
		var viewer struct {
			Decodable *bool
			Message   string
		}
		if err := json.Unmarshal(test.get("/viewer").Body.Bytes(), &viewer); err != nil {
			t.Fatal(err)
		}
		if viewer.Decodable == nil || *viewer.Decodable || !strings.Contains(viewer.Message, "64 megapixels") {
			t.Errorf("%s: the viewer is told %+v", name, viewer)
		}
		size := uploadImageDescriptorForPath(test.path, "image/tiff")
		if size.Width != width || size.Height != height || len(size.Warnings) > 0 {
			t.Errorf("%s is described as %+v", name, size)
		}
	}
	page.height--
	head := []byte("IHDR\x00\x00\x20\x00\x00\x00\x20\x01\x08\x00\x00\x00\x00") // the size, and gray of 8 bits
	other := append([]byte("\x89PNG\r\n\x1a\n\x00\x00\x00\x0d"), head...)
	for name, file := range map[string][]byte{
		"a TIFF file of 64 megapixels": lensTestTIFF(page),
		"a PNG file of more":           binary.BigEndian.AppendUint32(other, crc32.ChecksumIEEE(head)),
	} {
		if err := validatePreviewSource(t.Context(), newDecodeTest(t, file).path); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestNoOtherDecoderIsAskedAfterARequestHasEnded(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := decodeError(ctx, t, lensTestTIFF(newLensTestPage(2, 2))); !errors.Is(err, context.Canceled) {
		t.Errorf("it ended with %v", err)
	}
}
