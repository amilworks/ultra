package httpapi

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"image"
	"image/color"
	"image/png"
	"net/http"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/bytecache"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/raster"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// lensTestGreyPNG is a picture of one grey. Its size does not depend on the grey.
func lensTestGreyPNG(t *testing.T, width, height int, grey byte) []byte {
	t.Helper()
	picture := image.NewGray(image.Rect(0, 0, width, height))
	for i := range picture.Pix {
		picture.Pix[i] = grey
	}
	var file bytes.Buffer
	encoder := png.Encoder{CompressionLevel: png.NoCompression}
	if err := encoder.Encode(&file, picture); err != nil {
		t.Fatal(err)
	}
	return file.Bytes()
}

func TestLensShowsAPhoto(t *testing.T) {
	const width, height = 60, 45
	server := newLensTestServer(t, withLensTestFormats(lensFormatPNG, lensFormatJPEG))
	photo := testJPEGBytes(t, width, height)
	decoder, err := raster.Open(bytes.NewReader(photo), int64(len(photo)))
	if err != nil {
		t.Fatal(err)
	}
	decoded, err := decoder.Decode(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	var figure []byte // red, green and blue, one after the other
	for c := range 3 {
		for y := range height {
			for x := range width {
				figure = append(figure, []byte{byte(40 * x), byte(60 * y), 120}[c])
			}
		}
	}
	for _, test := range []struct {
		name          string
		content, want []byte
	}{
		{"figure.png", testPNGBytes(t, width, height), figure},
		{"photo.jpg", photo, decoded},
		{"photo.png", photo, decoded}, // The content decides, not the name.
	} {
		id := server.upload(test.name, test.content)
		document := server.document(id)
		if document.Ultra.Semantics != lensColour {
			t.Errorf("%s: semantics = %q, want rgb", test.name, document.Ultra.Semantics)
		}
		level, got := server.finest(id, document, 1)
		if want := [5]int64{1, 3, 1, height, width}; level.shape != want || level.chunk[1] != 3 {
			t.Fatalf("%s: %v in chunks of %v, want %v with all colours together", test.name, level.shape, level.chunk, want)
		}
		if !bytes.Equal(got, test.want) {
			t.Errorf("%s: the samples are not those of the picture", test.name)
		}
	}
}

func TestLensSaysEachTimeThatAPictureLiesOnWhite(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatPNG))
	figure := image.NewNRGBA(image.Rect(0, 0, 2, 1))
	figure.Set(0, 0, color.NRGBA{R: 255, A: 255})
	var content bytes.Buffer
	if err := png.Encode(&content, figure); err != nil {
		t.Fatal(err)
	}
	id := server.upload("logo.png", content.Bytes())
	// The first time the picture is decoded, and afterwards it is in memory.
	for range 2 {
		document := server.document(id)
		if got, want := document.Ultra.Notes, []string{"alpha:over-white"}; !slices.Equal(got, want) {
			t.Errorf("notes = %v, want %v", got, want)
		}
		_, got := server.finest(id, document, 1)
		if want := []byte{255, 255, 0, 255, 0, 255}; !bytes.Equal(got, want) {
			t.Errorf("samples = %v, want %v", got, want)
		}
	}
}

func TestLensRefusesADamagedPhotoBeforeItIsShown(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatPNG, lensFormatJPEG))
	photo, figure := testJPEGBytes(t, 60, 45), testPNGBytes(t, 60, 45)
	for name, content := range map[string][]byte{
		"photo.jpg":  photo[:len(photo)/2],
		"figure.png": figure[:len(figure)-30],
	} {
		answer := server.get(server.upload(name, content), "lens")
		if answer.Code != http.StatusUnprocessableEntity || !strings.Contains(answer.Body.String(), lensReasonDamaged) {
			t.Errorf("half of %s = %d %s, want 422", name, answer.Code, answer.Body)
		}
	}
}

// lensTestClaim is a small PNG whose header has another size, and other numbers for its kind.
func lensTestClaim(t *testing.T, width, height int, bits, kind, passes byte) []byte {
	t.Helper()
	// Signature, length, "IHDR", width, height, 5 bytes, sum.
	file := testPNGBytes(t, 4, 4)
	binary.BigEndian.PutUint32(file[16:], uint32(width))
	binary.BigEndian.PutUint32(file[20:], uint32(height))
	file[24], file[25], file[28] = bits, kind, passes
	binary.BigEndian.PutUint32(file[29:], crc32.ChecksumIEEE(file[12:29]))
	return file
}

func TestLensRefusesAPhotoThatIsTooLarge(t *testing.T) {
	const tooLarge = `415 {"error":"lens_unsupported","reason":"no_coarse_level"}`
	const tooLong = `415 {"error":"lens_unsupported","reason":"format"}`
	// A file too short for so many samples is a damaged one, whatever its size.
	const mayPass = `422 {"error":"lens_unreadable","reason":"damaged"}`
	server := newLensTestServer(t, withLensTestFormats(lensFormatPNG, lensFormatJPEG))
	// Only the header says how large a picture is.
	type claim func(width, height int) (file []byte)
	expect := func(name string, file []byte, want string) {
		t.Helper()
		answer := server.ask(server.upload("poster.png", append(file, make([]byte, 1<<20)...)), "lens", 5*time.Second)
		if got := fmt.Sprintf("%d %s", answer.Code, strings.TrimSpace(answer.Body.String())); got != want {
			t.Errorf("%s: %s, want %s", name, got, want)
		}
	}
	ofPNG := func(bits, kind, passes byte) claim {
		return func(width, height int) []byte { return lensTestClaim(t, width, height, bits, kind, passes) }
	}
	ofJPEG := func(kind, brightness byte) claim {
		return func(width, height int) []byte {
			// Marker, length, bits, height, width, the number of components, then the first one: its number
			// and how many samples of it there are for one of the others, across and down.
			file := testJPEGBytes(t, 4, 4)
			header := file[bytes.Index(file, []byte("\xff\xc0")):]
			binary.BigEndian.PutUint16(header[5:], uint16(height))
			binary.BigEndian.PutUint16(header[7:], uint16(width))
			header[1], header[11] = kind, brightness
			return file
		}
	}
	// docs/wire.md names these numbers of pixels.
	const width = 16384
	for name, test := range map[string]struct {
		file claim
		rows int
	}{
		"335 million in grey":                           {ofPNG(8, 0, 0), 20480},
		"67 million in colour":                          {ofPNG(8, 2, 0), 4096},
		"33 million in colour with 16 bits":             {ofPNG(16, 2, 0), 2048},
		"104 million in a JPEG, four share a colour":    {ofJPEG(0xc0, 0x22), 6371},
		"78 million in a JPEG, each has its own colour": {ofJPEG(0xc0, 0x11), 4778},
		"44 million in a progressive JPEG, four share":  {ofJPEG(0xc2, 0x22), 2730},
		"26 million in a progressive JPEG, none do":     {ofJPEG(0xc2, 0x11), 1592},
		"26 million decoded in nine times their memory": {ofPNG(16, 4, 1), 1592},
	} {
		expect(name, test.file(width, test.rows), mayPass)
		expect(name+", and a row more", test.file(width, test.rows+1), tooLarge)
	}
	grey := ofPNG(8, 0, 0)
	expect("much larger", grey(width, 3*20480), tooLarge)
	expect("as long as allowed", grey(4, lensMaxAxis), mayPass)
	expect("longer", grey(4, lensMaxAxis+1), tooLong)
}

// If the largest picture were not kept, each of its chunks would decode all of it again.
func TestLensDecodesTheLargestPhotoOnce(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatPNG))
	const width = 16384
	id := server.upload("poster.png", lensTestPoster(t, width, lensMaxRasterBytes/width))
	decoded := lensTestCollected(func() {
		document := server.document(id)
		_, levels := server.levels(document)
		for _, level := range levels {
			server.object(id, document, level.path+"/c/0/0/0/0/0")
		}
	})
	if decoded != 1 {
		t.Errorf("decoded %d times", decoded)
	}
}

// lensTestPoster is a grey PNG whose rows are all the same one in memory.
func lensTestPoster(t *testing.T, width, height int) []byte {
	t.Helper()
	poster := &image.Gray{Pix: bytes.Repeat([]byte{7}, width), Rect: image.Rect(0, 0, width, height)}
	var file bytes.Buffer
	encoder := png.Encoder{CompressionLevel: png.BestSpeed}
	if err := encoder.Encode(&file, poster); err != nil {
		t.Fatal(err)
	}
	return file.Bytes()
}

// Only one of two such photos can be kept, and each chunk would decode the other one again.
func TestLensShowsTheTilesOfALargePhotoIfItHasACopy(t *testing.T) {
	const width, half = 16384, lensPartsBytes / 2
	server := newLensTestServer(t, withLensTestFormats(lensFormatPNG, lensFormatConverted))
	for name, test := range map[string]struct {
		rows, copiedRows int
		number           string // in the copy
		notes            []string
	}{
		"two fit into memory":        {half / width, half / width, "uint8", nil},
		"only one does":              {half/width + 1, half/width + 1, "uint8", []string{"file:converted"}},
		"its copy has another size":  {half/width + 2, half/width + 1, "uint8", nil},
		"its copy has other numbers": {half/width + 3, half/width + 3, "float16", nil},
	} {
		id := server.upload("poster.png", lensTestPoster(t, width, test.rows))
		before := server.document(id)
		isHalf := test.number == "float16"
		copied := lensTestPage{width: width, height: test.copiedRows, isHalf: isHalf, samples: []byte("its copy")}
		level := lensTestPage{width: width / 32, height: (test.copiedRows + 31) / 32, isHalf: isHalf, isReduced: true}
		server.copied(id, "libbioimage", test.number,
			derivativeViewerInfoForTest(1, 1, 1, test.copiedRows, width, 512), lensTestTIFF(copied, level))
		if notes := server.document(id).Ultra.Notes; !slices.Equal(notes, test.notes) {
			t.Errorf("%s: notes = %q, want %q", name, notes, test.notes)
		}
		// Somebody looks at the photo at this moment.
		if chunk := server.object(id, before, "0/c/0/0/0/0/0"); chunk[0] != 7 {
			t.Errorf("%s: a sample of the photo is %d", name, chunk[0])
		}
	}
	poster := raster.Picture{Width: width, Height: half/width + 1, Channels: 1, Number: samples.Uint8}
	for _, poster.IsPlain = range []bool{true, false} {
		if isLensPoster(&poster) != poster.IsPlain {
			t.Errorf("plain = %v: the copy may have other samples only if it is not", poster.IsPlain)
		}
	}
}

// Its copy is shown, and each chunk of that asks for the photo first.
func TestLensDecodesADamagedPhotoOnce(t *testing.T) {
	const width, height = 6000, 3000
	server := newLensTestServer(t, withLensTestFormats(lensFormatPNG, lensFormatConverted))
	photo := lensTestGreyPNG(t, width, height, 7)
	id := server.upload("photo.png", photo[:len(photo)-1000])
	page := lensTestPage{width: width, height: height, samples: bytes.Repeat([]byte{9}, width*height)}
	server.copied(id, "libbioimage", "uint8", derivativeViewerInfoForTest(1, 1, 1, height, width, 512), lensTestTIFF(page))
	decoded := lensTestCollected(func() {
		document := server.document(id)
		_, levels := server.levels(document)
		for _, level := range levels {
			if chunk := server.object(id, document, level.path+"/c/0/0/0/0/0"); chunk[0] != 9 {
				t.Errorf("a sample of level %s is %d", level.path, chunk[0])
			}
		}
	})
	if decoded != 1 {
		t.Errorf("decoded %d times", decoded)
	}
}

func TestLensRemembersOnlySoManyRefusals(t *testing.T) {
	var refusals lensRefusals
	want := lensRefusal{http.StatusUnprocessableEntity, lensReasonDamaged}
	for i := range 3 * lensMaxRefusals {
		version := fmt.Sprint(i)
		if _, ok := refusals.get(version); ok {
			t.Fatalf("file %d was never refused", i)
		}
		refusals.put(version, want)
		if got, ok := refusals.get(version); !ok || got != want {
			t.Fatalf("the refusal of file %d is %v", i, got)
		}
	}
	if count := len(refusals.kept); count > lensMaxRefusals {
		t.Errorf("%d are kept", count)
	}
}

func TestLensRefusesAPhotoOfAnotherKind(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatJPEG))
	photo := bytes.Replace(testJPEGBytes(t, 60, 45), []byte("\xff\xc0"), []byte("\xff\xc3"), 1) // without loss
	if got := server.answer(server.upload("scan.jpg", photo), "lens"); got != `415 {"error":"lens_unsupported","reason":"format"}` {
		t.Errorf("answer = %s", got)
	}
}

// lensTestCollected counts how often memory was collected because somebody asked for it. That happens after
// each decoder of a large picture.
func lensTestCollected(work func()) uint32 {
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	work()
	runtime.ReadMemStats(&after)
	return after.NumForcedGC - before.NumForcedGC
}

// Decoders make hundreds of megabytes for a photo and keep a part of them. The limits say little if the
// rest stays in memory until Go collects it by itself.
func TestLensCollectsWhatALargeDecoderLeaves(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatPNG))
	for name, test := range map[string]struct {
		file []byte
		want uint32
	}{
		"a photo":  {lensTestGreyPNG(t, 6000, 3000, 7), 1},
		"a figure": {lensTestGreyPNG(t, 600, 300, 7), 0},
	} {
		id := server.upload("picture.png", test.file)
		if got := lensTestCollected(func() { server.document(id) }); got != test.want {
			t.Errorf("collected %d times after %s", got, name)
		}
		if got := lensTestCollected(func() { server.document(id) }); got != 0 {
			t.Errorf("collected %d times after %s that was kept", got, name)
		}
	}
}

// A photo that has to go for another one would otherwise stay in memory beside it, and counted nowhere.
func TestLensCollectsThePhotoThatMadeRoom(t *testing.T) {
	const width, height = 6000, 3000
	server := newLensTestServer(t, withLensTestFormats(lensFormatPNG))
	server.engine.parts = bytecache.New[lensPartKey](width * height * 3 / 2)
	first := server.upload("first.png", lensTestGreyPNG(t, width, height, 7))
	second := server.upload("second.png", lensTestGreyPNG(t, width, height, 9))
	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	server.document(first)
	server.document(second)
	runtime.ReadMemStats(&after)
	if more := int64(after.HeapAlloc) - int64(before.HeapAlloc); more > width*height*3/2 {
		t.Errorf("%d more bytes are in memory, and a photo has %d", more, width*height)
	}
}

// Two people look at photos of which only one can be kept. Each chunk may have to wait until its photo is
// decoded once more, but nobody is sent away.
func TestLensShowsTwoPhotosThatDoNotFitTogether(t *testing.T) {
	const width, height = 6000, 3000
	server := newLensTestServer(t, withLensTestFormats(lensFormatPNG))
	server.engine.parts = bytecache.New[lensPartKey](width * height * 3 / 2)
	var people sync.WaitGroup
	for _, grey := range []byte{7, 9} {
		id := server.upload("photo.png", lensTestGreyPNG(t, width, height, grey))
		document := server.document(id)
		people.Go(func() {
			for i := range 10 {
				chunk := server.get(id, fmt.Sprintf("%s0/c/0/0/0/%d/%d", document.Store, i%5, i))
				if chunk.Code != http.StatusOK || bytes.Count(chunk.Body.Bytes(), []byte{grey}) != 512*512 {
					t.Errorf("chunk %d of the photo with %d = %d", i, grey, chunk.Code)
				}
			}
		})
	}
	people.Wait()
	if !server.engine.rasterWork.TryAcquire(lensRasterWorkBytes) {
		t.Error("some memory of the decoders did not come back")
	}
}

// Whenever somebody leaves, the memory for the decoder is free again as soon as they are gone. The first leave
// before their file is found, which the platform answers with 500 like every lookup that is given up.
func TestLensStopsDecodingForThoseWhoLeft(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatPNG))
	id := server.upload("photo.png", lensTestGreyPNG(t, 6000, 3000, 7))
	for patience := time.Microsecond; ; patience *= 2 {
		status := server.ask(id, "lens", patience).Code
		if !server.engine.rasterWork.TryAcquire(lensRasterWorkBytes) {
			t.Fatalf("after %v some memory did not come back", patience)
		}
		server.engine.rasterWork.Release(lensRasterWorkBytes)
		if status == http.StatusOK {
			break
		}
		hasGivenUp := status == http.StatusServiceUnavailable || status == http.StatusInternalServerError
		if !hasGivenUp || patience > time.Minute {
			t.Fatalf("after %v: %d", patience, status)
		}
	}
}

// A figure needs little and is ready at once. It should not wait behind photos that take seconds.
func TestLensDecodesAFigureBesideLargePhotos(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatPNG))
	figure := server.upload("figure.png", testPNGBytes(t, 60, 45))
	var large bytes.Buffer
	if err := png.Encode(&large, image.NewGray(image.Rect(0, 0, 5000, 5000))); err != nil {
		t.Fatal(err)
	}
	photo := server.upload("photo.png", large.Bytes())
	if !server.engine.rasterWork.TryAcquire(lensRasterWorkBytes) {
		t.Fatal("somebody else is decoding")
	}
	if answer := server.ask(photo, "lens", 50*time.Millisecond); answer.Code != http.StatusServiceUnavailable {
		t.Errorf("a photo without memory to decode it = %d", answer.Code)
	}
	if answer := server.ask(figure, "lens", 5*time.Second); answer.Code != http.StatusOK {
		t.Errorf("a figure = %d", answer.Code)
	}
	server.engine.rasterWork.Release(lensRasterWorkBytes)
	server.document(photo)
	// All of the memory is free again.
	if !server.engine.rasterWork.TryAcquire(lensRasterWorkBytes) ||
		!server.engine.smallRasterWork.TryAcquire(lensSmallRasterWorkBytes) {
		t.Error("some memory did not come back")
	}
}
