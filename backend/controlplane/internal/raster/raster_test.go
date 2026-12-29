package raster

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"image"
	"image/jpeg"
	"image/png"
	"io"
	"io/fs"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"syscall"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// decode reads a whole picture from memory.
func decode(content string) (*Picture, []byte, error) {
	picture, err := Open(strings.NewReader(content), int64(len(content)))
	if err != nil {
		return nil, nil, err
	}
	planes, err := picture.Decode(context.Background())
	return picture, planes, err
}

func mustDecode(t *testing.T, content string) (*Picture, []byte) {
	t.Helper()
	picture, planes, err := decode(content)
	if err != nil {
		t.Fatal(err)
	}
	return picture, planes
}

// testdata returns the pictures that make_pictures.py wrote, by their names.
func testdata(t testing.TB, pattern string) map[string]string {
	t.Helper()
	paths, err := filepath.Glob(filepath.Join("testdata", pattern))
	if err != nil || len(paths) == 0 {
		t.Fatalf("no pictures like %s: %v", pattern, err)
	}
	contents := map[string]string{}
	for _, path := range paths {
		content, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		contents[filepath.Base(path)] = string(content)
	}
	return contents
}

// The pictures in testdata have these numbers. The formula and the palettes are those of
// make_pictures.py.
const patternWidth, patternHeight = 11, 7

func pattern(bits, channel, y, x int) int {
	return (4099*x + 257*x*y + 9973*y + 20011*channel) % (1 << bits)
}

// over lays a number over white in the most obvious way.
func over(value, alpha, white int) int {
	share := float64(alpha) / float64(white)
	return int(math.Round(float64(value)*share + float64(white)*(1-share)))
}

func TestPNGFilesOfOtherProgramsHaveTheirNumbers(t *testing.T) {
	grey := func(bits int) func(c, y, x int) int {
		return func(_, y, x int) int { return pattern(bits, 0, y, x) }
	}
	colour := func(bits int) func(c, y, x int) int {
		return func(c, y, x int) int { return pattern(bits, c, y, x) }
	}
	alpha := func(bits, at int) func(c, y, x int) int {
		return func(c, y, x int) int {
			return over(pattern(bits, c, y, x), pattern(bits, at, y, x), 1<<bits-1)
		}
	}
	tests := map[string]struct {
		channels    int64
		number      samples.Number
		transparent bool
		sample      func(c, y, x int) int
	}{
		"grey1.png":              {1, samples.Uint8, false, grey(1)},
		"grey2-interlaced.png":   {1, samples.Uint8, false, grey(2)},
		"grey8.png":              {1, samples.Uint8, false, grey(8)},
		"grey16.png":             {1, samples.Uint16, false, grey(16)},
		"grey8-alpha.png":        {1, samples.Uint8, true, alpha(8, 1)},
		"grey16-alpha.png":       {1, samples.Uint16, true, alpha(16, 1)},
		"colour8.png":            {3, samples.Uint8, false, colour(8)},
		"colour8-interlaced.png": {3, samples.Uint8, false, colour(8)},
		"colour8-opaque.png":     {3, samples.Uint8, false, colour(8)},
		"colour8-alpha.png":      {3, samples.Uint8, true, alpha(8, 3)},
		"colour16.png":           {3, samples.Uint16, false, colour(16)},
		"colour16-alpha.png":     {3, samples.Uint16, true, alpha(16, 3)},
		"animated.png":           {3, samples.Uint8, false, colour(8)},
		"colour8-transparent.png": {3, samples.Uint8, true, func(c, y, x int) int {
			for channel := range 3 {
				if pattern(8, channel, y, x) != pattern(8, channel, 3, 5) {
					return pattern(8, c, y, x)
				}
			}
			return 255
		}},
		"palette4.png": {3, samples.Uint8, false, func(c, y, x int) int {
			return (pattern(4, 0, y, x)*73 + 41*c) % 256
		}},
		"palette8-grey.png": {1, samples.Uint8, false, func(_, y, x int) int {
			return pattern(8, 0, y, x) * 73 % 256
		}},
		"palette8-transparent.png": {3, samples.Uint8, true, func(c, y, x int) int {
			number := pattern(8, 0, y, x)
			return over((number*73+41*c)%256, min(5*number, 255), 255)
		}},
	}
	files := testdata(t, "*.png")
	for name, want := range tests {
		t.Run(name, func(t *testing.T) {
			picture, planes := mustDecode(t, files[name])
			if picture.Width != patternWidth || picture.Height != patternHeight ||
				picture.Channels != want.channels || picture.Number != want.number {
				t.Fatalf("got %d x %d, %d channels of %s",
					picture.Width, picture.Height, picture.Channels, picture.Number)
			}
			if got := slices.Equal(picture.Notes, []string{"alpha:over-white"}); got != want.transparent {
				t.Errorf("the notes are %q", picture.Notes)
			}
			for c := range int(want.channels) {
				for y := range patternHeight {
					for x := range patternWidth {
						i, got := (c*patternHeight+y)*patternWidth+x, 0
						if want.number == samples.Uint16 {
							got = int(binary.LittleEndian.Uint16(planes[2*i:]))
						} else {
							got = int(planes[i])
						}
						if got != want.sample(c, y, x) {
							t.Fatalf("channel %d, row %d, column %d: got %d, want %d",
								c, y, x, got, want.sample(c, y, x))
						}
					}
				}
			}
		})
	}
}

func TestTheFirstBytesTellTheKindOfAFile(t *testing.T) {
	for content, want := range map[string]error{
		"":                         ErrDamaged,
		"\x89PNG":                  ErrDamaged,
		pngSignature:               ErrDamaged,
		"\xff\xd8\xff\xe0":         ErrDamaged,
		"\xff\xd8\xff\xe0\x00\x02": ErrDamaged,
		"\xff\xd8" + zeros(9):      ErrUnsupported,
		"GIF89a\x01\x00\x01\x00":   ErrUnsupported,
		"RIFF\x00\x00\x00\x00WEBP": ErrUnsupported,
	} {
		if _, _, err := decode(content); !errors.Is(err, want) {
			t.Errorf("%q: got the error %v, want %v", content, err, want)
		}
	}
}

// brokenDisk fails to read what lies behind the good bytes, always or only once.
type brokenDisk struct {
	content string
	good    int64
	once    bool
	err     error
}

func (disk *brokenDisk) ReadAt(p []byte, at int64) (int, error) {
	if disk.err == nil || at+int64(len(p)) <= disk.good {
		return strings.NewReader(disk.content).ReadAt(p, at)
	}
	err := disk.err
	if disk.once {
		disk.err = nil
	}
	return copy(p, disk.content[min(at, disk.good):disk.good]), err
}

func TestAnErrorOfTheDiskIsPassedOnUnchanged(t *testing.T) {
	failure := &fs.PathError{Op: "read", Path: "/uploads/secret", Err: syscall.EIO}
	for name, content := range testdata(t, "*") {
		_, whole, err := decode(content)
		if err != nil {
			continue // a script, or a picture that is not supported
		}
		// Nobody reads the last checksum of a PNG file.
		for good := range len(strings.TrimSuffix(content, pngEnd[8:])) {
			for _, once := range []bool{false, true} {
				disk := &brokenDisk{content: content, good: int64(good), once: once, err: failure}
				var planes []byte
				picture, err := Open(disk, int64(len(content)))
				if err == nil {
					planes, err = picture.Decode(t.Context())
				}
				// If the disk fails only once, it may have delivered all that was needed.
				if err != error(failure) && !(once && err == nil && bytes.Equal(planes, whole)) {
					t.Fatalf("%s, broken after %d bytes, once %v: got the error %v", name, good, once, err)
				}
			}
		}
	}
}

// noise returns files that take many reads, because random colours cannot be compressed.
func noise(t *testing.T) map[string]string {
	t.Helper()
	picture := image.NewRGBA(image.Rect(0, 0, 400, 400))
	random := rand.New(rand.NewPCG(1, 2))
	for i := range picture.Pix {
		picture.Pix[i] = byte(random.Uint32())
		if i%4 == 3 {
			picture.Pix[i] = 255
		}
	}
	var ofPNG, ofJPEG bytes.Buffer
	err := errors.Join(png.Encode(&ofPNG, picture), jpeg.Encode(&ofJPEG, picture, nil))
	if err != nil {
		t.Fatal(err)
	}
	return map[string]string{"PNG": ofPNG.String(), "JPEG": ofJPEG.String()}
}

// watchedDisk calls a function before every read.
type watchedDisk struct {
	io.ReaderAt
	before func(at int64)
}

func (disk watchedDisk) ReadAt(p []byte, at int64) (int, error) {
	disk.before(at)
	return disk.ReaderAt.ReadAt(p, at)
}

func TestOpenReadsOnlyTheHeader(t *testing.T) {
	for name, content := range noise(t) {
		furthest := int64(0)
		disk := watchedDisk{strings.NewReader(content), func(at int64) { furthest = max(furthest, at) }}
		if _, err := Open(disk, int64(len(content))); err != nil {
			t.Fatal(name, err)
		}
		if furthest > 64<<10 {
			t.Errorf("%s: read as far as byte %d of %d", name, furthest, len(content))
		}
	}
}

func TestAPhotoIsNotReadTwice(t *testing.T) {
	content := noise(t)["JPEG"]
	furthest, goesBack := int64(0), false
	disk := watchedDisk{strings.NewReader(content), func(at int64) {
		goesBack = goesBack || at < furthest && furthest > 64<<10
		furthest = max(furthest, at)
	}}
	picture, err := Open(disk, int64(len(content)))
	if err == nil {
		_, err = picture.Decode(t.Context())
	}
	if err != nil || goesBack || furthest < int64(len(content)/2) {
		t.Errorf("read as far as byte %d of %d, went back %v, and got the error %v", furthest, len(content), goesBack, err)
	}
}

func TestDecodingEndsWithTheContext(t *testing.T) {
	for name, content := range noise(t) {
		ctx, cancel := context.WithCancel(t.Context())
		decoding, readsAfter := false, 0
		disk := watchedDisk{strings.NewReader(content), func(at int64) {
			if ctx.Err() != nil {
				readsAfter++
			}
			if decoding && at > int64(len(content)/3) {
				cancel()
			}
		}}
		picture, err := Open(disk, int64(len(content)))
		if err != nil {
			t.Fatal(name, err)
		}
		decoding = true
		if _, err := picture.Decode(ctx); err != context.Canceled || readsAfter != 0 {
			t.Errorf("%s: got the error %v after %d more reads", name, err, readsAfter)
		}
		cancel()
	}
}

func TestAFileThatIsCutOffIsNeverShownInPart(t *testing.T) {
	for name, content := range testdata(t, "*") {
		_, whole, err := decode(content)
		if err != nil {
			continue // a script, or a picture that is not supported
		}
		for length := range len(content) {
			_, planes, err := decode(content[:length])
			// Behind the samples a PNG file may end where it wants.
			if !errors.Is(err, ErrDamaged) && !(err == nil && bytes.Equal(planes, whole)) {
				t.Fatalf("%s, only its first %d bytes: got other samples and the error %v", name, length, err)
			}
		}
	}
}

// allocated tells how much memory a function takes, also what it gives back.
func allocated(work func()) int64 {
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	work()
	runtime.ReadMemStats(&after)
	return int64(after.TotalAlloc - before.TotalAlloc)
}

func TestAHugeClaimTakesNoMemory(t *testing.T) {
	const most = math.MaxInt32
	short := rows("\x00\x00")
	for name, content := range map[string]string{
		"PNG, more than Go can hold": filePNG(header(most, most, 16, pngAlpha, 0), short),
		"PNG, beyond the format":     filePNG(header(1<<32-1, 1<<32-1, 16, pngAlpha, 0), short),
		"PNG, narrow":                filePNG(header(1, most, 1, pngGrey, 0), short),
		"PNG, with a palette":        filePNG(header(100000, 100000, 1, pngPalette, 1), chunk("PLTE", "\x00\x00\x00"), short),
		"PNG, 2^64 bits":             filePNG(header(1<<29, 1<<29, 16, pngAlpha, 0), short),
		"JPEG":                       flatJPEG(65535, 65535, 1),
		// These claim a fifth more than files of their size can hold.
		"PNG, colours with alpha": filePNG(header(1032/4, 48000, 8, pngAlpha, 0), short, chunk("tEXt", zeros(40000))),
		"PNG, grey with alpha":    filePNG(header(1032/2, 48000, 8, pngGreyAlpha, 0), short, chunk("tEXt", zeros(40000))),
		"JPEG, nearly possible":   flatJPEG(4096, 48000/8, 8*40000),
	} {
		var err error
		taken := allocated(func() { _, _, err = decode(content) })
		if !errors.Is(err, ErrDamaged) || taken > 1<<20 {
			t.Errorf("%s: got the error %v and took %d bytes", name, err, taken)
		}
	}
}

func TestTheSmallestFilesClaimNothingImpossible(t *testing.T) {
	// Nothing gets as small as many equal samples. These files are close to the limits.
	const side = 1024
	for name, test := range map[string]struct {
		content string
		sample  byte
	}{
		"PNG":         {filePNG(header(side, side, 8, pngGrey, 0), rows(zeros(side+side*side))), 0},
		"PNG, a mask": {filePNG(header(side, side, 1, pngGrey, 0), rows(zeros(side+side*side/8))), 0},
		"PNG, a palette": {filePNG(header(side, side, 8, pngPalette, 0), chunk("PLTE", "\x07\x07\x07"),
			rows(zeros(side+side*side))), 7},
		"JPEG": {flatJPEG(side, side, side*side/64), 128},
	} {
		_, planes, err := decode(test.content)
		if want := bytes.Repeat([]byte{test.sample}, side*side); err != nil || !bytes.Equal(planes, want) {
			t.Errorf("%s of %d bytes: got %d bytes of samples and the error %v",
				name, len(test.content), len(planes), err)
		}
	}
}

func TestDecodingTakesNoMoreMemoryThanItSays(t *testing.T) {
	const side = 512
	const size, interlacedRows = side * side, 960
	var photo, grey bytes.Buffer
	whole := image.Rect(0, 0, side, side)
	if err := errors.Join(
		jpeg.Encode(&photo, image.NewYCbCr(whole, image.YCbCrSubsampleRatio420), nil),
		jpeg.Encode(&grey, image.NewGray(whole), nil),
	); err != nil {
		t.Fatal(err)
	}
	// with adds a segment at the beginning of a JPEG file.
	with := func(marker byte, content, file string) string {
		return file[:2] + segment(marker, content) + file[2:]
	}
	const colours = "Adobe\x00\x64\x00\x00\x00\x00\x00" // says that they were not converted
	for name, test := range map[string]struct {
		content string
		want    float64 // times the memory of the samples
	}{
		"grey": {filePNG(header(side, side, 8, pngGrey, 0), rows(zeros(side+size))), 1},
		"grey with a transparent one": {filePNG(header(side, side, 8, pngGrey, 0),
			chunk("tEXt", "x"), chunk("tRNS", "\x00\x01"), rows(zeros(side+size))), 5},
		"a palette of greys": {filePNG(header(side, side, 8, pngPalette, 0), chunk("PLTE", "\x07\x07\x07"),
			rows(zeros(side+size))), 1},
		"a palette of greys with a transparent one": {filePNG(header(side, side, 8, pngPalette, 0),
			chunk("PLTE", "\x07\x07\x07"), chunk("tRNS", "\x00"), rows(zeros(side+size))), 2},
		"a palette of colours": {filePNG(header(side, side, 8, pngPalette, 0), chunk("PLTE", "\x07\x08\x09"),
			rows(zeros(side+size))), 4. / 3},
		"colours":                             {filePNG(header(side, side, 8, pngColour, 0), rows(zeros(side+3*size))), 7. / 3},
		"colours of 16 bits":                  {filePNG(header(side, side, 16, pngColour, 0), rows(zeros(side+6*size))), 7. / 3},
		"colours, interlaced":                 {filePNG(header(side, side, 8, pngColour, 1), rows(zeros(interlacedRows+3*size))), 11. / 3},
		"grey with alpha, interlaced":         {filePNG(header(side, side, 8, pngGreyAlpha, 1), rows(zeros(interlacedRows+2*size))), 9},
		"a PNG of an upright phone":           {filePNG(header(side, side, 8, pngColour, 0), held(6), rows(zeros(side+3*size))), 8. / 3},
		"a grey PNG of an upright phone":      {filePNG(header(side, side, 8, pngGrey, 0), held(6), rows(zeros(side+size))), 2},
		"a photo":                             {photo.String(), 3. / 2},
		"a photo of an upright phone":         {with(jpegExif, exif(6), photo.String()), 3. / 2},
		"a grey photo of an upright phone":    {with(jpegExif, exif(6), grey.String()), 2},
		"a photo without conversion":          {with(0xee, colours, photo.String()), 17. / 6},
		"an upright photo without conversion": {with(jpegExif, exif(6), with(0xee, colours, photo.String())), 17. / 6},
		"a progressive photo":                 {flatPhoto(side), 7. / 2},
		"a progressive photo in grey":         {flatJPEG(side, side, size/64), 5},
	} {
		picture, err := Open(strings.NewReader(test.content), int64(len(test.content)))
		if err != nil {
			t.Fatal(name, err)
		}
		if ratio := float64(picture.Work()) / float64(picture.Bytes()); math.Abs(ratio-test.want) > 1e-5 {
			t.Errorf("%s: says that it takes %.2f times the memory of the samples, want %.2f", name, ratio, test.want)
		}
		const more = 200 << 10 // for what the decoders keep besides the samples
		taken := allocated(func() { _, err = picture.Decode(t.Context()) })
		if err != nil || taken > picture.Work()+more || taken < picture.Work()-more {
			t.Errorf("%s: took %d bytes and said %d, with the error %v", name, taken, picture.Work(), err)
		}
	}
}

func TestAFileThatWasReplacedIsRefused(t *testing.T) {
	files := testdata(t, "grey*.png")
	disk := strings.NewReader(files["grey16.png"])
	picture, err := Open(disk, disk.Size())
	if err != nil {
		t.Fatal(err)
	}
	disk.Reset(files["grey8.png"])
	if _, err := picture.Decode(t.Context()); !errors.Is(err, ErrDamaged) {
		t.Errorf("got the error %v", err)
	}
}

func FuzzDecode(f *testing.F) {
	for _, content := range testdata(f, "*") {
		f.Add(content)
	}
	f.Fuzz(func(t *testing.T, content string) {
		_ = CheckScans(strings.NewReader(content)) // also where Open does not let it come to that
		picture, err := Open(strings.NewReader(content), int64(len(content)))
		var planes []byte
		if err == nil && picture.Bytes() < 1<<22 {
			planes, err = picture.Decode(t.Context())
			if err == nil && int64(len(planes)) != picture.Bytes() {
				t.Errorf("got %d bytes of samples, want %d", len(planes), picture.Bytes())
			}
		}
		if err != nil && !errors.Is(err, ErrDamaged) && !errors.Is(err, ErrUnsupported) {
			t.Error(err)
		}
	})
}
