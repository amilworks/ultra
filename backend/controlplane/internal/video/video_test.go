package video

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"testing"
	"time"
)

// The files in testdata are a moving test picture. ffmpeg has written them, and a browser has encoded those
// with VP8, VP9 and AV1. ffprobe.json is what ffprobe says of them: where each picture is, how many bytes it
// has, when it is shown in milliseconds, and whether a decoder can begin with it.
type probed struct {
	Name          string
	Width, Height int64
	Aspect        string
	Rotation      int
	Matrix        string
	Frames        [][4]int64
}

func read(t testing.TB, name string) []byte {
	t.Helper()
	content, err := os.ReadFile("testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return content
}

func open(content []byte) (*File, error) {
	return Open(context.Background(), bytes.NewReader(content), int64(len(content)))
}

func opened(t testing.TB, content []byte) *File {
	t.Helper()
	file, err := open(content)
	if err != nil {
		t.Fatal(err)
	}
	return file
}

func TestPicturesAreWhereFFmpegFindsThem(t *testing.T) {
	var all []probed
	if err := json.Unmarshal(read(t, "ffprobe.json"), &all); err != nil {
		t.Fatal(err)
	}
	codecs := map[string]string{
		"av1.mp4": "av01.0.00M.08", "av1.webm": "av01.0.00M.08", "h264.mkv": "avc1.64000b", "h264.mp4": "avc1.64000b",
		"hevc.mp4": "hvc1.1.6.L60.B0", "live.webm": "vp09.00.62.08", "painted.mov": "avc1.64000d", "parts.mp4": "avc1.64000b",
		"turned.mov": "avc1.64000b", "uneven.mp4": "avc1.64000b", "vp8.webm": "vp8", "vp9.mp4": "vp09.00.62.08",
		"vp9.webm": "vp09.00.62.08",
	}
	matrices := map[string]int{"smpte170m": 6, "bt709": 1}
	for _, want := range all {
		if want.Name == "old.mp4" {
			continue
		}
		t.Run(want.Name, func(t *testing.T) {
			content := read(t, want.Name)
			file := opened(t, content)
			if file.Codec != codecs[want.Name] {
				t.Errorf("codec %q", file.Codec)
			}
			if (file.Codec == "") != (file.Stills != nil) {
				t.Error("neither a codec nor stills")
			}
			if file.Width != want.Width || file.Height != want.Height {
				t.Errorf("%d x %d", file.Width, file.Height)
			}
			if aspect := fmt.Sprintf("%d:%d", file.Aspect[0], file.Aspect[1]); aspect != want.Aspect {
				t.Errorf("aspect %s", aspect)
			}
			// ffprobe counts to the left.
			if turned := (360 - want.Rotation) % 360 / 90; file.Turned != turned {
				t.Errorf("turned %d times", file.Turned)
			}
			if matrix := matrices[want.Matrix]; matrix != 0 && file.Colour.Matrix != matrix {
				t.Errorf("matrix %d", file.Colour.Matrix)
			}
			if len(file.Frames) != len(want.Frames) || len(file.Times) != len(want.Frames) {
				t.Fatalf("%d pictures, %d are shown", len(file.Frames), len(file.Times))
			}
			// A recording in parts begins later than at 0.
			first, before := want.Frames[0][2], int64(0)
			if strings.HasSuffix(want.Name, ".webm") || strings.HasSuffix(want.Name, ".mkv") {
				before = 4 // ffprobe says where a block begins, and a picture begins after four bytes.
			}
			for i, frame := range file.Frames {
				in := want.Frames[i]
				in[0] += before
				at := float64(file.Times[frame.Shown]) * 1000 / float64(file.Scale)
				if frame.Offset != in[0] || frame.Size != in[1] || frame.IsKey != (in[3] == 1) ||
					max(at-float64(in[2]-first), float64(in[2]-first)-at) > 1 {
					t.Errorf("picture %d: %+v at %v ms, not %v", i, frame, at, in)
				}
			}
			if !slices.IsSorted(file.Times) {
				t.Error("the times are not in order")
			}
			if file.HasSound != (want.Name == "turned.mov") {
				t.Error("sound")
			}
		})
	}
}

func TestTheSamePicturesHaveTheSameBytesInEveryKindOfFile(t *testing.T) {
	for _, names := range [][]string{
		{"h264.mp4", "h264.mkv", "parts.mp4", "turned.mov"}, {"vp9.mp4", "vp9.webm", "live.webm"}, {"av1.mp4", "av1.webm"},
	} {
		var first [][]byte
		for _, name := range names {
			content := read(t, name)
			file := opened(t, content)
			var pictures [][]byte
			for _, frame := range file.Frames {
				pictures = append(pictures, content[frame.Offset:frame.Offset+frame.Size])
			}
			if first == nil {
				first = pictures
			}
			if !slices.EqualFunc(first, pictures, bytes.Equal) {
				t.Errorf("%s has other pictures than %s", name, names[0])
			}
		}
	}
}

func TestAPictureLastsUntilTheNextOne(t *testing.T) {
	for name, want := range map[string]struct {
		rate   float64
		isEven bool
		end    float64
	}{
		"h264.mp4":   {10, true, 2.4},
		"parts.mp4":  {10, true, 2.4},
		"live.webm":  {10, true, 2.4},
		"raw.avi":    {10, true, 0.5},
		"uneven.mp4": {23 / 4.5, false, 4.6},
	} {
		file := opened(t, read(t, name))
		rate, isEven := file.Rate()
		end := float64(file.End) / float64(file.Scale)
		if max(rate-want.rate, want.rate-rate) > 0.01 || isEven != want.isEven || max(end-want.end, want.end-end) > 0.21 {
			t.Errorf("%s: %v a second, even %v, for %v s", name, rate, isEven, end)
		}
	}
}

func TestEveryKindOfOldPictureIsRefused(t *testing.T) {
	if _, err := open(read(t, "old.mp4")); !errors.Is(err, ErrUnsupported) {
		t.Error(err)
	}
	if _, err := open([]byte("neither of them, but long enough")); !errors.Is(err, ErrUnsupported) {
		t.Error(err)
	}
}

func TestStillsHaveTheSamplesThatFFmpegFinds(t *testing.T) {
	// The picture of raw.avi is the same as those of the others, up to the colours of the palette.
	raw := opened(t, read(t, "raw.avi"))
	want := stillOf(t, "raw.avi", raw, 3)
	mov := opened(t, read(t, "raw.mov"))
	if got := stillOf(t, "raw.mov", mov, 3); !bytes.Equal(got, want) {
		t.Error("raw.mov has other samples")
	}
	grey := opened(t, read(t, "grey.avi"))
	if got := stillOf(t, "grey.avi", grey, 3); !grey.Stills.IsGrey() || len(got) != 45*31 {
		t.Errorf("%d samples of grey", len(got))
	}
	palette := opened(t, read(t, "palette.avi"))
	got := stillOf(t, "palette.avi", palette, 3)
	if palette.Stills.IsGrey() || len(got) != len(want) {
		t.Fatalf("%d samples of a palette", len(got))
	}
	far := 0
	for i := range got {
		if off := int(got[i]) - int(want[i]); max(off, -off) > 64 {
			far++
		}
	}
	if far > len(got)/50 {
		t.Errorf("%d of %d samples are far off", far, len(got))
	}
}

func stillOf(t *testing.T, name string, file *File, number int) []byte {
	t.Helper()
	frame := file.Frames[number]
	planes, err := file.Stills.Planes(read(t, name)[frame.Offset:frame.Offset+frame.Size], file.Width, file.Height)
	if err != nil {
		t.Fatal(name, err)
	}
	return planes
}

func TestJPEGGetsTheTablesOfTheStandard(t *testing.T) {
	file := opened(t, read(t, "jpeg.avi"))
	frame := file.Frames[0]
	whole := read(t, "jpeg.avi")[frame.Offset : frame.Offset+frame.Size]
	if !file.Stills.IsPacked || !bytes.Equal(file.Stills.Packed(whole), whole) {
		t.Fatal("a picture with tables is changed")
	}
	// The picture without the segments with tables, as cameras write it.
	bare := append([]byte(nil), whole[:2]...)
	for rest := whole[2:]; ; {
		length := 2 + int(binary.BigEndian.Uint16(rest[2:]))
		if rest[1] == 0xda {
			bare = append(bare, rest...)
			break
		}
		if rest[1] != 0xc4 {
			bare = append(bare, rest[:length]...)
		}
		rest = rest[length:]
	}
	again := file.Stills.Packed(bare)
	if len(bare) == len(whole) || len(again) != len(bare)+len(standardTables()) || !bytes.Contains(again, standardTables()) {
		t.Errorf("%d bytes became %d", len(bare), len(again))
	}
}

func TestAFileThatWasCutShortIsRefusedOrShownAsFarAsItGoes(t *testing.T) {
	for _, name := range []string{"h264.mp4", "hevc.mp4", "turned.mov"} {
		content := read(t, name)
		if _, err := open(content[:len(content)*2/3]); !errors.Is(err, ErrDamaged) {
			t.Errorf("%s: %v", name, err)
		}
	}
	for _, name := range []string{"h264.mkv", "live.webm", "vp8.webm", "parts.mp4"} {
		content := read(t, name)
		file, err := open(content[:len(content)*2/3])
		if err != nil || len(file.Times) < 8 || len(file.Times) > 22 {
			t.Errorf("%s: %v, %+v", name, err, file)
		}
	}
}

// failing is a file that cannot be read any more.
type failing struct{}

func (failing) ReadAt([]byte, int64) (int, error) { return 0, errBroken }

var errBroken = errors.New("the disk is broken")

func TestADiskThatFailsIsNotADamagedVideo(t *testing.T) {
	if _, err := Open(t.Context(), failing{}, 100); !errors.Is(err, errBroken) || errors.Is(err, ErrDamaged) {
		t.Error(err)
	}
	if _, err := Open(t.Context(), bytes.NewReader(nil), 0); !errors.Is(err, ErrDamaged) {
		t.Error(err)
	}
	content := read(t, "h264.mp4")
	if _, err := Open(t.Context(), bytes.NewReader(content[:900]), int64(len(content))); !errors.Is(err, ErrDamaged) || errors.Is(err, io.EOF) {
		t.Error(err)
	}
}

func TestNobodyWaitsForeverForALongFile(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	content := read(t, "h264.mkv")
	if _, err := Open(ctx, bytes.NewReader(content), int64(len(content))); !errors.Is(err, context.Canceled) {
		t.Error(err)
	}
}

// FuzzOpen checks that no file makes the reader fail or take much memory, and that no picture lies outside
// of the file.
func FuzzOpen(f *testing.F) {
	files, err := os.ReadDir("testdata")
	if err != nil {
		f.Fatal(err)
	}
	for _, file := range files {
		if !file.IsDir() && file.Name() != "ffprobe.json" {
			content := read(f, file.Name())
			f.Add(content[:min(len(content), 12<<10)])
		}
	}
	f.Fuzz(func(t *testing.T, content []byte) {
		begun := time.Now()
		file, err := open(content)
		if took := time.Since(begun); took > 2*time.Second {
			t.Fatalf("%d bytes took %v", len(content), took)
		}
		if err != nil {
			if !errors.Is(err, ErrDamaged) && !errors.Is(err, ErrUnsupported) {
				t.Fatal(err)
			}
			return
		}
		size := int64(len(content))
		places := make([]bool, len(file.Times))
		for _, frame := range file.Frames {
			if frame.Offset < 0 || frame.Size < 1 || frame.Offset+frame.Size > size {
				t.Fatalf("a picture at %d with %d bytes in a file of %d", frame.Offset, frame.Size, size)
			}
			if frame.Shown != Hidden {
				if places[frame.Shown] {
					t.Fatal("two pictures at one place")
				}
				places[frame.Shown] = true
			}
		}
		if slices.Contains(places, false) || !slices.IsSorted(file.Times) || file.Times[0] < 0 || file.End <= file.Times[len(file.Times)-1] {
			t.Fatalf("the times are %v until %d", file.Times, file.End)
		}
		file.Rate()
		if stills := file.Stills; stills != nil {
			frame := file.Frames[0]
			coded := content[frame.Offset : frame.Offset+frame.Size]
			if stills.IsPacked {
				stills.Packed(coded)
			} else if _, err := stills.Planes(coded, file.Width, file.Height); err != nil {
				t.Fatal(err)
			}
		}
	})
}
