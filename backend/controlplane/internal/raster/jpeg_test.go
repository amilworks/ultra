package raster

import (
	"encoding/binary"
	"errors"
	"slices"
	"strings"
	"testing"
)

// flatJPEG is a grey picture in as few bytes as JPEG allows. A first scan has one bit for each
// block of 8 x 8 pixels, which says that nothing changes. A second scan says in two bytes that
// there is nothing else in the next 16384 blocks.
func flatJPEG(width, height, blocks int) string {
	size := string([]byte{byte(height >> 8), byte(height), byte(width >> 8), byte(width)})
	return "\xff\xd8" +
		"\xff\xdb\x00\x43\x00" + strings.Repeat("\x01", 64) + // steps of 1
		"\xff\xc2\x00\x0b\x08" + size + "\x01\x01\x11\x00" + // progressive, one channel of 8 bits
		"\xff\xc4\x00\x14\x00\x01" + strings.Repeat("\x00", 16) + // the only code has one bit
		"\xff\xc4\x00\x14\x10\x01" + strings.Repeat("\x00", 15) + "\xe0" + // here as well
		"\xff\xda\x00\x08\x01\x01\x00\x00\x00\x00" + strings.Repeat("\x00", (blocks+7)/8) +
		"\xff\xda\x00\x08\x01\x01\x00\x01\x3f\x00" + "\x00\x00" +
		"\xff\xd9"
}

// flatPhoto is a square of one colour in as few bytes. Four pixels share their samples of colour.
func flatPhoto(side int) string {
	size := string([]byte{byte(side >> 8), byte(side), byte(side >> 8), byte(side)})
	file := "\xff\xd8" +
		segment(jpegTable, "\x00"+strings.Repeat("\x01", 64)) +
		segment(jpegProgressive, "\x08"+size+"\x03\x01\x22\x00\x02\x11\x00\x03\x11\x00") +
		segment(0xc4, "\x00\x01"+strings.Repeat("\x00", 16)) + // the tables of flatJPEG
		segment(0xc4, "\x10\x01"+strings.Repeat("\x00", 15)+"\xe0") +
		segment(jpegScan, "\x03\x01\x00\x02\x00\x03\x00\x00\x00\x00") + strings.Repeat("\x00", side*side/256)
	for channel := range byte(3) {
		file += segment(jpegScan, "\x01"+string([]byte{channel + 1})+"\x00\x01\x3f\x00") + "\x00\x00"
	}
	return file + "\xff\xd9"
}

func segment(marker byte, content string) string {
	start := binary.BigEndian.AppendUint16([]byte{0xff, marker}, uint16(len(content)+2))
	return string(start) + content
}

// exif has the orientation behind another entry, big-endian as most cameras write it.
func exif(orientation byte) string {
	return "Exif\x00\x00" + "MM\x00\x2a\x00\x00\x00\x08" + "\x00\x02" +
		"\x01\x10\x00\x02\x00\x00\x00\x02a\x00\x00\x00" +
		"\x01\x12\x00\x03\x00\x00\x00\x01\x00" + string([]byte{orientation}) + "\x00\x00" +
		"\x00\x00\x00\x00"
}

// blocks are the colours of the pictures in testdata, as make_pictures.py has them.
var blocks = map[byte][3]int{
	'R': {200, 60, 60}, 'G': {60, 180, 70}, 'B': {70, 80, 210},
	'Y': {220, 200, 60}, 'W': {128, 128, 128}, 'K': {30, 30, 30},
}

// spread returns for every pixel along one side of a picture the number of its block.
func spread(sizes []int) (numbers []int) {
	for number, size := range sizes {
		numbers = append(numbers, slices.Repeat([]int{number}, size)...)
	}
	return numbers
}

// checkBlocks compares the pixels with the colour of their block. JPEG keeps numbers only nearly, and
// where blocks touch, it mixes the colours if two pixels share them.
func checkBlocks(t *testing.T, content string, letters []string, widths, heights []int) {
	t.Helper()
	const tolerance = 3
	columns, rows := spread(widths), spread(heights)
	isEdge := func(numbers []int, at int) bool {
		return numbers[max(at-1, 0)] != numbers[at] || numbers[min(at+1, len(numbers)-1)] != numbers[at]
	}
	picture, planes := mustDecode(t, content)
	if picture.Width != int64(len(columns)) || picture.Height != int64(len(rows)) {
		t.Fatalf("got %d x %d, want %d x %d", picture.Width, picture.Height, len(columns), len(rows))
	}
	for y, row := range rows {
		for x, column := range columns {
			if isEdge(rows, y) || isEdge(columns, x) {
				continue
			}
			want := blocks[letters[row][column]]
			if picture.Channels == 1 {
				want[0] = (299*want[0] + 587*want[1] + 114*want[2]) / 1000
			}
			for channel := range int(picture.Channels) {
				got := int(planes[(channel*len(rows)+y)*len(columns)+x])
				if max(got-want[channel], want[channel]-got) > tolerance {
					t.Fatalf("channel %d, row %d, column %d: got %d, want %d", channel, y, x, got, want[channel])
				}
			}
		}
	}
}

func TestJPEGFilesOfOtherProgramsHaveTheirColours(t *testing.T) {
	files := testdata(t, "*.jpg")
	for _, name := range []string{
		"grey.jpg", "colour-444.jpg", "colour-420.jpg", "restarts.jpg", "progressive.jpg", "rgb.jpg", "held-upright.jpg",
	} {
		t.Run(name, func(t *testing.T) {
			checkBlocks(t, files[name], []string{"RGB", "YWK"}, []int{16, 16, 5}, []int{16, 5})
		})
	}
}

// Two or four pixels share their colours in most photos. How these are spread is not in the standard, so
// that other numbers would be right too, but they would not be those of other programs.
func TestSharedColoursAreMixedAsInOtherPrograms(t *testing.T) {
	const tolerance = 3
	for _, name := range []string{"edges-420", "edges-422"} {
		files := testdata(t, name+".*")
		picture, got := mustDecode(t, files[name+".jpg"])
		_, want := mustDecode(t, files[name+".png"])
		if len(got) != len(want) || picture.Channels != 3 {
			t.Fatalf("%s: %d samples in %d channels, want %d", name, len(got), picture.Channels, len(want))
		}
		for i := range want {
			if difference := int(got[i]) - int(want[i]); max(difference, -difference) > tolerance {
				size := int(picture.Width * picture.Height)
				t.Fatalf("%s: channel %d, row %d, column %d: got %d, want %d", name,
					i/size, i%size/int(picture.Width), i%int(picture.Width), got[i], want[i])
			}
		}
	}
}

func TestAPictureIsTurnedAsTheCameraWasHeld(t *testing.T) {
	whole, half := []int{16, 16, 5}, []int{16, 5}
	wholeBack, halfBack := []int{5, 16, 16}, []int{5, 16}
	for orientation, seen := range map[byte]struct {
		letters         []string
		widths, heights []int
	}{
		1: {[]string{"RGB", "YWK"}, whole, half},
		2: {[]string{"BGR", "KWY"}, wholeBack, half},
		3: {[]string{"KWY", "BGR"}, wholeBack, halfBack},
		4: {[]string{"YWK", "RGB"}, whole, halfBack},
		5: {[]string{"RY", "GW", "BK"}, half, whole},
		6: {[]string{"YR", "WG", "KB"}, halfBack, whole},
		7: {[]string{"KB", "WG", "YR"}, halfBack, wholeBack},
		8: {[]string{"BK", "GW", "RY"}, half, wholeBack},
	} {
		for _, name := range []string{"grey.jpg", "colour-420.jpg", "rgb.jpg"} {
			content := testdata(t, name)[name]
			turned := content[:2] + segment(0xe1, exif(orientation)) + content[2:]
			checkBlocks(t, turned, seen.letters, seen.widths, seen.heights)
			picture, err := Open(strings.NewReader(turned), int64(len(turned)))
			if err != nil {
				t.Fatal(err)
			}
			if want := orientation == 1; picture.IsPlain != want {
				t.Errorf("%s with orientation %d: plain = %v", name, orientation, picture.IsPlain)
			}
		}
	}
}

func TestTheOrientationIsFoundBetweenOtherSegments(t *testing.T) {
	content := testdata(t, "grey.jpg")["grey.jpg"]
	for name, segments := range map[string]string{
		"other data of the same kind": segment(0xe1, "http://ns.adobe.com/xap/1.0/\x00<x/>") + segment(0xe1, exif(6)),
		"a second orientation":        segment(0xe1, exif(6)) + segment(0xe1, exif(3)),
		"a picture in a segment":      segment(0xed, "\xff\xd8"+segment(0xe1, exif(3))+"\xff\xda") + segment(0xe1, exif(6)),
		"more than one 0xff":          "\xff\xff\xff" + segment(0xe1, exif(6)),
		"bytes that belong nowhere":   segment(0xfe, "a comment") + "\x00\xe1\xff\x00\x12" + segment(0xe1, exif(6)),
		"a restart":                   "\xff\xd0" + segment(0xe1, exif(6)),
		"a comment about it":          segment(0xfe, exif(3)) + segment(0xe1, exif(6)),
		"a comment on a new page":     segment(0xfe, "\x0c...") + segment(0xe1, exif(6)),
	} {
		turned := content[:2] + segments + content[2:]
		picture, err := Open(strings.NewReader(turned), int64(len(turned)))
		if err != nil {
			t.Errorf("%s: %v", name, err)
		} else if picture.Width != 21 || picture.Height != 37 {
			t.Errorf("%s: got %d x %d", name, picture.Width, picture.Height)
		}
	}
}

func TestExifDataSayHowTheCameraWasHeld(t *testing.T) {
	const entry = "\x12\x01\x03\x00\x01\x00\x00\x00\x08\x00\x00\x00"
	for name, test := range map[string]struct {
		exif string
		want int
	}{
		"big-endian":                  {exif(5)[6:], 5},
		"little-endian":               {"II\x2a\x00\x08\x00\x00\x00\x01\x00" + entry, 8},
		"further back":                {"II\x2a\x00\x0a\x00\x00\x00..\x01\x00" + entry, 8},
		"nothing":                     {"", upright},
		"only a start":                {"II\x2a\x00", upright},
		"no such format":              {"II\x2b\x00\x08\x00\x00\x00\x01\x00" + entry, upright},
		"a list behind the end":       {"II\x2a\x00\xff\xff\xff\xff\x01\x00" + entry, upright},
		"a list at the end":           {"II\x2a\x00\x07\x00\x00\x00\x01", upright},
		"an entry behind the list":    {"II\x2a\x00\x08\x00\x00\x00\x00\x00" + entry, upright},
		"more entries than there are": {"II\x2a\x00\x08\x00\x00\x00\xff\xff" + entry[:11], upright},
		"an orientation of 0":         {exif(0)[6:], upright},
		"an orientation of 9":         {exif(9)[6:], upright},
		"a text as orientation":       {"II\x2a\x00\x08\x00\x00\x00\x01\x00\x12\x01\x02" + entry[3:], upright},
		"four orientations elsewhere": {"II\x2a\x00\x08\x00\x00\x00\x01\x00" + entry[:4] + "\x04" + entry[5:], upright},
		"no order of bytes":           {"XX" + exif(5)[8:], upright},
	} {
		if got := readOrientation([]byte(test.exif)); got != test.want {
			t.Errorf("%s: got %d, want %d", name, got, test.want)
		}
	}
}

func TestCodingsThatTheDecoderDoesNotKnowHaveNames(t *testing.T) {
	files := testdata(t, "*.jpg")
	coded := func(marker string) string {
		return strings.Replace(files["grey.jpg"], "\xff\xc0", "\xff"+marker, 1)
	}
	for name, test := range map[string]struct{ file, want string }{
		"four inks":         {files["cmyk.jpg"], "CMYK"},
		"12 bits":           {files["twelve-bits.jpg"], "12 bits"},
		"without loss":      {files["lossless.jpg"], "lossless"},
		"another standard":  {files["jpeg-ls.jpg"], "JPEG-LS"},
		"arithmetic":        {coded("\xc9"), "arithmetic"},
		"in steps":          {coded("\xc5"), "hierarchical"},
		"height at the end": {flatJPEG(8, 0, 1), "height"},
		"two channels":      {"\xff\xd8" + headerOf(jpegHeader, "\x11\x11"), "components"},
	} {
		_, err := Open(strings.NewReader(test.file), int64(len(test.file)))
		if !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), test.want) {
			t.Errorf("%s: got the error %v", name, err)
		}
	}
}

func TestAJPEGWithoutAWidthIsDamaged(t *testing.T) {
	file := flatJPEG(0, 8, 1)
	if _, err := Open(strings.NewReader(file), int64(len(file))); !errors.Is(err, ErrDamaged) {
		t.Errorf("got the error %v", err)
	}
}
