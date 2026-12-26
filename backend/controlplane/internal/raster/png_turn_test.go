package raster

import (
	"bytes"
	"encoding/hex"
	"strings"
	"testing"
)

// seen has the numbers of 3 x 2 samples in the order in which they are seen.
//
//	1 2 3
//	4 5 6
var seen = [9][]byte{
	1: {1, 2, 3, 4, 5, 6},
	2: {3, 2, 1, 6, 5, 4},
	3: {6, 5, 4, 3, 2, 1},
	4: {4, 5, 6, 1, 2, 3},
	5: {1, 4, 2, 5, 3, 6},
	6: {4, 1, 5, 2, 6, 3},
	7: {6, 3, 5, 2, 4, 1},
	8: {3, 6, 2, 5, 1, 4},
}

// held is the chunk that says how the camera was held.
func held(orientation byte) string { return chunk("eXIf", exif(orientation)[6:]) }

func TestAPNGIsTurnedAsTheCameraWasHeld(t *testing.T) {
	// The colour of each number is easy to see in the bytes: itself, 10 more, and 20 more.
	colours := func(numbers string) (row string) {
		for _, number := range []byte(numbers) {
			row += string([]byte{number, number + 10, number + 20})
		}
		return row
	}
	kinds := map[string]struct {
		head, samples string
		want          func(number byte) []byte // of every channel
		channels      int
	}{
		"grey": {header(3, 2, 8, pngGrey, 0), "\x00\x01\x02\x03\x00\x04\x05\x06", func(n byte) []byte { return []byte{n} }, 1},
		"interlaced": {
			header(3, 2, 8, pngGrey, 1), "\x00\x01" + "\x00\x03" + "\x00\x02" + "\x00\x04\x05\x06", func(n byte) []byte { return []byte{n} }, 1,
		},
		"grey of 4 bits":  {header(3, 2, 4, pngGrey, 0), "\x00\x12\x30\x00\x45\x60", func(n byte) []byte { return []byte{n} }, 1},
		"grey of 16 bits": {header(3, 2, 16, pngGrey, 0), "\x00\x07\x01\x07\x02\x07\x03\x00\x07\x04\x07\x05\x07\x06", func(n byte) []byte { return []byte{n, 7} }, 1},
		"colours":         {header(3, 2, 8, pngColour, 0), "\x00" + colours("\x01\x02\x03") + "\x00" + colours("\x04\x05\x06"), func(n byte) []byte { return []byte{n} }, 3},
		"a palette": {
			header(3, 2, 8, pngPalette, 0) + chunk("PLTE", colours("\x00\x01\x02\x03\x04\x05\x06")), "\x00\x01\x02\x03\x00\x04\x05\x06", func(n byte) []byte { return []byte{n} }, 3,
		},
	}
	for name, kind := range kinds {
		for orientation := byte(1); orientation <= 8; orientation++ {
			picture, planes := mustDecode(t, filePNG(kind.head, held(orientation), rows(kind.samples)))
			width, height := int64(3), int64(2)
			if orientation >= sideways {
				width, height = height, width
			}
			if picture.Width != width || picture.Height != height || picture.IsPlain != (orientation == 1 && name != "a palette" && name != "grey of 4 bits") {
				t.Errorf("%s, orientation %d: %d x %d, plain %v", name, orientation, picture.Width, picture.Height, picture.IsPlain)
			}
			var want []byte
			for channel := range kind.channels {
				for _, number := range seen[orientation] {
					want = append(want, kind.want(number+byte(10*channel))...)
				}
			}
			if !bytes.Equal(planes, want) {
				t.Errorf("%s, orientation %d: got %v, want %v", name, orientation, planes, want)
			}
		}
	}
}

func TestOnlyTheFirstExifDataBeforeTheSamplesOfAPNGCount(t *testing.T) {
	head, samples := header(3, 2, 8, pngGrey, 0), rows("\x00\x01\x02\x03\x00\x04\x05\x06")
	entry := func(content string) string { return chunk("eXIf", "MM\x00\x2a\x00\x00\x00\x08\x00\x01"+content) }
	for name, test := range map[string]struct {
		content string
		want    int
	}{
		"behind a long text":     {filePNG(head, chunk("tEXt", strings.Repeat("a", 100_000)), held(6), samples), 6},
		"behind the samples":     {filePNG(head, samples, held(6)), 1},
		"before and behind":      {filePNG(head, held(3), samples, held(6)), 3},
		"twice":                  {filePNG(head, held(6), held(3), samples), 6},
		"upright, then turned":   {filePNG(head, held(1), held(6), samples), 1},
		"an orientation of 0":    {filePNG(head, held(0), samples), 1},
		"an orientation of 9":    {filePNG(head, held(9), samples), 1},
		"as a JPEG has it":       {filePNG(head, chunk("eXIf", exif(6)), samples), 1},
		"a wrong checksum":       {filePNG(head, broken(held(6)), samples), 1},
		"damaged, then another":  {filePNG(head, broken(held(6)), held(3), samples), 1},
		"a number of 16 bits":    {filePNG(head, entry("\x01\x12\x00\x03\x00\x00\x00\x01\x00\x06\x00\x00"), samples), 6},
		"a number of 32 bits":    {filePNG(head, entry("\x01\x12\x00\x04\x00\x00\x00\x01\x00\x00\x00\x06"), samples), 1},
		"an entry that is cut":   {filePNG(head, entry("\x01\x12\x00\x03\x00\x00\x00\x01\x00\x06"), samples), 1},
		"as hexadecimal text":    {filePNG(head, chunk("tEXt", "Raw profile type exif\x00\nexif\n"+hex.EncodeToString([]byte(exif(6)))), samples), 1},
		"in XMP":                 {filePNG(head, chunk("iTXt", "XML:com.adobe.xmp\x00\x00\x00\x00\x00"+`<x tiff:Orientation="6"/>`), samples), 1},
		"too long, then another": {filePNG(head, chunk("eXIf", exif(6)[6:]+zeros(mostExif)), held(6), samples), 1},
		"behind too many chunks": {filePNG(head, strings.Repeat(chunk("tEXt", ""), mostChunks), held(6), samples), 1},
	} {
		if _, planes := mustDecode(t, test.content); !bytes.Equal(planes, seen[test.want]) {
			t.Errorf("%s: got %v, want orientation %d", name, planes, test.want)
		}
	}
}
