package raster

import (
	"bytes"
	"compress/zlib"
	"encoding/binary"
	"errors"
	"hash/crc32"
	"io"
	"slices"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// filePNG puts a file together from its chunks, without the last one.
func filePNG(chunks ...string) string {
	return pngSignature + strings.Join(chunks, "") + pngEnd
}

func chunk(name, content string) string {
	length := binary.BigEndian.AppendUint32(nil, uint32(len(content)))
	sum := binary.BigEndian.AppendUint32(nil, crc32.ChecksumIEEE([]byte(name+content)))
	return string(length) + name + content + string(sum)
}

// broken gives a chunk a wrong checksum.
func broken(chunk string) string {
	last := len(chunk) - 1
	return chunk[:last] + string([]byte{chunk[last] + 1})
}

func header(width, height uint32, depth, colourType, interlaced byte) string {
	content := binary.BigEndian.AppendUint32(nil, width)
	content = binary.BigEndian.AppendUint32(content, height)
	return chunk("IHDR", string(append(content, depth, colourType, 0, 0, interlaced)))
}

// rows packs the samples. Every row begins with the number of its filter, and 0 is none.
func rows(samples string) string {
	var packed bytes.Buffer
	writer, _ := zlib.NewWriterLevel(&packed, zlib.BestCompression)
	_, _ = io.WriteString(writer, samples)
	_ = writer.Close()
	return chunk("IDAT", packed.String())
}

func zeros(count int) string {
	return strings.Repeat("\x00", count)
}

func TestSmallGreyNumbersAreKept(t *testing.T) {
	for _, test := range []struct {
		depth byte
		row   []byte
		want  []byte
	}{
		{1, []byte{0, 0b01000110, 0b1_0000000}, []byte{0, 1, 0, 0, 0, 1, 1, 0, 1}},
		{2, []byte{0, 0b00_01_10_11, 0b01_000000}, []byte{0, 1, 2, 3, 1}},
		{4, []byte{0, 0x07, 0xf0}, []byte{0, 7, 15}},
		{8, []byte{0, 0, 1, 254, 255}, []byte{0, 1, 254, 255}},
	} {
		width := uint32(len(test.want))
		picture, planes := mustDecode(t, filePNG(header(width, 1, test.depth, pngGrey, 0), rows(string(test.row))))
		if picture.Channels != 1 || picture.Number != samples.Uint8 || !bytes.Equal(planes, test.want) {
			t.Errorf("%d bits: got %v, want %v", test.depth, planes, test.want)
		}
	}
}

func TestSixteenBitsStaySixteenBits(t *testing.T) {
	picture, planes := mustDecode(t, filePNG(header(2, 1, 16, pngGrey, 0), rows("\x00\x01\x02\xff\x00")))
	if picture.Number != samples.Uint16 || picture.Bytes() != 4 || string(planes) != "\x02\x01\x00\xff" {
		t.Errorf("got % x", planes)
	}
}

func TestTransparentPixelsAreLaidOverWhite(t *testing.T) {
	for name, test := range map[string]struct {
		content string
		want    []byte
	}{
		// 200 with an alpha of 128 of 255 leaves 100.4, and white adds 127. 100 with a fifth
		// leaves 20, and white adds 204. Black that is almost opaque becomes 1.
		"grey with alpha": {
			filePNG(header(5, 1, 8, pngGreyAlpha, 0), rows("\x00\xc8\x80\x64\x33\x00\xfe\x00\xff\x00\x00")),
			[]byte{227, 224, 1, 0, 255},
		},
		// 1000 with an alpha of 32768 of 65535 leaves 500.01, and white adds 32767: 0x81f3.
		"grey of 16 bits with alpha": {
			filePNG(header(2, 1, 16, pngGreyAlpha, 0), rows("\x00\x03\xe8\x80\x00\x00\x00\xff\xfe")),
			[]byte{0xf3, 0x81, 1, 0},
		},
		"colours with alpha": {
			filePNG(header(1, 2, 8, pngAlpha, 0), rows("\x00\xc8\x64\x00\x80"+"\x00\x01\x02\x03\xff")),
			[]byte{227, 1, 177, 2, 127, 3},
		},
		// With two bits white is 3.
		"one grey": {
			filePNG(header(4, 1, 2, pngGrey, 0), chunk("tRNS", "\x00\x01"), rows("\x00\x1b")),
			[]byte{0, 3, 2, 3},
		},
		"one colour": {
			filePNG(header(2, 1, 8, pngColour, 0), chunk("tRNS", "\x00\x0a\x00\x14\x00\x1e"),
				rows("\x00\x0a\x14\x1e\x0a\x14\x1f")),
			[]byte{255, 10, 255, 20, 255, 31},
		},
		"a colour of a palette": {
			filePNG(header(2, 1, 1, pngPalette, 0), chunk("PLTE", "\xc8\x64\x00\x01\x02\x03"),
				chunk("tRNS", "\x80"), rows("\x00\x40")),
			[]byte{227, 1, 177, 2, 127, 3},
		},
		"a grey of a palette": {
			filePNG(header(2, 1, 1, pngPalette, 0), chunk("PLTE", "\xc8\xc8\xc8\x01\x01\x01"),
				chunk("tRNS", "\x80"), rows("\x00\x40")),
			[]byte{227, 1},
		},
	} {
		picture, err := Open(strings.NewReader(test.content), int64(len(test.content)))
		if err != nil {
			t.Fatal(name, err)
		}
		if picture.Notes != nil {
			t.Errorf("%s: %q before anything is decoded", name, picture.Notes)
		}
		for range 2 {
			planes, err := picture.Decode(t.Context())
			if err != nil || !bytes.Equal(planes, test.want) {
				t.Errorf("%s: got %v and the error %v, want %v", name, planes, err, test.want)
			}
			if !slices.Equal(picture.Notes, []string{"alpha:over-white"}) {
				t.Errorf("%s: the notes are %q", name, picture.Notes)
			}
			// To keep them with the samples must not copy all of these.
			if room := cap(planes) - len(planes); room < len(picture.Notes[0]) {
				t.Errorf("%s: there is room for %d bytes behind the samples", name, room)
			}
		}
	}
}

func TestAlphaWithoutTransparentPixelsIsDropped(t *testing.T) {
	for name, test := range map[string]struct {
		content string
		want    []byte
	}{
		"all are opaque": {
			filePNG(header(2, 1, 8, pngAlpha, 0), rows("\x00\x01\x02\x03\xff\x04\x05\x06\xff")),
			[]byte{1, 4, 2, 5, 3, 6},
		},
		"all are opaque, with 16 bits": {
			filePNG(header(2, 1, 16, pngGreyAlpha, 0), rows("\x00\x01\x02\xff\xff\x03\x04\xff\xff")),
			[]byte{2, 1, 4, 3},
		},
		"no pixel has the transparent grey": {
			filePNG(header(2, 1, 8, pngGrey, 0), chunk("tRNS", "\x00\x07"), rows("\x00\x01\x02")),
			[]byte{1, 2},
		},
		"no pixel has the transparent colour of the palette": {
			filePNG(header(2, 1, 8, pngPalette, 0), chunk("PLTE", "\x01\x02\x03\x04\x05\x06"),
				chunk("tRNS", "\x00"), rows("\x00\x01\x01")),
			[]byte{4, 4, 5, 5, 6, 6},
		},
	} {
		picture, planes := mustDecode(t, test.content)
		if !bytes.Equal(planes, test.want) || picture.Notes != nil {
			t.Errorf("%s: got %v with the notes %q, want %v", name, planes, picture.Notes, test.want)
		}
	}
}

// Other programs may leave the numbers of a palette as they are, make 255 of the largest small number, or
// keep a colour that nobody is to see.
func TestAPictureIsPlainIfItsSamplesNeedNoRule(t *testing.T) {
	grey, colour := chunk("tRNS", "\x00\x07"), chunk("tRNS", "\x00\x01\x00\x02\x00\x03")
	palette := chunk("PLTE", "\x01\x01\x01\x02\x02\x02")
	for name, test := range map[string]struct {
		header, more, samples string
		want                  bool
	}{
		"greys":                       {header(1, 1, 8, pngGrey, 0), "", "\x00\x01", true},
		"greys of 16 bits":            {header(1, 1, 16, pngGrey, 0), "", "\x00\x01\x02", true},
		"colours":                     {header(1, 1, 8, pngColour, 0), "", "\x00\x01\x02\x03", true},
		"greys of 4 bits":             {header(1, 1, 4, pngGrey, 0), "", "\x00\x10", false},
		"greys, one transparent":      {header(1, 1, 8, pngGrey, 0), grey, "\x00\x01", false},
		"colours, one transparent":    {header(1, 1, 8, pngColour, 0), colour, "\x00\x01\x02\x03", false},
		"greys with their opacity":    {header(1, 1, 8, pngGreyAlpha, 0), "", "\x00\x01\xff", false},
		"colours with their opacity":  {header(1, 1, 8, pngAlpha, 0), "", "\x00\x01\x02\x03\xff", false},
		"greys that are in a palette": {header(1, 1, 8, pngPalette, 0), palette, "\x00\x01", false},
	} {
		if picture, _ := mustDecode(t, filePNG(test.header, test.more, rows(test.samples))); picture.IsPlain != test.want {
			t.Errorf("%s: plain = %v", name, picture.IsPlain)
		}
	}
}

func TestAPaletteOfGreysIsOneChannel(t *testing.T) {
	const greys = "\x00\x00\x00\x50\x50\x50\xff\xff\xff"
	for name, test := range map[string]struct {
		palette string
		want    []byte
	}{
		"greys":                       {chunk("PLTE", greys), []byte{255, 80, 0}},
		"a colour that no pixel has":  {chunk("PLTE", greys+"\x02\x02\x03"), []byte{255, 80, 0, 255, 80, 0, 255, 80, 0}},
		"red that cannot be seen":     {chunk("PLTE", "\xff"+greys[1:]) + chunk("tRNS", "\x00"), []byte{255, 80, 255}},
		"red of which half is to see": {chunk("PLTE", "\xff"+greys[1:]) + chunk("tRNS", "\x80"), []byte{255, 80, 255, 255, 80, 127, 255, 80, 127}},
	} {
		picture, planes := mustDecode(t, filePNG(header(3, 1, 8, pngPalette, 0), test.palette, rows("\x00\x02\x01\x00")))
		if picture.Channels != int64(len(test.want)/3) || !bytes.Equal(planes, test.want) {
			t.Errorf("%s: got %v in %d channels, want %v", name, planes, picture.Channels, test.want)
		}
	}
}

func TestAColourThatThePaletteDoesNotHaveIsDamage(t *testing.T) {
	two := []string{header(2, 1, 8, pngPalette, 0), chunk("PLTE", "\x00\x00\x00\x01\x01\x01")}
	mustDecode(t, filePNG(append(two, rows("\x00\x00\x01"))...))
	if _, _, err := decode(filePNG(append(two, rows("\x00\x01\x02"))...)); !errors.Is(err, ErrDamaged) {
		t.Errorf("got the error %v", err)
	}
}

func TestTheDecoderSeesOnlyTheChunksThatCount(t *testing.T) {
	text, palette, transparent := chunk("tEXt", "a\x00b"), chunk("PLTE", "\x01\x02\x03"), chunk("tRNS", "\x00\x00")
	start, end := header(1, 1, 8, pngGrey, 0), rows("\x00\x00")
	for colourType, want := range map[uint8]string{
		pngGrey:      filePNG(start, transparent, end),
		pngColour:    filePNG(start, transparent, end),
		pngPalette:   filePNG(start, palette, transparent, end),
		pngGreyAlpha: filePNG(start, end),
		pngAlpha:     filePNG(start, end),
	} {
		file := filePNG(start, text, palette, text, transparent, end, text) + transparent
		got, err := io.ReadAll(newChunkFilter(strings.NewReader(file), colourType))
		if err != nil || string(got) != want {
			t.Errorf("colour type %d: got %q and the error %v, want %q", colourType, got, err, want)
		}
	}
}

func TestChunksWithoutSamplesDoNotMatter(t *testing.T) {
	text := chunk("tEXt", "Software\x00something")
	grey, greySamples := header(2, 1, 8, pngGrey, 0), rows("\x00\x01\x02")
	colour, colourSamples := header(1, 1, 8, pngColour, 0), rows("\x00\x01\x02\x03")
	alpha, alphaSamples := header(1, 1, 8, pngAlpha, 0), rows("\x00\x01\x02\x03\xff")
	for name, test := range map[string]struct {
		chunks string
		want   []byte
	}{
		"broken text before the samples": {grey + broken(text) + greySamples + pngEnd, []byte{1, 2}},
		"broken text behind the samples": {grey + greySamples + broken(text) + pngEnd, []byte{1, 2}},
		"text that is cut off":           {grey + greySamples + text[:20], []byte{1, 2}},
		"no end":                         {grey + greySamples, []byte{1, 2}},
		"a broken end":                   {grey + greySamples + broken(pngEnd), []byte{1, 2}},
		"zeros at the end":               {grey + greySamples + zeros(100), []byte{1, 2}},
		"a palette for greys":            {grey + chunk("PLTE", "\x07\x08\x09") + greySamples + pngEnd, []byte{1, 2}},
		"a broken palette for colours":   {colour + broken(chunk("PLTE", "\x07\x08\x09")) + colourSamples + pngEnd, []byte{1, 2, 3}},
		"transparency beside alpha":      {alpha + chunk("tRNS", "\x00\x01\x00\x02\x00\x03") + alphaSamples + pngEnd, []byte{1, 2, 3}},
	} {
		picture, planes, err := decode(pngSignature + test.chunks)
		if err != nil || !bytes.Equal(planes, test.want) || picture.Notes != nil {
			t.Errorf("%s: got %v and the error %v, want %v", name, planes, err, test.want)
		}
	}
}

func TestBrokenChunksWithSamplesAreDamage(t *testing.T) {
	grey := header(2, 1, 8, pngGrey, 0)
	palette := header(2, 1, 8, pngPalette, 0)
	for name, content := range map[string]string{
		"a wrong checksum of the header":       filePNG(broken(grey), rows("\x00\x01\x02")),
		"a wrong checksum of the samples":      filePNG(grey, broken(rows("\x00\x01\x02"))),
		"a wrong checksum of the transparency": filePNG(grey, broken(chunk("tRNS", "\x00\x01")), rows("\x00\x01\x02")),
		"a wrong checksum of the palette":      filePNG(palette, broken(chunk("PLTE", "\x01\x02\x03")), rows("\x00\x00\x00")),
		"no palette":                           filePNG(palette, rows("\x00\x00\x00")),
		"no samples":                           filePNG(grey),
		"too few samples":                      filePNG(grey, rows("\x00\x01")),
	} {
		if _, _, err := decode(content); !errors.Is(err, ErrDamaged) {
			t.Errorf("%s: got the error %v", name, err)
		}
	}
}

func TestAHeaderIsBrokenOrOnlyUnknown(t *testing.T) {
	samples := rows("\x00\x01\x02")
	grey := header(2, 1, 8, pngGrey, 0)
	for name, test := range map[string]struct {
		content string
		want    error
	}{
		"3 bits":                 {filePNG(header(2, 1, 3, pngGrey, 0), samples), ErrUnsupported},
		"3 bits by mistake":      {filePNG(strings.Replace(grey, "\x08", "\x03", 1), samples), ErrDamaged},
		"a colour type of 5":     {filePNG(header(2, 1, 8, 5, 0), samples), ErrUnsupported},
		"no width":               {filePNG(header(0, 1, 8, pngGrey, 0), samples), ErrDamaged},
		"text before the header": {filePNG(chunk("tEXt", "a\x00 small text"), grey, samples), ErrDamaged},
	} {
		if _, err := Open(strings.NewReader(test.content), int64(len(test.content))); !errors.Is(err, test.want) {
			t.Errorf("%s: got the error %v, want %v", name, err, test.want)
		}
	}
}

func TestAChangedByteNeverChangesASample(t *testing.T) {
	files := testdata(t, "*.png")
	for _, name := range []string{"colour8-interlaced.png", "grey16-alpha.png", "palette4.png", "animated.png"} {
		want, samples := mustDecode(t, files[name])
		for at := range len(files[name]) {
			for _, bits := range []byte{0x01, 0x20, 0xff} {
				changed := []byte(files[name])
				changed[at] ^= bits
				picture, planes, err := decode(string(changed))
				if err == nil && (!bytes.Equal(planes, samples) || picture.Width != want.Width ||
					!slices.Equal(picture.Notes, want.Notes)) {
					t.Fatalf("%s: byte %d can change without being noticed", name, at)
				}
			}
		}
	}
}
