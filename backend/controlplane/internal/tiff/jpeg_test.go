package tiff

import (
	"bytes"
	"context"
	"errors"
	"image"
	"image/color"
	"image/jpeg"
	"os"
	"slices"
	"testing"
)

const jpegQuantities = 0xdb

// evenly makes a JPEG stream in one colour. Its colours are coarser than its brightness, and there
// is no marker of JFIF.
func evenly(t *testing.T, width, height int, sample color.YCbCr) []byte {
	t.Helper()
	picture := image.NewYCbCr(image.Rect(0, 0, width, height), image.YCbCrSubsampleRatio420)
	for _, plane := range []struct {
		samples []byte
		sample  byte
	}{{picture.Y, sample.Y}, {picture.Cb, sample.Cb}, {picture.Cr, sample.Cr}} {
		for i := range plane.samples {
			plane.samples[i] = plane.sample
		}
	}
	return finely(t, picture)
}

// finely makes a JPEG stream that is as good as possible.
func finely(t *testing.T, picture image.Image) []byte {
	t.Helper()
	var stream bytes.Buffer
	if err := jpeg.Encode(&stream, picture, &jpeg.Options{Quality: 100}); err != nil {
		t.Fatal(err)
	}
	return stream.Bytes()
}

var orange = color.YCbCr{Y: 124, Cb: 86, Cr: 182} // red 200, green 100 and blue 50

// jpegPage makes a page of 16 x 16 pixels with three samples.
func jpegPage(photometric uint16, stream []byte) sheet {
	return packed(16, 16, jpegCompressed, stream, map[uint16]any{tagPhotometric: photometric, tagSamples: uint16(3)})
}

func TestColoursOfJPEGBecomeRedGreenAndBlue(t *testing.T) {
	picture := only(t, plain.file(jpegPage(yCbCr, evenly(t, 16, 16, orange))))
	is(t, "whether there are colours", picture.IsColor, true)
	want := bytes.Join([][]byte{bytes.Repeat([]byte{200}, 256), bytes.Repeat([]byte{100}, 256), bytes.Repeat([]byte{50}, 256)}, nil)
	if worst := apart(all(t, picture, 0), want); worst > 2 {
		t.Errorf("a sample is off by %d", worst)
	}
}

func TestCoarseColoursOfJPEGAreSmooth(t *testing.T) {
	// The left half has the blue component 64, and the right half 192. It is stored once for two
	// pixels, and at the border the closer value counts three times: 96 and 160.
	picture := image.NewYCbCr(image.Rect(0, 0, 32, 16), image.YCbCrSubsampleRatio420)
	copy(picture.Y, bytes.Repeat([]byte{128}, len(picture.Y)))
	copy(picture.Cr, bytes.Repeat([]byte{128}, len(picture.Cr)))
	for i := range picture.Cb {
		picture.Cb[i] = 64 + byte(i%16/8)*128
	}
	page := packed(32, 16, jpegCompressed, finely(t, picture), map[uint16]any{tagPhotometric: uint16(yCbCr), tagSamples: uint16(3)})
	samples, err := box(only(t, plain.file(page)), 0, [5]int64{0, 2, 0, 3, 14}, [5]int64{1, 1, 1, 1, 4})
	if err != nil {
		t.Fatal(err)
	}
	if want := []byte{15, 71, 185, 241}; apart(samples, want) > 2 {
		t.Errorf("the blue samples are %v, not %v", samples, want)
	}
}

func TestThePageSaysWhatTheComponentsOfJPEGAre(t *testing.T) {
	file := testFile(t, "jpeg-rgb")
	stored := all(t, only(t, file), 0)
	little.PutUint16(entryOf(t, file, 0, tagPhotometric)[8:], yCbCr)
	converted := all(t, only(t, file), 0)
	const plane = 20 * 30
	for i := range plane {
		pixel := []byte{stored[i], stored[plane+i], stored[2*plane+i]}
		convertToRGB(pixel)
		is(t, "a converted pixel", []byte{converted[i], converted[plane+i], converted[2*plane+i]}, pixel)
	}
}

func TestJFIFKnowsNoRedGreenAndBlue(t *testing.T) {
	stream := evenly(t, 16, 16, orange)
	file := plain.file(jpegPage(rgb, stream))
	if err := refused(file); !errors.Is(err, ErrUnsupported) {
		t.Errorf("red, green and blue, of which two are coarser: %v", err)
	}
	marker := []byte("\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00")
	file = plain.file(jpegPage(rgb, append(append(bytes.Clone(stream[:2]), marker...), stream[2:]...)))
	samples := all(t, only(t, file), 0)
	if worst := apart([]byte{samples[0], samples[256], samples[512]}, []byte{200, 100, 50}); worst > 2 {
		t.Errorf("a sample is off by %d", worst)
	}
}

func TestAJPEGThatIsNotCompleteIsDamaged(t *testing.T) {
	stream := evenly(t, 16, 16, orange)
	scan := bytes.Index(stream, []byte{0xff, jpegScan})
	tables := bytes.Index(stream, []byte{0xff, jpegQuantities})
	tablesEnd := tables + 2 + int(stream[tables+2])<<8 + int(stream[tables+3])
	firstTable := slices.Concat([]byte{0xff, jpegQuantities, 0, 67}, stream[tables+4:][:65])
	taller := packed(16, 17, jpegCompressed, stream, map[uint16]any{tagPhotometric: uint16(yCbCr), tagSamples: uint16(3)})
	for name, page := range map[string]sheet{
		"nothing":                 jpegPage(yCbCr, []byte{1, 2}),
		"no JPEG":                 jpegPage(yCbCr, bytes.Repeat([]byte{7}, 1000)),
		"no samples":              jpegPage(yCbCr, stream[:scan]),
		"half of the samples":     jpegPage(yCbCr, stream[:(scan+len(stream))/2]),
		"no quantities":           jpegPage(yCbCr, append(bytes.Clone(stream[:tables]), stream[tablesEnd:]...)),
		"half of the quantities":  jpegPage(yCbCr, slices.Concat(stream[:tables], firstTable, stream[tablesEnd:])),
		"an empty table":          jpegPage(yCbCr, slices.Concat(stream[:tables], []byte{0xff, jpegQuantities, 0, 2}, stream[tablesEnd:])),
		"an empty frame":          jpegPage(yCbCr, slices.Concat(stream[:tables], []byte{0xff, jpegFirstFrame, 0, 2}, stream[scan:])),
		"an empty scan":           jpegPage(yCbCr, slices.Concat(stream[:scan], []byte{0xff, jpegScan, 0, 2}, stream[scan+14:])),
		"fewer rows than needed":  taller,
		"another number of parts": packed(16, 16, jpegCompressed, stream, nil),
	} {
		picture := only(t, plain.file(page))
		if _, err := box(picture, 0, [5]int64{}, picture.Size); !errors.Is(err, ErrDamaged) {
			t.Errorf("%s: %v", name, err)
		}
	}
	// Some programs forget the end, which has no samples.
	picture := only(t, plain.file(jpegPage(yCbCr, stream[:len(stream)-2])))
	if _, err := box(picture, 0, [5]int64{}, picture.Size); err != nil {
		t.Errorf("without an end: %v", err)
	}
}

func TestTheLastStripOfJPEGMayHaveAllRows(t *testing.T) {
	page := jpegPage(yCbCr, nil).with(map[uint16]any{tagHeight: uint32(20), tagRowsPerStrip: uint32(16)})
	page.blocks = [][]byte{evenly(t, 16, 16, orange), evenly(t, 16, 16, color.YCbCr{Y: 7, Cb: 128, Cr: 128})}
	samples := all(t, only(t, plain.file(page)), 0)
	if worst := apart([]byte{samples[16*16-1], samples[16*20-1]}, []byte{200, 7}); worst > 2 {
		t.Errorf("the last red sample of a strip is off by %d", worst)
	}

	// A tile is as large as the others anyway.
	page.tags[tagTileWidth], page.tags[tagTileHeight] = uint32(16), uint32(16)
	tall := packed(16, 20, jpegCompressed, nil, page.tags)
	tall.blocks = page.blocks
	is(t, "the samples of tiles", all(t, only(t, plain.file(tall)), 0), samples)
}

// progressive returns a file with a single tile, whose stream has several scans, and that stream.
func progressive(t *testing.T) (file, stream []byte) {
	t.Helper()
	file = testFile(t, "jpeg-progressive")
	place, length := entryOf(t, file, 0, tagTileOffsets), entryOf(t, file, 0, tagTileBytes)
	return file, file[little.Uint32(place[8:]):][:little.Uint32(length[8:])]
}

func TestAJPEGWithoutOneOfItsScansIsDamaged(t *testing.T) {
	file, stream := progressive(t)
	is(t, "how many scans there are", bytes.Count(stream, []byte{0xff, jpegScan}), 6)
	for at := range stream {
		if !bytes.HasPrefix(stream[at:], []byte{0xff, jpegScan}) {
			continue
		}
		end := at + 10
		for stream[end] != 0xff || stream[end+1] == 0 {
			end++
		}
		// Most of these streams could be decoded, but the samples would be wrong.
		for name, rest := range map[string][]byte{"the scan": stream[end:], "all that follows": nil} {
			shorter := slices.Concat(stream[:at], rest)
			file := append(bytes.Clone(file), shorter...)
			little.PutUint32(entryOf(t, file, 0, tagTileOffsets)[8:], uint32(len(file)-len(shorter)))
			little.PutUint32(entryOf(t, file, 0, tagTileBytes)[8:], uint32(len(shorter)))
			if err := refused(file); !errors.Is(err, ErrDamaged) {
				t.Errorf("without %s at %d: %v", name, at, err)
			}
		}
	}
}

// inTurn makes a JPEG stream whose components come one after the other, and not all at once.
func inTurn(t *testing.T, picture *image.YCbCr) []byte {
	t.Helper()
	var stream []byte
	size, coarse := picture.Rect, image.Rect(0, 0, picture.Rect.Dx()/2, picture.Rect.Dy()/2)
	for i, plane := range []image.Gray{
		{Pix: picture.Y, Stride: picture.YStride, Rect: size},
		{Pix: picture.Cb, Stride: picture.CStride, Rect: coarse}, {Pix: picture.Cr, Stride: picture.CStride, Rect: coarse},
	} {
		single := finely(t, &plane)
		frame, codes := bytes.Index(single, []byte{0xff, jpegFirstFrame}), bytes.Index(single, []byte{0xff, jpegHuffman})
		scan := bytes.Index(single, []byte{0xff, jpegScan})
		if i == 0 {
			components := []byte{3, 1, 0x22, 0, 2, 0x11, 0, 3, 0x11, 0}
			stream = slices.Concat(single[:frame], []byte{0xff, jpegFirstFrame, 0, 17}, single[frame+4:][:5], components, single[codes:scan])
		}
		single[scan+5] = byte(i + 1) // the name of the component
		stream = append(stream, single[scan:len(single)-2]...)
	}
	return append(stream, 0xff, jpegEnd)
}

func TestTheComponentsOfJPEGMayComeInTurn(t *testing.T) {
	picture := image.NewYCbCr(image.Rect(0, 0, 32, 16), image.YCbCrSubsampleRatio420)
	for i := range picture.Y {
		picture.Y[i] = byte(60 + 5*(i%32) + i/32)
	}
	for i := range picture.Cb {
		picture.Cb[i], picture.Cr[i] = byte(100+3*(i%16)), byte(150-4*(i/16))
	}
	page := func(stream []byte) sheet {
		return packed(32, 16, jpegCompressed, stream, map[uint16]any{tagPhotometric: uint16(yCbCr), tagSamples: uint16(3)})
	}
	want := all(t, only(t, plain.file(page(finely(t, picture)))), 0)
	is(t, "the samples", all(t, only(t, plain.file(page(inTurn(t, picture)))), 0), want)
}

func TestAStreamMayBeALittleLargerThanItsStrip(t *testing.T) {
	page := func(width, height int) sheet {
		return packed(width, height, jpegCompressed, evenly(t, 32, 32, orange),
			map[uint16]any{tagPhotometric: uint16(yCbCr), tagSamples: uint16(3)})
	}
	samples := all(t, only(t, plain.file(page(17, 17))), 0)
	if worst := apart(samples[:17*17], bytes.Repeat([]byte{200}, 17*17)); worst > 2 {
		t.Errorf("a red sample is off by %d", worst)
	}
	for _, page := range []sheet{page(16, 32), page(32, 16), page(33, 32), page(32, 33)} {
		picture := only(t, plain.file(page))
		if _, err := box(picture, 0, [5]int64{}, picture.Size); !errors.Is(err, ErrDamaged) {
			t.Errorf("a stream of 32 x 32 in a strip of %v: %v", picture.Size, err)
		}
	}
}

func TestAStreamMayBeWrittenInOtherWays(t *testing.T) {
	stream := evenly(t, 16, 16, orange)
	want := all(t, only(t, plain.file(jpegPage(yCbCr, stream))), 0)
	at := bytes.Index(stream, []byte{0xff, jpegQuantities})
	tables := stream[at+4:][:2*65] // each has its number and 64 quantities
	precise := []byte{0xff, jpegQuantities, 1, 4}
	for i, quantity := range tables {
		if i%65 == 0 {
			precise = append(precise, 1<<4+quantity) // the number of a table with 16 bits
		} else {
			precise = append(precise, 0, quantity)
		}
	}
	behind := stream[at+4+2*65:]
	for name, stream := range map[string][]byte{
		"with bytes that fill":       slices.Concat(stream[:at], []byte{0xff, 0xff, 0xff}, stream[at:]),
		"with quantities of 16 bits": slices.Concat(stream[:at], precise, behind),
		"with a table for each segment": slices.Concat(stream[:at],
			[]byte{0xff, jpegQuantities, 0, 67}, tables[:65], []byte{0xff, jpegQuantities, 0, 67}, tables[65:], behind),
		"with a text":  slices.Concat(stream[:at], []byte{0xff, 0xfe, 0, 6, 'J', 'F', 'I', 'F'}, stream[at:]),
		"with no text": slices.Concat(stream[:at], []byte{0xff, 0xfe, 0, 2}, stream[at:]),
	} {
		is(t, "the samples "+name, all(t, only(t, plain.file(jpegPage(yCbCr, stream))), 0), want)
	}
	page := jpegPage(yCbCr, stream).with(map[uint16]any{tagPredictor: uint16(2)})
	is(t, "the samples if the page names a predictor", all(t, only(t, plain.file(page)), 0), want)
}

func TestAStreamMayLieInTwoParts(t *testing.T) {
	stream := evenly(t, 16, 16, orange)
	frame := bytes.Index(stream, []byte{0xff, jpegFirstFrame})
	page := jpegPage(yCbCr, append([]byte{0xff, jpegStart}, stream[frame:]...))
	if _, err := box(only(t, plain.file(page)), 0, [5]int64{}, [5]int64{1, 3, 1, 1, 1}); !errors.Is(err, ErrDamaged) {
		t.Errorf("without the first part: %v", err)
	}
	page.tags[tagJPEGTables] = append(bytes.Clone(stream[:frame]), 0xff, jpegEnd, 0, 3, 7) // and something behind the end
	is(t, "the samples", all(t, only(t, plain.file(page)), 0), all(t, only(t, plain.file(jpegPage(yCbCr, stream))), 0))
}

func TestOtherKindsOfJPEGAreRefused(t *testing.T) {
	stream := evenly(t, 16, 16, orange)
	precise := bytes.Clone(stream)
	precise[bytes.Index(precise, []byte{0xff, jpegFirstFrame})+4] = 12 // bits
	restarts, err := os.ReadFile("../raster/testdata/restarts-progressive.jpg")
	if err != nil {
		t.Fatal(err)
	}
	// The profile of the colours can come first, and be long.
	const length = 2 * windowBytes
	profile := slices.Concat([]byte{0xff, 0xe2, length >> 8, length & 0xff}, make([]byte, length-2))
	behind := func(stream []byte, profiles int) []byte {
		return slices.Concat(stream[:2], bytes.Repeat(profile, profiles), stream[2:])
	}
	for name, other := range map[string][]byte{
		"12 bits": precise, "restarts in scans of one component": restarts, "the same behind a profile": behind(restarts, 1),
	} {
		file := plain.file(jpegPage(yCbCr, other))
		if _, err := Open(context.Background(), bytes.NewReader(file), int64(len(file))); !errors.Is(err, ErrUnsupported) {
			t.Errorf("%s: opened with %v", name, err)
		}
		// A tile behind the first one is looked at when somebody wants it.
		page := jpegPage(yCbCr, nil).with(map[uint16]any{
			tagHeight: uint32(32), tagTileWidth: uint32(16), tagTileHeight: uint32(16),
		})
		page.blocks = [][]byte{stream, other}
		picture := only(t, plain.file(page))
		if _, err := box(picture, 0, [5]int64{}, [5]int64{1, 3, 1, 16, 16}); err != nil {
			t.Errorf("%s, the tile before it: %v", name, err)
		}
		if _, err := box(picture, 0, [5]int64{0, 0, 0, 16, 0}, [5]int64{1, 3, 1, 1, 1}); !errors.Is(err, ErrUnsupported) {
			t.Errorf("%s: read with %v", name, err)
		}
	}
	// What was looked at may also end before the frame.
	long := behind(stream, firstBlockBytes/length+1)
	is(t, "behind long profiles", all(t, only(t, plain.file(jpegPage(yCbCr, long))), 0),
		all(t, only(t, plain.file(jpegPage(yCbCr, stream))), 0))
}
