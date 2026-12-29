package tiff

import (
	"bytes"
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

func TestWhatIsNotReadIsRefusedWithAWord(t *testing.T) {
	for word, tags := range map[string]map[uint16]any{
		"12 bits":                      {tagBits: uint16(12)},
		"24 bits in format 3":          {tagBits: uint16(24), tagFormat: uint16(3)},
		"32 bits in format 6":          {tagBits: uint16(32), tagFormat: uint16(6)},
		"of different kinds":           {tagSamples: uint16(3), tagBits: []uint16{5, 6, 5}},
		"photometric interpretation 5": {tagPhotometric: uint16(5)},
		"photometric interpretation 8": {tagPhotometric: uint16(8)},
		"compression 6":                {tagCompression: uint16(6)},
		"compression 34712":            {tagCompression: uint16(34712)},
		"predictor 4":                  {tagPredictor: uint16(4), tagCompression: uint16(lzwCompressed)},
		"predictor 3":                  {tagPredictor: uint16(3), tagCompression: uint16(lzwCompressed)},
		"predictor 2":                  {tagPredictor: uint16(2), tagCompression: uint16(packBitsCompressed)},
		": predictor 2":                {tagPredictor: uint16(2)},
		"predictor 34892":              {tagPredictor: uint16(34892), tagCompression: uint16(zstdCompressed)},
		"kind of palette":              {tagPhotometric: uint16(palette), tagSamples: uint16(2)},
		"reverse order":                {tagFillOrder: uint16(2)},
		"depth":                        {tagDepth: uint32(2)},
		"planar configuration 256":     {tagSamples: uint16(2), tagPlanar: uint16(256)},
		"MetaMorph":                    {tagMetaMorph: []uint32{1, 2}},
		"LSM":                          {tagLSM: make([]byte, 500)},
		"4096 samples":                 {tagSamples: uint32(4097)},
		"512 MiB":                      {tagWidth: uint32(1 << 15), tagHeight: uint32(1<<14 + 1), tagCompression: uint16(lzwCompressed)},
		"more than 512 MiB": { // with the 32 bits that a sample gets
			tagBits: uint16(16), tagFormat: uint16(3),
			tagWidth: uint32(1 << 14), tagHeight: uint32(1<<13 + 1), tagCompression: uint16(lzwCompressed),
		},
	} {
		file := plain.file(flat(4, 4, 1).with(tags))
		_, err := Open(context.Background(), bytes.NewReader(file), int64(len(file)))
		if !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), word) {
			t.Errorf("%s: %v", word, err)
		}
	}
}

// usualYCbCr are tags which say that the colours of a page are the same as in JPEG, and that each
// pixel has its own.
var usualYCbCr = map[uint16]any{
	tagPhotometric: uint16(yCbCr), tagSubsampling: []uint16{1, 1},
	tagCoefficients: [][2]uint32{{299, 1000}, {587, 1000}, {114, 1000}},
	tagReferences:   [][2]uint32{{0, 1}, {255, 1}, {128, 1}, {255, 1}, {128, 1}, {255, 1}},
}

func TestUnusualColoursAreRefused(t *testing.T) {
	page := pixel(yCbCr, 1, 2, 3).with(usualYCbCr)
	for name, tags := range map[string]map[uint16]any{
		"with a colour for two pixels":        {tagSubsampling: []uint16{2, 1}},
		"with a colour for four pixels":       {tagSubsampling: nil},
		"with another brightness of red":      {tagCoefficients: [][2]uint32{{2126, 10000}, {587, 1000}, {114, 1000}}},
		"with other names for the brightness": {tagCoefficients: []uint32{1, 2, 3}},
		"with too few of them":                {tagCoefficients: [][2]uint32{{299, 1000}, {587, 1000}}},
		"with too many of them":               {tagCoefficients: [][2]uint32{{299, 1000}, {587, 1000}, {114, 1000}, {1, 1}}},
		"with black at 16":                    {tagReferences: [][2]uint32{{16, 1}, {235, 1}, {128, 1}, {240, 1}, {128, 1}, {240, 1}}},
		"with black at 16, and no brightness": {tagCoefficients: nil, tagReferences: [][2]uint32{{16, 1}, {235, 1}, {128, 1}, {240, 1}, {128, 1}, {240, 1}}},
		"with only one tag, which is another": {tagReferences: nil, tagCoefficients: [][2]uint32{{2126, 10000}, {7152, 10000}, {722, 10000}}},
		"that lie apart":                      {tagPlanar: uint16(2), tagStripOffsets: []uint32{8, 9, 10}, tagStripBytes: []uint32{1, 1, 1}},
		"with two components":                 {tagSamples: uint16(2)},
		"with 16 bits":                        {tagBits: uint16(16)},
		"with a sign":                         {tagFormat: uint16(2)},
	} {
		file := plain.file(page.with(tags))
		_, err := Open(context.Background(), bytes.NewReader(file), int64(len(file)))
		if !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), "YCbCr") {
			t.Errorf("%s: %v", name, err)
		}
	}
	for name, tags := range map[string]map[uint16]any{
		"brightness": {tagCoefficients: nil}, "references": {tagReferences: nil},
	} {
		is(t, "the notes without a word about "+name, len(only(t, plain.file(page.with(tags))).Notes), 0)
	}
}

func TestOtherSamplesThanBytesAreNoJPEG(t *testing.T) {
	for name, page := range map[string]sheet{
		"16 bits":      grey(1, 1, 2).with(map[uint16]any{tagBits: uint16(16)}),
		"a sign":       grey(1, 1).with(map[uint16]any{tagFormat: uint16(2)}),
		"a palette":    grey(1, 1).with(map[uint16]any{tagPhotometric: uint16(palette), tagColorMap: make([]uint16, 3*256)}),
		"two samples":  pixel(blackIsZero, 1, 2),
		"five samples": pixel(blackIsZero, 1, 2, 3, 4, 5),
	} {
		file := plain.file(page.with(map[uint16]any{tagCompression: uint16(jpegCompressed)}))
		_, err := Open(context.Background(), bytes.NewReader(file), int64(len(file)))
		if !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), "JPEG") {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestSizesThatCannotBeCountedAreRefused(t *testing.T) {
	for name, tags := range map[string]map[uint16]any{
		"a page":            {tagWidth: uint32(1 << 31), tagHeight: uint32(1 << 27)},
		"a tile":            {tagTileWidth: uint32(1 << 31), tagTileHeight: uint32(1 << 27)},
		"a page of samples": {tagWidth: uint32(1 << 28), tagHeight: uint32(1 << 20), tagSamples: uint16(1 << 10)},
	} {
		file := plain.file(flat(4, 4, 1).with(tags))
		_, err := Open(context.Background(), bytes.NewReader(file), int64(len(file)))
		if !errors.Is(err, ErrUnsupported) || !strings.HasSuffix(err.Error(), "size") {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestAPageMayBeAsLargeAsTheLimits(t *testing.T) {
	picture := only(t, plain.file(pixel(blackIsZero, make([]byte, maxPerPixel)...)))
	is(t, "the size", picture.Size, [5]int64{1, maxPerPixel, 1, 1, 1})
	picture = only(t, plain.file(packed(1<<15, 1<<14, lzwCompressed, lzwExample, nil)))
	is(t, "the size of a strip", picture.Levels[0].BlockWidth*picture.Levels[0].BlockHeight, int64(maxBlockBytes))
}

func TestSingleBitsHaveNoPredictor(t *testing.T) {
	tags := map[uint16]any{tagBits: uint16(1), tagPredictor: uint16(2)}
	file := plain.file(packed(8, 1, deflateCompressed, deflated([]byte{7}), tags))
	if _, err := Open(context.Background(), bytes.NewReader(file), int64(len(file))); !errors.Is(err, ErrUnsupported) {
		t.Error(err)
	}
}

func TestAPageThatContradictsItselfIsDamaged(t *testing.T) {
	for name, tags := range map[string]map[uint16]any{
		"without a width":         {tagWidth: nil},
		"without a height":        {tagHeight: uint32(0)},
		"with two widths":         {tagWidth: []uint32{4, 4}},
		"with two heights":        {tagHeight: []uint32{4, 4}},
		"without samples":         {tagSamples: uint16(0)},
		"with tiles of no height": {tagTileWidth: uint32(16)},
		"with tiles of no width":  {tagTileWidth: uint32(0), tagTileHeight: uint32(16)},
		"with tiles but no width": {tagTileWidth: uint32(16), tagTileHeight: uint32(16), tagWidth: uint32(0)},
		"with too few strips":     {tagRowsPerStrip: uint32(1)},
		"with too few places":     {tagRowsPerStrip: uint32(2), tagStripBytes: []uint32{8, 8}},
		"with too few channels":   {tagSamples: uint16(2), tagPlanar: uint16(2)},
		"with broken bits":        {tagBits: [2]uint32{8, 1}},
		"with too few lengths":    {tagRowsPerStrip: uint32(2), tagStripOffsets: []uint32{8, 16}},
		"with a short palette":    {tagPhotometric: uint16(palette), tagColorMap: make([]uint16, 3*255)},
		"with a broken number":    {tagWidth: [2]uint32{4, 1}},
	} {
		file := plain.file(flat(4, 4, 1).with(tags))
		if _, err := Open(context.Background(), bytes.NewReader(file), int64(len(file))); !errors.Is(err, ErrDamaged) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestSizesThatAFileClaimsNeedNoMemory(t *testing.T) {
	page := flat(4, 4, 1)
	// The last strip has a single row, but its stream claims to have as many as the others.
	stream := evenly(t, 16, 16, orange)
	copy(stream[bytes.Index(stream, []byte{0xff, jpegFirstFrame})+5:], []byte{1 << 6, 0, 1 << 5, 0})
	streams := packed(1<<13, 1<<14+1, jpegCompressed, nil, map[uint16]any{
		tagSamples: uint16(3), tagPhotometric: uint16(yCbCr), tagRowsPerStrip: uint32(1 << 14),
	})
	streams.blocks = [][]byte{nil, stream}
	// This one is as it should be.
	lastRow := packed(1<<16, 1<<13+1, zstdCompressed, nil, map[uint16]any{tagRowsPerStrip: uint32(1 << 13)})
	lastRow.blocks = [][]byte{nil, zstandard(t, make([]byte, 1<<16))}
	file := plain.file(lastRow)
	if used := allocated(func() {
		if _, err := box(only(t, file), 0, [5]int64{3: 1 << 13}, [5]int64{1, 1, 1, 1, 1}); err != nil {
			t.Error(err)
		}
	}); used > 20_000_000 {
		t.Errorf("a short strip: %d bytes were allocated", used)
	}
	for name, page := range map[string]sheet{
		"a size":               page.with(map[uint16]any{tagWidth: uint32(1 << 28), tagHeight: uint32(1 << 28)}),
		"a tile":               page.with(map[uint16]any{tagTileWidth: uint32(1 << 28), tagTileHeight: uint32(1 << 28)}),
		"a packed strip":       packed(1<<14, 1<<14, deflateCompressed, deflated(nil), nil),
		"the rows of a stream": streams,
		"a length":             page.with(map[uint16]any{tagStripBytes: uint32(1<<32 - 1), tagCompression: uint16(packBitsCompressed)}),
		"a number of tiles": page.with(map[uint16]any{
			tagWidth: uint32(1 << 20), tagHeight: uint32(1 << 20), tagTileWidth: uint32(1), tagTileHeight: uint32(1),
		}),
	} {
		file := plain.file(page)
		used := allocated(func() {
			made, err := Open(context.Background(), bytes.NewReader(file), int64(len(file)))
			if err == nil {
				picture := made.Pictures[0]
				_, err = box(picture, 0, [5]int64{3: picture.Size[3] - 1}, [5]int64{1, 1, 1, 1, 1})
			}
			if !errors.Is(err, ErrDamaged) {
				t.Errorf("%s: %v", name, err)
			}
		})
		if used > 100_000 {
			t.Errorf("%s: %d bytes were allocated", name, used)
		}
	}
}

func TestABlockIsNotHigherThanThePage(t *testing.T) {
	for _, rows := range []uint32{0, 3, 4, 1<<32 - 1} {
		picture := only(t, plain.file(grey(1, 1, 2, 3).with(map[uint16]any{tagRowsPerStrip: rows})))
		is(t, "the levels", picture.Levels, []Level{{Width: 1, Height: 3, BlockWidth: 1, BlockHeight: 3, BlockBytes: 3}})
	}
	page := packed(20, 3, lzwCompressed, lzwExample, map[uint16]any{tagTileWidth: uint32(16), tagTileHeight: uint32(32)})
	page.blocks = [][]byte{lzwExample, lzwExample}
	is(t, "the levels in tiles", only(t, plain.file(page)).Levels,
		[]Level{{Width: 20, Height: 3, BlockWidth: 16, BlockHeight: 32, BlockBytes: 16 * 32, IsPacked: true}})
}

func TestASingleSampleLiesNeitherBesideOthersNorApart(t *testing.T) {
	for _, planar := range []uint16{0, 2, 256} {
		picture := only(t, plain.file(grey(1, 7).with(map[uint16]any{tagPlanar: planar})))
		is(t, "the sample", all(t, picture, 0), []byte{7})
	}
}

func TestSamplesOfAnUnknownFormatAreTakenAsTheyAre(t *testing.T) {
	picture := only(t, plain.file(grey(1, 200).with(map[uint16]any{tagFormat: uint16(4)})))
	is(t, "the kind of number", picture.Number, samples.Uint8)
	is(t, "the sample", all(t, picture, 0), []byte{200})
}

func TestSamplesOfIndicaLabsAreFloatingPointNumbers(t *testing.T) {
	page := grey(1, 0, 0, 0, 0x3f).with(map[uint16]any{tagBits: uint16(32), tagHeight: uint32(1)}) // 0.5
	for software, want := range map[string]samples.Number{
		indicaLabs + " v1.2.1": samples.Float32, "tifffile.py": samples.Uint32, indicaLabs[1:] + "s": samples.Uint32,
	} {
		first := page.with(map[uint16]any{tagSoftware: software})
		picture := only(t, plain.file(first, page))
		is(t, "the kind of samples by "+software, picture.Number, want)
		is(t, "the samples of the second page", all(t, picture, 0)[4:], []byte{0, 0, 0, 0x3f})
		whole := only(t, plain.file(first.with(map[uint16]any{tagFormat: uint16(1)})))
		is(t, "the kind of samples if the page says it", whole.Number, samples.Uint32)
	}
	single := only(t, plain.file(grey(1, 7).with(map[uint16]any{tagSoftware: indicaLabs})))
	is(t, "the kind of single bytes", single.Number, samples.Uint8)
}

func TestWhatAUserShouldKnowIsNoted(t *testing.T) {
	four := pixel(rgb, 1, 2, 3, 4)
	for note, page := range map[string]sheet{
		"channel:alpha-ignored": four,
		"orientation:ignored":   grey(1, 7).with(map[uint16]any{tagOrientation: uint16(3)}),
	} {
		is(t, "the notes", only(t, plain.file(page)).Notes, []string{note})
	}
	picture := only(t, plain.file(four))
	is(t, "the samples without the fourth", all(t, picture, 0), []byte{1, 2, 3})
	is(t, "whether they are red, green and blue", picture.IsColor, true)
	is(t, "whether 0 is white in it", picture.IsNegative, false)
	picture = only(t, plain.file(grey(1, 7).with(map[uint16]any{tagPhotometric: uint16(whiteIsZero)})))
	is(t, "whether 0 is white", picture.IsNegative, true)
	is(t, "the sample, which stays as it is", all(t, picture, 0), []byte{7})
}

func TestSamplesOfOtherCountsAreChannels(t *testing.T) {
	picture := only(t, plain.file(pixel(rgb, 1, 2, 3, 4, 5)))
	is(t, "the size", picture.Size, [5]int64{1, 5, 1, 1, 1})
	is(t, "the samples", all(t, picture, 0), []byte{1, 2, 3, 4, 5})
	is(t, "whether they are red, green and blue", picture.IsColor, false)
}

func TestTheLastSampleOfAPixelMayBeItsOpacity(t *testing.T) {
	const none = "channel:alpha-ignored"
	colours := []Channel{{Color: "#ff0000"}, {Color: "#00ff00"}, {Color: "#0000ff"}, {}}
	for name, test := range map[string]struct {
		photometric uint16
		samples     []byte
		extra       any
		want        []byte
		notes       []string
		channels    []Channel
	}{
		"colours and opacity":           {rgb, []byte{1, 2, 3, 4}, uint16(2), []byte{1, 2, 3}, []string{none}, nil},
		"colours that are multiplied":   {rgb, []byte{1, 2, 3, 4}, uint16(1), []byte{1, 2, 3}, []string{none}, nil},
		"colours and something":         {rgb, []byte{1, 2, 3, 4}, nil, []byte{1, 2, 3}, []string{none}, nil},
		"colours and infrared":          {rgb, []byte{1, 2, 3, 4}, uint16(0), []byte{1, 2, 3, 4}, nil, colours},
		"infrared and opacity":          {rgb, []byte{1, 2, 3, 4, 5}, []uint16{0, 2}, []byte{1, 2, 3, 4}, []string{none}, colours},
		"opacity in the middle":         {rgb, []byte{1, 2, 3, 4, 5}, []uint16{2, 0}, []byte{1, 2, 3, 4, 5}, nil, append(colours, Channel{})},
		"grey and opacity":              {blackIsZero, []byte{1, 2}, uint16(2), []byte{1}, []string{none}, nil},
		"grey and something":            {blackIsZero, []byte{1, 2}, nil, []byte{1, 2}, nil, nil},
		"grey and another channel":      {blackIsZero, []byte{1, 2}, uint16(0), []byte{1, 2}, nil, nil},
		"channels that are all opacity": {blackIsZero, []byte{1, 2, 3}, []uint16{2, 2}, []byte{1, 2, 3}, nil, nil},
		"fewer words than samples":      {blackIsZero, []byte{1, 2, 3}, uint16(2), []byte{1, 2, 3}, nil, nil},
		"a single sample":               {blackIsZero, []byte{1}, uint16(2), []byte{1}, nil, nil},
	} {
		page := pixel(test.photometric, test.samples...).with(map[uint16]any{tagExtraSamples: test.extra})
		apart := page.with(map[uint16]any{tagPlanar: uint16(2)})
		apart.blocks = nil
		for i := range test.samples {
			apart.blocks = append(apart.blocks, test.samples[i:i+1])
		}
		for form, page := range map[string]sheet{"side by side": page, "apart": apart} {
			picture := only(t, plain.file(page))
			is(t, name+", "+form+": the samples", all(t, picture, 0), test.want)
			is(t, name+", "+form+": the notes", picture.Notes, test.notes)
			is(t, name+", "+form+": the channels", picture.Channels, test.channels)
			is(t, name+", "+form+": whether it is a picture in colours", picture.IsColor, len(test.want) == 3 && test.photometric == rgb)
		}
	}
}

func TestTheOpacityTakesItsNameAlong(t *testing.T) {
	text := ome(`SizeX="1" SizeY="1" SizeZ="1" SizeC="2" SizeT="1" DimensionOrder="XYCZT" Type="uint8"`,
		`<Channel Name="DAPI"/><Channel Name="Alpha"/><TiffData/>`)
	page := pixel(blackIsZero, 1, 2).with(map[uint16]any{tagExtraSamples: uint16(2)})
	is(t, "the channels", only(t, plain.file(page.described(text))).Channels, []Channel{{Name: "DAPI"}})
}

func TestSomeRefusalsSayMore(t *testing.T) {
	for name, test := range map[string]struct {
		tags          map[uint16]any
		number, block bool
	}{
		"complex numbers": {map[uint16]any{tagBits: uint16(64), tagFormat: uint16(6)}, true, false},
		"floats of 24":    {map[uint16]any{tagBits: uint16(24), tagFormat: uint16(3)}, true, false},
		"colours in 16":   {map[uint16]any{tagSamples: uint16(3), tagBits: []uint16{5, 6, 5}}, true, false},
		"a large strip": {map[uint16]any{
			tagWidth: uint32(1 << 15), tagHeight: uint32(1<<14 + 1), tagCompression: uint16(lzwCompressed),
		}, false, true},
		"a compression": {map[uint16]any{tagCompression: uint16(6)}, false, false},
	} {
		file := plain.file(flat(4, 4, 1).with(test.tags))
		_, err := Open(context.Background(), bytes.NewReader(file), int64(len(file)))
		is(t, name+": whether it is refused", errors.Is(err, ErrUnsupported), true)
		is(t, name+": whether it is because of the numbers", errors.Is(err, ErrNumbers), test.number)
		is(t, name+": whether it is because of the strips", errors.Is(err, ErrBlocks), test.block)
	}
}
