package tiff

import (
	"fmt"
	"math"
	"slices"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

const (
	// maxPerPixel is far more than anybody looks at.
	maxPerPixel = 4096
	// maxBlockBytes is the most that a strip or tile may have when it is unpacked, because that
	// can only be done with all of it at once.
	maxBlockBytes = 512 << 20
)

// What the samples of a pixel mean, by the number in the standard. The standard calls it the
// photometric interpretation.
const (
	whiteIsZero = 0
	blackIsZero = 1
	rgb         = 2
	palette     = 3
	mask        = 4
	yCbCr       = 6
)

// layout is what pages of one kind have in common: how their samples are stored.
type layout struct {
	width, height           int64
	blockWidth, blockHeight int64 // of a strip or tile
	isTiled                 bool
	bits                    int64 // of a stored sample
	perPixel                int64 // stored samples
	isPlanar                bool  // each sample of a pixel has strips or tiles of its own
	compression             int64
	predictor               int64
	photometric             int64
	isTurned                bool // the first row is not the top, or the first column not the left
	isMask                  bool // it says which pixels of another page are to be shown

	number   samples.Number // of the samples that are handed out
	channels int64          // that are handed out

	// trouble says why the samples cannot be read. It is empty if they can.
	trouble trouble
	// isChecked means that checkFirst has looked at a page of this kind.
	isChecked bool
}

type trouble struct {
	kind error // ErrDamaged or ErrUnsupported
	what string
}

func (trouble trouble) err() error {
	if trouble.kind == nil {
		return nil
	}
	return fmt.Errorf("%w: %s", trouble.kind, trouble.what)
}

// shape is what the pages of a picture have in common.
type shape struct {
	width, height int64
	kind          kind
}

// kind is what a picture and its coarser levels have in common.
type kind struct {
	number     samples.Number
	channels   int64
	isColor    bool
	isNegative bool
}

func (layout *layout) shape() shape {
	return shape{layout.width, layout.height, kind{
		number:     layout.number,
		channels:   layout.channels,
		isColor:    layout.isColor(),
		isNegative: layout.photometric == whiteIsZero,
	}}
}

func (layout *layout) isColor() bool {
	return layout.channels == 3 && layout.photometric >= rgb
}

func (layout *layout) isPacked() bool { return layout.compression != uncompressed }

// area is how many pixels a page has. If it cannot be read, its sizes may be anything.
func (layout *layout) area() float64 {
	return float64(max(layout.width, 0)) * float64(max(layout.height, 0))
}

// notes says what a user should know about the samples.
func (layout *layout) notes() []string {
	var notes []string
	if layout.perPixel > layout.channels {
		notes = append(notes, NoteAlpha)
	}
	if layout.isTurned {
		notes = append(notes, NoteTurned)
	}
	return notes
}

// storedTogether is how many samples of a pixel lie side by side in a strip or tile.
func (layout *layout) storedTogether() int64 {
	if layout.isPlanar {
		return 1
	}
	return layout.perPixel
}

// readyTogether is the same after a strip or tile has been made ready. A palette makes three
// numbers of one.
func (layout *layout) readyTogether() int64 {
	if layout.photometric == palette {
		return 3
	}
	return layout.storedTogether()
}

// storedRow is how many bytes a row of a strip or tile has when it is unpacked.
func (layout *layout) storedRow() int64 {
	return ceil(layout.blockWidth*layout.storedTogether()*layout.bits, 8)
}

// readyBytes is how many bytes a number of unpacked bytes become when they are made ready.
func (layout *layout) readyBytes(unpacked int64) int64 {
	samples := unpacked * 8 / layout.bits
	if layout.photometric == palette {
		samples *= 3
	}
	return samples * layout.number.Bytes()
}

// shared returns the layout itself, or the same one of an earlier page.
func (parser *parser) shared(own layout) *layout {
	earlier, ok := parser.layouts[own]
	if !ok {
		first := own // a copy, so that only new ones take memory
		earlier = &first
		parser.layouts[own] = earlier
	}
	return earlier
}

// numberKinds are the samples that are read, by their bits and their format, which is 1 for whole
// numbers without a sign, 2 for those with one, and 3 for floating point numbers. Of these, the ones
// with 16 bits are handed out with 32, which hold each of them exactly.
var numberKinds = map[[2]int64]samples.Number{
	{1, 1}: samples.Uint8,
	{8, 1}: samples.Uint8, {8, 2}: samples.Int8,
	{16, 1}: samples.Uint16, {16, 2}: samples.Int16, {16, 3}: samples.Float32,
	{32, 1}: samples.Uint32, {32, 2}: samples.Int32, {32, 3}: samples.Float32,
	{64, 1}: samples.Uint64, {64, 2}: samples.Int64, {64, 3}: samples.Float64,
}

func (parser *parser) layout(directory directory) (layout, error) {
	tags := &tagReader{parser: parser, directory: directory}
	layout := layout{
		width:       tags.number(tagWidth, 0),
		height:      tags.number(tagHeight, 0),
		perPixel:    tags.number(tagSamples, 1),
		compression: tags.number(tagCompression, uncompressed),
		predictor:   tags.number(tagPredictor, 1),
		photometric: tags.number(tagPhotometric, blackIsZero),
		isTurned:    tags.number(tagOrientation, 1) != 1,
	}
	if parser.file.isLSM {
		layout.photometric = blackIsZero
	}
	layout.isMask = !parser.file.hasNoMasks &&
		(layout.photometric == mask || tags.number(tagSubfileType, 0)&4 != 0)
	layout.isPlanar = layout.perPixel > 1 && tags.number(tagPlanar, 1) == 2
	layout.blockWidth = tags.number(tagTileWidth, layout.width)
	if _, layout.isTiled = directory.find(tagTileWidth); layout.isTiled {
		layout.blockHeight = tags.number(tagTileHeight, 0)
	} else if layout.blockHeight = tags.number(tagRowsPerStrip, 0); layout.blockHeight <= 0 {
		layout.blockHeight = layout.height
	} else {
		layout.blockHeight = min(layout.blockHeight, layout.height)
	}
	// The kind of samples is found out first. A page that is broken in another way still
	// belongs to its picture, and only reading it fails.
	for _, check := range [...]func(*tagReader) trouble{
		layout.checkSizes, layout.checkSamples, layout.checkColors, layout.checkPacking, layout.checkTables,
	} {
		if layout.trouble = check(tags); layout.trouble.kind != nil {
			break
		}
	}
	return layout, tags.err
}

// checkSizes looks for sizes that cannot be right.
func (layout *layout) checkSizes(tags *tagReader) trouble {
	for _, tag := range [...]uint16{tagWidth, tagHeight} {
		if size, _ := tags.directory.find(tag); size.count > 1 {
			return trouble{ErrDamaged, "a page has several sizes"}
		}
	}
	if layout.width < 1 || layout.height < 1 || layout.blockWidth < 1 || layout.blockHeight < 1 ||
		layout.perPixel < 1 {
		return trouble{ErrDamaged, "a page has no size"}
	}
	if layout.perPixel > maxPerPixel {
		return trouble{ErrUnsupported, "more than 4096 samples per pixel"}
	}
	// Eight bytes is the most that a sample has. With this no product of the sizes overflows.
	_, fits := product(layout.width, layout.height, layout.perPixel, 8*8)
	_, blockFits := product(layout.blockWidth, layout.blockHeight, layout.perPixel, 8*8)
	if !fits || !blockFits {
		return trouble{ErrUnsupported, "size"}
	}
	return trouble{}
}

// checkTables looks whether a page says where all its strips or tiles are.
func (layout *layout) checkTables(tags *tagReader) trouble {
	blocks := ceil(layout.width, layout.blockWidth) * ceil(layout.height, layout.blockHeight)
	if layout.isPlanar {
		blocks *= layout.perPixel
	}
	offsets, lengths := tags.blocks()
	if offsets.count < blocks {
		return trouble{ErrDamaged, "a page has too few strips or tiles"}
	}
	if lengths.count < blocks && (lengths.count > 0 || layout.isPacked()) {
		return trouble{ErrDamaged, "a page does not say how long its strips or tiles are"}
	}
	return trouble{}
}

// checkSamples finds out which samples a page has, and whether they can be read.
func (layout *layout) checkSamples(tags *tagReader) trouble {
	file := tags.parser.file
	bits, haveSameBits := tags.same(tagBits, 1, layout.perPixel)
	if !haveSameBits && file.isLSM {
		bits, haveSameBits = tags.misplacedBits()
	}
	usual := int64(1)
	if bits == 32 && (file.hidesFloats || file.isLSM) {
		usual = 3
	}
	format, haveSameFormat := tags.same(tagFormat, usual, layout.perPixel)
	if !haveSameBits || !haveSameFormat {
		return trouble{ErrNumbers, "of different kinds"}
	}
	if format == 4 { // nobody knows what they are
		format = 1
	}
	layout.bits, layout.number = bits, numberKinds[[2]int64{bits, format}]
	if layout.number == 0 {
		return trouble{ErrNumbers, fmt.Sprintf("of %d bits in format %d", bits, format)}
	}
	if planar := tags.number(tagPlanar, 1); layout.perPixel > 1 && planar != 1 && planar != 2 {
		return trouble{ErrUnsupported, fmt.Sprintf("planar configuration %d", planar)}
	}
	if tags.number(tagDepth, 1) > 1 {
		return trouble{ErrUnsupported, "pages with depth"}
	}
	// These microscopes put what the planes are, and where, into tags of their own.
	if _, ok := tags.directory.find(tagMetaMorph); ok {
		return trouble{ErrUnsupported, "MetaMorph stack"}
	}
	if _, ok := tags.directory.find(tagLSM); ok && !file.isLSM {
		return trouble{ErrUnsupported, "LSM file"}
	}
	if tags.number(tagFillOrder, 1) != 1 {
		return trouble{ErrUnsupported, "bits in reverse order"}
	}
	return trouble{}
}

// checkColors finds out what the samples of a pixel become.
func (layout *layout) checkColors(tags *tagReader) trouble {
	layout.channels = layout.perPixel
	switch layout.photometric {
	case whiteIsZero, blackIsZero, rgb:
		if layout.hasOpacity(tags) {
			layout.channels--
		}
	case palette:
		if layout.perPixel != 1 || (layout.number != samples.Uint8 && layout.number != samples.Uint16) {
			return trouble{ErrUnsupported, "kind of palette"}
		}
		layout.number, layout.channels = samples.Uint8, 3
		if colors, _ := tags.directory.find(tagColorMap); colors.count < 3<<layout.bits {
			return trouble{ErrDamaged, "a palette is too short"}
		}
	case yCbCr:
		if layout.perPixel != 3 || layout.isPlanar || layout.bits != 8 || layout.number != samples.Uint8 {
			return trouble{ErrUnsupported, "kind of YCbCr"}
		}
	default:
		return trouble{ErrUnsupported, fmt.Sprintf("photometric interpretation %d", layout.photometric)}
	}
	return trouble{}
}

// hasOpacity reports whether the last sample of a pixel is its opacity, which nobody measured. A page
// can say what the samples are that a pixel has beyond the usual ones.
func (layout *layout) hasOpacity(tags *tagReader) bool {
	extra := layout.perPixel - 1
	if layout.photometric == rgb {
		extra = layout.perPixel - 3
	}
	if extra < 1 {
		return false
	}
	entry, ok := tags.directory.find(tagExtraSamples)
	if !ok {
		return layout.photometric == rgb && extra == 1 // All programs take it for that.
	}
	if tags.err != nil || entry.count < extra {
		return false
	}
	kinds, err := tags.parser.numbers(entry, 0, extra)
	if tags.err = err; err != nil {
		return false
	}
	isOpacity := func(kind int64) bool { return kind == 1 || kind == 2 }
	// A pixel has only one. If all of its samples are said to be that, they are something else.
	return isOpacity(kinds[extra-1]) && !slices.ContainsFunc(kinds[:extra-1], isOpacity)
}

// plainYCbCr is what the tags about YCbCr say if it is the same as in JPEG: how bright red, green
// and blue are, and which numbers stand for black and white.
var plainYCbCr = map[uint16][]float64{
	tagCoefficients: {0.299, 0.587, 0.114},
	tagReferences:   {0, 255, 128, 255, 128, 255},
}

// isPlainYCbCr reports whether every pixel has a colour of its own, which is stored in the usual
// way.
func (tags *tagReader) isPlainYCbCr() bool {
	// Without the tag four pixels share their colour.
	if across, isSame := tags.same(tagSubsampling, 2, 2); !isSame || across != 1 {
		return false
	}
	for tag, usual := range plainYCbCr {
		entry, ok := tags.directory.find(tag)
		if !ok {
			continue
		}
		if entry.kind != kindFraction || entry.count != int64(len(usual)) {
			return false
		}
		for i, number := range usual {
			fraction, err := tags.parser.fraction(entry, int64(i))
			if tags.err = err; err != nil || math.Abs(fraction-number) > 0.001 {
				return false
			}
		}
	}
	return true
}

// checkPacking looks whether the strips or tiles can be unpacked.
func (layout *layout) checkPacking(tags *tagReader) trouble {
	if tags.parser.file.isOnlyDescribed {
		return trouble{}
	}
	canUndo := layout.predictor == 1
	switch layout.compression {
	case uncompressed, packBitsCompressed:
		// Some programs would undo a predictor here, and others would not.
	case lzwCompressed, deflateCompressed, oldDeflateCompressed, zstdCompressed:
		canUndo = canUndo || (layout.predictor == 2 && layout.bits > 1) ||
			(layout.predictor == 3 && layout.number.IsFloat())
	case jpegCompressed:
		if layout.bits != 8 || layout.number != samples.Uint8 || layout.photometric == palette ||
			!slices.Contains([]int64{1, 3, 4}, layout.storedTogether()) {
			return trouble{ErrUnsupported, "kind of JPEG"}
		}
		canUndo = true // there is none, whatever the page says
	default:
		return trouble{ErrUnsupported, fmt.Sprintf("compression %d", layout.compression)}
	}
	if !canUndo {
		return trouble{ErrUnsupported, fmt.Sprintf("predictor %d", layout.predictor)}
	}
	// A JPEG stream knows by itself how its colours are stored.
	if layout.photometric == yCbCr && layout.compression != jpegCompressed && !tags.isPlainYCbCr() {
		return trouble{ErrUnsupported, "kind of YCbCr"}
	}
	if layout.isPacked() && layout.readyBytes(layout.storedRow()*layout.blockHeight) > maxBlockBytes {
		return trouble{ErrBlocks, "of more than 512 MiB"}
	}
	return trouble{}
}
