package raster

import (
	"context"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"image"
	"image/color"
	"image/png"
	"io"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

const pngSignature = "\x89PNG\r\n\x1a\n"

// The colour types of PNG.
const (
	pngGrey      = 0
	pngColour    = 2
	pngPalette   = 3
	pngGreyAlpha = 4
	pngAlpha     = 6
)

// pngSamples has the number of samples that a pixel takes in the file.
var pngSamples = map[uint8]uint64{
	pngGrey: 1, pngColour: 3, pngPalette: 1, pngGreyAlpha: 2, pngAlpha: 4,
}

// deflateRatio is the most bytes that one byte of compressed data can stand for.
const deflateRatio = 1032

// pngFile is a PNG file whose header is known.
type pngFile struct {
	content *io.SectionReader
	// depth has the bits of a sample, or those of the number of a colour in the palette.
	depth, colourType uint8
	channels          int
	palette           *palette
	orientation       int
}

func openPNG(content *io.SectionReader) (*Picture, error) {
	// Behind the signature: the length and the name of the header, the width, the height, the
	// depth, the colour type, three more bytes, and a checksum.
	start := make([]byte, 33)
	in := newInput(context.Background(), content)
	if _, err := io.ReadFull(in, start); err != nil {
		return nil, in.explain(err)
	}
	if string(start[8:16]) != "\x00\x00\x00\x0dIHDR" ||
		binary.BigEndian.Uint32(start[29:]) != crc32.ChecksumIEEE(start[12:29]) {
		return nil, damaged("the header is not valid")
	}
	file := &pngFile{content: content, depth: start[24], colourType: start[25], channels: 1}
	pixels := uint64(binary.BigEndian.Uint32(start[16:])) * uint64(binary.BigEndian.Uint32(start[20:]))
	bits := pngSamples[file.colourType] * uint64(file.depth)
	// Dividing first keeps the largest numbers that a header can hold from overflowing.
	if pixels/(8*deflateRatio)*bits > uint64(content.Size()) {
		return nil, damaged("the header claims more samples than the file can hold")
	}

	in = newInput(context.Background(), content)
	var err error
	if file.orientation, err = readPNGOrientation(in); err != nil {
		return nil, in.explain(err)
	}
	in = newInput(context.Background(), content)
	chunks := newChunkFilter(in, file.colourType)
	config, err := png.DecodeConfig(chunks)
	if err != nil {
		return nil, in.explain(err)
	}
	isOpaque, decoded := false, int64(4) // samples for each pixel, see below
	switch file.colourType {
	case pngGrey, pngColour:
		// The chunk that makes one grey or one colour transparent stands before the samples.
		if err := chunks.next(); err != nil {
			return nil, in.explain(err)
		}
		isOpaque = chunks.name != "tRNS"
		if file.colourType == pngColour {
			file.channels = 3
		} else if isOpaque {
			decoded = 1
		}
	case pngAlpha:
		file.channels = 3
	case pngPalette:
		decoded = 1
		file.palette = newPalette(config.ColorModel.(color.Palette))
		if !file.palette.isGrey() {
			file.channels = 3
		}
	}
	width, height := int64(config.Width), int64(config.Height)
	if file.orientation >= sideways {
		width, height = height, width
	}
	picture := &Picture{
		Width:    width,
		Height:   height,
		IsPlain:  isOpaque && file.depth >= 8 && file.orientation == upright,
		Channels: int64(file.channels),
		Number:   samples.Uint8,
		decoder:  file,
	}
	if file.depth == 16 {
		picture.Number = samples.Uint16
	}
	// The decoder has one sample for a pixel, or four of which not all count. Then the planes are
	// made of them, and so are those of most palettes. Of an interlaced picture it has every pass as
	// a picture of its own as well.
	picture.work = picture.Width * picture.Height * decoded * picture.Number.Bytes()
	if isInterlaced := start[28] != 0; isInterlaced {
		picture.work *= 2
	}
	if decoded > 1 || file.palette != nil && !file.palette.fitsInPlace() {
		picture.work += picture.Bytes()
	}
	if file.orientation != upright {
		picture.work += width * height * picture.Number.Bytes()
	}
	return picture, nil
}

func (file *pngFile) decode(ctx context.Context) (planes []byte, transparent bool, err error) {
	in := newInput(ctx, file.content)
	picture, err := png.Decode(newChunkFilter(in, file.colourType))
	if err != nil {
		return nil, false, in.explain(err)
	}
	switch picture := picture.(type) {
	case *image.Gray:
		planes = picture.Pix
	case *image.Gray16:
		planes = picture.Pix
		swapBytes(planes)
	case *image.Paletted:
		if planes, transparent, err = file.palette.planes(picture.Pix, file.channels); err != nil {
			return nil, false, err
		}
	case *image.RGBA:
		planes, transparent = fromRGBA(picture.Pix, file.channels)
	case *image.NRGBA:
		planes, transparent = fromRGBA(picture.Pix, file.channels)
	case *image.RGBA64:
		planes, transparent = fromRGBA64(picture.Pix, file.channels)
	case *image.NRGBA64:
		planes, transparent = fromRGBA64(picture.Pix, file.channels)
	default:
		return nil, false, unsupported(fmt.Sprintf("a decoded picture of type %T", picture))
	}
	if file.depth < 8 && file.palette == nil {
		// The decoder repeats the bits of a small number until there are eight. The first ones
		// are the number itself.
		for i := range planes {
			planes[i] >>= 8 - file.depth
		}
	}
	size := picture.Bounds().Size()
	turn(planes, nil, size.X, size.Y, max(int(file.depth)/8, 1), file.orientation)
	return planes, transparent, nil
}
