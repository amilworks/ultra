package raster

import (
	"context"
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"io"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

const jpegSignature = "\xff\xd8\xff"

// jpegRatio is the most pixels that one byte can stand for: every block of 8 x 8 pixels takes
// at least one bit.
const jpegRatio = 512

// jpegFile is a JPEG file whose header is known.
type jpegFile struct {
	content     *io.SectionReader
	orientation int
}

func openJPEG(content *io.SectionReader) (*Picture, error) {
	in := newInput(context.Background(), content)
	facts, err := readSegments(in)
	if err := in.explain(err); err != nil {
		return nil, err
	}
	in = newInput(context.Background(), content)
	config, err := jpeg.DecodeConfig(in)
	if err != nil {
		return nil, in.explain(err)
	}
	width, height := int64(config.Width), int64(config.Height)
	switch {
	case config.ColorModel == color.CMYKModel:
		return nil, unsupported("CMYK")
	case height == 0:
		return nil, unsupported("a height that follows after the samples")
	case width == 0 || width*height/jpegRatio > content.Size():
		return nil, damaged("the header claims a size that the file cannot have")
	}
	if facts.orientation >= sideways {
		width, height = height, width
	}
	picture := &Picture{
		Width:    width,
		Height:   height,
		IsPlain:  facts.orientation == upright,
		Channels: 3,
		Number:   samples.Uint8,
		decoder:  &jpegFile{content: content, orientation: facts.orientation},
	}
	if config.ColorModel == color.GrayModel {
		picture.Channels = 1
	}
	decoded := width * height * facts.blocks[1] / facts.blocks[0]
	picture.work = decoded
	if facts.isProgressive {
		picture.work += 4 * decoded // The coefficients have 32 bits and wait for the last scan.
	}
	if config.ColorModel == color.RGBAModel {
		picture.work += 4 * width * height // The decoder adds an alpha to colours that were not converted.
	}
	switch {
	case picture.Channels > 1:
		// Colours get planes of their own. These are turned in what the decoder does not need any more.
		picture.work += picture.Bytes()
	case facts.orientation != upright:
		picture.work += width * height
	}
	return picture, nil
}

func (file *jpegFile) decode(ctx context.Context) (planes []byte, transparent bool, err error) {
	in := newInput(ctx, file.content)
	if err := in.explain(CheckScans(in)); err != nil {
		return nil, false, err
	}
	in = newInput(ctx, file.content)
	picture, err := jpeg.Decode(in)
	if err != nil {
		return nil, false, in.explain(err)
	}
	size := picture.Bounds().Size()
	var spare []byte
	switch picture := picture.(type) {
	case *image.Gray:
		planes = fromGray(picture)
	case *image.YCbCr:
		planes, spare = fromYCbCr(picture), picture.Y
	case *image.RGBA:
		planes, _ = fromRGBA(picture.Pix, 3)
		spare = picture.Pix
	default:
		return nil, false, unsupported(fmt.Sprintf("a decoded picture of type %T", picture))
	}
	turn(planes, spare, size.X, size.Y, 1, file.orientation)
	return planes, false, nil
}
