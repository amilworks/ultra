package tiff

import (
	"context"
	"fmt"
	"image"
	"image/color"
	"io"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

const (
	// MaxImageArea is how many pixels a page may have to be decoded as a whole.
	MaxImageArea = 64 << 20
	// imageRows is how many of its rows are decoded at once, unless its strips or tiles have more.
	imageRows = 256
)

// What a sample beside red, green and blue is, as the tag has it: an opacity by which they have been multiplied,
// or one by which they have not.
const (
	multipliedOpacity = 1
	plainOpacity      = 2
)

// imageModels are the pictures that Go has for samples of a type: of one channel, of red, green and blue, and of
// these with an opacity by which they have not been multiplied.
var imageModels = map[samples.Number][3]color.Model{
	samples.Uint8:  {color.GrayModel, color.RGBAModel, color.NRGBAModel},
	samples.Uint16: {color.Gray16Model, color.RGBA64Model, color.NRGBA64Model},
}

// imagePage is a page for which Go has a picture.
type imagePage struct {
	parser   *parser
	page     *page
	config   image.Config
	channels int64 // of the page that are in the picture
}

// ImageConfig says what Image would return, without decoding it.
func ImageConfig(ctx context.Context, source io.ReaderAt, size int64, number int) (image.Config, error) {
	wanted, err := openImage(ctx, source, size, number)
	if err != nil {
		return image.Config{}, err
	}
	return wanted.config, nil
}

// Image decodes a page, counted from the first one of the file, as the decoders of Go do: black is 0, a bit
// becomes 0 or 255, the opacity of colours counts, and nothing is turned. ErrUnsupported means that Go has no
// picture for it, or that this package does not read it.
func Image(ctx context.Context, source io.ReaderAt, size int64, number int) (image.Image, error) {
	wanted, err := openImage(ctx, source, size, number)
	if err != nil {
		return nil, err
	}
	picture, pixels := newImage(wanted.config)
	if err := wanted.decode(ctx, pixels); err != nil {
		return nil, err
	}
	return picture, nil
}

// decode fills the pixels of a picture. It writes nothing before the samples are there, so that memory is only
// used for what a file really has.
func (wanted *imagePage) decode(ctx context.Context, pixels []byte) error {
	layout := wanted.page.layout
	rows := int64(imageRows)
	if layout.isPacked() {
		// The parts end where strips or tiles do, so that none of these is unpacked twice.
		block := layout.blockHeight * layout.keptTogether()
		rows = max(rows-rows%block, block)
	}
	bytes := layout.number.Bytes()
	row := int64(len(pixels)) / layout.height
	pixel := row / layout.width
	planes := make([]byte, min(rows, layout.height)*layout.width*wanted.channels*bytes)
	reader := reader{parser: wanted.parser, blocks: once{}}
	level := levelPages{shape: layout.shape(), pages: []*page{wanted.page}}
	for top := int64(0); top < layout.height; top += rows {
		part := area{y: top, width: layout.width, height: min(rows, layout.height-top)}
		plane := part.width * part.height * bytes
		err := reader.plane(ctx, &level, 0, &target{
			area: part, samples: planes, bytes: bytes, row: part.width * bytes, plane: plane, channels: wanted.channels,
		})
		if err != nil {
			return err
		}
		painted := pixels[top*row : (top+part.height)*row]
		if wanted.channels == 3 {
			for i := range painted {
				painted[i] = 0xff // so that nothing shines through
			}
		}
		for c := range wanted.channels {
			layout.paint(painted[c*bytes:], planes[c*plane:(c+1)*plane], pixel)
		}
	}
	return nil
}

// openImage finds a page and looks whether Go has a picture for it.
func openImage(ctx context.Context, source io.ReaderAt, size int64, number int) (*imagePage, error) {
	parser := newParser(ctx, &File{size: size}, source)
	at, err := parser.header()
	if err != nil {
		return nil, err
	}
	if number < 0 || number > maxPages {
		return nil, damaged("it has no such page")
	}
	// Of those before the page only the place of the next one counts. If they run in a circle, the sum ends it.
	for together := int64(0); number > 0 && at != 0; number-- {
		directory, err := parser.directory(at)
		if err != nil {
			return nil, err
		}
		if together += directory.bytes; together > size {
			return nil, damaged("its pages overlap")
		}
		at = directory.next
	}
	if at == 0 {
		return nil, damaged("it has no such page")
	}
	page, directory, err := parser.page(at)
	if err != nil {
		return nil, err
	}
	layout := page.layout
	if layout.area() > MaxImageArea {
		return nil, ErrArea
	}
	if err := parser.checkFirst(&page); err != nil {
		return nil, err
	}
	if err := layout.trouble.err(); err != nil {
		return nil, err
	}
	// Some files say how many bits each sample of a pixel has, and not how many samples these are. Their colours
	// would become a wrong picture in gray.
	if bits, _ := directory.find(tagBits); bits.count > layout.perPixel {
		return nil, unsupported(fmt.Sprintf("the bits of %d samples, but only %d in a pixel", bits.count, layout.perPixel))
	}
	wanted := &imagePage{parser: parser, page: &page, channels: layout.channels}
	model := 0
	switch {
	case layout.photometric == rgb && layout.perPixel == 4:
		// Nothing is made of a fourth sample if the page does not say what it is.
		model, wanted.channels = 1, 3
		tags := tagReader{parser: parser, directory: directory}
		switch tags.number(tagExtraSamples, 0) {
		case multipliedOpacity:
			wanted.channels = 4
		case plainOpacity:
			model, wanted.channels = 2, 4
		}
		if tags.err != nil {
			return nil, tags.err
		}
	case layout.isColor():
		model = 1
	case layout.channels > 1:
		return nil, unsupported(fmt.Sprintf("%d channels in one picture", layout.channels))
	}
	models, ok := imageModels[layout.number]
	if !ok {
		return nil, unsupported(fmt.Sprintf("samples of the type %s in a picture", layout.number))
	}
	wanted.config = image.Config{ColorModel: models[model], Width: int(layout.width), Height: int(layout.height)}
	return wanted, nil
}

// newImage returns a picture and the bytes of its pixels.
func newImage(config image.Config) (image.Image, []byte) {
	bounds := image.Rect(0, 0, config.Width, config.Height)
	switch config.ColorModel {
	case color.GrayModel:
		picture := image.NewGray(bounds)
		return picture, picture.Pix
	case color.Gray16Model:
		picture := image.NewGray16(bounds)
		return picture, picture.Pix
	case color.RGBAModel:
		picture := image.NewRGBA(bounds)
		return picture, picture.Pix
	case color.RGBA64Model:
		picture := image.NewRGBA64(bounds)
		return picture, picture.Pix
	case color.NRGBAModel:
		picture := image.NewNRGBA(bounds)
		return picture, picture.Pix
	}
	picture := image.NewNRGBA64(bounds)
	return picture, picture.Pix
}

// paint puts the samples of a channel into pixels that lie a number of bytes apart. Go keeps the upper byte
// first.
func (layout *layout) paint(pixels, plane []byte, pixel int64) {
	white, turn := byte(1), byte(0)
	if layout.bits == 1 && layout.photometric != palette {
		white = 0xff
	}
	if layout.photometric == whiteIsZero {
		turn = 0xff
	}
	if layout.number == samples.Uint8 {
		for i, sample := range plane {
			pixels[int64(i)*pixel] = sample*white ^ turn
		}
		return
	}
	for i := int64(0); 2*i < int64(len(plane)); i++ {
		pixels[i*pixel], pixels[i*pixel+1] = plane[2*i+1]^turn, plane[2*i]^turn
	}
}

// once keeps nothing of what is unpacked, because every strip or tile is needed only once.
type once struct{}

func (once) Get(
	ctx context.Context, _ BlockKey, _ int64, decode func(context.Context) ([]byte, error),
) ([]byte, error) {
	return decode(ctx)
}
