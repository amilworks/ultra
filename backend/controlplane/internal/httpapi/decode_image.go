package httpapi

import (
	"context"
	"errors"
	"image"
	"io"
	"math"
	"os"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
	xtiff "golang.org/x/image/tiff"
)

const (
	tiffTagCompression  = 259
	tiffTagPhotometric  = 262
	tiffTagRowsPerStrip = 278
	tiffTagTileWidth    = 322
	tiffTagTileHeight   = 323
)

// decodeImage decodes a picture that Go has a type for.
func decodeImage(ctx context.Context, file *os.File) (image.Image, error) {
	return decodeImagePage(ctx, file, 0)
}

// decodeImagePage decodes a page of a TIFF file. Other files have only one. The decoder of golang.org/x/image
// refuses the LZW of old programs and shears tiles that reach over the edge, so it is asked only for what our
// own reader refuses, such as faxes.
func decodeImagePage(ctx context.Context, file *os.File, page int) (image.Image, error) {
	if !isTIFFFile(file) {
		picture, _, err := image.Decode(file)
		return picture, err
	}
	info, err := file.Stat()
	if err != nil {
		return nil, err
	}
	picture, err := tiff.Image(ctx, file, info.Size(), page)
	if !errors.Is(err, tiff.ErrUnsupported) && !errors.Is(err, tiff.ErrDamaged) {
		return picture, err
	}
	if other, otherErr := decodeTIFFOfGo(file, info.Size(), page); otherErr == nil {
		return other, nil
	}
	return nil, err
}

// decodeTIFFOfGo decodes a page with the decoder of golang.org/x/image.
func decodeTIFFOfGo(file *os.File, size int64, page int) (image.Image, error) {
	source, err := tiffFromPage(file, size, page)
	if err != nil {
		return nil, err
	}
	config, err := xtiff.DecodeConfig(source)
	if err != nil {
		return nil, err
	}
	entries, _, err := readClassicTIFFIFD(file, source.order, source.firstIFDOffset)
	if entries == nil {
		return nil, err
	}
	// The decoder unpacks strips and tiles that are as large as the page says, even if the picture is smaller.
	tags := map[uint16]uint64{}
	for i, entry := range entries {
		number, isOne := exifUnsignedValue(nil, source.order, entry)
		if !isOne {
			number = math.MaxUint32 // It is a list, which lies elsewhere in the file. No size is one.
		}
		tags[entry.Tag] = uint64(number)
		if entry.Tag == tiffTagRowsPerStrip && uint64(number) > uint64(config.Height) {
			// If this tag has no value, a strip has the rows of the picture.
			source.numbers[int64(source.firstIFDOffset)+2+12*int64(i)+4] = 0
		}
	}
	if isTooLarge(config) || tags[tiffTagTileWidth]*tags[tiffTagTileHeight] > tiff.MaxImageArea {
		return nil, tiff.ErrArea
	}
	picture, err := xtiff.Decode(source)
	if err != nil {
		return nil, err
	}
	// The white runs of a fax stand for 0. The decoder shows them white even if the page says that 0 is black.
	isFax := tags[tiffTagCompression] == 3 || tags[tiffTagCompression] == 4
	if gray, ok := picture.(*image.Gray); ok && isFax && tags[tiffTagPhotometric] == 1 {
		for i := range gray.Pix {
			gray.Pix[i] ^= 0xff
		}
	}
	return picture, nil
}

func isTooLarge(config image.Config) bool {
	return uint64(config.Width)*uint64(config.Height) > tiff.MaxImageArea
}

// decodeImageConfig says how large a picture is and of which type its pixels are, without decoding it. Here the
// decoder of golang.org/x/image comes first, because both find the same sizes, and only it says that the colours
// of a palette have 16 bits.
func decodeImageConfig(ctx context.Context, file *os.File) (image.Config, error) {
	if !isTIFFFile(file) {
		config, _, err := image.DecodeConfig(file)
		return config, err
	}
	info, err := file.Stat()
	if err != nil {
		return image.Config{}, err
	}
	config, err := xtiff.DecodeConfig(io.NewSectionReader(file, 0, info.Size()))
	if err != nil {
		return tiff.ImageConfig(ctx, file, info.Size(), 0)
	}
	return config, nil
}

func isTIFFFile(file *os.File) bool {
	var start [4]byte
	_, err := file.ReadAt(start[:], 0)
	return err == nil && lensFormatByStart(start[:]) == lensFormatTIFF
}
