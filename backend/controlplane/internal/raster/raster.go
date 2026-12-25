// Package raster reads the samples of PNG and JPEG pictures.
//
// The decoders are those of the standard library. This package looks at the header first, does
// what the decoders leave out, and turns their pictures into planes of plain numbers.
//
// The decoders take memory for the whole picture as soon as its samples begin, and only then
// find out whether they are all there. So Open refuses a header that claims more than a file of
// that size can hold. The samples of a PNG file have at most 1032 times its size, and a JPEG
// file has at most 512 pixels for each byte.
//
// A PNG file has checksums, so no change of its samples goes unnoticed. A JPEG file has none. If
// some of its samples were changed, it is often shown with the wrong ones.
package raster

import (
	"bytes"
	"context"
	"io"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// Picture is what the header says.
type Picture struct {
	// Width and Height are those of the picture as it is seen. A phone that was held upright
	// stores its photos lying on their side, and says so in the Exif data.
	Width, Height int64
	// IsPlain means that every program makes the same samples of it. Some do not turn a photo that
	// lies on its side, and they have their own ways with palettes, with numbers of fewer than 8
	// bits and with pixels that are not opaque.
	IsPlain bool
	// Channels is 1 for grey, and 3 for red, green and blue.
	Channels int64
	// Number is Uint8 or Uint16.
	Number samples.Number
	// Notes say what was done to the samples. That is known only when they are decoded, so
	// Decode sets them, and until then there are none. The only one is "alpha:over-white":
	// some pixels are not opaque, and the picture was laid over white.
	Notes []string

	decoder decoder
	work    int64
}

// decoder is a PNG or a JPEG file whose header is known.
type decoder interface {
	// decode returns the samples in the order channel, row, column. transparent reports whether
	// some pixels were not opaque, so that the picture was laid over white.
	decode(ctx context.Context) (planes []byte, transparent bool, err error)
}

// Open reads the header. It decodes nothing. Decode reads the source again, so it has to stay
// open for that long.
func Open(source io.ReaderAt, size int64) (*Picture, error) {
	content := io.NewSectionReader(source, 0, size)
	start := make([]byte, len(pngSignature))
	in := newInput(context.Background(), content)
	if _, err := io.ReadFull(in, start); err != nil {
		return nil, in.explain(err)
	}
	switch {
	case string(start) == pngSignature:
		return openPNG(content)
	case bytes.HasPrefix(start, []byte(jpegSignature)):
		return openJPEG(content)
	default:
		return nil, unsupported("neither PNG nor JPEG")
	}
}

// Bytes is the size of all decoded samples.
func (picture *Picture) Bytes() int64 {
	return picture.Width * picture.Height * picture.Channels * picture.Number.Bytes()
}

// Work is about the most memory that Decode takes, with what it returns. That is one to four times
// Bytes, and up to nine times for a few kinds of files: progressive JPEG, interlaced PNG, and PNG
// with grey that is not opaque.
func (picture *Picture) Work() int64 {
	return picture.work
}

// Decode returns all samples in the order channel, row, column, little-endian, and sets Notes. If
// there are any, the capacity of the slice has room for their text. It ends early if the context
// does. A Picture must not be decoded twice at the same time.
func (picture *Picture) Decode(ctx context.Context) ([]byte, error) {
	planes, transparent, err := picture.decoder.decode(ctx)
	if err != nil {
		return nil, err
	}
	if int64(len(planes)) != picture.Bytes() {
		return nil, damaged("it was changed after its header was read")
	}
	if transparent {
		picture.Notes = []string{"alpha:over-white"}
	}
	return planes, nil
}
