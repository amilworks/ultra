package tiff

import (
	"bytes"
	"errors"
	"image"
	"image/jpeg"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/chroma"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/raster"
)

// jpegPadding is how much larger than its strip or tile a JPEG picture may be. Some programs
// store whole squares of 16 x 16 samples.
const jpegPadding = 15

// openJPEG finds out what is in a strip or tile that is a JPEG stream. That stands at its beginning, so
// the end of it may be missing here. The page says what the three components of a colour picture are,
// as a stream need not know. Only if the stream has the marker of JFIF they are never red, green and
// blue, whatever the page says.
func (layout *layout) openJPEG(packed, tables []byte) (stream []byte, size image.Point, isYCbCr bool, err error) {
	stream, header, err := wholeJPEG(packed, tables)
	if err != nil {
		return nil, size, false, err
	}
	config, err := jpeg.DecodeConfig(bytes.NewReader(stream))
	if err != nil {
		return nil, size, false, jpegError(err)
	}
	together := layout.storedTogether()
	if int64(len(header.frame)/3) != together {
		return nil, size, false, damaged("a strip or tile has other components than the page says")
	}
	isYCbCr = layout.photometric == yCbCr || (layout.photometric == rgb && together == 3 && header.isJFIF)
	if !isYCbCr && !header.isFullColor() {
		return nil, size, false, unsupported("JPEG with coarser components")
	}
	if err := raster.CheckScans(bytes.NewReader(stream)); err != nil {
		return nil, size, false, jpegError(err)
	}
	return stream, image.Pt(config.Width, config.Height), isYCbCr, nil
}

// unpackJPEG makes the samples of a strip or tile ready that is a JPEG stream.
func (layout *layout) unpackJPEG(packed, tables []byte, part area) ([]byte, error) {
	together := layout.storedTogether()
	stream, stored, isYCbCr, err := layout.openJPEG(packed, tables)
	if err != nil {
		return nil, err
	}
	width, height := int64(stored.X), int64(stored.Y)
	inPage := part.common(area{0, 0, layout.width, layout.height})
	// Some programs store a last strip with as many rows as the others have.
	if width < inPage.width || height < inPage.height ||
		width > part.width+jpegPadding || height > layout.blockHeight+jpegPadding ||
		width*height/mostOfOne[jpegCompressed] > int64(len(packed)) {
		return nil, damaged("a strip or tile has another size than the page says")
	}
	decoded, err := jpeg.Decode(bytes.NewReader(stream))
	if err != nil {
		return nil, jpegError(err)
	}
	components := components(decoded)
	samples := make([]byte, part.width*part.height*together)
	for y := range min(part.height, height) {
		row := samples[y*part.width*together:]
		for c, component := range components {
			from := component.samples[y*component.row:]
			for x := range min(part.width, width) {
				row[x*together+int64(c)] = from[x*component.pixel]
			}
		}
	}
	if isYCbCr {
		convertToRGB(samples)
	}
	return samples, nil
}

// component is one of the numbers that every pixel of a decoded picture has.
type component struct {
	samples    []byte
	row, pixel int64 // bytes from a row to the next one, and from a pixel to the next one
}

// components returns the components as they are in the stream.
func components(decoded image.Image) []component {
	var samples []byte
	var row, count int64
	switch decoded := decoded.(type) {
	case *image.Gray:
		return []component{{decoded.Pix, int64(decoded.Stride), 1}}
	case *image.YCbCr:
		width, height := decoded.Rect.Dx(), decoded.Rect.Dy()
		blue, red := chroma.Components(decoded)
		colours := make([]byte, 2*width*height)
		blues, reds := colours[:width*height], colours[width*height:]
		for y := range height {
			blue.Row(y, blues[y*width:][:width])
			red.Row(y, reds[y*width:][:width])
		}
		return []component{{decoded.Y, int64(decoded.YStride), 1}, {blues, int64(width), 1}, {reds, int64(width), 1}}
	case *image.RGBA:
		samples, row, count = decoded.Pix, int64(decoded.Stride), 3
	case *image.CMYK:
		samples, row, count = decoded.Pix, int64(decoded.Stride), 4
		for i := range samples {
			samples[i] = ^samples[i] // Go takes them for inks, which are stored the other way round
		}
	}
	parts := make([]component, count)
	for i := range parts {
		parts[i] = component{samples[i:], row, 4}
	}
	return parts
}

func jpegError(err error) error {
	var other jpeg.UnsupportedError
	if errors.As(err, &other) || errors.Is(err, raster.ErrUnsupported) {
		return unsupported("kind of JPEG")
	}
	return damaged("a strip or tile cannot be unpacked")
}
