package tiffmeta

import (
	"errors"
	"image"
	"io"

	"golang.org/x/image/tiff"
)

// maxConfigBytes leaves room for two million strips or tiles, whose places and lengths take eight bytes each. The
// largest whole slides have a few hundred thousand.
const maxConfigBytes = 16 << 20

// DecodeConfig reads the size and the color model of the first picture in a TIFF file. The directory is often at the
// end of the file. This looks there, while image.DecodeConfig first reads all that comes before it into memory.
func DecodeConfig(file io.ReaderAt) (image.Config, error) {
	return tiff.DecodeConfig(&configReader{file: file, left: maxConfigBytes})
}

// configReader ends a read of the directory and its lists that takes too much.
type configReader struct {
	file io.ReaderAt
	left int
}

func (reader *configReader) ReadAt(into []byte, offset int64) (int, error) {
	if reader.left -= len(into); reader.left < 0 {
		return 0, errors.New("the directory of the TIFF file is too long")
	}
	return reader.file.ReadAt(into, offset)
}

// Read is what the decoder asks for. Because there is ReadAt, it does not use it.
func (reader *configReader) Read([]byte) (int, error) { return 0, errors.ErrUnsupported }
