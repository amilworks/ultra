package tiffmeta

import (
	"encoding/binary"
	"fmt"
	"io"
	"os"
)

type redirectedReader struct {
	base           io.ReaderAt
	reader         *io.SectionReader
	order          binary.ByteOrder
	firstIFDOffset uint32
}

func (reader *redirectedReader) Read(p []byte) (int, error) {
	return reader.reader.Read(p)
}

func (reader *redirectedReader) ReadAt(p []byte, off int64) (int, error) {
	n, err := reader.base.ReadAt(p, off)
	for index := 0; index < n; index++ {
		absolute := off + int64(index)
		if absolute < 4 || absolute >= 8 {
			continue
		}
		var encoded [4]byte
		reader.order.PutUint32(encoded[:], reader.firstIFDOffset)
		p[index] = encoded[int(absolute-4)]
	}
	return n, err
}

// OpenPage gives a TIFF decoder, which only reads the first page of a file, another one.
func OpenPage(file *os.File, page int) (io.Reader, error) {
	stat, err := file.Stat()
	if err != nil {
		return nil, err
	}
	order, firstOffset, err := readHeader(file)
	if err != nil {
		return nil, err
	}
	offsets, err := directoryOffsets(file, order, firstOffset, page+1)
	if err != nil {
		return nil, err
	}
	if page >= len(offsets) {
		return nil, fmt.Errorf("TIFF IFD %d is unavailable", page)
	}
	return &redirectedReader{
		base:           file,
		reader:         io.NewSectionReader(file, 0, stat.Size()),
		order:          order,
		firstIFDOffset: offsets[page],
	}, nil
}
