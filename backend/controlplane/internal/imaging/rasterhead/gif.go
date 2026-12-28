package rasterhead

import (
	"encoding/binary"
	"errors"
	"os"
)

func gifSize(file *os.File, size int64) (int, int, error) {
	if size < 14 {
		return 0, 0, errors.New("GIF header is truncated")
	}
	var header [13]byte
	if err := readAt(file, 0, header[:]); err != nil {
		return 0, 0, err
	}
	width := int(binary.LittleEndian.Uint16(header[6:8]))
	height := int(binary.LittleEndian.Uint16(header[8:10]))
	offset := int64(13)
	if header[10]&0x80 != 0 {
		offset += int64(3 * (1 << ((header[10] & 0x07) + 1)))
	}
	if offset >= size {
		return 0, 0, errors.New("GIF color table is truncated")
	}
	sawImage := false
	operations := 0
	for operations < maxChunks {
		operations++
		var introducer [1]byte
		if err := readAt(file, offset, introducer[:]); err != nil {
			return 0, 0, err
		}
		offset++
		switch introducer[0] {
		case 0x2c:
			var descriptor [9]byte
			if err := readAt(file, offset, descriptor[:]); err != nil {
				return 0, 0, err
			}
			offset += int64(len(descriptor))
			if descriptor[8]&0x80 != 0 {
				offset += int64(3 * (1 << ((descriptor[8] & 0x07) + 1)))
			}
			if offset >= size {
				return 0, 0, errors.New("GIF image descriptor is truncated")
			}
			offset++ // LZW minimum code size.
			var err error
			offset, operations, err = skipGIFSubBlocks(file, size, offset, operations)
			if err != nil {
				return 0, 0, err
			}
			sawImage = true
		case 0x21:
			if offset >= size {
				return 0, 0, errors.New("GIF extension is truncated")
			}
			offset++ // Extension label.
			var err error
			offset, operations, err = skipGIFSubBlocks(file, size, offset, operations)
			if err != nil {
				return 0, 0, err
			}
		case 0x3b:
			if !sawImage || offset != size {
				return 0, 0, errors.New("GIF trailer is invalid or the source is truncated")
			}
			return width, height, nil
		default:
			return 0, 0, errors.New("GIF block introducer is invalid")
		}
	}
	return 0, 0, errors.New("GIF has too many structural blocks")
}

func skipGIFSubBlocks(file *os.File, size, offset int64, operations int) (int64, int, error) {
	for operations < maxChunks {
		operations++
		var length [1]byte
		if err := readAt(file, offset, length[:]); err != nil {
			return 0, operations, err
		}
		offset++
		if length[0] == 0 {
			return offset, operations, nil
		}
		if int64(length[0]) > size-offset {
			return 0, operations, errors.New("GIF data sub-block is truncated")
		}
		offset += int64(length[0])
	}
	return 0, operations, errors.New("GIF has too many data sub-blocks")
}
