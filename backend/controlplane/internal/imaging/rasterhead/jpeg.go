package rasterhead

import (
	"encoding/binary"
	"errors"
	"math"
	"os"
)

func jpegSize(file *os.File, size int64) (int, int, error) {
	offset := int64(2)
	width, height := 0, 0
	sawStartOfFrame := false
	for markerCount := 0; markerCount < maxChunks; markerCount++ {
		if offset >= size || offset >= maxHeaderBytes {
			return 0, 0, errors.New("JPEG header is truncated or exceeds the structural scan limit")
		}
		var markerPrefix [1]byte
		if err := readAt(file, offset, markerPrefix[:]); err != nil {
			return 0, 0, err
		}
		offset++
		if markerPrefix[0] != 0xff {
			return 0, 0, errors.New("JPEG marker prefix is invalid")
		}
		marker := byte(0xff)
		for marker == 0xff {
			if offset >= size || offset >= maxHeaderBytes {
				return 0, 0, errors.New("JPEG marker is truncated")
			}
			if err := readAt(file, offset, markerPrefix[:]); err != nil {
				return 0, 0, err
			}
			marker = markerPrefix[0]
			offset++
		}
		if marker == 0x00 || marker == 0xd8 || marker == 0xd9 {
			return 0, 0, errors.New("JPEG marker sequence is invalid")
		}
		if marker == 0x01 || (marker >= 0xd0 && marker <= 0xd7) {
			continue
		}
		var lengthBytes [2]byte
		if err := readAt(file, offset, lengthBytes[:]); err != nil {
			return 0, 0, err
		}
		segmentLength := int64(binary.BigEndian.Uint16(lengthBytes[:]))
		if segmentLength < 2 || segmentLength > math.MaxInt64-offset {
			return 0, 0, errors.New("JPEG segment length is invalid")
		}
		segmentEnd := offset + segmentLength
		if segmentEnd > size || segmentEnd > maxHeaderBytes {
			return 0, 0, errors.New("JPEG segment is truncated or exceeds the structural scan limit")
		}
		if jpegStartOfFrameMarker(marker) {
			if segmentLength < 8 {
				return 0, 0, errors.New("JPEG start-of-frame segment is truncated")
			}
			var dimensions [5]byte
			if err := readAt(file, offset+2, dimensions[:]); err != nil {
				return 0, 0, err
			}
			height = int(binary.BigEndian.Uint16(dimensions[1:3]))
			width = int(binary.BigEndian.Uint16(dimensions[3:5]))
			sawStartOfFrame = width > 0 && height > 0
		}
		if marker == 0xda {
			if !sawStartOfFrame || segmentLength < 6 || size <= segmentEnd+2 {
				return 0, 0, errors.New("JPEG scan header is invalid")
			}
			var end [2]byte
			if err := readAt(file, size-2, end[:]); err != nil {
				return 0, 0, err
			}
			if end != [2]byte{0xff, 0xd9} {
				return 0, 0, errors.New("JPEG end marker is missing")
			}
			return width, height, nil
		}
		offset = segmentEnd
	}
	return 0, 0, errors.New("JPEG has too many header segments")
}

func jpegStartOfFrameMarker(marker byte) bool {
	return marker >= 0xc0 && marker <= 0xcf && marker != 0xc4 && marker != 0xc8 && marker != 0xcc
}
