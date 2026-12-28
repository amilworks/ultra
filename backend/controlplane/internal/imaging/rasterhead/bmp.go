package rasterhead

import (
	"encoding/binary"
	"errors"
	"math"
	"os"
)

func bmpSize(file *os.File, size int64) (int, int, error) {
	if size < 26 || size > math.MaxUint32 {
		return 0, 0, errors.New("BMP header is truncated")
	}
	var prefix [26]byte
	if err := readAt(file, 0, prefix[:]); err != nil {
		return 0, 0, err
	}
	if string(prefix[0:2]) != "BM" || int64(binary.LittleEndian.Uint32(prefix[2:6])) != size {
		return 0, 0, errors.New("BMP file-size declaration is invalid")
	}
	pixelOffset := int64(binary.LittleEndian.Uint32(prefix[10:14]))
	dibSize := int64(binary.LittleEndian.Uint32(prefix[14:18]))
	if dibSize < 12 || dibSize > maxHeaderBytes || pixelOffset < 14+dibSize || pixelOffset >= size {
		return 0, 0, errors.New("BMP data offset or DIB header is invalid")
	}
	if dibSize == 12 {
		width := int(binary.LittleEndian.Uint16(prefix[18:20]))
		height := int(binary.LittleEndian.Uint16(prefix[20:22]))
		bitsPerPixel := binary.LittleEndian.Uint16(prefix[24:26])
		if binary.LittleEndian.Uint16(prefix[22:24]) != 1 || !validBMPBitsPerPixel(bitsPerPixel) || width <= 0 || height <= 0 {
			return 0, 0, errors.New("BMP core header is invalid")
		}
		return width, height, nil
	}
	if dibSize < 40 {
		return 0, 0, errors.New("unsupported BMP DIB header")
	}
	var info [40]byte
	if err := readAt(file, 14, info[:]); err != nil {
		return 0, 0, err
	}
	width64 := int64(int32(binary.LittleEndian.Uint32(info[4:8])))
	height64 := int64(int32(binary.LittleEndian.Uint32(info[8:12])))
	if height64 == math.MinInt32 {
		return 0, 0, errors.New("BMP height overflows")
	}
	if height64 < 0 {
		height64 = -height64
	}
	if width64 <= 0 || height64 <= 0 || width64 > math.MaxInt32 || height64 > math.MaxInt32 || binary.LittleEndian.Uint16(info[12:14]) != 1 || !validBMPBitsPerPixel(binary.LittleEndian.Uint16(info[14:16])) {
		return 0, 0, errors.New("BMP info header dimensions are invalid")
	}
	return int(width64), int(height64), nil
}

func validBMPBitsPerPixel(bits uint16) bool {
	switch bits {
	case 1, 2, 4, 8, 16, 24, 32:
		return true
	default:
		return false
	}
}
