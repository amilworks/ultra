package rasterhead

import (
	"encoding/binary"
	"errors"
	"math"
	"os"
)

func webpSize(file *os.File, size int64) (int, int, error) {
	if size < 20 || size > math.MaxUint32+8 {
		return 0, 0, errors.New("WebP RIFF header is truncated")
	}
	var riff [12]byte
	if err := readAt(file, 0, riff[:]); err != nil {
		return 0, 0, err
	}
	declaredSize := int64(binary.LittleEndian.Uint32(riff[4:8])) + 8
	if string(riff[0:4]) != "RIFF" || string(riff[8:12]) != "WEBP" || declaredSize != size {
		return 0, 0, errors.New("WebP RIFF size is invalid")
	}
	offset := int64(12)
	canvasWidth, canvasHeight := 0, 0
	imageWidth, imageHeight := 0, 0
	for chunk := 0; chunk < maxChunks; chunk++ {
		if offset > size-8 || offset > maxHeaderBytes {
			return 0, 0, errors.New("WebP chunk header is truncated or exceeds the structural scan limit")
		}
		var header [8]byte
		if err := readAt(file, offset, header[:]); err != nil {
			return 0, 0, err
		}
		chunkSize := int64(binary.LittleEndian.Uint32(header[4:8]))
		dataOffset := offset + 8
		paddedSize := chunkSize + chunkSize%2
		if paddedSize > math.MaxInt64-dataOffset || dataOffset+paddedSize > size {
			return 0, 0, errors.New("WebP chunk is truncated")
		}
		switch string(header[0:4]) {
		case "VP8X":
			if chunkSize < 10 {
				return 0, 0, errors.New("WebP VP8X header is truncated")
			}
			var body [10]byte
			if err := readAt(file, dataOffset, body[:]); err != nil {
				return 0, 0, err
			}
			if body[0]&0x02 != 0 {
				return 0, 0, errors.New("animated WebP thumbnails require a derived raster")
			}
			canvasWidth = 1 + int(uint24LittleEndian(body[4:7]))
			canvasHeight = 1 + int(uint24LittleEndian(body[7:10]))
		case "VP8 ":
			if chunkSize < 10 {
				return 0, 0, errors.New("WebP VP8 header is truncated")
			}
			var body [10]byte
			if err := readAt(file, dataOffset, body[:]); err != nil {
				return 0, 0, err
			}
			if body[3] != 0x9d || body[4] != 0x01 || body[5] != 0x2a {
				return 0, 0, errors.New("WebP VP8 frame signature is invalid")
			}
			imageWidth = int(binary.LittleEndian.Uint16(body[6:8]) & 0x3fff)
			imageHeight = int(binary.LittleEndian.Uint16(body[8:10]) & 0x3fff)
		case "VP8L":
			if chunkSize < 5 {
				return 0, 0, errors.New("WebP VP8L header is truncated")
			}
			var body [5]byte
			if err := readAt(file, dataOffset, body[:]); err != nil {
				return 0, 0, err
			}
			if body[0] != 0x2f {
				return 0, 0, errors.New("WebP VP8L signature is invalid")
			}
			imageWidth = 1 + int(body[1]) + int(body[2]&0x3f)<<8
			imageHeight = 1 + int(body[2]>>6) + int(body[3])<<2 + int(body[4]&0x0f)<<10
		}
		offset = dataOffset + paddedSize
		if offset == size {
			if imageWidth <= 0 || imageHeight <= 0 {
				return 0, 0, errors.New("WebP image payload is missing")
			}
			if canvasWidth > 0 || canvasHeight > 0 {
				if canvasWidth <= 0 || canvasHeight <= 0 || imageWidth > canvasWidth || imageHeight > canvasHeight {
					return 0, 0, errors.New("WebP canvas dimensions are invalid")
				}
				return canvasWidth, canvasHeight, nil
			}
			return imageWidth, imageHeight, nil
		}
	}
	return 0, 0, errors.New("WebP has too many chunks")
}

func uint24LittleEndian(body []byte) uint32 {
	return uint32(body[0]) | uint32(body[1])<<8 | uint32(body[2])<<16
}
