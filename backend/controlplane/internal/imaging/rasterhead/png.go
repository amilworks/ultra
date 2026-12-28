package rasterhead

import (
	"encoding/binary"
	"errors"
	"hash/crc32"
	"math"
	"os"
)

func pngSize(file *os.File, size int64) (int, int, error) {
	const signatureSize = int64(8)
	offset := signatureSize
	headerBytes := signatureSize
	sawHeader := false
	sawImageData := false
	width, height := 0, 0
	for chunk := 0; chunk < maxChunks; chunk++ {
		if offset > size-12 || headerBytes > maxHeaderBytes-8 {
			return 0, 0, errors.New("PNG chunk header is truncated or exceeds the structural scan limit")
		}
		var header [8]byte
		if err := readAt(file, offset, header[:]); err != nil {
			return 0, 0, err
		}
		headerBytes += 8
		length := int64(binary.BigEndian.Uint32(header[0:4]))
		if length > math.MaxInt64-offset-12 {
			return 0, 0, errors.New("PNG chunk length overflows")
		}
		next := offset + 12 + length
		if next > size {
			return 0, 0, errors.New("PNG chunk is truncated")
		}
		chunkType := string(header[4:8])
		switch chunkType {
		case "IHDR":
			if sawHeader || chunk != 0 || length != 13 || headerBytes > maxHeaderBytes-17 {
				return 0, 0, errors.New("PNG IHDR is invalid")
			}
			var body [13]byte
			if err := readAt(file, offset+8, body[:]); err != nil {
				return 0, 0, err
			}
			var checksum [4]byte
			if err := readAt(file, offset+8+int64(len(body)), checksum[:]); err != nil {
				return 0, 0, err
			}
			hash := crc32.NewIEEE()
			_, _ = hash.Write(header[4:8])
			_, _ = hash.Write(body[:])
			if hash.Sum32() != binary.BigEndian.Uint32(checksum[:]) {
				return 0, 0, errors.New("PNG IHDR checksum is invalid")
			}
			headerBytes += 17
			width64 := int64(binary.BigEndian.Uint32(body[0:4]))
			height64 := int64(binary.BigEndian.Uint32(body[4:8]))
			if width64 <= 0 || height64 <= 0 || width64 > math.MaxInt32 || height64 > math.MaxInt32 || !validPNGHeaderFields(body) {
				return 0, 0, errors.New("PNG IHDR fields are invalid")
			}
			width, height = int(width64), int(height64)
			sawHeader = true
		case "IDAT":
			if !sawHeader {
				return 0, 0, errors.New("PNG image data precedes IHDR")
			}
			if length > 0 {
				sawImageData = true
			}
		case "IEND":
			if length != 0 || !sawHeader || !sawImageData || next != size {
				return 0, 0, errors.New("PNG IEND is invalid or the source is truncated")
			}
			var checksum [4]byte
			if err := readAt(file, offset+8, checksum[:]); err != nil {
				return 0, 0, err
			}
			if crc32.ChecksumIEEE(header[4:8]) != binary.BigEndian.Uint32(checksum[:]) {
				return 0, 0, errors.New("PNG IEND checksum is invalid")
			}
			return width, height, nil
		}
		offset = next
	}
	return 0, 0, errors.New("PNG has too many chunks")
}

func validPNGHeaderFields(body [13]byte) bool {
	bitDepth := body[8]
	colorType := body[9]
	validDepth := false
	switch colorType {
	case 0:
		validDepth = bitDepth == 1 || bitDepth == 2 || bitDepth == 4 || bitDepth == 8 || bitDepth == 16
	case 2, 4, 6:
		validDepth = bitDepth == 8 || bitDepth == 16
	case 3:
		validDepth = bitDepth == 1 || bitDepth == 2 || bitDepth == 4 || bitDepth == 8
	}
	return validDepth && body[10] == 0 && body[11] == 0 && body[12] <= 1
}
