// Package tiffmeta reads what TIFF files and photos say about themselves: the directories of a TIFF file, the OME
// description in it, and the EXIF data of a photo, which are a small TIFF file of their own.
package tiffmeta

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
)

// field is an entry of a directory. Values of up to four bytes are in it, longer ones are where it says.
type field struct {
	Tag        uint16
	DataType   uint16
	Count      uint32
	ValueBytes [4]byte
}

// IsTIFF reports whether the file has the header of a TIFF file, other than BigTIFF.
func IsTIFF(file io.ReaderAt) bool {
	_, _, err := readHeader(file)
	return err == nil
}

// readHeader gives the byte order and the place of the first directory. BigTIFF files have another header.
func readHeader(file io.ReaderAt) (binary.ByteOrder, uint32, error) {
	var header [8]byte
	if _, err := file.ReadAt(header[:], 0); err != nil {
		return binary.LittleEndian, 0, err
	}
	var order binary.ByteOrder
	switch string(header[0:2]) {
	case "II":
		order = binary.LittleEndian
	case "MM":
		order = binary.BigEndian
	default:
		return binary.LittleEndian, 0, errors.New("not a TIFF file")
	}
	if magic := order.Uint16(header[2:4]); magic != 42 {
		if magic == 43 {
			return order, 0, errors.New("BigTIFF is not supported by the native preview reader")
		}
		return order, 0, fmt.Errorf("unsupported TIFF magic %d", magic)
	}
	return order, order.Uint32(header[4:8]), nil
}

func readDirectory(file io.ReaderAt, order binary.ByteOrder, offset uint32) ([]field, uint32, error) {
	if offset == 0 {
		return nil, 0, errors.New("TIFF IFD offset is empty")
	}
	var countBytes [2]byte
	if _, err := file.ReadAt(countBytes[:], int64(offset)); err != nil {
		return nil, 0, err
	}
	count := int(order.Uint16(countBytes[:]))
	if count < 0 || count > 4096 {
		return nil, 0, fmt.Errorf("TIFF IFD entry count %d is out of range", count)
	}
	raw := make([]byte, count*12+4)
	if _, err := file.ReadAt(raw, int64(offset)+2); err != nil {
		return nil, 0, err
	}
	entries := make([]field, 0, count)
	for index := 0; index < count; index++ {
		entryBytes := raw[index*12 : index*12+12]
		var valueBytes [4]byte
		copy(valueBytes[:], entryBytes[8:12])
		entries = append(entries, field{
			Tag:        order.Uint16(entryBytes[0:2]),
			DataType:   order.Uint16(entryBytes[2:4]),
			Count:      order.Uint32(entryBytes[4:8]),
			ValueBytes: valueBytes,
		})
	}
	nextOffset := order.Uint32(raw[count*12 : count*12+4])
	return entries, nextOffset, nil
}

func readValue(file io.ReaderAt, order binary.ByteOrder, entry field) ([]byte, error) {
	size := typeSize(entry.DataType)
	if size <= 0 {
		return nil, fmt.Errorf("unsupported TIFF datatype %d", entry.DataType)
	}
	length64 := uint64(size) * uint64(entry.Count)
	const maxTIFFTagByteLength = 128 * 1024 * 1024
	if length64 > maxTIFFTagByteLength {
		return nil, fmt.Errorf("TIFF tag %d is too large", entry.Tag)
	}
	length := int(length64)
	if length <= 4 {
		return append([]byte(nil), entry.ValueBytes[:length]...), nil
	}
	valueOffset := order.Uint32(entry.ValueBytes[:])
	raw := make([]byte, length)
	if _, err := file.ReadAt(raw, int64(valueOffset)); err != nil {
		return nil, err
	}
	return raw, nil
}

func typeSize(dataType uint16) int {
	switch dataType {
	case 1, 2, 6, 7:
		return 1
	case 3, 8:
		return 2
	case 4, 9, 11:
		return 4
	case 5, 10, 12:
		return 8
	default:
		return 0
	}
}

func directoryOffsets(file io.ReaderAt, order binary.ByteOrder, firstOffset uint32, limit int) ([]uint32, error) {
	offsets := []uint32{}
	seen := map[uint32]bool{}
	offset := firstOffset
	for offset != 0 && (limit <= 0 || len(offsets) < limit) {
		if seen[offset] {
			return offsets, errors.New("TIFF IFD chain contains a cycle")
		}
		seen[offset] = true
		offsets = append(offsets, offset)
		_, nextOffset, err := readDirectory(file, order, offset)
		if err != nil {
			return offsets, err
		}
		offset = nextOffset
	}
	return offsets, nil
}

func imageDescription(path string) (string, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer func() {
		_ = file.Close()
	}()
	order, firstIFDOffset, err := readHeader(file)
	if err != nil {
		return "", err
	}
	entries, _, err := readDirectory(file, order, firstIFDOffset)
	if err != nil {
		return "", err
	}
	for _, entry := range entries {
		if entry.Tag != 270 {
			continue
		}
		raw, err := readValue(file, order, entry)
		if err != nil {
			return "", err
		}
		return strings.TrimRight(string(raw), "\x00"), nil
	}
	return "", errors.New("TIFF ImageDescription is not present")
}
