package tiffmeta

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestEXIFTellsCameraAndFocalLength(t *testing.T) {
	t.Parallel()

	metadata := parseEXIF(jpegWithEXIF(t))
	if metadata["camera_make"] != "OpenAI" || metadata["camera_model"] != "UltraCam" {
		t.Fatalf("camera metadata = %+v, want OpenAI UltraCam", metadata)
	}
	if metadata["iso"] != float64(800) {
		t.Fatalf("iso = %v, want 800", metadata["iso"])
	}
	if metadata["focal_length_mm"] != float64(35) {
		t.Fatalf("focal_length_mm = %v, want 35", metadata["focal_length_mm"])
	}
}

func jpegWithEXIF(t *testing.T) []byte {
	t.Helper()
	tiffData := make([]byte, 0, 128)
	tiffData = append(tiffData, 'I', 'I')
	tiffData = binary.LittleEndian.AppendUint16(tiffData, 42)
	tiffData = binary.LittleEndian.AppendUint32(tiffData, 8)
	ifd0Offset := len(tiffData)
	tiffData = binary.LittleEndian.AppendUint16(tiffData, 3)
	ifd0EntriesOffset := len(tiffData)
	tiffData = append(tiffData, make([]byte, 3*12)...)
	tiffData = binary.LittleEndian.AppendUint32(tiffData, 0)
	appendASCII := func(value string) uint32 {
		offset := uint32(len(tiffData))
		tiffData = append(tiffData, value...)
		tiffData = append(tiffData, 0)
		return offset
	}
	makeOffset := appendASCII("OpenAI")
	modelOffset := appendASCII("UltraCam")
	exifOffset := uint32(len(tiffData))
	tiffData = binary.LittleEndian.AppendUint16(tiffData, 2)
	exifEntriesOffset := len(tiffData)
	tiffData = append(tiffData, make([]byte, 2*12)...)
	tiffData = binary.LittleEndian.AppendUint32(tiffData, 0)
	focalOffset := uint32(len(tiffData))
	tiffData = binary.LittleEndian.AppendUint32(tiffData, 35)
	tiffData = binary.LittleEndian.AppendUint32(tiffData, 1)
	putEntry := func(offset int, tag uint16, typ uint16, count uint32, value uint32) {
		binary.LittleEndian.PutUint16(tiffData[offset:offset+2], tag)
		binary.LittleEndian.PutUint16(tiffData[offset+2:offset+4], typ)
		binary.LittleEndian.PutUint32(tiffData[offset+4:offset+8], count)
		binary.LittleEndian.PutUint32(tiffData[offset+8:offset+12], value)
	}
	putEntry(ifd0EntriesOffset, 0x010f, 2, uint32(len("OpenAI")+1), makeOffset)
	putEntry(ifd0EntriesOffset+12, 0x0110, 2, uint32(len("UltraCam")+1), modelOffset)
	putEntry(ifd0EntriesOffset+24, 0x8769, 4, 1, exifOffset)
	isoValue := make([]byte, 4)
	binary.LittleEndian.PutUint16(isoValue, 800)
	putEntry(exifEntriesOffset, 0x8827, 3, 1, binary.LittleEndian.Uint32(isoValue))
	putEntry(exifEntriesOffset+12, 0x920a, 5, 1, focalOffset)
	if ifd0Offset != 8 {
		t.Fatalf("unexpected IFD0 offset %d", ifd0Offset)
	}
	payload := append([]byte("Exif\x00\x00"), tiffData...)
	if len(payload)+2 > math.MaxUint16 {
		t.Fatalf("EXIF payload too large")
	}
	jpegBytes := []byte{0xff, 0xd8, 0xff, 0xe1, byte((len(payload) + 2) >> 8), byte(len(payload) + 2)}
	jpegBytes = append(jpegBytes, payload...)
	jpegBytes = append(jpegBytes, 0xff, 0xd9)
	return jpegBytes
}
