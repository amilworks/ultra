package tiffmeta

import (
	"encoding/binary"
	"io"
	"os"
	"strings"
)

// EXIF gives what a camera wrote into a JPEG file: its make, the exposure, how it was held. Other files have none.
func EXIF(path string, contentType string) map[string]any {
	normalizedType := strings.ToLower(strings.TrimSpace(contentType))
	lowerPath := strings.ToLower(strings.TrimSpace(path))
	if normalizedType != "image/jpeg" && normalizedType != "image/jpg" && !strings.HasSuffix(lowerPath, ".jpg") && !strings.HasSuffix(lowerPath, ".jpeg") {
		return nil
	}
	file, err := os.Open(path)
	if err != nil {
		return nil
	}
	defer func() {
		_ = file.Close()
	}()
	data, err := io.ReadAll(io.LimitReader(file, 2<<20))
	if err != nil {
		return nil
	}
	return parseEXIF(data)
}

func parseEXIF(data []byte) map[string]any {
	tiffData, ok := exifPayload(data)
	if !ok {
		return nil
	}
	metadata := parseEXIFDirectories(tiffData)
	if len(metadata) == 0 {
		return nil
	}
	return metadata
}

func exifPayload(data []byte) ([]byte, bool) {
	if len(data) < 4 || data[0] != 0xff || data[1] != 0xd8 {
		return nil, false
	}
	offset := 2
	for offset+4 <= len(data) {
		for offset < len(data) && data[offset] == 0xff {
			offset++
		}
		if offset >= len(data) {
			return nil, false
		}
		marker := data[offset]
		offset++
		if marker == 0xd9 || marker == 0xda {
			return nil, false
		}
		if offset+2 > len(data) {
			return nil, false
		}
		segmentLength := int(binary.BigEndian.Uint16(data[offset : offset+2]))
		if segmentLength < 2 || offset+segmentLength > len(data) {
			return nil, false
		}
		payload := data[offset+2 : offset+segmentLength]
		if marker == 0xe1 && len(payload) > 6 && string(payload[:6]) == "Exif\x00\x00" {
			return payload[6:], true
		}
		offset += segmentLength
	}
	return nil, false
}

func parseEXIFDirectories(data []byte) map[string]any {
	if len(data) < 8 {
		return nil
	}
	var order binary.ByteOrder
	switch string(data[:2]) {
	case "II":
		order = binary.LittleEndian
	case "MM":
		order = binary.BigEndian
	default:
		return nil
	}
	if order.Uint16(data[2:4]) != 42 {
		return nil
	}
	ifd0Offset := int(order.Uint32(data[4:8]))
	entries, ok := exifFields(data, order, ifd0Offset)
	if !ok {
		return nil
	}
	metadata := map[string]any{}
	var exifOffset int
	for _, entry := range entries {
		switch entry.Tag {
		case 0x010f:
			if value, ok := exifText(data, order, entry); ok {
				metadata["camera_make"] = value
			}
		case 0x0110:
			if value, ok := exifText(data, order, entry); ok {
				metadata["camera_model"] = value
			}
		case 0x0112:
			if value, ok := exifNumber(data, order, entry); ok {
				metadata["orientation"] = float64(value)
			}
		case 0x0132:
			if value, ok := exifText(data, order, entry); ok {
				metadata["datetime"] = value
			}
		case 0x8769:
			if value, ok := exifNumber(data, order, entry); ok {
				exifOffset = int(value)
			}
		}
	}
	if exifOffset > 0 {
		if exifEntries, ok := exifFields(data, order, exifOffset); ok {
			for _, entry := range exifEntries {
				switch entry.Tag {
				case 0x829a:
					if value, ok := exifRatio(data, order, entry); ok {
						metadata["exposure_time_seconds"] = value
					}
				case 0x829d:
					if value, ok := exifRatio(data, order, entry); ok {
						metadata["f_number"] = value
					}
				case 0x8827:
					if value, ok := exifNumber(data, order, entry); ok {
						metadata["iso"] = float64(value)
					}
				case 0x9003:
					if value, ok := exifText(data, order, entry); ok {
						metadata["datetime_original"] = value
					}
				case 0x920a:
					if value, ok := exifRatio(data, order, entry); ok {
						metadata["focal_length_mm"] = value
					}
				case 0xa434:
					if value, ok := exifText(data, order, entry); ok {
						metadata["lens_model"] = value
					}
				}
			}
		}
	}
	return metadata
}

func exifFields(data []byte, order binary.ByteOrder, offset int) ([]field, bool) {
	if offset < 0 || offset+2 > len(data) {
		return nil, false
	}
	count := int(order.Uint16(data[offset : offset+2]))
	entriesOffset := offset + 2
	if count < 0 || entriesOffset+count*12 > len(data) {
		return nil, false
	}
	entries := make([]field, 0, count)
	for index := 0; index < count; index++ {
		entryOffset := entriesOffset + index*12
		entry := field{
			Tag:      order.Uint16(data[entryOffset : entryOffset+2]),
			DataType: order.Uint16(data[entryOffset+2 : entryOffset+4]),
			Count:    order.Uint32(data[entryOffset+4 : entryOffset+8]),
		}
		copy(entry.ValueBytes[:], data[entryOffset+8:entryOffset+12])
		entries = append(entries, entry)
	}
	return entries, true
}

func exifBytes(data []byte, order binary.ByteOrder, entry field) ([]byte, bool) {
	typeSize := exifTypeSize(entry.DataType)
	if typeSize <= 0 {
		return nil, false
	}
	total := int(entry.Count) * typeSize
	if total < 0 {
		return nil, false
	}
	if total <= 4 {
		return entry.ValueBytes[:total], true
	}
	offset := int(order.Uint32(entry.ValueBytes[:]))
	if offset < 0 || offset+total > len(data) {
		return nil, false
	}
	return data[offset : offset+total], true
}

func exifTypeSize(dataType uint16) int {
	switch dataType {
	case 1, 2, 7:
		return 1
	case 3:
		return 2
	case 4, 9:
		return 4
	case 5, 10:
		return 8
	default:
		return 0
	}
}

func exifText(data []byte, order binary.ByteOrder, entry field) (string, bool) {
	if entry.DataType != 2 {
		return "", false
	}
	raw, ok := exifBytes(data, order, entry)
	if !ok {
		return "", false
	}
	value := strings.TrimRight(string(raw), "\x00")
	value = strings.TrimSpace(value)
	return value, value != ""
}

func exifNumber(data []byte, order binary.ByteOrder, entry field) (uint32, bool) {
	raw, ok := exifBytes(data, order, entry)
	if !ok || len(raw) == 0 {
		return 0, false
	}
	switch entry.DataType {
	case 1, 7:
		return uint32(raw[0]), true
	case 3:
		if len(raw) < 2 {
			return 0, false
		}
		return uint32(order.Uint16(raw[:2])), true
	case 4:
		if len(raw) < 4 {
			return 0, false
		}
		return order.Uint32(raw[:4]), true
	default:
		return 0, false
	}
}

func exifRatio(data []byte, order binary.ByteOrder, entry field) (float64, bool) {
	raw, ok := exifBytes(data, order, entry)
	if !ok || len(raw) < 8 {
		return 0, false
	}
	numerator := float64(order.Uint32(raw[:4]))
	denominator := float64(order.Uint32(raw[4:8]))
	if denominator == 0 {
		return 0, false
	}
	return numerator / denominator, true
}
