package raster

import "encoding/binary"

const (
	exifOrientation = 0x0112 // a tag
	exifShort       = 3      // a type: whole numbers of 16 bits
)

// readOrientation finds out from Exif data how the camera was held. If they do not say it, or
// make no sense, the picture is upright.
func readOrientation(exif []byte) int {
	if len(exif) < 8 {
		return upright
	}
	var order binary.ByteOrder
	switch string(exif[:4]) {
	case "II*\x00":
		order = binary.LittleEndian
	case "MM\x00*":
		order = binary.BigEndian
	default:
		return upright
	}
	list := uint64(order.Uint32(exif[4:]))
	if list+2 > uint64(len(exif)) {
		return upright
	}
	count, entries := order.Uint16(exif[list:]), exif[list+2:]
	for range count {
		if len(entries) < 12 {
			break
		}
		// An entry has a tag, a type, a count, and four bytes for the value. If the values need
		// more room than that, these bytes only say where they are.
		if order.Uint16(entries) == exifOrientation && order.Uint16(entries[2:]) == exifShort &&
			order.Uint32(entries[4:]) == 1 {
			if value := order.Uint16(entries[8:]); 1 <= value && value <= 8 {
				return int(value)
			}
		}
		entries = entries[12:]
	}
	return upright
}
