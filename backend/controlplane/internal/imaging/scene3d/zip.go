package scene3d

import (
	"encoding/binary"
	"math"
	"os"
)

const (
	// zipMaxEntries and zipMaxDirectoryBytes bound the archive probe. archive/zip
	// parses the WHOLE central directory eagerly, and this probe runs on every
	// viewer, manifest and chunk request for the resource, so an archive with a
	// hostile — or merely enormous — member count has to be refused BEFORE that
	// parse rather than re-paid on every request. 20k members covers a
	// sparse model plus a few thousand source photographs; a larger archive is not
	// recognized here at all (it stays an ordinary file resource) rather than
	// turning the request path into an unbounded directory walk.
	zipMaxEntries        = 20_000
	zipMaxDirectoryBytes = int64(8 << 20)
)

// zip end-of-central-directory constants (APPNOTE 4.3.16 / 4.3.14 / 4.3.15).
const (
	zipEOCDSignature       = uint32(0x06054b50)
	zip64LocatorSignature  = uint32(0x07064b50)
	zip64EOCDSignature     = uint32(0x06064b50)
	zipEOCDMinBytes        = 22
	zipEOCDMaxCommentBytes = 0xFFFF
	zip64LocatorBytes      = 20
	zip64EOCDBytes         = 56
)

// hasZipMagic reads the 4-byte local-file-header signature. This is the gate that
// keeps the archive path off every non-archive resource: a TIFF or a NIfTI pays
// one 4-byte read and stops.
func hasZipMagic(file *os.File) bool {
	magic := make([]byte, 4)
	if _, err := file.ReadAt(magic, 0); err != nil {
		return false
	}
	switch binary.LittleEndian.Uint32(magic) {
	case 0x04034b50, // PK\x03\x04 local file header
		0x06054b50, // PK\x05\x06 empty archive (EOCD only)
		0x08074b50: // PK\x07\x08 spanned marker
		return true
	}
	return false
}

// zipCentralDirectoryExtent reads the end-of-central-directory record from a
// BOUNDED tail read and reports how many entries the central directory holds and
// how many bytes it occupies — before archive/zip is asked to parse any of it.
// Without this, "cheap probe" would mean "parse an attacker-chosen number of
// central-directory records on every request".
func zipCentralDirectoryExtent(file *os.File, size int64) (entries, centralDirectoryBytes int64, ok bool) {
	if size < zipEOCDMinBytes {
		return 0, 0, false
	}
	window := int64(zipEOCDMinBytes + zipEOCDMaxCommentBytes)
	if window > size {
		window = size
	}
	tail := make([]byte, window)
	if _, err := file.ReadAt(tail, size-window); err != nil {
		return 0, 0, false
	}
	index := -1
	for offset := len(tail) - zipEOCDMinBytes; offset >= 0; offset-- {
		if binary.LittleEndian.Uint32(tail[offset:]) != zipEOCDSignature {
			continue
		}
		// The declared comment length must consume exactly the rest of the file, or
		// this is archive bytes that merely look like a signature.
		if int(binary.LittleEndian.Uint16(tail[offset+20:]))+offset+zipEOCDMinBytes != len(tail) {
			continue
		}
		index = offset
		break
	}
	if index < 0 {
		return 0, 0, false
	}
	entries = int64(binary.LittleEndian.Uint16(tail[index+10:]))
	centralDirectoryBytes = int64(binary.LittleEndian.Uint32(tail[index+12:]))
	centralDirectoryOffset := int64(binary.LittleEndian.Uint32(tail[index+16:]))
	if entries != 0xFFFF && centralDirectoryBytes != 0xFFFFFFFF && centralDirectoryOffset != 0xFFFFFFFF {
		return entries, centralDirectoryBytes, true
	}
	// A zip64 sentinel: the real counts live in the zip64 EOCD record, reached via
	// the 20-byte locator immediately before the EOCD.
	locatorAt := size - window + int64(index) - zip64LocatorBytes
	if locatorAt < 0 {
		return 0, 0, false
	}
	locator := make([]byte, zip64LocatorBytes)
	if _, err := file.ReadAt(locator, locatorAt); err != nil {
		return 0, 0, false
	}
	if binary.LittleEndian.Uint32(locator) != zip64LocatorSignature {
		return 0, 0, false
	}
	recordAt := binary.LittleEndian.Uint64(locator[8:])
	if recordAt > math.MaxInt64 || int64(recordAt)+zip64EOCDBytes > size {
		return 0, 0, false
	}
	record := make([]byte, zip64EOCDBytes)
	if _, err := file.ReadAt(record, int64(recordAt)); err != nil {
		return 0, 0, false
	}
	if binary.LittleEndian.Uint32(record) != zip64EOCDSignature {
		return 0, 0, false
	}
	entries64 := binary.LittleEndian.Uint64(record[32:])
	bytes64 := binary.LittleEndian.Uint64(record[40:])
	if entries64 > math.MaxInt64 || bytes64 > math.MaxInt64 {
		return 0, 0, false
	}
	return int64(entries64), int64(bytes64), true
}
