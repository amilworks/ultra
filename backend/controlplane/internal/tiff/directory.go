package tiff

import (
	"encoding/binary"
	"iter"
	"slices"
)

// The tags that are read, by their number in the standard.
const (
	tagSubfileType    = 254
	tagOldSubfileType = 255
	tagWidth          = 256
	tagHeight         = 257
	tagBits           = 258
	tagCompression    = 259
	tagPhotometric    = 262
	tagFillOrder      = 266
	tagDescription    = 270
	tagStripOffsets   = 273
	tagOrientation    = 274
	tagSamples        = 277
	tagRowsPerStrip   = 278
	tagStripBytes     = 279
	tagXResolution    = 282
	tagYResolution    = 283
	tagPlanar         = 284
	tagResolutionUnit = 296
	tagPageNumber     = 297
	tagSoftware       = 305
	tagPredictor      = 317
	tagColorMap       = 320
	tagTileWidth      = 322
	tagTileHeight     = 323
	tagTileOffsets    = 324
	tagTileBytes      = 325
	tagChildren       = 330
	tagExtraSamples   = 338
	tagFormat         = 339
	tagJPEGTables     = 347
	tagCoefficients   = 529
	tagSubsampling    = 530
	tagReferences     = 532
	tagDepth          = 32997
	tagGel            = 33445
	tagMapScale       = 33550
	tagMetaMorph      = 33629
	tagMapTransform   = 34264
	tagLSM            = 34412
	tagGDAL           = 42112
	tagNoData         = 42113
	tagImageJLengths  = 50838
	tagImageJParts    = 50839
)

// maxEntries is far more than a page has tags.
const maxEntries = 4096

// directory describes a page. The standard calls it an image file directory.
type directory struct {
	entries []entry // valid until the next directory is read
	bytes   int64
	next    int64 // the place of the next one, or 0
}

// header reads the first bytes of a file, and returns the place of the first directory.
func (parser *parser) header() (int64, error) {
	raw, err := parser.bytes(0, 8)
	if err != nil {
		return 0, err
	}
	file := parser.file
	switch string(raw[:2]) {
	case "II":
		file.order = binary.LittleEndian
	case "MM":
		file.order = binary.BigEndian
	default:
		return 0, damaged("it does not begin like one")
	}
	switch file.order.Uint16(raw[2:]) {
	case 42:
		return int64(file.order.Uint32(raw[4:])), nil
	case 43:
		file.isBig = true
		if file.order.Uint16(raw[4:]) == 8 {
			return parser.number(entry{kind: 16, at: 8})
		}
	}
	return 0, damaged("it does not begin like one")
}

// indicaLabs is how the name of a program begins that writes floating point numbers and does not
// say so.
const indicaLabs = "IndicaLabsImageWriter"

// isByIndicaLabs reports whether that program wrote the file. Only the first page has to say it.
func (parser *parser) isByIndicaLabs(first int64) (bool, error) {
	directory, err := parser.directory(first)
	if err != nil {
		return false, err
	}
	software, _ := directory.find(tagSoftware)
	if software.count < int64(len(indicaLabs)) {
		return false, nil
	}
	name, err := parser.bytes(software.at, int64(len(indicaLabs)))
	return string(name) == indicaLabs, err
}

func (parser *parser) directory(at int64) (directory, error) {
	order := parser.file.order
	countBytes, entryBytes, placeBytes, placeKind := int64(2), int64(12), int64(4), uint16(4)
	if parser.file.isBig {
		countBytes, entryBytes, placeBytes, placeKind = 8, 20, 8, 16
	}
	raw, err := parser.bytes(at, countBytes)
	if err != nil {
		return directory{}, err
	}
	count := uint64(0)
	if parser.file.isBig {
		count = order.Uint64(raw)
	} else {
		count = uint64(order.Uint16(raw))
	}
	if count > maxEntries {
		return directory{}, damaged("a page has too many tags")
	}
	bytes := countBytes + int64(count)*entryBytes + placeBytes
	if raw, err = parser.bytes(at, bytes); err != nil {
		return directory{}, err
	}
	parser.entries = parser.entries[:0]
	for start := countBytes; start < bytes-placeBytes; start += entryBytes {
		parser.entries = append(parser.entries, parser.entry(raw[start:], at+start))
	}
	next, err := wholeNumber(order, placeKind, raw[bytes-placeBytes:])
	return directory{entries: parser.entries, bytes: bytes, next: next}, err
}

// entry reads an entry that lies at a place of the file. A few values are in the entry itself,
// more are elsewhere. If an entry cannot be right, its value is said to be at the end of the file,
// where nothing can be read. So whoever needs it gets an error, and does not take it for missing.
func (parser *parser) entry(raw []byte, at int64) entry {
	order, size := parser.file.order, uint64(parser.file.size)
	var count, place uint64
	inside := uint64(4)
	if parser.file.isBig {
		inside = 8
		count, place = order.Uint64(raw[4:]), order.Uint64(raw[12:])
	} else {
		count, place = uint64(order.Uint32(raw[4:])), uint64(order.Uint32(raw[8:]))
	}
	kind := order.Uint16(raw[2:])
	if int(kind) >= len(kindBytes) {
		kind = 0
	}
	switch bytes := uint64(kindBytes[kind]); {
	case bytes == 0 || count > size:
		count, place = 1, size
	case count == 0:
		place = size
	case count <= inside/bytes:
		place = uint64(at) + 4 + inside
	}
	return entry{tag: order.Uint16(raw), kind: kind, count: int64(count), at: int64(min(place, size))}
}

// all goes through the entries with a tag. Descriptions can occur more than once.
func (directory directory) all(tag uint16) iter.Seq[entry] {
	return func(yield func(entry) bool) {
		for _, entry := range directory.entries {
			if entry.tag == tag && !yield(entry) {
				return
			}
		}
	}
}

// descriptions returns the texts about a page. tifffile writes two, and nobody more than a few.
func (directory directory) descriptions() []entry {
	descriptions := slices.Collect(directory.all(tagDescription))
	return descriptions[:min(len(descriptions), 4)]
}

// find returns the first entry with a tag.
func (directory directory) find(tag uint16) (entry, bool) {
	for entry := range directory.all(tag) {
		return entry, true
	}
	return entry{}, false
}
