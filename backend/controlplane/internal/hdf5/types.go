package hdf5

import (
	"encoding/binary"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// class is what the elements of a data set are.
type class uint8

const (
	classWhole     class = 0
	classFloat     class = 1
	classText      class = 3
	classBits      class = 4
	classReference class = 7
	classEnum      class = 8
	classVariable  class = 9
)

// elements is the type of the elements of a data set or an attribute.
type elements struct {
	class class
	bytes int64 // of one of them
	// number is the type of a plain number, or 0 if it is none. One with 16 bits and a point becomes one
	// with 32 bits, which can hold each of them.
	number samples.Number
	isHalf bool
	order  binary.ByteOrder
	// isNamed means that a number stands for a word from a list, such as true and false.
	isNamed bool
	// isText means that an element of any length is a text. The others are lists.
	isText bool
	// padding is how a text ends that is shorter than its room.
	padding uint64
}

// float is where the parts of a number with a point are.
type float struct{ bits, sign, exponentAt, exponentBits, mantissaAt, mantissaBits, bias uint64 }

// floats are the types that every processor has.
var floats = map[int64]float{
	2: {16, 15, 10, 5, 0, 10, 15},
	4: {32, 31, 23, 8, 0, 23, 127},
	8: {64, 63, 52, 11, 0, 52, 1023},
}

var wholes = map[int64][2]samples.Number{
	1: {samples.Uint8, samples.Int8},
	2: {samples.Uint16, samples.Int16},
	4: {samples.Uint32, samples.Int32},
	8: {samples.Uint64, samples.Int64},
}

// elements reads the message about a type.
func (cursor *cursor) elements() elements {
	first := cursor.number(1)
	flags := cursor.number(3)
	found := elements{class: class(first & 15), bytes: cursor.size(4), order: binary.LittleEndian}
	if version := first >> 4; version < 1 || version > 5 {
		cursor.err = unsupported("a type of a later version")
	}
	isBig := flags&1 != 0
	switch found.class {
	case classWhole, classBits:
		// Some of the bits may have no meaning. Such numbers would have to be converted.
		offset, precision := cursor.number(2), cursor.number(2)
		if both, ok := wholes[found.bytes]; ok && offset == 0 && precision == uint64(8*found.bytes) {
			hasSign := found.class == classWhole && flags>>3&1 != 0
			if found.number = both[0]; hasSign {
				found.number = both[1]
			}
		}
	case classFloat:
		isBig = flags&0x41 == 1
		offset := cursor.number(2)
		parts := float{
			bits: cursor.number(2), sign: flags >> 8 & 0xff,
			exponentAt: cursor.number(1), exponentBits: cursor.number(1),
			mantissaAt: cursor.number(1), mantissaBits: cursor.number(1), bias: cursor.number(4),
		}
		const isNormal = 2 // The first digit is always 1, and left out.
		if known, ok := floats[found.bytes]; ok && parts == known && offset == 0 && flags>>4&3 == isNormal &&
			flags&0x40 == 0 {
			found.number, found.isHalf = samples.Float32, found.bytes == 2
			if found.bytes == 8 {
				found.number = samples.Float64
			}
		}
	case classText:
		found.padding = flags & 15
	case classVariable:
		found.isText = flags&15 == 1
		found.padding = flags >> 4 & 15
	case classEnum:
		named := cursor.elements()
		if named.class == classWhole && named.bytes == found.bytes {
			found.number, found.order, found.isNamed = named.number, named.order, true
		}
		return found
	}
	if isBig {
		found.order = binary.BigEndian
	}
	return found
}

// shape reads the message about the shape of a data set or an attribute. It is nil if there are no
// elements, and empty if there is one. limits are the most that an axis can grow to, or -1 if there is
// no end.
func (cursor *cursor) shape() (shape, limits []int64) {
	version := cursor.number(1)
	rank, flags := cursor.size(1), cursor.number(1)
	switch version {
	case 1:
		cursor.take(5)
	case 2:
		if cursor.number(1) == 2 {
			return nil, nil
		}
	default:
		cursor.err = unsupported("a shape of a later version")
	}
	if rank > maxRank {
		cursor.err = damaged("a shape has too many axes")
	}
	if cursor.err != nil {
		return nil, nil
	}
	shape = make([]int64, rank)
	for axis := range shape {
		if shape[axis] = cursor.length(); shape[axis] < 0 {
			cursor.err = damaged("an axis has no length")
		}
	}
	limits = shape
	if flags&1 != 0 {
		limits = make([]int64, rank)
		for axis := range limits {
			limits[axis] = cursor.length()
		}
	}
	return shape, limits
}
