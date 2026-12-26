// Package filters undoes what programs do to the pieces of an array before they write them into an HDF5
// file: they put similar bytes next to each other, pack them, and add a checksum.
package filters

import (
	"encoding/binary"
	"errors"
)

var (
	// ErrBroken means that a piece cannot be unpacked.
	ErrBroken = errors.New("a piece cannot be unpacked")
	// ErrChecksum means that a piece is not what somebody has written.
	ErrChecksum = errors.New("a checksum is wrong")
)

const (
	// Checksum is the number of the filter that puts a checksum behind the data, ChecksumBytes what it needs.
	Checksum      = 3
	ChecksumBytes = 4
	// MaxSettings is how many settings of a filter can matter.
	MaxSettings = 20
)

// Filter is a step that was done to the pieces of an array.
type Filter struct {
	// ID is the number that The HDF Group has given to the filter.
	ID uint64
	// Settings are numbers that the filter has written about itself. At most MaxSettings are looked at.
	Settings []uint32
}

// undo has the filters that are known. most is how many bytes there can be afterwards.
var undo = map[uint64]func(data []byte, most int64, settings settings) ([]byte, error){
	1:        inflate,
	2:        unshuffle,
	Checksum: withoutChecksum,
	4:        unpackSZIP,
	6:        unpackDifferences,
	32000:    unpackLZF,
	32001:    unpackBlosc,
	32004:    unpackLZ4,
	32008:    unpackBits,
	32015:    unpackZstandard,
}

// IsKnown reports whether a filter can be undone.
func (filter Filter) IsKnown() bool { return undo[filter.ID] != nil }

// Undo gives back what there was before the filter. If that has more than most bytes, it is an error, or
// only the first of them are there. The data must not be used any more.
func (filter Filter) Undo(data []byte, most int64) ([]byte, error) {
	return undo[filter.ID](data, most, filter.Settings)
}

// settings are those of a filter. One that a file leaves out is 0.
type settings []uint32

func (settings settings) at(i int) uint32 {
	if i < len(settings) {
		return settings[i]
	}
	return 0
}

// buffer returns room for what a filter promises to unpack. Nothing grows by more than the factor. Data
// that claims it is broken, and gets no memory.
func buffer(size uint64, most int64, packed []byte, factor uint64) ([]byte, error) {
	if size > uint64(most) || size > uint64(len(packed))*factor {
		return nil, ErrBroken
	}
	return make([]byte, 0, size), nil
}

// again adds count bytes that are in the data already, from a distance before its end. They may reach into
// what is just being added: a distance of 1 repeats the last byte.
func again(data []byte, distance, count int) []byte {
	for count > 0 {
		part := data[len(data)-distance:]
		part = part[:min(count, distance)]
		data = append(data, part...)
		count -= len(part)
		distance += len(part) // What repeats after a distance also does after twice that.
	}
	return data
}

var little, big = binary.LittleEndian, binary.BigEndian
