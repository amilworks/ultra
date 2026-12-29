// Package coarse makes the coarser levels of a picture that has only one: which levels it
// gets, and their samples.
//
// The rules are those of engine/docs/picture.md, "Coarser levels that we write" and "Missing
// samples". The module lens_core::pyramid has them in Rust, and both give the same numbers,
// bit by bit.
//
// A sample is missing if it is not a finite number, if its size is 3.4e38 or more, or if it
// equals the code for "no data". A block in which less than half of the samples have a value
// is missing as a whole. That is written as NaN, and in whole numbers as the code for "no
// data". In all other blocks only the samples with a value count. Samples beyond the end of an
// axis are not missing. They do not exist.
package coarse

import (
	"encoding/binary"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// Rule says how the samples that one coarser sample covers become one.
type Rule uint8

const (
	// Average is for measured values. Whole numbers are rounded once, halves up. Those of 64
	// bits are converted to float64 first.
	Average Rule = iota
	// MostFrequent is for labels, because the average of two labels is a third one. On a tie
	// the smallest label wins.
	MostFrequent
)

// Numbers says how samples lie in memory.
type Numbers struct {
	Type samples.Number
	// Order is not needed for samples of one byte.
	Order binary.ByteOrder
	// NoData is the code that means "no data", nil if there is none. Whole numbers of 64 bits
	// are compared with it as float64.
	NoData *float64
}

// Reduce fills into with samples of a coarser level, little-endian. base holds all samples of
// level 0 that they cover, row by row and plane by plane without gaps. size is that of base in
// samples along x, y and z. The first block begins where base does. At the end of an axis a
// block may be cut short, and then it has the samples that are there.
//
// It needs memory for a few rows, and for labels eight bytes for each sample of a block.
//
// It panics if base or into is too short for that, or if the order of the bytes is missing.
func Reduce(into, base []byte, numbers Numbers, size, factor [3]int64, rule Rule) {
	var level [3]int64
	for axis := range size {
		if size[axis] < 1 {
			return
		}
		factor[axis] = max(min(factor[axis], size[axis]), 1)
		level[axis] = blocks(size[axis], factor[axis])
	}
	bytes := numbers.Type.Bytes()
	if !holds(base, size, bytes) || !holds(into, level, bytes) {
		panic("coarse: base or into is too short")
	}
	if numbers.Order == nil && bytes > 1 {
		panic("coarse: the order of the bytes is missing")
	}
	reduce := reducer(numbers, size[0], factor[0], rule)
	line, reduced := size[0]*bytes, level[0]*bytes
	plane := size[1] * line
	for z := int64(0); z < size[2]; z += factor[2] {
		for y := int64(0); y < size[1]; y += factor[1] {
			reduce(into[:reduced], rows{
				base:   base[z*plane+y*line:],
				length: int(line),
				line:   int(line),
				plane:  int(plane),
				lines:  int(min(factor[1], size[1]-y)),
				planes: int(min(factor[2], size[2]-z)),
			})
			into = into[reduced:]
		}
	}
}

// holds reports whether a buffer is long enough for so many samples. It divides because their
// product may not fit into 64 bits.
func holds(buffer []byte, size [3]int64, bytes int64) bool {
	left := int64(len(buffer)) / bytes
	for _, length := range size {
		left /= length
	}
	return left > 0
}

// reducer chooses what turns all rows that a row of blocks covers into one. size and factor are
// those along x.
func reducer(numbers Numbers, size, factor int64, rule Rule) func(into []byte, rows rows) {
	format := formatOf(numbers)
	switch {
	case rule == MostFrequent:
		return newLabels(format, factor).reduce
	case numbers.NoData == nil && format.bytes <= 2:
		return newLanes(format, size, factor).reduce
	default:
		return newAverages(format, size, factor).reduce
	}
}
