package coarse

import (
	"bytes"
	"encoding/binary"
	"slices"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// labels finds the most frequent number of each block. Labels lie in large areas. So it looks
// first whether many blocks have only one number, and looks closer where they do not.
type labels struct {
	format format
	// width is that of a block, in bytes.
	width int
	block []uint64
}

func newLabels(format format, factor int64) *labels {
	return &labels{format: format, width: int(factor) * format.bytes}
}

func (labels *labels) reduce(into []byte, rows rows) {
	size := labels.format.bytes
	count := len(into) / size
	if haveOneNumber(rows, size) {
		// One sample can stand for all.
		rows.length, rows.lines, rows.planes = size, 1, 1
	} else if count > 1 {
		half := count / 2
		border := half * labels.width
		labels.reduce(into[:half*size], rows.part(0, border))
		labels.reduce(into[half*size:], rows.part(border, rows.length))
		return
	}
	labels.gather(rows)
	label := labels.mostFrequent()
	for ; len(into) > 0; into = into[size:] {
		labels.format.put(into, label)
	}
}

// haveOneNumber reports whether all samples are the same. Each has so many bytes.
func haveOneNumber(rows rows, size int) bool {
	first := rows.base[:rows.length]
	if !bytes.Equal(first[size:], first[:len(first)-size]) {
		return false
	}
	for row := range rows.all {
		if !bytes.Equal(row, first) {
			return false
		}
	}
	return true
}

// gather fills the block with the bits of all samples in these rows.
func (labels *labels) gather(rows rows) {
	order, size := binary.LittleEndian, labels.format.bytes
	block := slices.Grow(labels.block[:0], rows.count()*rows.length/size)
	for row := range rows.all {
		for ; len(row) > 0; row = row[size:] {
			var bits uint64
			switch size {
			case 1:
				bits = uint64(row[0])
			case 2:
				bits = uint64(order.Uint16(row))
			case 4:
				bits = uint64(order.Uint32(row))
			case 8:
				bits = order.Uint64(row)
			}
			bits = labels.format.inOrder(bits)
			if bits == labels.sign() && labels.format.number.IsFloat() {
				bits = 0 // As a number, minus zero is the same as zero.
			}
			block = append(block, bits)
		}
	}
	labels.block = block
}

// mostFrequent returns the bits of the label that the block becomes. It sorts the block.
func (labels *labels) mostFrequent() uint64 {
	block := labels.block
	if label, ok := majority(block); ok && labels.isKnown(label) {
		return label
	}
	all, known, most, label := len(block), 0, 0, uint64(0)
	slices.Sort(block)
	for len(block) > 0 {
		next, count := block[0], 1
		for count < len(block) && block[count] == next {
			count++
		}
		block = block[count:]
		if !labels.isKnown(next) {
			continue
		}
		known += count
		if count > most || count == most && labels.rank(next) < labels.rank(label) {
			most, label = count, next
		}
	}
	if !isEnough(known, all) {
		return labels.format.missing
	}
	return label
}

// majority returns the number that more than half of the samples have, if there is one. It is
// what remains when two samples with different numbers are taken away again and again. That is
// much faster than counting every number.
func majority(block []uint64) (number uint64, ok bool) {
	left := 0
	for _, bits := range block {
		switch {
		case left == 0:
			number, left = bits, 1
		case bits == number:
			left++
		default:
			left--
		}
	}
	count := 0
	for _, bits := range block {
		if bits == number {
			count++
		}
	}
	return number, 2*count > len(block)
}

func (labels *labels) isKnown(bits uint64) bool {
	var sample [8]byte
	var value [1]float64
	labels.format.put(sample[:], bits)
	labels.format.number.Decode(value[:], sample[:])
	return labels.format.isKnown(value[0])
}

// rank turns the bits of samples into whole numbers that are in the same order as the samples.
func (labels *labels) rank(bits uint64) uint64 {
	switch labels.format.number {
	case samples.Uint8, samples.Uint16, samples.Uint32, samples.Uint64:
		return bits
	case samples.Float32, samples.Float64:
		if bits >= labels.sign() {
			// Negative floats become smaller as their bits become larger.
			return 2*labels.sign() - bits
		}
	}
	return bits ^ labels.sign()
}

// sign is the highest bit of a sample.
func (labels *labels) sign() uint64 {
	return 1 << (8*labels.format.bytes - 1)
}
