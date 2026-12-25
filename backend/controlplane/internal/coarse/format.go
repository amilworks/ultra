package coarse

import (
	"encoding/binary"
	"math"
	"math/bits"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// limit is 3.4e38 as a 32-bit float has it. The engine compares with this number too.
const limit = float64(float32(3.4e38))

// format is how samples lie in memory, prepared for reading and writing them.
type format struct {
	number    samples.Number
	bytes     int
	bigEndian bool
	// noData is NaN if there is no such code. No number equals it.
	noData float64
	// missing is what is written for a block without a value.
	missing uint64
}

func formatOf(numbers Numbers) format {
	format := format{
		number:    numbers.Type,
		bytes:     int(numbers.Type.Bytes()),
		bigEndian: numbers.Order == binary.BigEndian,
		noData:    math.NaN(),
	}
	if numbers.NoData != nil {
		format.noData = *numbers.NoData
	}
	// These bits are f32::NAN and f64::NAN in Rust. math.NaN has others.
	switch numbers.Type {
	case samples.Float32:
		// A file of 32-bit floats cannot hold its own code more exactly than its samples.
		format.noData = float64(float32(format.noData))
		format.missing = 0x7fc00000
	case samples.Float64:
		format.missing = 0x7ff8000000000000
	default:
		// Without a code no whole number is missing, and nothing else is written.
		if numbers.NoData != nil {
			format.missing = format.encode(format.noData)
		}
	}
	return format
}

// isKnown reports whether a sample has a value.
func (format *format) isKnown(value float64) bool {
	return math.Abs(value) < limit && value != format.noData
}

// isEnough reports whether a block has a value if so many of its samples have one. "Half" is a
// little less than that, as in Rust.
func isEnough(known, all int) bool {
	return float64(known) >= float64(all)*0.499
}

// littleEndian returns a row with its bytes in this order: the row itself or a copy in spare.
func (format *format) littleEndian(row, spare []byte) []byte {
	if !format.bigEndian || format.bytes == 1 {
		return row
	}
	little, big := binary.LittleEndian, binary.BigEndian
	switch format.bytes {
	case 2:
		for i := 0; i < len(row); i += 2 {
			little.PutUint16(spare[i:], big.Uint16(row[i:]))
		}
	case 4:
		for i := 0; i < len(row); i += 4 {
			little.PutUint32(spare[i:], big.Uint32(row[i:]))
		}
	case 8:
		for i := 0; i < len(row); i += 8 {
			little.PutUint64(spare[i:], big.Uint64(row[i:]))
		}
	}
	return spare[:len(row)]
}

// inOrder does the same with the bits of one sample.
func (format *format) inOrder(sample uint64) uint64 {
	if !format.bigEndian {
		return sample
	}
	return bits.ReverseBytes64(sample) >> (64 - 8*format.bytes)
}

// decode converts little-endian samples. Those of 64 bits are rounded.
func (format *format) decode(into []float64, row []byte) {
	order := binary.LittleEndian
	switch format.number {
	case samples.Uint8:
		for i := range into {
			into[i] = float64(row[i])
		}
	case samples.Int8:
		for i := range into {
			into[i] = float64(int8(row[i]))
		}
	case samples.Uint16:
		for i := range into {
			into[i] = float64(order.Uint16(row[2*i:]))
		}
	case samples.Int16:
		for i := range into {
			into[i] = float64(int16(order.Uint16(row[2*i:])))
		}
	case samples.Uint32:
		for i := range into {
			into[i] = float64(order.Uint32(row[4*i:]))
		}
	case samples.Int32:
		for i := range into {
			into[i] = float64(int32(order.Uint32(row[4*i:])))
		}
	case samples.Uint64:
		for i := range into {
			into[i] = float64(order.Uint64(row[8*i:]))
		}
	case samples.Int64:
		for i := range into {
			into[i] = float64(int64(order.Uint64(row[8*i:])))
		}
	case samples.Float32:
		for i := range into {
			into[i] = float64(math.Float32frombits(order.Uint32(row[4*i:])))
		}
	case samples.Float64:
		for i := range into {
			into[i] = math.Float64frombits(order.Uint64(row[8*i:]))
		}
	}
}

// encode returns the bits of the sample with this value. A number that rounding has pushed out
// of the range of 64 bits becomes the largest, whatever the machine would make of it.
func (format *format) encode(value float64) uint64 {
	switch {
	case format.number == samples.Float32:
		return uint64(math.Float32bits(float32(value)))
	case format.number == samples.Float64:
		return math.Float64bits(value)
	case value < 1<<63:
		return uint64(int64(value))
	case format.number == samples.Int64:
		return math.MaxInt64
	case value < 1<<64:
		return uint64(value)
	default:
		return math.MaxUint64
	}
}

// put writes the bits of a sample, little-endian.
func (format *format) put(into []byte, sample uint64) {
	switch format.bytes {
	case 1:
		into[0] = byte(sample)
	case 2:
		binary.LittleEndian.PutUint16(into, uint16(sample))
	case 4:
		binary.LittleEndian.PutUint32(into, uint32(sample))
	case 8:
		binary.LittleEndian.PutUint64(into, sample)
	}
}
