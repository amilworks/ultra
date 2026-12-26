package filters

import "math"

// unpackDifferences undoes the filter that the library calls scale-offset. Numbers are stored as their
// differences to the smallest one, with as few bits as the largest difference needs. Those with a point have
// been rounded before, to a number of digits.
func unpackDifferences(packed []byte, most int64, settings settings) ([]byte, error) {
	const (
		header    = 21
		roundsOff = 0 // the only way for numbers with a point
		classReal = 1
	)
	way, digits, count, isReal := settings.at(0), int32(settings.at(1)), uint64(settings.at(2)), settings.at(3) == classReal
	element, isBig, hasFill := int(settings.at(4)), settings.at(6) == 1, settings.at(7) == 1
	if len(packed) < header || element != 1 && element != 2 && element != 4 && element != 8 ||
		isReal && (way != roundsOff || element < 4) {
		return nil, ErrBroken
	}
	size := count * uint64(element)
	if size > uint64(most) {
		return nil, ErrBroken
	}
	bits, smallest := uint(little.Uint32(packed)), little.Uint64(packed[5:])
	packed = packed[header:]
	full := uint(8 * element)
	if bits > full || uint64(bits)*count > 8*uint64(len(packed)) {
		return nil, ErrBroken
	}
	fill := uint64(settings.at(8)) | uint64(settings.at(9))<<32
	missing := uint64(1)<<bits - 1 // All bits are set where nobody has written a number.
	scale := math.Pow10(int(digits))
	scale32 := float32(scale)
	reader := bitReader{data: packed}
	data := make([]byte, size)
	for at := 0; at < len(data); at += element {
		number := uint64(0)
		if high := bits / 2; bits > 0 {
			number = uint64(reader.bits(high))<<(bits-high) | uint64(reader.bits(bits-high))
		}
		switch {
		case bits == full: // They are stored as they are.
			number = swapped(number, element)
		case hasFill && number == missing:
			number = fill
		case isReal && element == 4:
			number = uint64(math.Float32bits(float32(number)/scale32 + math.Float32frombits(uint32(smallest))))
		case isReal:
			number = math.Float64bits(float64(number)/scale + math.Float64frombits(smallest))
		default:
			number += smallest
		}
		for i := range element {
			if isBig {
				data[at+element-1-i] = byte(number >> (8 * i))
			} else {
				data[at+i] = byte(number >> (8 * i))
			}
		}
	}
	return data, nil
}

// swapped has the bytes of a number in the other order.
func swapped(number uint64, element int) uint64 {
	other := uint64(0)
	for range element {
		other = other<<8 | number&0xff
		number >>= 8
	}
	return other
}
