package filters

const (
	bitsLZ4       = 2
	bitsZstandard = 3
)

// unpackBits undoes bitshuffle, which puts the bits of numbers next to each other and can pack them, too.
// It does so with blocks of numbers. What is left at the end, fewer than 8 of them, stays as it is.
func unpackBits(packed []byte, most int64, settings settings) ([]byte, error) {
	const (
		header    = 12
		usual     = 8192 // bytes in a block, if nobody says anything
		leastRows = 128
	)
	element, block, way := int(settings.at(2)), int(settings.at(3)), settings.at(4)
	if element == 0 || int64(element) > most {
		return nil, ErrBroken
	}
	size, growth := uint64(len(packed)), uint64(1)
	switch way {
	case 0:
	case bitsLZ4, bitsZstandard:
		if len(packed) < header {
			return nil, ErrBroken
		}
		size, block = big.Uint64(packed), int(big.Uint32(packed[8:]))/element
		packed = packed[header:]
		if growth = lz4Growth; way == bitsZstandard {
			growth = zstdGrowth
		}
	default:
		return nil, ErrBroken
	}
	data, err := buffer(size, most, packed, growth)
	if err != nil {
		return nil, err
	}
	if block == 0 {
		block = max(usual/element&^7, leastRows)
	}
	if block%8 != 0 {
		return nil, ErrBroken
	}
	numbers := cap(data) / element
	block = min(block, numbers&^7)
	room, turned := make([]byte, 0, block*element), make([]byte, block*element)
	for left := numbers &^ 7; left > 0; left -= block {
		block = min(block, left)
		count := block * element
		into := room[:0]
		if way == 0 {
			into, packed = packed[:count], packed[count:]
		} else {
			var part []byte
			if part, packed, err = sized(packed, big.Uint32); err != nil {
				return nil, err
			}
			unpackPart := appendLZ4
			if way == bitsZstandard {
				unpackPart = appendExactZstandard
			}
			if into, err = unpackPart(into, part, count); err != nil {
				return nil, err
			}
		}
		data = data[:len(data)+count]
		joinBits(data[len(data)-count:], into, turned[:count], element)
	}
	rest := cap(data) - len(data)
	if rest > len(packed) {
		return nil, ErrBroken
	}
	return append(data, packed[:rest]...), nil
}
