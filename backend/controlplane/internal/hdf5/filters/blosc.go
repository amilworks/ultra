package filters

import (
	"io"

	"github.com/klauspost/compress/snappy"
)

// Flags of Blosc. The highest three bits say how the data is packed.
const (
	bloscShuffled     = 1
	bloscStored       = 2
	bloscBitsShuffled = 4
	bloscReserved     = 8
	bloscWhole        = 16 // The blocks are not split.
)

// bloscPacked puts what is in a packed part behind the data. There are count bytes, and there is room for
// them.
var bloscPacked = [8]func(data, packed []byte, count int) ([]byte, error){
	appendBloscLZ, appendLZ4, appendSnappy, appendZlib, appendExactZstandard,
}

// unpackBlosc undoes Blosc in its first version. The data is cut into blocks, and the blocks into as many
// parts as a number has bytes.
func unpackBlosc(packed []byte, most int64, _ settings) ([]byte, error) {
	const (
		header       = 16
		laterVersion = 3
		mostParts    = 16
		smallestPart = 128 // numbers
	)
	if len(packed) < header {
		return nil, ErrBroken
	}
	version, flags, element := packed[0], packed[2], int(packed[3])
	size, block, all := little.Uint32(packed[4:]), int(little.Uint32(packed[8:])), int(little.Uint32(packed[12:]))
	if version == 0 || version >= laterVersion || flags&bloscReserved != 0 || all < header || all > len(packed) {
		return nil, ErrBroken
	}
	packed = packed[:all]
	data, err := buffer(uint64(size), most, packed, zstdGrowth)
	if err != nil || size == 0 {
		return data, err
	}
	if flags&bloscStored != 0 {
		if all != header+int(size) {
			return nil, ErrBroken
		}
		return packed[header:], nil
	}
	unpackPart := bloscPacked[flags>>5]
	if block == 0 || block > int(size) || element == 0 || unpackPart == nil {
		return nil, ErrBroken
	}
	blocks := (int(size)-1)/block + 1
	if header+4*blocks > all {
		return nil, ErrBroken
	}
	// Parts never overlap. If they did, the same bytes could be unpacked again and again.
	left := all - header - 4*blocks
	isShuffled := flags&bloscShuffled != 0 && element > 1
	areBits := !isShuffled && flags&bloscBitsShuffled != 0 && block >= element
	var room, joined []byte
	if isShuffled || areBits {
		room, joined = make([]byte, 0, block), make([]byte, 2*block)
	}
	for i := range blocks {
		from, count := int(little.Uint32(packed[header+4*i:])), min(block, cap(data)-len(data))
		if from > all {
			return nil, ErrBroken
		}
		parts := 1
		if flags&bloscWhole == 0 && element <= mostParts && block/element >= smallestPart && count == block {
			parts = element
		}
		into := data
		if room != nil {
			into = room[:0]
		}
		rest := packed[from:]
		for range parts {
			var part []byte
			if part, rest, err = sized(rest, little.Uint32); err != nil {
				return nil, err
			}
			if left -= 4 + len(part); left < 0 {
				return nil, ErrBroken
			}
			if one := count / parts; len(part) == one {
				into = append(into, part...) // It could not be packed.
			} else if into, err = unpackPart(into, part, one); err != nil {
				return nil, err
			}
		}
		switch numbers := count / element; {
		case isShuffled && len(into) == count:
			data = data[:len(data)+count]
			joinBytes(data[len(data)-count:], into, element)
		case areBits && len(into) == count && numbers%8 == 0:
			end := numbers * element
			joinBits(joined[:end], into[:end], joined[block:][:end], element)
			data = append(append(data, joined[:end]...), into[end:]...)
		case room != nil:
			data = append(data, into...)
		default:
			data = into
		}
	}
	if len(data) != int(size) {
		return nil, ErrBroken
	}
	return data, nil
}

func appendSnappy(data, packed []byte, count int) ([]byte, error) {
	start := len(data)
	if size, err := snappy.DecodedLen(packed); err != nil || size != count {
		return nil, ErrBroken
	}
	if _, err := snappy.Decode(data[start:start+count], packed); err != nil {
		return nil, ErrBroken
	}
	return data[:start+count], nil
}

func appendZlib(data, packed []byte, count int) ([]byte, error) {
	inflater, err := newInflater(packed)
	if err != nil {
		return nil, ErrBroken
	}
	defer inflaters.Put(inflater)
	start := len(data)
	data = data[:start+count]
	if _, err := io.ReadFull(inflater, data[start:]); err != nil {
		return nil, ErrBroken
	}
	return data, nil
}

func appendExactZstandard(data, packed []byte, count int) ([]byte, error) {
	start := len(data)
	unpacked, err := appendZstandard(data[:start:start+count], packed)
	if err != nil || len(unpacked) != start+count {
		return nil, ErrBroken
	}
	data = data[:start+count]
	copy(data[start:], unpacked[start:]) // Mostly they are there already.
	return data, nil
}
