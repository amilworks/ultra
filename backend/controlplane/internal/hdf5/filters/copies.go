package filters

// These ways to pack are alike. The data consists of parts that are copied as they are, and of parts that
// say where the same bytes have been before.

// unpackLZF undoes the filter that the Python library h5py has brought with it.
func unpackLZF(packed []byte, most int64, _ settings) ([]byte, error) {
	const mostGrowth = 90 // 264 bytes from 3
	data := make([]byte, 0, min(most, int64(len(packed))*mostGrowth))
	for len(packed) > 0 {
		control := int(packed[0])
		packed = packed[1:]
		if control < 32 {
			count := control + 1
			if count > len(packed) || len(data)+count > cap(data) {
				return nil, ErrBroken
			}
			data = append(data, packed[:count]...)
			packed = packed[count:]
			continue
		}
		count := control >> 5
		if count == 7 && len(packed) > 0 {
			count += int(packed[0])
			packed = packed[1:]
		}
		if len(packed) == 0 {
			return nil, ErrBroken
		}
		count += 2
		distance := (control&31)<<8 + int(packed[0]) + 1
		packed = packed[1:]
		if distance > len(data) || len(data)+count > cap(data) {
			return nil, ErrBroken
		}
		data = again(data, distance, count)
	}
	return data, nil
}

const lz4Growth = 255

// unpackLZ4 undoes the filter of that name. The data begins with how many bytes there are, and how many
// in a block. Each block begins with how many it has when it is packed.
func unpackLZ4(packed []byte, most int64, _ settings) ([]byte, error) {
	const header = 12
	if len(packed) < header {
		return nil, ErrBroken
	}
	block := int(big.Uint32(packed[8:]))
	data, err := buffer(big.Uint64(packed), most, packed, lz4Growth)
	if err != nil {
		return nil, err
	}
	packed = packed[header:]
	for len(data) < cap(data) {
		count := min(block, cap(data)-len(data))
		var part []byte
		if part, packed, err = sized(packed, big.Uint32); err != nil || count == 0 {
			return nil, ErrBroken
		}
		if len(part) == count {
			data = append(data, part...) // It could not be packed.
		} else if data, err = appendLZ4(data, part, count); err != nil {
			return nil, err
		}
	}
	return data, nil
}

// sized takes a part from the beginning of the data, which has its size in front.
func sized(data []byte, number func([]byte) uint32) (part, rest []byte, err error) {
	const header = 4
	if len(data) < header {
		return nil, nil, ErrBroken
	}
	size := int(number(data))
	data = data[header:]
	if size > len(data) {
		return nil, nil, ErrBroken
	}
	return data[:size], data[size:], nil
}

// appendLZ4 puts what is in a block behind the data. There are count bytes, and there is room for them.
func appendLZ4(data, packed []byte, count int) ([]byte, error) {
	start, end := len(data), len(data)+count
	// length reads one of the two lengths in a control byte. If all of its bits are set, more follows.
	length := func(length byte) int {
		length &= 15
		count := int(length)
		for more := byte(255); length == 15 && more == 255; count += int(more) {
			if len(packed) == 0 {
				return end + 1 // It fits nowhere.
			}
			more, packed = packed[0], packed[1:]
		}
		return count
	}
	for len(packed) > 0 {
		control := packed[0]
		packed = packed[1:]
		count := length(control >> 4)
		if count > len(packed) || len(data)+count > end {
			return nil, ErrBroken
		}
		data = append(data, packed[:count]...)
		packed = packed[count:]
		if len(packed) == 0 {
			break // The last part of a block says nothing about bytes from before.
		}
		if len(packed) < 2 {
			return nil, ErrBroken
		}
		distance := int(little.Uint16(packed))
		packed = packed[2:]
		count = length(control) + 4
		if distance == 0 || distance > len(data)-start || len(data)+count > end {
			return nil, ErrBroken
		}
		data = again(data, distance, count)
	}
	if len(data) != end {
		return nil, ErrBroken
	}
	return data, nil
}

// appendBloscLZ does the same for the way to pack that Blosc has brought with it.
func appendBloscLZ(data, packed []byte, count int) ([]byte, error) {
	const farthest = 31<<8 + 255 // the largest distance that the control bytes can say
	start, end := len(data), len(data)+count
	if len(packed) == 0 {
		return nil, ErrBroken
	}
	for control := packed[0] & 31; ; control = packed[0] {
		packed = packed[1:]
		if control < 32 {
			count := int(control) + 1
			if count > len(packed) || len(data)+count > end {
				return nil, ErrBroken
			}
			data = append(data, packed[:count]...)
			packed = packed[count:]
		} else {
			count := int(control >> 5)
			for more := byte(255); control>>5 == 7 && more == 255; count += int(more) {
				if len(packed) == 0 {
					return nil, ErrBroken
				}
				more, packed = packed[0], packed[1:]
			}
			if len(packed) == 0 {
				return nil, ErrBroken
			}
			count += 2
			distance := int(control&31)<<8 + int(packed[0])
			packed = packed[1:]
			if distance == farthest {
				if len(packed) < 2 {
					return nil, ErrBroken
				}
				distance += int(big.Uint16(packed))
				packed = packed[2:]
			}
			distance++
			if distance > len(data)-start || len(data)+count > end {
				return nil, ErrBroken
			}
			data = again(data, distance, count)
		}
		if len(packed) == 0 {
			break
		}
	}
	if len(data) != end {
		return nil, ErrBroken
	}
	return data, nil
}
