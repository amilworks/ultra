package filters

import "math/bits"

// unpackSZIP undoes the filter of that name. It is the lossless packing of the space agencies, CCSDS
// 121.0-B. Numbers are replaced by their differences to the ones before, which are small if neighbours are
// alike. They are packed in blocks, each in the way that is the shortest for it.
func unpackSZIP(packed []byte, most int64, settings settings) ([]byte, error) {
	const (
		header           = 4
		highestByteFirst = 16
		hasDifferences   = 32
		mostGrowth       = 1 << 12 // a line of 4096 numbers from less than three bytes
	)
	flags, block, width, line := settings.at(0), int(settings.at(1)), settings.at(2), int(settings.at(3))
	if len(packed) < header || block < 2 || block > 32 || block%2 != 0 || line < 1 || line > 1<<12 {
		return nil, ErrBroken
	}
	size := int(little.Uint32(packed))
	packed = packed[header:]
	if _, err := buffer(uint64(size), most, packed, mostGrowth); err != nil {
		return nil, err
	}
	// Longer numbers are packed as bytes: all the first ones, then all the second ones, and so on.
	parts := 1
	switch width {
	case 8, 16:
	case 32, 64:
		parts, width = int(width/8), 8
	default:
		return nil, ErrBroken
	}
	element := int(width / 8)
	numbers := size / element
	if numbers*element != size {
		return nil, ErrBroken
	}
	data := make([]byte, 0, size)
	reader := bitReader{data: packed}
	// Each line begins anew. Blocks have a full length, and what is too much at the end of a line is left out.
	blocks := (line-1)/block + 1
	room := make([]uint32, blocks*block)
	for numbers > 0 {
		wanted := min(line, numbers)
		samples := room[:((wanted-1)/block+1)*block]
		if !reader.line(samples, block, blocks, uint(width), flags&hasDifferences != 0) {
			return nil, ErrBroken
		}
		for _, sample := range samples[:wanted] {
			switch {
			case element == 1:
				data = append(data, byte(sample))
			case flags&highestByteFirst != 0:
				data = append(data, byte(sample>>8), byte(sample))
			default:
				data = append(data, byte(sample), byte(sample>>8))
			}
		}
		numbers -= wanted
	}
	if parts > 1 {
		joined := make([]byte, size)
		joinBytes(joined, data, parts)
		return joined, nil
	}
	return data, nil
}

// bitReader reads bits, the highest of a byte first. After the end there are only zeros.
type bitReader struct {
	data []byte
	// next are the bits that come next, the first one highest, and count is how many there are.
	next  uint64
	count uint
	// isOver means that more was read than there is.
	isOver bool
}

func (reader *bitReader) fill() {
	for reader.count <= 56 && len(reader.data) > 0 {
		reader.next |= uint64(reader.data[0]) << (56 - reader.count)
		reader.count += 8
		reader.data = reader.data[1:]
	}
}

// bits reads a number of up to 32 bits.
func (reader *bitReader) bits(count uint) uint32 {
	if reader.count < count {
		reader.fill()
		if reader.count < count {
			reader.isOver, reader.count, reader.next = true, 0, 0
			return 0
		}
	}
	number := uint32(reader.next >> 32 >> (32 - count))
	reader.next <<= count
	reader.count -= count
	return number
}

// zeros counts the zeros before the next one, and reads that as well.
func (reader *bitReader) zeros() int {
	zeros := 0
	for {
		if found := uint(bits.LeadingZeros64(reader.next)); found < reader.count {
			reader.next <<= found + 1
			reader.count -= found + 1
			return zeros + int(found)
		}
		zeros += int(reader.count)
		reader.next, reader.count = 0, 0
		if reader.fill(); reader.count == 0 {
			reader.isOver = true
			return zeros
		}
	}
}

// line reads the numbers of a line, which are blocks of the same length. most is how many blocks a full line
// has. It reports whether that was possible.
func (reader *bitReader) line(samples []uint32, block, most int, width uint, hasDifferences bool) bool {
	nameBits := uint(3)
	if width > 8 {
		nameBits = 4
	}
	largest := uint32(1)<<width - 1
	for at := 0; at < len(samples) && !reader.isOver; {
		part := samples[at : at+block]
		// The first number of a line has nothing before it, and is there as it is.
		rest := part
		way := reader.bits(nameBits)
		isStored := way == 1<<nameBits-1
		isPaired := way == 0 && reader.bits(1) == 1
		if at == 0 && hasDifferences && !isStored {
			part[0], rest = reader.bits(width), part[1:]
		}
		at += block
		switch {
		case isStored:
			for i := range rest {
				rest[i] = reader.bits(width)
			}
		case isPaired:
			// A number stands for two small ones: their sum, and which of the pairs with that sum it is.
			for i := len(part) - len(rest); i < block && !reader.isOver; i++ {
				number := reader.zeros()
				sum := 0
				for ; number > sum; sum++ {
					number -= sum + 1
				}
				if i%2 == 0 {
					part[i] = uint32(sum - number)
					i++
				}
				part[i] = uint32(number)
			}
		case way == 0:
			// This many blocks have only zeros.
			const toTheEnd = 5
			blocks := reader.zeros() + 1
			before := at/block - 1
			if blocks == toTheEnd {
				blocks = min(most-before, 64-before%64)
			} else if blocks > toTheEnd {
				blocks--
			}
			clear(rest)
			end := at + (blocks-1)*block
			if blocks > most-before {
				return false
			}
			end = min(end, len(samples))
			clear(samples[at:end])
			at = end
		default:
			low := uint(way) - 1
			for i := range rest {
				rest[i] = uint32(reader.zeros()) << low
			}
			for i := range rest {
				rest[i] |= reader.bits(low)
			}
		}
	}
	if reader.isOver {
		return false
	}
	if hasDifferences {
		last := samples[0]
		for i, difference := range samples[1:] {
			// Even numbers go up and odd ones go down, as far as both are possible.
			switch most := min(last, largest-last); {
			case difference > 2*most:
				if last > largest-last {
					difference = largest - difference
				}
				last = difference
			case difference%2 == 0:
				last += difference / 2
			default:
				last -= difference/2 + 1
			}
			last &= largest
			samples[i+1] = last
		}
	}
	return true
}
