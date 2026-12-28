package video

// bitReader reads numbers of a few bits, the highest first. After the end there are only zeros, and
// isOver is set.
type bitReader struct {
	from   []byte
	at     int
	isOver bool
}

func (in *bitReader) bit() uint32 {
	if in.at >= 8*len(in.from) {
		in.isOver = true
		return 0
	}
	bit := in.from[in.at/8] >> (7 - in.at%8) & 1
	in.at++
	return uint32(bit)
}

func (in *bitReader) flag() bool { return in.bit() == 1 }

// bits reads up to 32 of them.
func (in *bitReader) bits(count int) (value uint32) {
	for range count {
		value = value<<1 | in.bit()
	}
	return value
}

func (in *bitReader) skip(count int) {
	in.at += count
	in.isOver = in.isOver || in.at > 8*len(in.from)
}

// unsigned reads a number that begins with as many zeros as it has bits after its first one, as H.264 and
// HEVC write them. More than 31 zeros are damage.
func (in *bitReader) unsigned() uint32 {
	zeros := 0
	for !in.isOver && in.bit() == 0 {
		if zeros++; zeros > 31 {
			in.isOver = true
			return 0
		}
	}
	return 1<<zeros - 1 + in.bits(zeros)
}

// signed reads such a number that stands for 0, 1, -1, 2, -2 and so on.
func (in *bitReader) signed() int32 {
	value := in.unsigned()
	if value%2 == 1 {
		return int32(value/2) + 1
	}
	return -int32(value / 2)
}
