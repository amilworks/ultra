package filters

// withoutChecksum compares the checksum behind a piece, and leaves it out.
func withoutChecksum(data []byte, _ int64, _ settings) ([]byte, error) {
	end := len(data) - ChecksumBytes
	if end < 0 {
		return nil, ErrBroken
	}
	found, right := little.Uint32(data[end:]), fletcher32(data[:end])
	// Old versions of the library had the bytes of both halves in the other order.
	swapped := right>>8&0x00ff00ff | right<<8&0xff00ff00
	if found != right && found != swapped {
		return nil, ErrChecksum
	}
	return data[:end], nil
}

// fletcher32 is the checksum of the filter with this name. It adds up numbers of two bytes, the higher
// one first.
func fletcher32(data []byte) uint32 {
	var first, second uint32
	fold := func(sum uint32) uint32 { return sum&0xffff + sum>>16 }
	for len(data) >= 2 {
		// After so many of them a sum could become too large.
		part := data[:min(len(data)&^1, 2*360)]
		data = data[len(part):]
		for i := 0; i+2 <= len(part); i += 2 {
			first += uint32(part[i])<<8 | uint32(part[i+1])
			second += first
		}
		first, second = fold(first), fold(second)
	}
	if len(data) > 0 {
		first += uint32(data[0]) << 8
		second += first
		first, second = fold(first), fold(second)
	}
	return fold(second)<<16 | fold(first)
}
