package tiff

// The codes of LZW. One below 256 is a byte, and those behind the two marks are strings of bytes.
// Codes begin with the fewest bits and get longer when the table of strings has grown.
const (
	lzwClear      = 256 // The table begins anew.
	lzwEnd        = 257
	lzwFewestBits = 9
	lzwMostBits   = 12
)

// lzwString is a string of bytes. The table holds no copy of it, because it is always the string of
// the code before and the byte behind that: a place in what is unpacked already, and a length.
type lzwString struct {
	at, length int32 // No strip or tile is too large for this, see maxBlockBytes.
}

// unpackLZW undoes LZW.
//
// An end mark should follow the bytes, but old versions of libtiff write it one bit too short if the
// last string has made the codes longer, and then it reads as one more string. So when the bytes
// are there, what is left does not count if it is no more than an end mark takes: the bits of a code
// and up to seven that fill the last byte. That is too little for a string and an end mark behind it.
// A strip that is larger than the page says is therefore still noticed.
func unpackLZW(packed []byte, size, full int64) ([]byte, error) {
	raw := make([]byte, size)
	unpacked := int64(0)
	var table [1 << lzwMostBits]lzwString
	var last lzwString
	// Every code adds a string at next. The first one has none before it, so that what it adds has the
	// number of the end mark, which never stands for a string.
	next, width := lzwEnd, lzwFewestBits
	bits, count := uint32(0), 0 // The lowest bits, as many as count says, are read and not used yet.
	for unpacked <= full+1 {
		if 8*len(packed)+count < width+8 && isWhole(unpacked, size, full) {
			break
		}
		for ; count < width && len(packed) > 0; count += 8 {
			bits, packed = bits<<8|uint32(packed[0]), packed[1:]
		}
		if count < width {
			break
		}
		count -= width
		code := int(bits>>count) & (1<<width - 1)
		if code == lzwClear {
			next, width = lzwEnd, lzwFewestBits
			continue
		}
		if code == lzwEnd || code > next {
			break
		}
		if next < len(table) {
			table[next] = lzwString{last.at, last.length + 1}
			next++
			if next+1 == 1<<width && width < lzwMostBits {
				width++
			}
		}
		last = lzwString{int32(unpacked), 1}
		if code > lzwEnd {
			from := table[code]
			last.length = from.length
			if unpacked < size {
				raw[unpacked] = raw[from.at] // First, because the string that this very code adds ends with it.
				copy(raw[unpacked+1:], raw[from.at+1:from.at+from.length])
			}
		} else if unpacked < size {
			raw[unpacked] = byte(code)
		}
		unpacked += int64(last.length)
	}
	if unpacked < size {
		return nil, damaged("a strip or tile cannot be unpacked")
	}
	if !isWhole(unpacked, size, full) {
		return nil, errSize
	}
	return raw, nil
}
