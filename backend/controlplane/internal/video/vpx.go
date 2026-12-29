package video

import (
	"encoding/binary"
	"fmt"
)

// readVP8 reads the size of the pictures from the first one: RFC 6386, section 9.1.
func readVP8(first []byte) (coding, error) {
	if len(first) < 10 || first[0]&1 != 0 || string(first[3:6]) != "\x9d\x01\x2a" {
		return coding{}, damaged("the first picture of VP8")
	}
	return coding{
		codec: "vp8", aspect: [2]int64{1, 1},
		width:  int64(binary.LittleEndian.Uint16(first[6:]) & 0x3fff),
		height: int64(binary.LittleEndian.Uint16(first[8:]) & 0x3fff),
		// VP8 knows no other colours.
		colour: Colour{Matrix: 6, Bits: 8, Across: 2, Down: 2},
	}, nil
}

// readVP9 reads the header of the first picture: the bitstream specification of VP9, section 6.2.
func readVP9(first []byte) (coding, error) {
	in := &bitReader{from: first}
	mark := in.bits(2)
	profile := in.bit() | in.bit()<<1
	if profile == 3 {
		in.skip(1)
	}
	isRepeated, isDependent := in.flag(), in.flag()
	in.skip(2)
	if mark != 2 || isRepeated || isDependent || in.bits(24) != 0x498342 {
		return coding{}, damaged("the first picture of VP9")
	}
	colour := Colour{Bits: 8, Across: 2, Down: 2}
	if profile >= 2 {
		colour.Bits = 10 + 2*int(in.bit())
	}
	// The spaces that VP9 knows, as ISO 23091-2 names them.
	space := in.bits(3)
	colour.Matrix = [...]int{0, 6, 1, 6, 7, 9, 0, 0}[space]
	const isRGB = 7
	if space != isRGB {
		colour.IsFull = in.flag()
		if profile%2 == 1 {
			colour.Across, colour.Down = 1+int(in.bit()), 1+int(in.bit())
			in.skip(1)
		}
	} else if profile%2 == 0 {
		return coding{}, damaged("the colours of VP9")
	} else {
		return coding{}, unsupported("VP9 with red, green and blue")
	}
	width, height := int64(in.bits(16))+1, int64(in.bits(16))+1
	if in.isOver {
		return coding{}, damaged("the first picture of VP9")
	}
	return coding{
		codec: nameVP9(int(profile), colour.Bits),
		width: width, height: height, aspect: [2]int64{1, 1}, colour: colour,
	}, nil
}

// nameVP9 writes the name of the coding. Nobody checks the level, and this one is enough for the
// largest pictures.
func nameVP9(profile, bits int) string { return fmt.Sprintf("vp09.%02d.62.%02d", profile, bits) }

// readAV1 reads the configuration of AV1, with the header of the sequence in it: the specification of
// AV1 in ISO files, section 2.3.
func readAV1(config []byte) (coding, error) {
	if len(config) < 4 || config[0] != 0x81 {
		return coding{}, damaged("the configuration of AV1")
	}
	// Each unit begins with its kind, and mostly with its length.
	for rest := config[4:]; len(rest) > 1; {
		kind, hasMore, hasLength := rest[0]>>3&15, rest[0]&4 != 0, rest[0]&2 != 0
		rest = rest[1:]
		if hasMore {
			rest = rest[1:]
		}
		length := uint64(len(rest))
		if hasLength {
			value, read := binary.Uvarint(rest)
			if read < 1 || value > uint64(len(rest)-read) {
				return coding{}, damaged("the header of AV1")
			}
			rest, length = rest[read:], value
		}
		if kind == 1 {
			picture, err := readAV1Sequence(rest[:length])
			tier := "M"
			if config[2]&128 != 0 {
				tier = "H"
			}
			picture.codec = fmt.Sprintf("av01.%d.%02d%s.%02d",
				config[1]>>5, config[1]&31, tier, picture.colour.Bits)
			picture.config = config
			return picture, err
		}
		rest = rest[length:]
	}
	return coding{}, damaged("AV1 without a header")
}

// readAV1Sequence reads the header of a sequence: the bitstream specification of AV1, section 5.5.
func readAV1Sequence(unit []byte) (coding, error) {
	in := &bitReader{from: unit}
	profile := in.bits(3)
	in.skip(1)
	isReduced := in.flag()
	if isReduced {
		in.skip(5)
	} else {
		skipAV1Points(in)
	}
	across, down := int(in.bits(4))+1, int(in.bits(4))+1
	width, height := int64(in.bits(across))+1, int64(in.bits(down))+1
	if !isReduced && in.flag() {
		in.skip(7)
	}
	in.skip(3)
	if !isReduced {
		in.skip(4)
		hasOrder := in.flag()
		if hasOrder {
			in.skip(2)
		}
		// Whether there are tools for pictures of screens: always, never, or as each picture says.
		if in.flag() || in.flag() {
			if !in.flag() {
				in.skip(1)
			}
		}
		if hasOrder {
			in.skip(3)
		}
	}
	in.skip(3)
	colour := readAV1Colour(in, profile)
	if in.isOver {
		return coding{}, damaged("the header of AV1")
	}
	return coding{width: width, height: height, aspect: [2]int64{1, 1}, colour: colour}, nil
}

func skipAV1Points(in *bitReader) {
	hasModel, delay := false, 0
	if in.flag() {
		in.skip(64)
		if in.flag() {
			in.unsigned()
		}
		if hasModel = in.flag(); hasModel {
			delay = int(in.bits(5)) + 1
			in.skip(42)
		}
	}
	hasDelays := in.flag()
	for range in.bits(5) + 1 {
		in.skip(12)
		if in.bits(5) > 7 {
			in.skip(1)
		}
		if hasModel && in.flag() {
			in.skip(2*delay + 1)
		}
		if hasDelays && in.flag() {
			in.skip(4)
		}
	}
}

func readAV1Colour(in *bitReader, profile uint32) (colour Colour) {
	colour.Bits = 8
	if in.flag() {
		colour.Bits = 10
		if profile == 2 && in.flag() {
			colour.Bits = 12
		}
	}
	isGrey := profile != 1 && in.flag()
	if in.flag() {
		colour.say(int(in.bits(8)), int(in.bits(8)), int(in.bits(8)))
	}
	if !isGrey && colour.Primaries == 1 && colour.Transfer == 13 && colour.IsRGB {
		colour.IsFull, colour.Across, colour.Down = true, 1, 1
		return colour
	}
	colour.IsFull = in.flag()
	switch {
	case isGrey:
	case profile == 0:
		colour.Across, colour.Down = 2, 2
	case profile == 1:
		colour.Across, colour.Down = 1, 1
	case colour.Bits == 12:
		if colour.Across, colour.Down = 1+int(in.bit()), 1; colour.Across == 2 {
			colour.Down = 1 + int(in.bit())
		}
	default:
		colour.Across, colour.Down = 2, 1
	}
	return colour
}
