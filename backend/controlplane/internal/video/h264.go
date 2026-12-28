package video

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math/bits"
	"strings"
)

// coding is what a file says of its pictures before the first of them.
type coding struct {
	codec         string
	config        []byte
	width, height int64
	aspect        [2]int64
	colour        Colour
}

// readAVC reads the configuration of H.264: ISO 14496-15, section 5.3.3.1.
func readAVC(config []byte) (coding, error) {
	if len(config) < 7 || config[0] != 1 {
		return coding{}, damaged("the configuration of H.264")
	}
	units := config[6:]
	if config[5]&31 == 0 || len(units) < 2 {
		return coding{}, damaged("H.264 without parameters")
	}
	length := int(binary.BigEndian.Uint16(units))
	if length > len(units)-2 {
		return coding{}, damaged("the parameters of H.264")
	}
	picture, err := readAVCParameters(units[2 : 2+length])
	picture.codec = fmt.Sprintf("avc1.%02x%02x%02x", config[1], config[2], config[3])
	picture.config = config
	return picture, err
}

// withoutGuards leaves out the bytes that keep a unit from looking like the beginning of another one.
func withoutGuards(unit []byte) []byte {
	return bytes.ReplaceAll(unit, []byte{0, 0, 3}, []byte{0, 0})
}

// readAVCParameters reads the sequence parameters of H.264: ITU-T H.264, section 7.3.2.1.1.
func readAVCParameters(unit []byte) (coding, error) {
	in := &bitReader{from: withoutGuards(unit)}
	in.skip(8)
	profile := in.bits(8)
	in.skip(16)
	in.unsigned()
	chroma, depth, isSplit := uint32(1), uint32(8), false
	switch profile {
	case 100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135:
		if chroma = in.unsigned(); chroma == 3 {
			isSplit = in.flag()
		}
		depth = 8 + max(in.unsigned(), in.unsigned())
		in.skip(1)
		if in.flag() {
			for i := range 12 {
				if i < 8 || chroma == 3 {
					skipAVCScaling(in, i)
				}
			}
		}
	}
	in.unsigned()
	switch in.unsigned() {
	case 0:
		in.unsigned()
	case 1:
		in.skip(1)
		in.signed()
		in.signed()
		for range min(in.unsigned(), 255) {
			in.signed()
		}
	}
	in.unsigned()
	in.skip(1)
	width, rows := int64(in.unsigned())+1, int64(in.unsigned())+1
	fields := int64(1)
	if !in.flag() {
		fields = 2
		in.skip(1)
	}
	in.skip(1)
	colour := Colour{Bits: int(depth)}
	colour.Across, colour.Down = shared(chroma, isSplit)
	right, down := int64(max(colour.Across, 1)), int64(max(colour.Down, 1))*fields
	width, height := cropped(in, 16*width, 16*rows*fields, right, down)
	aspect := readUsability(in, &colour)
	if in.isOver || chroma > 3 || depth > 14 {
		return coding{}, damaged("the parameters of H.264")
	}
	return coding{width: width, height: height, aspect: aspect, colour: colour}, nil
}

func skipAVCScaling(in *bitReader, list int) {
	if !in.flag() {
		return
	}
	count, last, next := 16, int32(8), int32(8)
	if list >= 6 {
		count = 64
	}
	for range count {
		if next != 0 {
			next = (last + in.signed()) & 255
		}
		if next != 0 {
			last = next
		}
	}
}

// shared is how many pixels share a sample of the colour, across and down.
func shared(chroma uint32, isSplit bool) (across, down int) {
	switch {
	case chroma == 0 || isSplit:
		return 0, 0
	case chroma == 1:
		return 2, 2
	case chroma == 2:
		return 2, 1
	}
	return 1, 1
}

// cropped reads what is cut off at the edges, which H.264 and HEVC write alike.
func cropped(in *bitReader, width, height, right, down int64) (int64, int64) {
	if !in.flag() {
		return width, height
	}
	left, rest := int64(in.unsigned()), int64(in.unsigned())
	top, bottom := int64(in.unsigned()), int64(in.unsigned())
	return width - right*(left+rest), height - down*(top+bottom)
}

// aspects are the shapes of pixels that have a number.
var aspects = [...][2]int64{
	{1, 1}, {1, 1}, {12, 11}, {10, 11}, {16, 11}, {40, 33}, {24, 11}, {20, 11}, {32, 11}, {80, 33}, {18, 11},
	{15, 11}, {64, 33}, {160, 99}, {4, 3}, {3, 2}, {2, 1},
}

// readUsability reads the beginning of what H.264 and HEVC say alike about how pictures are meant.
func readUsability(in *bitReader, colour *Colour) (aspect [2]int64) {
	aspect = [2]int64{1, 1}
	if !in.flag() {
		return aspect
	}
	if in.flag() {
		if number := in.bits(8); number == 255 {
			aspect = [2]int64{int64(in.bits(16)), int64(in.bits(16))}
		} else if int(number) < len(aspects) {
			aspect = aspects[number]
		}
	}
	if in.flag() {
		in.skip(1)
	}
	if in.flag() {
		in.skip(3)
		colour.IsFull = in.flag()
		if in.flag() {
			colour.say(int(in.bits(8)), int(in.bits(8)), int(in.bits(8)))
		}
	}
	if aspect[0] < 1 || aspect[1] < 1 {
		return [2]int64{1, 1}
	}
	return aspect
}

// readHEVC reads the configuration of HEVC: ISO 14496-15, section 8.3.3.1.
func readHEVC(config []byte) (coding, error) {
	const header = 23
	if len(config) < header || config[0] != 1 {
		return coding{}, damaged("the configuration of HEVC")
	}
	rest := config[header:]
	for range config[header-1] {
		if len(rest) < 3 {
			break
		}
		kind, count := rest[0]&63, binary.BigEndian.Uint16(rest[1:])
		rest = rest[3:]
		for range count {
			if len(rest) < 2 || int(binary.BigEndian.Uint16(rest)) > len(rest)-2 {
				return coding{}, damaged("the parameters of HEVC")
			}
			length := int(binary.BigEndian.Uint16(rest))
			if kind == 33 {
				picture, err := readHEVCParameters(rest[2 : 2+length])
				picture.codec, picture.config = nameHEVC(config), config
				return picture, err
			}
			rest = rest[2+length:]
		}
	}
	return coding{}, damaged("HEVC without parameters")
}

// nameHEVC writes the name of the coding: ISO 14496-15, annex E.
func nameHEVC(config []byte) string {
	space := [...]string{"", "A", "B", "C"}[config[1]>>6]
	tier := "L"
	if config[1]&32 != 0 {
		tier = "H"
	}
	name := fmt.Sprintf("hvc1.%s%d.%X.%s%d", space, config[1]&31,
		bits.Reverse32(binary.BigEndian.Uint32(config[2:])), tier, config[12])
	constraints := bytes.TrimRight(config[6:12], "\x00")
	var text strings.Builder
	for _, constraint := range constraints {
		fmt.Fprintf(&text, ".%X", constraint)
	}
	return name + text.String()
}

// readHEVCParameters reads the sequence parameters of HEVC: ITU-T H.265, section 7.3.2.2.1.
func readHEVCParameters(unit []byte) (coding, error) {
	in := &bitReader{from: withoutGuards(unit)}
	in.skip(16 + 4)
	layers := int(in.bits(3))
	in.skip(1)
	skipHEVCProfile(in, layers)
	in.unsigned()
	chroma, isSplit := in.unsigned(), false
	if chroma == 3 {
		isSplit = in.flag()
	}
	width, height := int64(in.unsigned()), int64(in.unsigned())
	colour := Colour{}
	colour.Across, colour.Down = shared(chroma, isSplit)
	width, height = cropped(in, width, height, int64(max(colour.Across, 1)), int64(max(colour.Down, 1)))
	colour.Bits = 8 + int(max(in.unsigned(), in.unsigned()))
	order := int(in.unsigned()) + 4
	first := layers
	if in.flag() {
		first = 0
	}
	for i := first; i <= layers; i++ {
		in.unsigned()
		in.unsigned()
		in.unsigned()
	}
	for range 6 {
		in.unsigned()
	}
	if in.flag() && in.flag() {
		skipHEVCScaling(in)
	}
	in.skip(2)
	if in.flag() {
		in.skip(8)
		in.unsigned()
		in.unsigned()
		in.skip(1)
	}
	if !skipHEVCReferences(in) {
		return coding{}, damaged("the references of HEVC")
	}
	if in.flag() {
		for range min(in.unsigned(), 32) {
			in.skip(order + 1)
		}
	}
	in.skip(2)
	aspect := readUsability(in, &colour)
	if in.isOver || chroma > 3 || colour.Bits > 16 {
		return coding{}, damaged("the parameters of HEVC")
	}
	return coding{width: width, height: height, aspect: aspect, colour: colour}, nil
}

func skipHEVCProfile(in *bitReader, layers int) {
	in.skip(96)
	var hasProfile, hasLevel [8]bool
	for i := range layers {
		hasProfile[i], hasLevel[i] = in.flag(), in.flag()
	}
	if layers > 0 {
		in.skip(2 * (8 - layers))
	}
	for i := range layers {
		if hasProfile[i] {
			in.skip(88)
		}
		if hasLevel[i] {
			in.skip(8)
		}
	}
}

func skipHEVCScaling(in *bitReader) {
	for size := range 4 {
		step := 1
		if size == 3 {
			step = 3
		}
		for matrix := 0; matrix < 6; matrix += step {
			if !in.flag() {
				in.unsigned()
				continue
			}
			if size > 1 {
				in.signed()
			}
			for range min(64, 1<<(4+2*size)) {
				in.signed()
			}
		}
	}
}

// skipHEVCReferences skips the lists of pictures that others may refer to: ITU-T H.265, section 7.3.7. Each
// may be told as the difference to the one before, so their lengths have to be known.
func skipHEVCReferences(in *bitReader) bool {
	count, before := in.unsigned(), uint32(0)
	if count > 64 {
		return false
	}
	for i := range count {
		length := uint32(0)
		if i > 0 && in.flag() {
			in.skip(1)
			in.unsigned()
			for range before + 1 {
				if in.flag() || in.flag() {
					length++
				}
			}
		} else {
			earlier, later := in.unsigned(), in.unsigned()
			if length = earlier + later; earlier > 16 || later > 16 {
				return false
			}
			for range length {
				in.unsigned()
				in.skip(1)
			}
		}
		if before = length; length > 16 || in.isOver {
			return false
		}
	}
	return true
}
