package video

import (
	"bytes"
	"encoding/binary"
	"errors"
)

func isDamaged(err error) bool { return errors.Is(err, ErrDamaged) }

// Stills says how pictures are stored that no decoder of a browser takes.
type Stills struct {
	// IsPacked means that each is a JPEG or PNG file. Otherwise it consists of rows of plain samples.
	IsPacked bool
	// Bits is the size of a pixel: 8 for grey or a number in the palette, 24 or 32 for red, green and blue.
	Bits int
	// Palette has a red, a green and a blue for each number. It is nil if the numbers are grey.
	Palette []byte
	// IsUpsideDown means that the last row comes first.
	IsUpsideDown bool
	// order says which bytes of a pixel are its red, green and blue.
	order [3]int
	// row is how far a row is from the next one.
	row int64
}

// stillsOf reads the kinds of stills that MOV files have.
func stillsOf(name string, about []byte, width, height int64) (*Stills, bool) {
	switch name {
	case "jpeg", "png ":
		return &Stills{IsPacked: true}, true
	case "raw ":
		switch depth := binary.BigEndian.Uint16(about[74:]); depth {
		case 24:
			return &Stills{Bits: 24, order: [3]int{0, 1, 2}}, true
		case 32:
			return &Stills{Bits: 32, order: [3]int{1, 2, 3}}, true
		case 40:
			// Grey, of which QuickTime says 32 more bits than there are, and 0 is white.
			palette := make([]byte, 3*256)
			for i := range palette {
				palette[i] = byte(255 - i/3)
			}
			return &Stills{Bits: 8, Palette: palette}, true
		}
	}
	return nil, false
}

// setPalette takes colours as blue, green, red and nothing. Without any, the numbers are grey.
func (stills *Stills) setPalette(colours []byte) {
	palette, isPlain := make([]byte, 0, 3*256), len(colours) == 4*256 || len(colours) == 0
	for ; len(colours) > 0; colours = colours[4:] {
		number := byte(len(palette) / 3)
		blue, green, red := colours[0], colours[1], colours[2]
		isPlain = isPlain && blue == number && green == number && red == number
		palette = append(palette, red, green, blue)
	}
	if !isPlain {
		stills.Palette = palette
	}
}

// IsGrey reports whether one channel is enough. What a packed picture has is known when it is opened.
func (stills *Stills) IsGrey() bool {
	for i := 0; i+2 < len(stills.Palette); i += 3 {
		if stills.Palette[i] != stills.Palette[i+1] || stills.Palette[i] != stills.Palette[i+2] {
			return false
		}
	}
	return stills.Bits == 8
}

// check finds out how long the rows are, and makes sure that every picture of plain samples is there in full.
// Rows are filled up to a multiple of 4 bytes, but some programs do it only to 2, or not at all.
func (stills *Stills) check(file *File) error {
	if stills.IsPacked {
		return nil
	}
	size := file.Frames[0].Size
	for _, frame := range file.Frames {
		size = min(size, frame.Size)
	}
	filled := func(unit int64) int64 { return (file.Width*int64(stills.Bits/8) + unit - 1) / unit * unit }
	stills.row = filled(4)
	for _, unit := range []int64{4, 2, 1} {
		if filled(unit)*file.Height == size {
			stills.row = filled(unit)
			break
		}
	}
	if size < stills.row*file.Height {
		return damaged("a picture is too small")
	}
	return nil
}

// Bytes is how many of its bytes a picture of plain samples needs. Some have more, which mean nothing.
func (stills *Stills) Bytes(height int64) int64 { return stills.row * height }

// Planes makes the samples of a picture out of its bytes, in the order channel, row, column. It is only for
// pictures of plain samples.
func (stills *Stills) Planes(from []byte, width, height int64) ([]byte, error) {
	row, area := stills.row, width*height
	if stills.IsPacked || int64(len(from)) < row*height {
		return nil, damaged("a picture is too small")
	}
	channels := int64(3)
	if stills.IsGrey() {
		channels = 1
	}
	planes := make([]byte, channels*area)
	pixel := int64(stills.Bits / 8)
	for y := range height {
		at := y
		if stills.IsUpsideDown {
			at = height - 1 - y
		}
		line := from[at*row : at*row+width*pixel]
		for channel := range channels {
			into := planes[channel*area+y*width:][:width]
			switch {
			case stills.Bits == 8 && stills.Palette == nil:
				copy(into, line)
			case stills.Bits == 8:
				for x, number := range line {
					// Numbers without a colour are black.
					if place := 3*int(number) + int(channel); place < len(stills.Palette) {
						into[x] = stills.Palette[place]
					}
				}
			default:
				place := int64(stills.order[channel])
				for x := range into {
					into[x] = line[int64(x)*pixel+place]
				}
			}
		}
	}
	return planes, nil
}

// Packed returns the JPEG or PNG file of a picture. Most cameras leave the tables of Huffman codes out of
// it, because they are always those of the standard, and a decoder does not know that.
func (stills *Stills) Packed(from []byte) []byte {
	if len(from) < 4 || from[0] != 0xff || from[1] != 0xd8 {
		return from
	}
	for rest := from[2:]; len(rest) >= 4 && rest[0] == 0xff; {
		marker, length := rest[1], 2+int(binary.BigEndian.Uint16(rest[2:]))
		const tables, begins = 0xc4, 0xda
		if marker == tables || length > len(rest) {
			return from
		}
		if marker == begins {
			at := len(from) - len(rest)
			return bytes.Join([][]byte{from[:at], standardTables(), from[at:]}, nil)
		}
		rest = rest[length:]
	}
	return from
}

// standardTables are the tables of ITU-T T.81, annex K.3, as a part of a JPEG file.
func standardTables() []byte {
	table := func(class byte, counts [16]byte, values []byte) []byte {
		return append(append([]byte{class}, counts[:]...), values...)
	}
	dc := []byte{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
	content := bytes.Join([][]byte{
		table(0x00, [16]byte{0, 1, 5, 1, 1, 1, 1, 1, 1}, dc),
		table(0x10, [16]byte{0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d}, standardLight),
		table(0x01, [16]byte{0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1}, dc),
		table(0x11, [16]byte{0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77}, standardColour),
	}, nil)
	return append([]byte{0xff, 0xc4, byte((len(content) + 2) >> 8), byte(len(content) + 2)}, content...)
}

var standardLight = []byte{
	0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
	0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
	0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
	0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
	0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
	0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
	0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
	0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
	0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
	0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
	0xf9, 0xfa,
}

var standardColour = []byte{
	0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
	0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
	0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
	0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
	0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
	0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
	0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
	0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
	0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
	0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
	0xf9, 0xfa,
}
