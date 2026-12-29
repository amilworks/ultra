package tiff

import (
	"encoding/binary"
	"math"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/chroma"
)

// The functions here turn unpacked bytes into samples as they are handed out: whole bytes,
// little-endian, colours as red, green and blue.

var little = binary.LittleEndian

// ready makes unpacked samples ready, in place where that is possible.
func (layout *layout) ready(raw []byte, order binary.ByteOrder, colors []byte) []byte {
	if layout.bits == 1 {
		raw = singleBits(raw)
	}
	toLittleEndian(raw, order, layout.bits/8)
	if layout.bits == 16 && layout.number.IsFloat() {
		raw = widenFloats(raw)
	}
	switch layout.photometric {
	case palette:
		return lookUp(raw, colors, layout.bits)
	case yCbCr:
		convertToRGB(raw)
	}
	return raw
}

// convertToRGB replaces brightness and two colour components by red, green and blue.
func convertToRGB(samples []byte) {
	for ; len(samples) >= 3; samples = samples[3:] {
		samples[0], samples[1], samples[2] = chroma.ToRGB(samples[0], samples[1], samples[2])
	}
}

// singleBits gives every bit a byte. The highest bit of a byte is the first one.
func singleBits(raw []byte) []byte {
	samples := make([]byte, 0, 8*len(raw))
	for _, bits := range raw {
		for shift := 7; shift >= 0; shift-- {
			samples = append(samples, bits>>shift&1)
		}
	}
	return samples
}

// widenFloats turns floating point numbers of 16 bits into the same ones of 32 bits.
func widenFloats(raw []byte) []byte {
	samples := make([]byte, 0, 2*len(raw))
	for ; len(raw) >= 2; raw = raw[2:] {
		half := uint32(little.Uint16(raw))
		number := half & 0x7fff << 13 // the exponent and the fraction, but the exponent counts from another number
		switch half >> 10 & 31 {
		case 0: // zero, or so small that it has no exponent
			number = math.Float32bits(float32(half&1023) * 0x1p-24)
		case 31: // infinite, or not a number
			number += (255 - 31) << 23
		default:
			number += (127 - 15) << 23
		}
		samples = little.AppendUint32(samples, half>>15<<31|number)
	}
	return samples
}

func toLittleEndian(raw []byte, order binary.ByteOrder, bytes int64) {
	if order == binary.ByteOrder(little) {
		return
	}
	switch bytes {
	case 2:
		for ; len(raw) >= 2; raw = raw[2:] {
			little.PutUint16(raw, binary.BigEndian.Uint16(raw))
		}
	case 4:
		for ; len(raw) >= 4; raw = raw[4:] {
			little.PutUint32(raw, binary.BigEndian.Uint32(raw))
		}
	case 8:
		for ; len(raw) >= 8; raw = raw[8:] {
			little.PutUint64(raw, binary.BigEndian.Uint64(raw))
		}
	}
}

// addUp undoes predictor 2, which stores the difference to the pixel before in the same row.
// Floating point numbers are treated like whole ones of the same size.
func addUp(raw []byte, row, together, bytes int64) {
	before := together * bytes
	for ; len(raw) > 0; raw = raw[row:] {
		samples := raw[:row]
		switch bytes {
		case 1:
			for i := before; i < row; i++ {
				samples[i] += samples[i-before]
			}
		case 2:
			for i := before; i < row; i += 2 {
				little.PutUint16(samples[i:], little.Uint16(samples[i:])+little.Uint16(samples[i-before:]))
			}
		case 4:
			for i := before; i < row; i += 4 {
				little.PutUint32(samples[i:], little.Uint32(samples[i:])+little.Uint32(samples[i-before:]))
			}
		case 8:
			for i := before; i < row; i += 8 {
				little.PutUint64(samples[i:], little.Uint64(samples[i:])+little.Uint64(samples[i-before:]))
			}
		}
	}
}

// joinFloats undoes predictor 3. It keeps the first bytes of all floating point numbers of a
// row together, then the second ones and so on, and stores the difference to the byte before.
func joinFloats(raw []byte, row, together, bytes int64) {
	apart := make([]byte, row)
	count := row / bytes
	for ; len(raw) > 0; raw = raw[row:] {
		for i := together; i < row; i++ {
			raw[i] += raw[i-together]
		}
		copy(apart, raw)
		for i := range count {
			for byte := range bytes {
				raw[i*bytes+byte] = apart[(bytes-1-byte)*count+i]
			}
		}
	}
}

// lookUp replaces samples by the red, green and blue that a palette has for them.
func lookUp(raw, colors []byte, bits int64) []byte {
	samples := make([]byte, 0, 3*len(raw))
	if bits == 16 {
		for ; len(raw) >= 2; raw = raw[2:] {
			start := 3 * int(little.Uint16(raw))
			samples = append(samples, colors[start:start+3]...)
		}
		return samples
	}
	for _, number := range raw {
		start := 3 * int(number)
		samples = append(samples, colors[start:start+3]...)
	}
	return samples
}

// emptyColor is what a strip or tile shows that was never written, or nil for zeros.
func (layout *layout) emptyColor(colors []byte) []byte {
	if layout.photometric == palette {
		return colors[:3]
	}
	return nil
}

// maxTables is much more than the tables of a JPEG stream can have.
const maxTables = 64 << 10

// extra reads what belongs to a page and is needed for each of its strips or tiles: the colours
// of its palette, or the tables that all JPEG blocks share.
func (reader *reader) extra(page *page) ([]byte, error) {
	switch {
	case page.layout.photometric == palette:
		return reader.parser.colors(page)
	case page.layout.compression == jpegCompressed && page.extra.count > 0:
		tables, err := reader.parser.bytes(page.extra.at, min(page.extra.count, maxTables))
		return append([]byte(nil), tables...), err
	}
	return nil, nil
}
