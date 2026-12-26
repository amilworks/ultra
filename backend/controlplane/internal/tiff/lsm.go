package tiff

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"strings"
)

// The confocal microscopes of Zeiss that are called LSM wrote TIFF files with a header of their own,
// which stands in a tag of the first page. Behind every page of a picture is another one with a small
// preview. The files are not what the standard asks for: the colours of a page have no meaning, and
// packed strips are said to be as long as what is in them.

const (
	// lsmShortest and lsmLongest are how much of the header there is at least, and how much is read. The
	// first versions wrote less.
	lsmShortest = 136
	lsmLongest  = 272
	// lsmLargest is from where on places in the file do not fit into its 32 bits. The program goes on all
	// the same, and counts from 0 again.
	lsmLargest = 1 << 32
)

// lsmMarks are what the header begins with, in the two versions that there are.
var lsmMarks = []uint32{0x0300494C, 0x0400494C}

// lsmRows says for each kind of scan what the rows of a page are. In some of them the microscope went
// along the same line again and again, in time or in depth.
var lsmRows = [...]byte{'Y', 'Z', 'T', 'Y', 'Z', 'T', 'Y', 'Y', 'Z', 'Z', 'T'}

// isLSM reports whether one of these microscopes wrote the file. Only the first page says it.
func (parser *parser) isLSM(first int64) (bool, error) {
	directory, err := parser.directory(first)
	if err != nil {
		return false, err
	}
	header, _ := directory.find(tagLSM)
	if header.count*kindBytes[header.kind] < lsmShortest || parser.file.isBig ||
		parser.file.order != binary.LittleEndian {
		return false, nil
	}
	raw, err := parser.bytes(header.at, 4)
	if err != nil || !slices.Contains(lsmMarks, binary.LittleEndian.Uint32(raw)) {
		return false, err
	}
	if parser.file.size >= lsmLargest {
		return false, unsupported("an LSM file of more than 4 GiB")
	}
	return true, nil
}

// withoutPreviews returns the pages that belong to a picture.
func withoutPreviews(pages []page) []page {
	return slices.DeleteFunc(pages, func(page page) bool { return page.isReduced })
}

// misplacedBits returns how many bits the samples of two channels have. The two numbers would fit into
// the page itself, but some versions write there at which place of the file they are.
func (tags *tagReader) misplacedBits() (int64, bool) {
	bits, _ := tags.directory.find(tagBits)
	if bits.count != 2 || kindBytes[bits.kind] != 2 || tags.err != nil {
		return 0, false
	}
	var numbers []int64
	raw, err := tags.parser.bytes(bits.at, 4)
	if err == nil {
		bits.at = int64(binary.LittleEndian.Uint32(raw))
		numbers, err = tags.parser.numbers(bits, 0, 2)
	}
	if tags.err = err; err != nil {
		return 0, false
	}
	return numbers[0], numbers[0] == numbers[1]
}

// lsmHeader is what the header of an LSM file says. What a version did not write is 0.
type lsmHeader [lsmLongest]byte

func (header *lsmHeader) whole(at int) int64 {
	return int64(int32(binary.LittleEndian.Uint32(header[at:])))
}

// micrometres reads a distance, which is in metres.
func (header *lsmHeader) micrometres(at int) float64 {
	return math.Float64frombits(binary.LittleEndian.Uint64(header[at:])) * 1e6
}

// lsmAxes is how long the axes of an LSM file are.
type lsmAxes struct {
	width, height, channels int64 // of a page
	slices, times           int64
	positions, tiles        int64 // each of them is a picture of its own
	steps                   [3]float64
}

func (header *lsmHeader) axes() (lsmAxes, error) {
	axes := lsmAxes{
		width: header.whole(8), height: header.whole(12), channels: header.whole(20),
		slices: max(header.whole(16), 1), times: max(header.whole(24), 1),
		positions: max(header.whole(264), 1), tiles: max(header.whole(268), 1),
		steps: [3]float64{header.micrometres(40), header.micrometres(48), header.micrometres(56)},
	}
	scan := int(binary.LittleEndian.Uint16(header[88:]))
	if scan >= len(lsmRows) {
		return axes, errMetadata
	}
	switch lsmRows[scan] {
	case 'Z':
		axes.height, axes.slices = axes.slices, 1
		axes.steps[1], axes.steps[2] = axes.steps[2], 0
	case 'T':
		axes.height, axes.times = axes.times, 1
		axes.steps[1] = 0
	}
	return axes, nil
}

// readLSM puts the pictures together that the header of an LSM file describes. It returns nil if there
// is none.
func (parser *parser) readLSM(entry entry, pages []page) ([]*stack, error) {
	if !parser.file.isLSM {
		return nil, nil
	}
	raw, err := parser.bytes(entry.at, min(entry.count*kindBytes[entry.kind], lsmLongest))
	if err != nil {
		return nil, err
	}
	header := &lsmHeader{}
	copy(header[:], raw[:min(int64(binary.LittleEndian.Uint32(raw[4:])), int64(len(raw)))])
	axes, err := header.axes()
	if err != nil {
		return nil, err
	}
	layout := pages[0].layout
	count, fits := product(axes.tiles, axes.positions, axes.times, axes.slices)
	if !fits || count != int64(len(pages)) || layout.width != axes.width || layout.height != axes.height ||
		layout.perPixel != axes.channels {
		return nil, errMetadata
	}
	for i := range pages {
		if pages[i].layout.numbers() != layout.numbers() {
			return nil, errMetadata
		}
	}
	return parser.lsmStacks(header, &axes)
}

// lsmStacks makes a stack for each position of the stage, and for each tile of a mosaic.
func (parser *parser) lsmStacks(header *lsmHeader, axes *lsmAxes) ([]*stack, error) {
	between, err := parser.lsmInterval(header, axes.times)
	if err != nil {
		return nil, err
	}
	shown, err := parser.lsmChannels(header.whole(108), axes.channels)
	if err != nil {
		return nil, err
	}
	spacing, _ := NewSpacing(axes.steps, [3]string{"um", "um", "um"})
	each := axes.times * axes.slices
	var stacks []*stack
	for tile := range axes.tiles {
		for position := range axes.positions {
			made := &stack{
				size:   [3]int64{axes.times, 1, axes.slices},
				planes: planes{stride: [3]int64{axes.slices, each, 1}},
				pages:  make([]int, each), spacing: spacing, interval: between, channels: shown,
			}
			for i := range made.pages {
				made.pages[i] = int((tile*axes.positions+position)*each) + i
			}
			var names []string
			if axes.positions > 1 {
				names = append(names, fmt.Sprintf("Position %d", position+1))
			}
			if axes.tiles > 1 {
				names = append(names, fmt.Sprintf("Tile %d", tile+1))
			}
			made.name = strings.Join(names, ", ")
			stacks = append(stacks, made)
		}
	}
	return stacks, nil
}

// lsmInterval returns the time between two time points: as it was measured, or as somebody asked for
// it, which is 0 if the microscope was to be as fast as it could.
func (parser *parser) lsmInterval(header *lsmHeader, times int64) (*Interval, error) {
	if times < 2 {
		return nil, nil
	}
	asked := math.Float64frombits(binary.LittleEndian.Uint64(header[112:]))
	stamps := int64(uint32(header.whole(132)))
	if stamps == 0 {
		return NewInterval(asked, "s"), nil
	}
	raw, err := parser.bytes(stamps, 8+8*times)
	if err != nil {
		return nil, err
	}
	if count := int64(binary.LittleEndian.Uint32(raw[4:])); count != times {
		return NewInterval(asked, "s"), nil
	}
	first := math.Float64frombits(binary.LittleEndian.Uint64(raw[8:]))
	last := math.Float64frombits(binary.LittleEndian.Uint64(raw[8*times:]))
	return NewInterval((last-first)/float64(times-1), "s"), nil
}

// lsmChannels reads the names and the colours of the channels. It returns nil if the file does not have
// them.
func (parser *parser) lsmChannels(at, count int64) ([]Channel, error) {
	const inFront, most = 24, 64 << 10
	at = int64(uint32(at))
	if at == 0 {
		return nil, nil
	}
	raw, err := parser.bytes(at, inFront)
	if err != nil {
		return nil, err
	}
	size, colors, names := int64(binary.LittleEndian.Uint32(raw)), int64(binary.LittleEndian.Uint32(raw[12:])), int64(binary.LittleEndian.Uint32(raw[16:]))
	if int64(binary.LittleEndian.Uint32(raw[4:])) != count || int64(binary.LittleEndian.Uint32(raw[8:])) != count ||
		size > most || colors > size-4*count || names > size {
		return nil, errMetadata
	}
	if raw, err = parser.bytes(at, size); err != nil {
		return nil, err
	}
	channels := make([]Channel, count)
	rest := raw[names:]
	for i := range channels {
		if color := raw[colors+4*int64(i):]; color[0]|color[1]|color[2] != 0 {
			channels[i].Color = fmt.Sprintf("#%02x%02x%02x", color[0], color[1], color[2])
		}
		if len(rest) < 4 || int64(binary.LittleEndian.Uint32(rest)) > int64(len(rest)-4) {
			return nil, errMetadata
		}
		end := 4 + int(binary.LittleEndian.Uint32(rest))
		channels[i].Name = fixedText(rest[4:end])
		rest = rest[end:]
	}
	return channels, nil
}
