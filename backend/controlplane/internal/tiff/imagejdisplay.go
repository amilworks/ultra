package tiff

import (
	"math"
	"slices"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

const (
	// maxImageJParts is far more than ImageJ writes: one for each slice, and a few for all.
	maxImageJParts = 1 << 20
	// imageJPalette is how many bytes a palette has: red for 256 numbers, then green, then blue.
	imageJPalette = 3 << 8
)

// imageJDisplay adds how ImageJ showed the channels: the colour of each, and the samples that were
// darkest and brightest. For a single channel this is in the description, for several of them in a tag
// of ImageJ's own.
func (parser *parser) imageJDisplay(stack *stack, facts imageJFacts, page *page) error {
	count := stack.size[1] * page.layout.perPixel
	if count > maxImageJParts {
		return nil // Where planes have no pages, a file can count as many channels as it has bytes.
	}
	channels := make([]Channel, count)
	if len(channels) == 1 {
		channels[0].Range = imageJRange(page.layout, facts.number("min"), facts.number("max"))
	} else if err := parser.imageJChannels(stack, channels, page); err != nil {
		return err
	}
	if slices.ContainsFunc(channels, func(channel Channel) bool { return channel != Channel{} }) {
		stack.channels = channels
	}
	return nil
}

func (parser *parser) imageJChannels(stack *stack, channels []Channel, page *page) error {
	parts, err := parser.imageJParts(page.directory, int64(len(channels)))
	if err != nil {
		return err
	}
	for i := range channels {
		if parts.ranges.count > 0 {
			limits, err := parser.floats(parts.ranges, 2*int64(i), 2)
			if err != nil {
				return err
			}
			channels[i].Range = imageJRange(page.layout, limits[0], limits[1])
		}
		if len(parts.palettes) == len(channels) {
			raw, err := parser.bytes(parts.palettes[i].at, imageJPalette)
			if err != nil {
				return err
			}
			brightest, isNegative, isRamp := ramp(pixelOrder(raw))
			if isRamp && !isNegative {
				channels[i].Color = colorName(brightest)
			} else {
				stack.note(notePalette)
			}
		}
	}
	return nil
}

// imageJRange turns a range of ImageJ into one of samples. ImageJ counts numbers of 16 bits with a
// sign from the lowest one on.
func imageJRange(layout *layout, least, most float64) [2]float64 {
	if layout.number == samples.Int16 {
		least, most = least-32768, most-32768
	}
	if !isFinite(least) || !isFinite(most) || least >= most {
		return [2]float64{}
	}
	return [2]float64{least, most}
}

// pixelOrder puts the three numbers of each colour side by side.
func pixelOrder(raw []byte) []byte {
	colors := make([]byte, 0, len(raw))
	for i := range len(raw) / 3 {
		colors = append(colors, raw[i], raw[len(raw)/3+i], raw[2*len(raw)/3+i])
	}
	return colors
}

// parts is what the tag of ImageJ has about the channels.
type parts struct {
	ranges    entry // two numbers for each channel
	palettes  []entry
	haveNames bool // some of the planes have one
}

// imageJParts finds what the tag of ImageJ has about the channels. It begins with a list of what
// follows: a name of four letters and a count for each kind. The length of the list and those of all
// parts are in another tag. What is not as expected is taken for missing.
func (parser *parser) imageJParts(at, channels int64) (found parts, _ error) {
	directory, err := parser.directory(at)
	if err != nil {
		return parts{}, err
	}
	tags := tagReader{parser: parser, directory: directory}
	all, isThere := directory.find(tagImageJParts)
	lengths, hasLengths := directory.find(tagImageJLengths)
	if !isThere || !hasLengths || max(lengths.count, channels) > maxImageJParts {
		return parts{}, nil
	}
	list := tags.number(tagImageJLengths, 0)
	if tags.err != nil || list < 12 || list > min(all.count, windowBytes) || list%8 != 4 {
		return parts{}, tags.err
	}
	raw, err := parser.bytes(all.at, list)
	if err != nil {
		return parts{}, err
	}
	raw = slices.Clone(raw)
	order := parser.file.order
	if order.Uint32(raw) != 0x494a494a { // "IJIJ"
		return parts{}, nil
	}
	place, part := all.at+list, int64(1)
	for raw = raw[4:]; len(raw) > 0; raw = raw[8:] {
		name, count := order.Uint32(raw), int64(order.Uint32(raw[4:]))
		if count > lengths.count-part {
			return parts{}, nil
		}
		for i := range count {
			length, err := parser.numbers(lengths, part+i, 1)
			if err != nil {
				return parts{}, err
			}
			switch {
			case length[0] < 0 || length[0] > all.at+all.count-place:
				return parts{}, nil
			case name == 0x72616e67 && length[0] == 16*channels: // "rang"
				found.ranges = entry{kind: kindFloat64, count: 2 * channels, at: place}
			case name == 0x6c757473 && length[0] == imageJPalette && int64(len(found.palettes)) < channels: // "luts"
				found.palettes = append(found.palettes, entry{at: place})
			case name == 0x6c61626c && length[0] > 0: // "labl"
				found.haveNames = true
			}
			place += length[0]
		}
		part += count
	}
	return found, nil
}

// floats returns some of the values of an entry of floating point numbers.
func (parser *parser) floats(entry entry, first, count int64) ([]float64, error) {
	raw, err := parser.bytes(entry.at+8*first, 8*count)
	if err != nil {
		return nil, err
	}
	numbers := make([]float64, count)
	for i := range numbers {
		numbers[i] = math.Float64frombits(parser.file.order.Uint64(raw[8*i:]))
	}
	return numbers, nil
}
