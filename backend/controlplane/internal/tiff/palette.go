package tiff

import (
	"errors"
	"fmt"
	"math"
	"slices"
)

// withoutPalette returns the layout of a page that gives the numbers stored in it, and not the colours
// that its palette has for them. Without a palette it is the same.
func (layout *layout) withoutPalette(photometric int64) layout {
	numbers := *layout
	if layout.channels > layout.perPixel { // Only a palette makes more samples than there are.
		numbers.photometric, numbers.channels = photometric, 1
		numbers.number = numberKinds[[2]int64{layout.bits, 1}]
	}
	return numbers
}

// numbers returns the shape of a page whatever palette it has. A palette only says how numbers are to be
// shown, so pages that differ in nothing else can belong together.
func (layout *layout) numbers() shape {
	plain := layout.withoutPalette(blackIsZero)
	return plain.shape()
}

// agreeOnPalettes ignores the palettes of a picture if not all its pages have one. Some programs write
// them only for the channels that have a colour.
func (parser *parser) agreeOnPalettes(stack *stack, pages []page) {
	first := pages[stack.pages[0]].layout.shape().kind
	for page := range stack.all(pages) {
		if page.layout.shape().kind != first {
			parser.ignorePalettes(stack, pages, blackIsZero)
			stack.note(notePalette)
			return
		}
	}
}

// haveSameNumbers reports whether the numbers in all pages of a picture are of one kind. Pages that no
// description puts together may be alike only in their colours, some with a palette and some without.
func haveSameNumbers(stack *stack, pages []page) bool {
	first := pages[stack.pages[0]].layout.numbers().kind
	for page := range stack.all(pages) {
		if page.layout.numbers().kind != first {
			return false
		}
	}
	return true
}

// judgePalette finds out whether a palette says what the picture is, as in a drawing with few
// colours, or only how its numbers are to be shown.
func (parser *parser) judgePalette(stack *stack, pages []page) error {
	if stack.size[1] > 1 {
		// There is no room for the three colours of each channel.
		parser.ignorePalettes(stack, pages, blackIsZero)
		stack.note(notePalette)
		return nil
	}
	if !haveSameNumbers(stack, pages) {
		return nil
	}
	colors, err := parser.colors(&pages[stack.pages[0]])
	if errors.Is(err, ErrDamaged) {
		return nil // Whoever reads the picture will be told.
	} else if err != nil {
		return err
	}
	brightest, isNegative, isRamp := ramp(colors)
	if !isRamp {
		return nil
	}
	if isSame, err := parser.havePalette(stack, pages); err != nil {
		return err
	} else if !isSame {
		// Whose colour would the channel have?
		parser.ignorePalettes(stack, pages, blackIsZero)
		stack.note(notePalette)
		return nil
	}
	photometric := int64(blackIsZero)
	if isNegative {
		photometric = whiteIsZero
	}
	parser.ignorePalettes(stack, pages, photometric)
	if brightest[0] == brightest[1] && brightest[1] == brightest[2] {
		return nil
	}
	stack.channels = slices.Clone(stack.channels)
	if len(stack.channels) == 0 {
		stack.channels = make([]Channel, 1)
	}
	if stack.channels[0].Color == "" {
		stack.channels[0].Color = colorName(brightest)
	}
	return nil
}

func colorName(color [3]byte) string {
	return fmt.Sprintf("#%02x%02x%02x", color[0], color[1], color[2])
}

// havePalette reports whether all pages of a picture have the palette of the first one.
func (parser *parser) havePalette(stack *stack, pages []page) (bool, error) {
	first := &pages[stack.pages[0]]
	bytes := 3 << first.layout.bits * kindBytes[first.extra.kind]
	raw, err := parser.bytes(first.extra.at, bytes)
	if err != nil {
		return false, err
	}
	raw = slices.Clone(raw)
	together := int64(0)
	for page := range stack.all(pages) {
		if page.extra.at == first.extra.at {
			continue
		}
		// More bytes than the file has are not worth reading: its palettes overlap.
		if together += bytes; page.extra.kind != first.extra.kind || together > parser.file.size {
			return false, nil
		}
		other, err := parser.bytes(page.extra.at, bytes)
		if err != nil {
			return false, err
		}
		if !slices.Equal(other, raw) {
			return false, nil
		}
	}
	return true, nil
}

// ramp reports whether a palette goes from black to a colour in even steps, or, if it is
// negative, from the colour to black. ImageJ gives a channel its colour like that. Programs round
// in different ways.
func ramp(colors []byte) (brightest [3]byte, isNegative, isRamp bool) {
	last := len(colors) - 3
	brightest = [3]byte(colors[last:])
	if isNegative = brightest == [3]byte{}; isNegative {
		brightest = [3]byte(colors)
	}
	if brightest == [3]byte{} {
		return brightest, false, false
	}
	for i := 0; i <= last; i += 3 {
		part := float64(i) / float64(last)
		if isNegative {
			part = 1 - part
		}
		for c, most := range brightest {
			if math.Abs(float64(colors[i+c])-part*float64(most)) > 1.5 {
				return brightest, false, false
			}
		}
	}
	return brightest, isNegative, true
}

// ignorePalettes makes the pages of a picture give the numbers that are stored in them.
func (parser *parser) ignorePalettes(stack *stack, pages []page, photometric int64) {
	for page := range stack.all(pages) {
		page.layout = parser.shared(page.layout.withoutPalette(photometric))
	}
}

// colors reads a palette: red, green and blue for each number. The file has all red ones first,
// and 16 bits for each. Some programs only use the lower 8.
func (parser *parser) colors(page *page) ([]byte, error) {
	count := int64(1) << page.layout.bits
	numbers, err := parser.numbers(page.extra, 0, 3*count)
	if err != nil {
		return nil, err
	}
	shift := 0
	for _, number := range numbers {
		if number > 255 {
			shift = 8
		}
	}
	colors := make([]byte, 0, len(numbers))
	for i := range count {
		for c := range int64(3) {
			colors = append(colors, byte(numbers[c*count+i]>>shift))
		}
	}
	return colors, nil
}
