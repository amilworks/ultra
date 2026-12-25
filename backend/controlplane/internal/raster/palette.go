package raster

import (
	"image/color"
	"slices"
)

// palette has the colours of a PNG file whose samples are the numbers of colours. They are laid
// over white already.
type palette struct {
	size        int
	colours     [256][3]uint8
	transparent [256]bool
}

func newPalette(entries color.Palette) *palette {
	palette := &palette{size: len(entries)}
	for number, entry := range entries {
		colour := color.NRGBAModel.Convert(entry).(color.NRGBA)
		palette.transparent[number] = colour.A != 255
		palette.colours[number] = [3]uint8{
			overWhite(colour.R, colour.A), overWhite(colour.G, colour.A), overWhite(colour.B, colour.A),
		}
	}
	return palette
}

func (palette *palette) isGrey() bool {
	for _, colour := range palette.colours[:palette.size] {
		if colour[0] != colour[1] || colour[1] != colour[2] {
			return false
		}
	}
	return true
}

// fitsInPlace reports whether the samples need no more memory than the numbers of their colours. Three
// channels do, and so does the room for a note.
func (palette *palette) fitsInPlace() bool {
	return palette.isGrey() && !slices.Contains(palette.transparent[:], true)
}

// planes puts the colours in the place of their numbers.
func (palette *palette) planes(numbers []byte, channels int) (planes []byte, transparent bool, err error) {
	var used [256]bool
	for _, number := range numbers {
		used[number] = true
	}
	for number := range used {
		if used[number] && number >= palette.size {
			return nil, false, damaged("a pixel has a colour that is not in the palette")
		}
		transparent = transparent || used[number] && palette.transparent[number]
	}
	planes = numbers
	if !palette.fitsInPlace() {
		planes = make([]byte, channels*len(numbers), channels*len(numbers)+noteBytes)
	}
	for channel := range channels {
		plane := planes[channel*len(numbers):][:len(numbers)]
		for i, number := range numbers {
			plane[i] = palette.colours[number][channel]
		}
	}
	return planes, transparent, nil
}
