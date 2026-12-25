package tiff

import (
	"errors"
	"math"
	"strconv"
	"strings"
)

// maxNumber is how many letters a number may have that stands in a text of its own.
const maxNumber = 64

// addPlainFacts adds what the first page of a picture says in tags of its own: about where its samples
// lie, and about what they stand for.
func (parser *parser) addPlainFacts(picture *Picture, stack *stack, first *page) error {
	directory, err := parser.directory(first.directory)
	if err != nil {
		return err
	}
	if picture.Spacing == nil {
		err := parser.addDistances(picture, stack, directory)
		if errors.Is(err, ErrDamaged) || errors.Is(err, errMetadata) {
			picture.note(noteMetadata)
		} else if err != nil {
			return err
		}
	}
	if picture.IsColor {
		return nil // Nobody has measured anything.
	}
	if err := parser.addScale(picture, directory, len(stack.pages) == 1); err != nil {
		return err
	}
	return parser.addNoData(picture, directory, first.layout)
}

// addScale adds what the samples stand for, if only the tags say so. isAlone means that the page has
// all of them; the others would have tags of their own.
func (parser *parser) addScale(picture *Picture, directory directory, isAlone bool) error {
	if picture.Scale != nil {
		return nil
	}
	if _, isGel := directory.find(tagGel); isGel {
		picture.note(noteScale) // Most scanners for gels store square roots.
		return nil
	}
	metadata, ok := directory.find(tagGDAL)
	if !ok {
		return nil
	}
	scale, err := parser.gdalScale(metadata, picture.perPage)
	if err == errMetadata || scale != nil && !isAlone {
		picture.note(noteScale)
		return nil
	}
	picture.Scale = scale
	return err
}

func (parser *parser) addNoData(picture *Picture, directory directory, layout *layout) error {
	noData, ok := directory.find(tagNoData)
	if !ok {
		return nil
	}
	text, err := parser.bytes(noData.at, min(noData.count, maxNumber))
	if err != nil {
		return err
	}
	number, err := strconv.ParseFloat(strings.Trim(string(text), "\x00 "), 64)
	if layout.bits == 16 && layout.number.IsFloat() {
		number = nearestHalf(number) // That is how the samples have it: -9999 is -10000 there.
	}
	if err != nil {
		picture.note(noteMetadata)
	} else if isFinite(number) { // The others are no samples anyway.
		picture.NoData = &number
	}
	return nil
}

// nearestHalf returns the floating point number of 16 bits that is closest to another number.
func nearestHalf(number float64) float64 {
	_, exponent := math.Frexp(number)
	step := math.Ldexp(1, max(exponent, -13)-11) // to the next one
	nearest := math.RoundToEven(number/step) * step
	if math.Abs(nearest) >= 1<<16 {
		return math.Inf(1)
	}
	return nearest
}

// shownChannels returns what the file says about the channels that are handed out, or nil if it does
// not say something about each.
func (layout *layout) shownChannels(stack *stack) []Channel {
	count := stack.size[1] * layout.channels
	channels := stack.channels
	if layout.channels < layout.perPixel && int64(len(channels)) == stack.size[1]*layout.perPixel {
		channels = nil
		for i, channel := range stack.channels {
			if int64(i)%layout.perPixel < layout.channels {
				channels = append(channels, channel)
			}
		}
	}
	if layout.photometric == rgb && len(channels) == 0 && stack.size[1] == 1 && count > 3 {
		// A page with more than three samples for each pixel still says what the first ones are.
		channels = make([]Channel, count)
		channels[0].Color, channels[1].Color, channels[2].Color = "#ff0000", "#00ff00", "#0000ff"
	}
	if int64(len(channels)) != count {
		return nil
	}
	return channels
}
