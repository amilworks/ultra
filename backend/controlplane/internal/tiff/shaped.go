package tiff

import (
	"bytes"
	"encoding/json"
	"slices"
	"strings"
)

// shaped is what the Python library tifffile writes into the first page of each array, for
// example {"shape": [15, 60, 158, 100]}.
type shaped struct {
	Shape []int64 `json:"shape"`
	Axes  string  `json:"axes"` // such as "TZYX"
	Name  string  `json:"name"`
}

// readShaped puts the arrays of tifffile together. It returns nil if the text is something
// else.
func (parser *parser) readShaped(description entry, pages []page) ([]*stack, error) {
	array, err := parser.shaped(description)
	if err != nil {
		return nil, err
	}
	var stacks []*stack
	for at := 0; array != nil; {
		end, next, err := parser.nextShaped(pages, at+1)
		if err != nil {
			return nil, err
		}
		made, err := parser.shapedStack(array, pages[at:end])
		if err != nil {
			return nil, err
		}
		for i := range made.pages {
			made.pages[i] += at
		}
		isLevel := false
		if made.behind == 0 { // else a level would lose the planes that have no page
			level := group{alike: pages[at].alike(), pages: made.pages, isDescribed: true}
			if isLevel, err = parser.comparison().isLevel(stacks, level, pages); err != nil {
				return nil, err
			}
		}
		if !isLevel {
			stacks = append(stacks, made)
		}
		if len(stacks) > maxPictures {
			return nil, errPictures
		}
		at, array = end, next
	}
	return stacks, nil
}

// nextShaped finds the next page, from a place on, that begins an array. If there is none it
// returns the number of pages.
func (parser *parser) nextShaped(pages []page, at int) (int, *shaped, error) {
	for ; at < len(pages); at++ {
		if !pages[at].isDescribed {
			continue
		}
		directory, err := parser.directory(pages[at].directory)
		if err != nil {
			return 0, nil, err
		}
		for _, description := range directory.descriptions() {
			if array, err := parser.shaped(description); err != nil || array != nil {
				return at, array, err
			}
		}
	}
	return at, nil, nil
}

// maxShaped is much more than the description of an array has, even with notes of the user.
const maxShaped = 4 << 20

// shaped reads the description of an array. It returns nil if the text is something else.
func (parser *parser) shaped(description entry) (*shaped, error) {
	if description.count > maxShaped {
		return nil, nil
	}
	// The texts of a file that is in order do not overlap. Else a small file could have the same
	// one read a million times.
	if parser.texts += description.count; parser.texts > parser.file.size {
		return nil, errMetadata
	}
	text, err := parser.bytes(description.at, description.count)
	if err != nil || !bytes.HasPrefix(text, []byte("{")) || !bytes.Contains(text, []byte(`"shape"`)) {
		return nil, err
	}
	var array shaped
	if err := json.Unmarshal(bytes.TrimRight(text, "\x00"), &array); err != nil {
		return nil, errMetadata
	}
	return &array, nil
}

func (parser *parser) shapedStack(array *shaped, pages []page) (*stack, error) {
	layout := pages[0].layout
	lengths, axes, ok := array.besidePage(layout)
	if !ok {
		return nil, errMetadata
	}
	size, stride, isGuess, ok := assign(lengths, axes)
	if !ok {
		return nil, errMetadata
	}
	planes := size[0] * size[1] * size[2]
	made, err := parser.series(pages[:min(planes, int64(len(pages)))], planes, size, stride)
	if err != nil {
		return nil, err
	}
	made.name = array.Name
	if isGuess {
		made.note(noteChannels)
	}
	return made, nil
}

// besidePage returns the lengths and the names of the axes that a page does not hold. The last
// ones have to be those of the page. Axes without names get a question mark.
func (array *shaped) besidePage(layout *layout) (lengths []int64, axes string, ok bool) {
	shape, axes := array.Shape, strings.ToUpper(array.Axes)
	if len(axes) != len(shape) {
		axes = strings.Repeat("?", len(shape))
	}
	inPage := []int64{layout.height, layout.width}
	switch {
	case layout.isPlanar:
		inPage = []int64{layout.perPixel, layout.height, layout.width}
	case layout.perPixel > 1 || strings.HasSuffix(axes, "S"):
		inPage = []int64{layout.height, layout.width, layout.perPixel}
	}
	beside := len(shape) - len(inPage)
	if beside < 0 || !slices.Equal(shape[beside:], inPage) {
		return nil, "", false
	}
	return shape[:beside], axes[:beside], true
}

// assign finds out what the axes of an array are, of which the last one grows with every plane.
// Those without a known name become slices, channels and time points, from the last one on. It
// returns true for isGuess if one of them became channels, and false for ok if there are too
// many.
func assign(lengths []int64, axes string) (size, stride [3]int64, isGuess, ok bool) {
	const names, guesses = "TCZ", "ZCT"
	size = [3]int64{1, 1, 1}
	free := guesses
	for i, length := range lengths {
		if length < 1 {
			return size, stride, false, false
		}
		if length > 1 {
			free = strings.Replace(free, axes[i:i+1], "", 1)
		}
	}
	step := int64(1)
	for i := len(lengths) - 1; i >= 0; i-- {
		if lengths[i] == 1 {
			continue
		}
		name := axes[i]
		if !strings.Contains(names, axes[i:i+1]) {
			if free == "" {
				return size, stride, false, false
			}
			name, free = free[0], free[1:]
			isGuess = isGuess || name == 'C'
		}
		axis := strings.IndexByte(names, name)
		planes, fits := product(step, lengths[i])
		if size[axis] != 1 || !fits {
			return size, stride, false, false
		}
		size[axis], stride[axis], step = lengths[i], step, planes
	}
	return size, stride, isGuess, true
}
