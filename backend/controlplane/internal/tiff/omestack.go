package tiff

import (
	"slices"
	"strings"
)

// readOME puts the images of a description in OME-XML together. It returns nil if the text is
// something else. If one image contradicts the pages, none of them counts: somebody may have taken
// pages out, and then nobody knows which image a page belongs to.
func (parser *parser) readOME(description entry, pages []page) ([]*stack, error) {
	images, err := parser.omeImages(description)
	if err != nil {
		return nil, err
	}
	var stacks []*stack
	isUsed := make([]bool, len(pages))
	for _, image := range images {
		stack, err := image.stack(pages, isUsed)
		if err != nil {
			return nil, err
		}
		if stack != nil {
			stacks = append(stacks, stack)
		}
	}
	if images != nil && stacks == nil {
		return nil, errMetadata
	}
	return stacks, nil
}

// stack finds the planes of an image among the pages. It returns nil if all of them are in
// other files.
func (image *omeImage) stack(pages []page, isUsed []bool) (*stack, error) {
	here := slices.IndexFunc(image.data, func(data omeData) bool { return !data.isElsewhere })
	if here < 0 {
		return nil, nil
	}
	first := max(image.data[here].page, 0)
	if first >= int64(len(pages)) {
		return nil, errMetadata
	}
	layout := pages[first].layout
	size, ok := image.sizeInPages(layout)
	if !ok {
		return nil, errMetadata
	}
	stride, ok := strides(strings.TrimPrefix(image.order, "XY"), size)
	if !ok {
		return nil, errMetadata
	}
	found, isElsewhere, err := image.find(pages, isUsed, layout.numbers(), size, stride)
	if err != nil {
		return nil, err
	}
	stack := arrange(found, size, stride)
	if stack == nil {
		return nil, errMetadata
	}
	if isElsewhere {
		stack.note(noteElsewhere)
	} else if int64(len(found)) < size[0]*size[1]*size[2] {
		stack.note(noteMissing)
	}
	image.describe(stack, layout)
	return stack, nil
}

// sizeInPages returns how many time points, channels and slices there are, where the channels
// that share a page count as one. It returns false if the pages cannot be like that.
func (image *omeImage) sizeInPages(layout *layout) ([3]int64, bool) {
	size := image.size
	if layout.perPixel < 1 || size[1]%layout.perPixel != 0 {
		return size, false
	}
	size[1] /= layout.perPixel
	for _, channel := range image.channels {
		if channel.perPixel != 0 && channel.perPixel != layout.perPixel {
			return size, false
		}
	}
	_, fits := product(size[0], size[1], size[2])
	return size, fits
}

// find looks for the planes of an image that are in this file. Each page can be used once, and
// has to look like the first one.
func (image *omeImage) find(
	pages []page, isUsed []bool, shape shape, size, stride [3]int64,
) (found []placed, isElsewhere bool, err error) {
	for _, data := range image.data {
		start := int64(0)
		for axis, index := range data.first {
			if index >= size[axis] {
				return nil, false, errMetadata
			}
			start += index * stride[axis]
		}
		rest, page := size[0]*size[1]*size[2]-start, max(data.page, 0)
		count := data.count
		if count == 0 {
			// Without a count it is one plane if the page is given, and else all. Some programs
			// mean all in both cases.
			count = 1
			if data.page < 0 || (len(image.data) == 1 && page+rest <= int64(len(pages))) {
				count = rest
			}
		}
		if count > rest {
			return nil, false, errMetadata
		}
		if data.isElsewhere {
			isElsewhere = true
			continue
		}
		if page > int64(len(pages))-count {
			return nil, false, errMetadata
		}
		for i := range count {
			if isUsed[page+i] || pages[page+i].layout.numbers() != shape {
				return nil, false, errMetadata
			}
			isUsed[page+i] = true
			found = append(found, placed{plane: start + i, page: page + i})
		}
	}
	return found, isElsewhere, nil
}

// describe adds what the description says about a picture beside its planes.
func (image *omeImage) describe(stack *stack, layout *layout) {
	stack.name = image.name
	stack.interval = image.interval
	stack.spacing = image.spacing
	if !image.isMeasured {
		stack.ignoresTags = true
		stack.note(NoteDistances)
	}
	if image.width != layout.width || image.height != layout.height {
		// Somebody made the pages smaller or larger, so the distances cannot be right either.
		stack.spacing, stack.ignoresTags = nil, true
		stack.note(noteMetadata)
	}
	if !image.hasNumber(layout) {
		stack.note(noteMetadata)
	}
	if layout.perPixel == 1 || int64(len(image.channels)) == image.size[1] {
		stack.channels = image.namedChannels(stack.size[1] * layout.perPixel)
	}
}

// hasNumber reports whether the description names the type that the samples have.
func (image *omeImage) hasNumber(layout *layout) bool {
	name := strings.ToLower(image.number)
	switch name {
	case "":
		return true
	case "bit":
		return layout.bits == 1
	case "float":
		name = "float32"
	case "double":
		name = "float64"
	}
	return name == layout.numbers().kind.number.String()
}

// namedChannels returns the names and colours of the channels, or nil if not all of them are
// described, or nothing is said about any of them.
func (image *omeImage) namedChannels(count int64) []Channel {
	if count > int64(len(image.channels)) {
		return nil
	}
	channels := make([]Channel, count)
	hasNames, hasColors := false, false
	for i := range channels {
		channels[i] = image.channels[i].Channel
		hasNames = hasNames || channels[i].Name != ""
		// White is what is written if nobody chose a colour, and nothing can be seen in black.
		hasColors = hasColors || !slices.Contains([]string{"", "#ffffff", "#000000"}, channels[i].Color)
	}
	if !hasColors {
		for i := range channels {
			channels[i].Color = ""
		}
	}
	if !hasNames && !hasColors {
		return nil
	}
	return channels
}
