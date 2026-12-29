package tiff

import (
	"errors"
	"iter"
	"slices"
)

// errMetadata means that a description contradicts the pages.
var errMetadata = errors.New("the description contradicts the pages")

// stack is a picture while it is put together. Pages are named by their place in the chain.
type stack struct {
	name   string
	size   [3]int64 // t, c and z, where the channels that share a page count as one
	planes planes
	pages  []int // that hold the planes, in the order of the file
	// behind is how many bytes the planes are apart if only the first of them has a page, and
	// the others follow it without one. Else it is 0.
	behind   int64
	coarser  [][]int // for each coarser level its pages, in the same order
	spacing  *Spacing
	interval *Interval
	scale    *Scale
	channels []Channel
	notes    []string
	// ignoresTags means that the tags of the pages do not count for distances either, because the
	// description is wrong or names a unit that nobody knows. Programs that make the pages smaller mostly
	// leave both as they were.
	ignoresTags bool
}

// all goes through the pages of a picture, at every level.
func (stack *stack) all(pages []page) iter.Seq[*page] {
	return func(yield func(*page) bool) {
		for _, places := range append([][]int{stack.pages}, stack.coarser...) {
			for _, place := range places {
				if !yield(&pages[place]) {
					return
				}
			}
		}
	}
}

func (stack *stack) note(note string) {
	if !slices.Contains(stack.notes, note) {
		stack.notes = append(stack.notes, note)
	}
}

// pictures finds out which pictures the pages make.
func (parser *parser) pictures(pages []page) ([]*Picture, error) {
	if err := pages[0].layout.trouble.err(); err != nil {
		return nil, err
	}
	stacks, isWrong, err := parser.described(pages)
	if err != nil {
		return nil, err
	}
	stacks, hasMasks, err := parser.stackRest(stacks, pages)
	if err != nil {
		return nil, err
	}
	pictures := make([]*Picture, 0, len(stacks))
	largest, leftOut := 0.0, 0.0 // pixels of a page
	var trouble error
	for _, stack := range stacks {
		if isWrong {
			stack.note(noteMetadata)
			stack.ignoresTags = true
		}
		parser.agreeOnPalettes(stack, pages)
		layout := pages[stack.pages[0]].layout
		if layout.trouble.kind != nil {
			isNoMask := func(page int) bool { return !pages[page].layout.isMask }
			if !slices.ContainsFunc(stack.pages, isNoMask) {
				hasMasks = true // Without it nothing of a picture is missing.
			} else if trouble == nil || layout.area() > leftOut {
				trouble, leftOut = layout.trouble.err(), layout.area()
			}
			continue
		}
		picture, err := parser.picture(stack, pages)
		if err != nil {
			return nil, err
		}
		largest = max(largest, layout.area())
		pictures = append(pictures, picture)
	}
	if leftOut > largest {
		return nil, trouble // What can be read is only a label or an overview of the picture.
	}
	if trouble != nil || hasMasks {
		pictures[0].note(NotePages)
	}
	return pictures, nil
}

// described puts the pictures together that the file describes in a way that is known. It also
// reports whether a description was ignored because it is wrong.
func (parser *parser) described(pages []page) (_ []*stack, isWrong bool, _ error) {
	directory, err := parser.directory(pages[0].directory)
	if err != nil {
		return nil, false, err
	}
	descriptions := directory.descriptions()
	fluoView, _ := directory.find(tagFluoView)
	lsm, _ := directory.find(tagLSM)
	for _, form := range [...]struct {
		read func(entry, []page) ([]*stack, error)
		from []entry
	}{
		{parser.readOME, descriptions}, {parser.readImageJ, descriptions}, {parser.readShaped, descriptions},
		{parser.readFluoView, []entry{fluoView}}, {parser.readLSM, []entry{lsm}},
	} {
		for _, description := range form.from {
			stacks, err := form.read(description, pages)
			if errors.Is(err, errMetadata) || errors.Is(err, ErrDamaged) {
				isWrong = true
			} else if err != nil || stacks != nil {
				return stacks, isWrong, err
			}
		}
	}
	return nil, isWrong, nil
}
