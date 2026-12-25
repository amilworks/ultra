package tiff

import (
	"errors"
	"slices"
)

// maxLevels is more than any picture has: each level is at most half as large as the one
// before.
const maxLevels = 32

// levelPages says where the samples of a level are.
type levelPages struct {
	shape shape
	// pages has one for each plane that the file contains.
	pages []*page
	// child is 0 if the samples are in these pages, or else says in which of the directories
	// below them, counted from 1.
	child int64
	// behind is how many bytes the planes are apart if only the first of them has a page.
	behind int64
}

func (parser *parser) picture(stack *stack, pages []page) (*Picture, error) {
	first := &pages[stack.pages[0]]
	if first.layout.photometric == palette {
		if err := parser.judgePalette(stack, pages); err != nil {
			return nil, err
		}
	}
	layout := first.layout
	picture := &Picture{
		Name:       stack.name,
		Size:       [5]int64{stack.size[0], stack.size[1] * layout.channels, stack.size[2], layout.height, layout.width},
		Number:     layout.number,
		IsColor:    layout.isColor() && stack.size[1] == 1,
		IsNegative: layout.photometric == whiteIsZero,
		Spacing:    stack.spacing,
		Interval:   stack.interval,
		file:       parser.file,
		source:     parser.source.source,
		perPage:    layout.channels,
		planes:     stack.planes,
	}
	if _, fits := product(append(picture.Size[:], layout.number.Bytes())...); !fits {
		return nil, unsupported("size")
	}
	picture.Notes = append(stack.notes, layout.notes()...)
	if !picture.IsColor {
		picture.Scale = stack.scale
		picture.Channels = layout.shownChannels(stack)
	}
	if err := parser.addPlainFacts(picture, stack, first); err != nil {
		return nil, err
	}
	picture.addLevel(layout, levelPages{pages: list(pages, stack.pages), behind: stack.behind})
	for _, coarser := range stack.coarser {
		level := list(pages, coarser)
		if slices.ContainsFunc(level, func(page *page) bool {
			// If palettes were ignored, a page may have other channels than the picture.
			return page.layout.trouble.kind != nil || page.layout.shape().kind != layout.shape().kind
		}) {
			picture.note(NotePages)
			continue
		}
		picture.addLevel(level[0].layout, levelPages{pages: level})
	}
	if stack.behind == 0 { // else most planes have no page that a level could belong to
		if err := parser.addLevelsBelow(picture); err != nil {
			return nil, err
		}
	}
	return picture, nil
}

func (picture *Picture) note(note string) {
	if !slices.Contains(picture.Notes, note) {
		picture.Notes = append(picture.Notes, note)
	}
}

func list(pages []page, places []int) []*page {
	listed := make([]*page, len(places))
	for i, place := range places {
		listed[i] = &pages[place]
	}
	return listed
}

func (picture *Picture) addLevel(layout *layout, level levelPages) {
	level.shape = layout.shape()
	picture.levels = append(picture.levels, level)
	height := layout.keptTogether() * layout.blockHeight
	if !layout.isTiled {
		height = min(height, layout.height)
	}
	picture.Levels = append(picture.Levels, Level{
		Width: layout.width, Height: layout.height,
		BlockWidth: layout.blockWidth, BlockHeight: height, BlockBytes: layout.unpackedBytes(height),
		IsPacked: layout.isPacked(),
	})
}

// addLevelsBelow adds the coarser levels that lie in directories below the pages. A level that
// some planes do not have is of no use.
func (parser *parser) addLevelsBelow(picture *Picture) error {
	planes := picture.levels[0].pages
	count := int64(maxLevels)
	for _, page := range planes {
		count = min(count, page.children.count)
	}
	for i := range count {
		child, err := parser.child(planes[0], i)
		if errors.Is(err, ErrDamaged) {
			picture.note(NotePages)
			return nil // the finest level is all right
		} else if err != nil {
			return err
		}
		last := picture.levels[len(picture.levels)-1].shape
		if child.layout.isMask && !planes[0].layout.isMask { // The levels of a mask are marked like it.
			picture.note(NotePages)
			continue
		}
		if !child.layout.shape().isNextLevel(picture.levels[0].shape, last) {
			continue
		}
		if err := parser.checkFirst(&child); err != nil {
			return err
		}
		if child.layout.trouble.kind != nil {
			picture.note(NotePages)
			continue
		}
		picture.addLevel(child.layout, levelPages{pages: planes, child: i + 1})
	}
	return nil
}
