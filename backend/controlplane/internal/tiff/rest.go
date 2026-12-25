package tiff

import "math"

// maxPictures is more than anybody finds something in.
const maxPictures = 10000

var errPictures = unsupported("more than 10000 pictures")

// alike is what pages have in common that belong together.
type alike struct {
	shape     shape
	isReduced bool // they are marked as coarser resolutions of other pages
}

func (page *page) alike() alike { return alike{page.layout.shape(), page.isReduced} }

// group is pages that are alike.
type group struct {
	alike
	pages []int
}

// isMask reports whether a page only says which pixels of a page before it are to be shown. If the first
// page is marked as such a one, the mark means something else in this file.
func isMask(page *page, pages []page) bool { return page.layout.isMask && !pages[0].layout.isMask }

// stackRest deals with the pages that no description mentions. Those of the same size and kind
// are the slices of a picture, or of a coarser level of one. It also reports whether there are masks,
// which are neither.
func stackRest(stacks []*stack, pages []page) (_ []*stack, hasMasks bool, _ error) {
	groups, hasMasks := groupRest(stacks, pages)
	if len(stacks)+len(groups) > maxPictures {
		return nil, hasMasks, errPictures
	}
	for _, group := range groups {
		if isLevel(stacks, group, pages) {
			continue
		}
		count := int64(len(group.pages))
		stacks = append(stacks, &stack{
			size:   [3]int64{1, 1, count},
			planes: planes{stride: [3]int64{count, count, 1}},
			pages:  group.pages,
		})
	}
	return stacks, hasMasks, nil
}

func groupRest(stacks []*stack, pages []page) (groups []group, hasMasks bool) {
	isUsed := make([]bool, len(pages))
	for _, stack := range stacks {
		for _, places := range append([][]int{stack.pages}, stack.coarser...) {
			for _, place := range places {
				isUsed[place] = true
			}
		}
	}
	places := map[alike]int{}
	for i := range pages {
		if isUsed[i] {
			continue
		}
		if isMask(&pages[i], pages) {
			hasMasks = true
			continue
		}
		alike := pages[i].alike()
		place, ok := places[alike]
		if !ok {
			place = len(groups)
			places[alike] = place
			groups = append(groups, group{alike: alike})
		}
		groups[place].pages = append(groups[place].pages, i)
	}
	return groups, hasMasks
}

// isLevel adds a group to the nearest picture before it of which it is a coarser level. It
// returns false if there is none.
func isLevel(stacks []*stack, group group, pages []page) bool {
	for i := len(stacks) - 1; i >= 0; i-- {
		if stacks[i].takes(group, pages) {
			return true
		}
	}
	return false
}

// takes adds a group as the next coarser level, if it looks like one.
func (stack *stack) takes(group group, pages []page) bool {
	if len(group.pages) != len(stack.pages) || stack.behind != 0 {
		return false
	}
	before := stack.pages
	if count := len(stack.coarser); count > 0 {
		before = stack.coarser[count-1]
	}
	finest, last := pages[stack.pages[0]].layout.shape(), pages[before[0]].layout.shape()
	if !group.shape.isNextLevel(finest, last) || !group.isReduced && !group.isLevelOf(before, pages) {
		return false
	}
	for i, page := range group.pages {
		if page < stack.pages[i] {
			return false
		}
	}
	stack.coarser = append(stack.coarser, group.pages)
	return true
}

// isLevelOf reports whether pages without a mark are a level of finer ones all the same. Scanners for
// slides leave the mark out, and they store every level in tiles. Elsewhere two pictures often have such
// sizes. So all pages must be in tiles, and none may say that it is a page of its own. The size must be
// the usual one, and a page must follow its finer one if there are several.
func (group group) isLevelOf(finer []int, pages []page) bool {
	if !isCoarser(pages[finer[0]].layout.shape(), group.shape, 4) {
		return false
	}
	for i, place := range group.pages {
		page := &pages[place]
		if !page.layout.isTiled || !pages[finer[i]].layout.isTiled || page.isSeparate ||
			len(group.pages) > 1 && place != finer[i]+1 {
			return false
		}
	}
	return true
}

// isNextLevel reports whether pages of a shape can be the next coarser level of a picture.
func (shape shape) isNextLevel(finest, last shape) bool {
	return isCoarser(finest, shape, math.MaxInt64) &&
		(shape.width < last.width || shape.height < last.height)
}

// isCoarser reports whether a sample of a coarser picture covers a whole number of samples of a
// finer one, from two up to a limit, and as many along x as along y. If the sizes cannot be
// divided by that number, they may have been rounded up or down.
func isCoarser(fine, coarse shape, most int64) bool {
	if fine.kind != coarse.kind || coarse.width < 1 || coarse.height < 1 {
		return false
	}
	least := int64(2)
	for _, sizes := range [2][2]int64{{fine.width, coarse.width}, {fine.height, coarse.height}} {
		// Divided by the number, the finer size differs by less than 1 from the coarser one.
		least = max(least, sizes[0]/(sizes[1]+1)+1)
		if sizes[1] > 1 {
			most = min(most, (sizes[0]-1)/(sizes[1]-1))
		}
	}
	return least <= most
}
