package hdf5

import "slices"

// region is a box of elements that go from one place to another. Along each axis, its neighbours lie so
// many bytes apart in both.
type region struct {
	size, fromSteps, toSteps []int64
	// from and to are where the first element is.
	from, to int64
}

// newRegion returns a region that begins at 0 in both places. Its axes are ordered by their steps in the
// place where the elements come from. Those along which the elements go on without a gap in both places
// become one.
func newRegion(size, fromSteps, toSteps []int64) region {
	var region region
	for axis := range size {
		if size[axis] == 1 && len(size) > 1 {
			continue
		}
		if last := len(region.size) - 1; last >= 0 && region.fromSteps[last] == size[axis]*fromSteps[axis] &&
			region.toSteps[last] == size[axis]*toSteps[axis] {
			region.size[last] *= size[axis]
			region.fromSteps[last], region.toSteps[last] = fromSteps[axis], toSteps[axis]
			continue
		}
		region.size = append(region.size, size[axis])
		region.fromSteps = append(region.fromSteps, fromSteps[axis])
		region.toSteps = append(region.toSteps, toSteps[axis])
	}
	return region
}

// isWhole reports whether the elements are in the same order in both places, without gaps.
func (region *region) isWhole(element int64) bool {
	return len(region.size) == 0 ||
		len(region.size) == 1 && region.fromSteps[0] == element && region.toSteps[0] == element
}

// longest is the axis with the largest steps that has more than one element, or -1.
func (region *region) longest() int {
	return slices.IndexFunc(region.size, func(size int64) bool { return size > 1 })
}

// cut returns a part of the region along an axis.
func (region region) cut(axis int, first, size int64) region {
	region.from += first * region.fromSteps[axis]
	region.to += first * region.toSteps[axis]
	region.size = slices.Clone(region.size)
	region.size[axis] = size
	return region
}

// copy copies the elements of a region.
func (region region) copy(into, from []byte, element int64) {
	if len(region.size) == 0 {
		copy(into[region.to:][:element], from[region.from:])
		return
	}
	// The innermost loop is the fastest, so it should be a long one. Of the axes that are long enough it
	// takes the one whose elements lie closest together.
	const long = 16
	inner := len(region.size) - 1
	for axis, size := range slices.Backward(region.size) {
		if size >= long {
			inner = axis
			break
		}
		if size > region.size[inner] {
			inner = axis
		}
	}
	region.rows(into, from, element, 0, inner, region.to, region.from)
}

func (region *region) rows(into, from []byte, element int64, axis, inner int, to, at int64) {
	if axis == inner {
		axis++
	}
	if axis == len(region.size) {
		pick(into[to:], from[at:], region.toSteps[inner], region.fromSteps[inner], region.size[inner], element)
		return
	}
	for range region.size[axis] {
		region.rows(into, from, element, axis+1, inner, to, at)
		to += region.toSteps[axis]
		at += region.fromSteps[axis]
	}
}

// pick copies elements that lie so many bytes apart. The sizes that are common have loops of their own,
// which are several times as fast.
func pick(into, from []byte, toStep, fromStep, count, element int64) {
	switch {
	case toStep == element && fromStep == element:
		copy(into[:count*element], from)
	case element == 1:
		for i := range count {
			into[i*toStep] = from[i*fromStep]
		}
	case element == 2:
		for i := range count {
			little.PutUint16(into[i*toStep:], little.Uint16(from[i*fromStep:]))
		}
	case element == 4:
		for i := range count {
			little.PutUint32(into[i*toStep:], little.Uint32(from[i*fromStep:]))
		}
	default:
		for i := range count {
			copy(into[i*toStep:][:element], from[i*fromStep:])
		}
	}
}
