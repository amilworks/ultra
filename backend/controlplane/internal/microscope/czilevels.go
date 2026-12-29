package microscope

import (
	"maps"
	"math"
	"slices"
)

// addCoarser adds the coarser levels that the file has. One that lacks a part of the picture is of no
// use, because nobody would see that something is missing.
func (frame *cziFrame) addCoarser(picture *Picture, finest, coarser []*cziEntry) error {
	base := cziBase(coarser)
	if base == 0 {
		return nil
	}
	levels := map[int64][]*cziEntry{}
	for _, entry := range coarser {
		factor := nearestPower(base, entry.factor())
		levels[factor] = append(levels[factor], entry)
	}
	wanted := frame.reach(finest)
	for _, factor := range slices.Sorted(maps.Keys(levels)) {
		if !covers(frame.reach(levels[factor]), wanted, factor) {
			continue
		}
		level, err := frame.level(levels[factor], factor)
		if err != nil {
			return err
		}
		picture.addLevel(level)
	}
	return nil
}

// factor is how many samples of the finest level a sample of the piece stands for, along its longer
// edge. The size of the piece was rounded, which matters less there.
func (entry *cziEntry) factor() float64 {
	if entry.area.width >= entry.area.height {
		return float64(entry.area.width) / float64(entry.width)
	}
	return float64(entry.area.height) / float64(entry.height)
}

// cziBase returns by how much each level is coarser than the one before: 2 or 3, or 0 if it is neither.
// The first of them tells, in its largest piece.
func cziBase(coarser []*cziEntry) int64 {
	least, size := math.Inf(1), int64(0)
	for _, entry := range coarser {
		factor, edge := entry.factor(), max(entry.width, entry.height)
		if factor < least*0.8 || factor < least*1.2 && edge > size {
			least, size = factor, edge
		}
	}
	for _, base := range [...]int64{2, 3} {
		if power := float64(nearestPower(base, least)); math.Abs(least-power) <= power/16 {
			return base
		}
	}
	return 0
}

// nearestPower returns the power of a base that is closest to a factor, by their ratio.
func nearestPower(base int64, factor float64) int64 {
	power := base
	for float64(power)*math.Sqrt(float64(base)) < factor && power < 1<<32 {
		power *= base
	}
	return power
}

// reach returns for each plane the smallest area that has all its pieces in it. It returns nil if one of
// them is in no plane of the picture, or has pixels of another kind.
func (frame *cziFrame) reach(entries []*cziEntry) []area {
	areas := make([]area, frame.size[0]*frame.size[1]*frame.size[2])
	for _, entry := range entries {
		number := int64(0)
		for axis, index := range entry.index {
			place := int64(index) - frame.first[axis]
			if place < 0 || place >= frame.size[axis] || entry.pixel != frame.pixel {
				return nil
			}
			number = number*frame.size[axis] + place
		}
		if areas[number].width == 0 {
			areas[number] = entry.area
		} else {
			areas[number] = areas[number].around(entry.area)
		}
	}
	return areas
}

// covers reports whether the pieces of a coarser level reach as far as those of the finest one, in each
// plane. At the edges one of its samples may be missing.
func covers(coarser, finest []area, factor int64) bool {
	for i, wanted := range finest {
		if wanted.width == 0 {
			continue
		}
		if coarser == nil || coarser[i].width == 0 || coarser[i].x > wanted.x+factor || coarser[i].y > wanted.y+factor ||
			coarser[i].right() < wanted.right()-factor || coarser[i].bottom() < wanted.bottom()-factor {
			return false
		}
	}
	return true
}
