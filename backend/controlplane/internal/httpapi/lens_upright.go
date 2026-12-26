package httpapi

import (
	"bytes"
	"image"
	"math"
)

// lensUpright says how the plane of the first two axes of a volume lies on the screen in the Lens
// viewer. A thumbnail has no letters at its edges, and must not be the mirror image of what opens.
// The zero value is the plane as it is stored.
type lensUpright struct {
	// isTransposed: the first axis runs down, and the second one to the right.
	isTransposed bool
	// isReversed: the first and the second axis run against the screen.
	isReversed [2]bool
}

// lensUprightOf goes by the header of a NIfTI file. What the engine cannot read, or what does not say
// where the left side of a patient is, stays as it is stored.
func lensUprightOf(header []byte) lensUpright {
	volume, err := readNiftiVolume(bytes.NewReader(header))
	if err != nil {
		return lensUpright{}
	}
	space := volume.facts.Space
	if space == nil || space.Frame != "patient" {
		return lensUpright{}
	}
	return space.upright()
}

// upright is what a reader sees who has not chosen otherwise: the left side of the patient on the
// left, and the head at the top or, where a slice does not have it, the front. The rule is that of
// Space::layout in engine/crates/lens-core/src/geometry.rs.
func (space *lensSpace) upright() lensUpright {
	// The axes of the world run to the right, to the front and to the head. The later one of
	// two stands upright.
	world := space.dominantAxes()
	upright := lensUpright{isTransposed: world[0] > world[1]}
	for axis := range upright.isReversed {
		isRising := space.IndexToWorld[4*world[axis]+axis] >= 0
		runsDown := (axis == 0) == upright.isTransposed
		upright.isReversed[axis] = isRising == runsDown
	}
	return upright
}

// dominantAxes gives each axis of the samples the axis of the world that it mostly points along.
// Each is given once.
func (space *lensSpace) dominantAxes() (world [3]int) {
	var isUsed [3]bool
	for column := range world {
		most := -1.0
		for row := range isUsed {
			if along := math.Abs(space.IndexToWorld[4*row+column]); !isUsed[row] && along > most {
				most, world[column] = along, row
			}
		}
		isUsed[world[column]] = true
	}
	return world
}

// size is that of a plane on the screen.
func (upright lensUpright) size(width, height int) image.Point {
	if upright.isTransposed {
		return image.Pt(height, width)
	}
	return image.Pt(width, height)
}

// place is where a sample of a plane lies on the screen.
func (upright lensUpright) place(x, y, width, height int) image.Point {
	if upright.isReversed[0] {
		x = width - 1 - x
	}
	if upright.isReversed[1] {
		y = height - 1 - y
	}
	if upright.isTransposed {
		return image.Pt(y, x)
	}
	return image.Pt(x, y)
}
