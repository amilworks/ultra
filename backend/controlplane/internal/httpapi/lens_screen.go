package httpapi

import (
	"math"
	"slices"
)

// Which slice of a picture the interface shows first, and how it lies on the screen. A small picture has no
// letters at its edges, so it must not be the mirror image of what opens.

// lensConvention says which side of a patient is on the left of the screen.
type lensConvention string

const (
	lensNeurological lensConvention = "neurological" // the patient's left
	lensRadiological lensConvention = "radiological" // the patient's right
	lensAsStored     lensConvention = "as-stored"
)

// lensScreen says which axes of the samples run to the right and down on the screen.
type lensScreen struct{ right, down lensScreenAxis }

type lensScreenAxis struct {
	axis       int
	isMirrored bool // the samples run to the left or up
}

func (space *lensSpace) isPatient() bool { return space != nil && space.Frame == "patient" }

// onScreen lays out the slice across an axis. The rule is that of Space::layout in
// engine/crates/lens-core/src/geometry.rs.
func (space *lensSpace) onScreen(across int, convention lensConvention) lensScreen {
	others := [3][2]int{{1, 2}, {0, 2}, {0, 1}}[across]
	right, down := others[0], others[1]
	if !space.isPatient() || convention == lensAsStored {
		return lensScreen{lensScreenAxis{axis: right}, lensScreenAxis{axis: down}}
	}
	// The axes of the world run to the right, to the front and to the head. The later one of two stands
	// upright.
	world := space.dominantAxes()
	if world[right] > world[down] {
		right, down = down, right
	}
	isRising := func(axis int) bool { return space.IndexToWorld[4*world[axis]+axis] >= 0 }
	// Radiologists look from the feet, or into the eyes. A slice from the side turns round for them as well.
	return lensScreen{
		right: lensScreenAxis{right, isRising(right) == (convention == lensRadiological)},
		down:  lensScreenAxis{down, isRising(down)},
	}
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

// firstAxis is the one across which the slices lie that the interface shows first. The rule is that of
// firstDirection in frontend/src/lens/model/first.ts.
func (picture *lensPicture) firstAxis() int {
	const thicker = 1.2
	for axis := 2; axis >= 0; axis-- {
		if picture.grids[0].shape[4-axis] == 1 {
			return axis
		}
	}
	space := picture.facts.Space
	if !space.isPatient() {
		return 2
	}
	steps := picture.alike()
	for axis, step := range steps {
		others := steps
		others[axis] = 0
		if step >= thicker*slices.Max(others[:]) {
			return axis
		}
	}
	world := space.dominantAxes()
	return slices.Index(world[:], 2) // Axial
}
