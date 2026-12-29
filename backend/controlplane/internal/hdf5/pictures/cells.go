package pictures

import (
	"cmp"
	"slices"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/hdf5"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// DREAM.3D puts its arrays beside a description of the grid that they are for, for example:
//
//	/DataContainers/Volume/_SIMPL_GEOMETRY/DIMENSIONS   how many cells there are along x, y and z
//	/DataContainers/Volume/_SIMPL_GEOMETRY/SPACING      how far they lie apart
//	/DataContainers/Volume/CellData/FeatureIds          an array with the axes z, y, x and one for components
//
// Mostly there are other grids too, without arrays, which the program needs for something else.

// cells returns the arrays that belong to the cells of the largest grid.
func cells(root *hdf5.Node) ([]*Picture, error) {
	var found []*Picture
	largest := 0.0
	var visit func(node *hdf5.Node) error
	visit = func(node *hdf5.Node) error {
		if geometry := node.Child("_SIMPL_GEOMETRY"); geometry != nil {
			size, err := numbers(geometry.Child("DIMENSIONS"))
			if err != nil {
				return err
			}
			if count := size[0] * size[1] * size[2]; count > largest {
				pictures, err := inGrid(node, geometry, size)
				if err != nil {
					return err
				}
				if len(pictures) > 0 {
					found, largest = pictures, count
				}
			}
		}
		for _, child := range node.Children {
			if err := visit(child); err != nil {
				return err
			}
		}
		return nil
	}
	return found, visit(root)
}

// inGrid returns the arrays for the cells of a grid. The first is the one that shows most of it.
func inGrid(container, geometry *hdf5.Node, size [3]float64) ([]*Picture, error) {
	step, err := numbers(geometry.Child("SPACING"))
	if err != nil {
		return nil, err
	}
	var found []*Picture
	for _, group := range container.Children {
		if normalized(group.Name) != "celldata" {
			continue
		}
		for _, node := range group.Children {
			picture, err := newPicture(node, []int64{int64(size[2]), int64(size[1]), int64(size[0])})
			if err != nil {
				return nil, err
			}
			if picture == nil {
				continue
			}
			if step[0]*step[1]*step[2] > 0 {
				picture.Spacing = &tiff.Spacing{Step: step} // The file does not give a unit.
			}
			found = append(found, picture)
		}
	}
	first(found, func(a, b *Picture) int { return cmp.Compare(a.importance(), b.importance()) })
	return found, nil
}

// importance is greater the more an array shows of the structure. The order is that of the older viewer.
func (picture *Picture) importance() int {
	name := strings.ToLower(picture.Path[strings.LastIndex(picture.Path, "/")+1:])
	for i, parts := range [...][]string{{"ipf"}, {"featureids", "grainids"}, {"confidence"}, {"imagequality", "image_quality"}} {
		if slices.ContainsFunc(parts, func(part string) bool { return strings.Contains(name, part) }) {
			return 4 - i
		}
	}
	return 0
}

// numbers reads how many cells there are along three axes, or how far they lie apart. If one of the numbers
// cannot be that, all are 0.
func numbers(node *hdf5.Node) (numbers [3]float64, err error) {
	if node == nil || !node.IsDataset() {
		return numbers, nil
	}
	value, err := node.Value()
	if err != nil {
		return numbers, skipped(err)
	}
	found := value.Numbers()
	if len(found) < 3 || slices.ContainsFunc(found[:3], func(number float64) bool { return !tiff.IsStep(number) }) {
		return numbers, nil
	}
	return [3]float64(found[:3]), nil
}

// axesInGrid says which axis of an array is t, c, z, y and x. It is no picture if it has another shape than
// the grid or a matrix for each cell, or if the grid is a line.
func axesInGrid(shape, grid []int64) (axes [5]int, isPicture bool) {
	axes = [5]int{none, none, 0, 1, 2}
	if len(shape) == 4 {
		axes[1] = 3
	}
	isLine := grid[0] == 1 && (grid[1] == 1 || grid[2] == 1) || grid[1] == 1 && grid[2] == 1
	return axes, (len(shape) == 3 || len(shape) == 4) && slices.Equal(shape[:3], grid) && !isLine
}
