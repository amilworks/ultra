package pictures

import (
	"cmp"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/hdf5"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

// Programs for electron backscatter diffraction store what they measure at each point as a list, and say
// beside it how long the rows of the map are. EDAX and Oxford Instruments do it like this:
//
//	/scan/EBSD/Header/nColumns, nRows, Step X, Step Y     or X Cells, Y Cells, X Step, Y Step
//	/scan/EBSD/Data/IQ                                    a number for each point
//	/scan/EBSD/Data/Euler                                 or a few of them
//
// Every second row of a hexagonal grid is shorter, so the points are no rectangle. Such a map is left out, as
// are those of Bruker, which look alike, but have their points in any order.

// maps returns the lists that are maps. The first is the one that looks most like a picture of the surface.
func maps(root *hdf5.Node) ([]*Picture, error) {
	var found []*Picture
	var visit func(node *hdf5.Node) error
	visit = func(node *hdf5.Node) error {
		if header, data := node.Child("Header"), node.Child("Data"); header != nil && data != nil {
			pictures, err := inMap(header, data)
			if err != nil {
				return err
			}
			found = append(found, pictures...)
		}
		for _, child := range node.Children {
			if err := visit(child); err != nil {
				return err
			}
		}
		return nil
	}
	if err := visit(root); err != nil {
		return nil, err
	}
	first(found, func(a, b *Picture) int { return cmp.Compare(a.contrast(), b.contrast()) })
	return found, nil
}

// inMap returns the lists of a map as pictures. There are none if the header does not say how long its rows
// are, or if there is another number of points.
func inMap(header, data *hdf5.Node) ([]*Picture, error) {
	var facts [4]float64 // columns, rows, and how far they lie apart
	for i, names := range [4][2]string{{"nColumns", "X Cells"}, {"nRows", "Y Cells"}, {"Step X", "X Step"}, {"Step Y", "Y Step"}} {
		for _, name := range names {
			number, err := single(header.Child(name))
			if err != nil {
				return nil, err
			}
			facts[i] = max(facts[i], number)
		}
	}
	const most = 1 << 30
	columns, rows := facts[0], facts[1]
	isGrid := columns == float64(int64(columns)) && rows == float64(int64(rows)) &&
		columns >= smallestEdge && rows >= smallestEdge && columns < most && rows < most
	if !isGrid {
		return nil, nil
	}
	spacing, _ := tiff.NewSpacing([3]float64{facts[2], facts[3]}, [3]string{"um", "um", "um"})
	var found []*Picture
	for _, node := range data.Children {
		if !node.IsDataset() {
			continue
		}
		dataset, err := node.Dataset()
		if err != nil {
			if skipped(err) != nil {
				return nil, err
			}
			continue
		}
		shape := dataset.Shape
		if len(shape) != 1 && (len(shape) != 2 || shape[1] < 1 || shape[1] > mostChannels) ||
			shape[0] != int64(columns)*int64(rows) {
			continue
		}
		picture := &Picture{
			Path: node.Path, Number: dataset.Number, Size: [5]int64{1, 1, 1, int64(rows), int64(columns)}, Spacing: spacing,
			dataset: dataset, axes: [5]int{none, none, none, none, 0}, columns: int64(columns),
		}
		name := strings.ToLower(node.Name)
		if len(shape) == 2 {
			picture.axes[1], picture.Size[1] = 1, shape[1]
			if shape[1] == 3 && strings.Contains(name, "euler") {
				picture.Channels = named("phi1", "Phi", "phi2")
			}
		}
		picture.IsLabels = picture.Size[1] == 1 && isWhole(picture.Number) && (name == "phase" || dataset.IsNamed)
		found = append(found, picture)
	}
	return found, nil
}

// contrast is greater the more a map looks like a picture that the microscope takes.
func (picture *Picture) contrast() int {
	switch normalized(picture.Path[strings.LastIndex(picture.Path, "/")+1:]) {
	case "iq", "imagequality", "bandcontrast":
		return 2
	case "ci", "confidenceindex", "bandslope":
		return 1
	}
	return 0
}

// single returns the only number in a data set, or 0 if there is something else.
func single(node *hdf5.Node) (float64, error) {
	if node == nil || !node.IsDataset() {
		return 0, nil
	}
	value, err := node.Value()
	if err != nil {
		return 0, skipped(err)
	}
	if numbers := value.Numbers(); len(numbers) == 1 {
		return numbers[0], nil
	}
	return 0, nil
}
