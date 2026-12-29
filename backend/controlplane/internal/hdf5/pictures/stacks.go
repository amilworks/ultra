package pictures

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/hdf5"
)

// Programs for large recordings give each channel an array of its own at each time point, and that in
// several sizes. Its axes are z, y and x. How the arrays are called depends on the program: see imaris.go
// and views.go. There can be thousands of them, so hardly one is looked at before somebody wants to see it.

// stackAxes are those of such an array.
var stackAxes = [5]int{none, none, 0, 1, 2}

const (
	// maxLevels is more than any of these programs writes. Each size is about half of the one before.
	maxLevels = 16
	// maxStackChannels is the same for channels.
	maxStackChannels = 1 << 10
)

var errOther = fmt.Errorf("%w: arrays of several kinds in one picture", hdf5.ErrUnsupported)

// stackAt returns the array at a path, or nil if there is none.
func stackAt(content *hdf5.File, path string) (*hdf5.Dataset, error) {
	object, err := content.Lookup(path)
	if err != nil || object == nil {
		return nil, err
	}
	dataset, err := object.Dataset()
	if err != nil {
		return nil, err
	}
	if !hasRoomFor(dataset, [5]int64{}) {
		return nil, errOther
	}
	return dataset, dataset.CanRead()
}

// hasRoomFor reports whether an array has at least so many planes, rows and columns, and one of each.
func hasRoomFor(dataset *hdf5.Dataset, size [5]int64) bool {
	if len(dataset.Shape) != 3 {
		return false
	}
	for axis, length := range dataset.Shape {
		if length < max(size[2+axis], 1) {
			return false
		}
	}
	return true
}

// numbersIn returns the numbers of the things in a group whose names have a form such as "Channel %d", in
// order. A group that is not there has none.
func numbersIn(content *hdf5.File, path, form string) ([]int64, error) {
	group, err := content.Lookup(path)
	if err != nil || group == nil {
		return nil, err
	}
	names, err := group.Names()
	if err != nil {
		return nil, err
	}
	before, _, _ := strings.Cut(form, "%")
	var numbers []int64
	for _, name := range names {
		number, err := strconv.ParseInt(strings.TrimPrefix(name, before), 10, 64)
		if err == nil && number >= 0 && name == fmt.Sprintf(form, number) {
			numbers = append(numbers, number)
		}
	}
	slices.Sort(numbers)
	return numbers, nil
}

// levelOf describes an array as a level, of which so many planes, rows and columns are in use.
func (picture *Picture) levelOf(dataset *hdf5.Dataset, size [3]int64) Level {
	level := Level{Size: picture.Size, Scale: [3]float64{1, 1, 1}, Block: blockOf(dataset, stackAxes)}
	copy(level.Size[2:], size[:])
	return level
}

// setLevels takes over the levels in the file, of which the first is the picture itself.
func (picture *Picture) setLevels(levels []Level) {
	picture.Size, picture.Block, picture.Coarser = levels[0].Size, levels[0].Block, levels[1:]
	picture.axes = stackAxes
}
