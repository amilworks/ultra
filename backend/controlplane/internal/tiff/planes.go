package tiff

import (
	"slices"
	"strings"
)

// planes says which of the pages of a picture holds a plane. The channels that share a page
// count as one.
type planes struct {
	// stride is how many pages further the next time point, channel and slice is, if all
	// planes are there and in order.
	stride [3]int64
	// listed has the planes one by one, by t, c and z, if they are not.
	listed map[[3]int64]int64
}

func (planes planes) find(t, c, z int64) (place int64, ok bool) {
	if planes.listed != nil {
		place, ok = planes.listed[[3]int64{t, c, z}]
		return place, ok
	}
	return t*planes.stride[0] + c*planes.stride[1] + z*planes.stride[2], true
}

// strides says how many planes further the next time point, channel and slice is. The order
// names the axes, such as "CZT", and begins with the one that grows with every plane.
func strides(order string, size [3]int64) (stride [3]int64, ok bool) {
	step := int64(1)
	for _, letter := range order {
		axis := strings.IndexRune("TCZ", letter)
		if axis < 0 || stride[axis] != 0 {
			return stride, false
		}
		stride[axis] = step
		step *= size[axis]
	}
	return stride, len(order) == 3
}

// placed is a plane that was found in a page.
type placed struct{ plane, page int64 }

// arrange puts planes that were found one by one into a stack. They are counted with strides
// in an array of a size. If the file lacks some of them, the stack gets the smallest size that
// holds all it has. It returns nil if a plane was found twice.
func arrange(found []placed, size, stride [3]int64) *stack {
	slices.SortFunc(found, func(a, b placed) int { return int(a.page - b.page) })
	arranged := &stack{size: size, planes: planes{stride: stride}, pages: make([]int, len(found))}
	isInOrder := int64(len(found)) == size[0]*size[1]*size[2]
	for i, placed := range found {
		arranged.pages[i] = int(placed.page)
		isInOrder = isInOrder && placed.plane == int64(i)
	}
	if isInOrder {
		return arranged
	}
	listed := make(map[[3]int64]int64, len(found))
	arranged.size = [3]int64{}
	for i, placed := range found {
		var index [3]int64
		for axis := range index {
			index[axis] = placed.plane / stride[axis] % size[axis]
			arranged.size[axis] = max(arranged.size[axis], index[axis]+1)
		}
		listed[index] = int64(i)
	}
	if len(listed) < len(found) {
		return nil
	}
	arranged.planes = planes{listed: listed}
	return arranged
}
