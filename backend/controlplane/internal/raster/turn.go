package raster

import "slices"

// Exif numbers the ways to hold a camera from 1 to 8. With 1 a picture is stored as it is seen,
// and from 5 on its rows are seen as columns.
const (
	upright  = 1
	sideways = 5
)

// turn moves the samples of every plane from where they are stored to where they are seen. It needs
// memory for one plane, which may be in spare.
func turn(planes, spare []byte, width, height, orientation int) {
	if orientation == upright {
		return
	}
	start, right, down := steps(width, height, orientation)
	size := width * height
	if len(spare) < size {
		spare = make([]byte, size)
	}
	stored := spare[:size]
	for plane := range slices.Chunk(planes, size) {
		copy(stored, plane)
		// Rows that become columns are written all over the plane. In strips of this width the
		// same places are used again while the processor still has them at hand.
		const strip = 64
		shareRows((width+strip-1)/strip, size, func(first, end int) {
			for left := first * strip; left < min(end*strip, width); left += strip {
				for y := range height {
					at := start + left*right + y*down
					for _, value := range stored[y*width:][left:min(left+strip, width)] {
						plane[at] = value
						at += right
					}
				}
			}
		})
	}
}

// steps says where the samples of a stored plane are seen: the first one at start, the next one
// in its row right places further, and the one below it down places further.
func steps(width, height, orientation int) (start, right, down int) {
	last := width*height - 1
	switch orientation {
	case 2:
		return width - 1, -1, width
	case 3:
		return last, -1, -width
	case 4:
		return last - width + 1, 1, -width
	case 5:
		return 0, height, 1
	case 6:
		return height - 1, height, -1
	case 7:
		return last, -height, -1
	case 8:
		return last - height + 1, -height, 1
	default:
		return 0, 1, width
	}
}
