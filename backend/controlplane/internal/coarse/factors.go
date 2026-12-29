package coarse

import "math"

// even is how many times as far apart as those of the finest axis the samples of an axis may
// be to be halved with it.
const even = 1.5

// Factors lists how many samples of level 0 one sample of each level covers along x, y and z,
// finest first. The first level is the data itself. The last one has at most largest samples
// along its longest axis.
//
// If an axis with several samples has no distance between them that is a positive number, all
// axes count as equally fine.
func Factors(size [3]int64, spacing [3]float64, largest int64) [][3]int64 {
	for axis, distance := range spacing {
		if size[axis] > 1 && !(distance > 0 && distance <= math.MaxFloat64) {
			spacing = [3]float64{1, 1, 1}
		}
		// No axis is that long, and up to here doubling a factor cannot overflow.
		size[axis] = min(size[axis], 1<<62)
	}
	factor := [3]int64{1, 1, 1}
	factors := [][3]int64{factor}
	for {
		var level [3]int64
		finest := math.Inf(1)
		for axis := range level {
			level[axis] = blocks(size[axis], factor[axis])
			if level[axis] > 1 {
				finest = min(finest, spacing[axis]*float64(factor[axis]))
			}
		}
		if max(level[0], level[1], level[2]) <= max(largest, 1) {
			return factors
		}
		for axis := range level {
			if level[axis] > 1 && spacing[axis]*float64(factor[axis]) <= even*finest {
				factor[axis] *= 2
			}
		}
		factors = append(factors, factor)
	}
}

// blocks is the number of blocks along an axis. The last one may be cut short.
func blocks(size, factor int64) int64 {
	return (size-1)/factor + 1
}
