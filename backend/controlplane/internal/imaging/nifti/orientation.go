package nifti

import "math"

// affine builds the voxel->RAS+ (mm) transform, preferring the
// sform (method 3, an explicit 3x4) and falling back to the qform quaternion
// (method 2) and finally to pixdim-only diagonal scaling (method 1, orientation
// unknown). Returns the row-major 3x4 matrix and the method code.
func (h Header) affine() ([12]float64, int) {
	var affine [12]float64
	if h.SformCode > 0 {
		nonZero := false
		for row, values := range h.Srow {
			copy(affine[row*4:], values[:])
			nonZero = nonZero || values[0] != 0 || values[1] != 0 || values[2] != 0
		}
		if nonZero {
			return affine, 3
		}
	}
	spacing := [3]float64{h.spacing(1), h.spacing(2), h.spacing(3)}
	if h.QformCode > 0 {
		b, c, d := h.Quatern[0], h.Quatern[1], h.Quatern[2]
		a := math.Sqrt(max(1-(b*b+c*c+d*d), 0))
		if !(h.Pixdim[0] >= 0) { // the third axis points the other way
			spacing[2] = -spacing[2]
		}
		rotation := [3][3]float64{
			{a*a + b*b - c*c - d*d, 2 * (b*c - a*d), 2 * (b*d + a*c)},
			{2 * (b*c + a*d), a*a + c*c - b*b - d*d, 2 * (c*d - a*b)},
			{2 * (b*d - a*c), 2 * (c*d + a*b), a*a + d*d - b*b - c*c},
		}
		for row := range rotation {
			for axis := range spacing {
				affine[row*4+axis] = rotation[row][axis] * spacing[axis]
			}
			affine[row*4+3] = h.Qoffset[row]
		}
		return affine, 2
	}
	// Method 1: pixdim scaling only; orientation is unknown (assumed RAS-ish).
	return [12]float64{0: spacing[0], 5: spacing[1], 10: spacing[2]}, 0
}

// AffineMethod names the part of the header that an affine transform came from.
func AffineMethod(code int) string {
	switch code {
	case 3:
		return "sform"
	case 2:
		return "qform"
	default:
		return "pixdim"
	}
}

var axisPositive = [3]string{"R", "A", "S"}
var axisNegative = [3]string{"L", "P", "I"}

// Orientation classifies each voxel axis (i,j,k) to its dominant anatomical
// direction from the affine's 3x3, mirroring nibabel's aff2axcodes. Returns the
// 3-letter orientation code (e.g. "RAS"), the positive/negative anatomical end
// label per voxel axis, and which voxel axis is normal to each standard plane.
func Orientation(affine [12]float64) (code string, ends [3][2]string, planeAxis map[string]int) {
	used := [3]bool{}
	var letters [3]byte
	for j := 0; j < 3; j++ {
		bestRow, bestAbs := -1, -1.0
		for i := 0; i < 3; i++ {
			if used[i] {
				continue
			}
			v := math.Abs(affine[i*4+j])
			if v > bestAbs {
				bestAbs = v
				bestRow = i
			}
		}
		if bestRow < 0 {
			for i := 0; i < 3; i++ {
				if !used[i] {
					bestRow = i
					break
				}
			}
		}
		used[bestRow] = true
		if affine[bestRow*4+j] >= 0 {
			letters[j] = axisPositive[bestRow][0]
			ends[j] = [2]string{axisNegative[bestRow], axisPositive[bestRow]}
		} else {
			letters[j] = axisNegative[bestRow][0]
			ends[j] = [2]string{axisPositive[bestRow], axisNegative[bestRow]}
		}
	}
	code = string(letters[:])
	planeAxis = map[string]int{}
	for axis := 0; axis < 3; axis++ {
		switch letters[axis] {
		case 'R', 'L':
			planeAxis["sagittal"] = axis
		case 'A', 'P':
			planeAxis["coronal"] = axis
		case 'S', 'I':
			planeAxis["axial"] = axis
		}
	}
	return code, ends, planeAxis
}
