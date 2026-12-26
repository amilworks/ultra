package nifti

import (
	"encoding/binary"
	"math"
)

// affine1 builds the voxel->RAS+ (mm) transform, preferring the
// sform (method 3, an explicit 3x4) and falling back to the qform quaternion
// (method 2) and finally to pixdim-only diagonal scaling (method 1, orientation
// unknown). Returns the row-major 3x4 matrix and the method code.
func affine1(order binary.ByteOrder, h []byte, sx, sy, sz float64) ([12]float64, int) {
	var affine [12]float64
	qformCode := int(int16At(order, h[252:254]))
	sformCode := int(int16At(order, h[254:256]))
	if sformCode > 0 {
		nonZero := false
		for c := 0; c < 4; c++ {
			affine[0*4+c] = float64(float32At(order, h[280+c*4:284+c*4]))
			affine[1*4+c] = float64(float32At(order, h[296+c*4:300+c*4]))
			affine[2*4+c] = float64(float32At(order, h[312+c*4:316+c*4]))
		}
		for i := 0; i < 9; i++ {
			if affine[(i/3)*4+(i%3)] != 0 {
				nonZero = true
				break
			}
		}
		if nonZero {
			return affine, 3
		}
		affine = [12]float64{}
	}
	if qformCode > 0 {
		b := float64(float32At(order, h[256:260]))
		c := float64(float32At(order, h[260:264]))
		d := float64(float32At(order, h[264:268]))
		a2 := 1.0 - (b*b + c*c + d*d)
		a := 0.0
		if a2 > 0 {
			a = math.Sqrt(a2)
		}
		qfac := float64(float32At(order, h[76:80]))
		if qfac >= 0 {
			qfac = 1
		} else {
			qfac = -1
		}
		r := [3][3]float64{
			{a*a + b*b - c*c - d*d, 2 * (b*c - a*d), 2 * (b*d + a*c)},
			{2 * (b*c + a*d), a*a + c*c - b*b - d*d, 2 * (c*d - a*b)},
			{2 * (b*d - a*c), 2 * (c*d + a*b), a*a + d*d - b*b - c*c},
		}
		off := [3]float64{
			float64(float32At(order, h[268:272])),
			float64(float32At(order, h[272:276])),
			float64(float32At(order, h[276:280])),
		}
		scale := [3]float64{sx, sy, sz * qfac}
		for i := 0; i < 3; i++ {
			affine[i*4+0] = r[i][0] * scale[0]
			affine[i*4+1] = r[i][1] * scale[1]
			affine[i*4+2] = r[i][2] * scale[2]
			affine[i*4+3] = off[i]
		}
		return affine, 2
	}
	// Method 1: pixdim scaling only; orientation is unknown (assumed RAS-ish).
	affine[0] = sx
	affine[5] = sy
	affine[10] = sz
	return affine, 0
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
