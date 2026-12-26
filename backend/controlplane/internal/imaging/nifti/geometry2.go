package nifti

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"strings"
)

// Dimension2 reads dim[i] (a 64-bit dimension) and clamps a negative/absurd
// value to 0 so the caller's geometry guards reject it cleanly.
func Dimension2(order binary.ByteOrder, header []byte, i int) int {
	off := 16 + i*8 // dim[] starts at offset 16, 8 bytes per entry
	v := int64At(order, header[off:off+8])
	if v < 0 || v > math.MaxInt32 {
		return 0
	}
	return int(v)
}

func spacing2(order binary.ByteOrder, header []byte, i int) float64 {
	off := 104 + i*8 // pixdim[] starts at offset 104
	v := float64At(order, header[off:off+8])
	if !finite(v) || v <= 0 {
		return 1
	}
	return v
}

// parseGeometry2 maps a NIfTI-2 header into the shared Geometry. Field
// offsets follow nifti2.h exactly; the dim->W/H/D/T/C mapping and datatype table
// match the NIfTI-1 path so the two produce interchangeable geometry.
func parseGeometry2(order binary.ByteOrder, header []byte) (Geometry, error) {
	if len(header) < Header2Size {
		return Geometry{}, errors.New("NIfTI-2 file is too small")
	}
	magic := string(header[4:8])
	if magic != "n+2\x00" && magic != "ni2\x00" {
		return Geometry{}, fmt.Errorf("unsupported NIfTI-2 magic %q", strings.TrimRight(magic, "\x00"))
	}
	dim0 := Dimension2(order, header, 0)
	if dim0 < 2 {
		return Geometry{}, fmt.Errorf("unsupported NIfTI dimension count %d", dim0)
	}
	width := Dimension2(order, header, 1)
	height := Dimension2(order, header, 2)
	depth := 1
	if dim0 >= 3 {
		depth = Dimension2(order, header, 3)
	}
	timeCount := 1
	if dim0 >= 4 {
		timeCount = Dimension2(order, header, 4)
	}
	channelCount := 1
	if dim0 >= 5 {
		channelCount = Dimension2(order, header, 5)
	}
	if width <= 0 || height <= 0 || depth <= 0 {
		return Geometry{}, fmt.Errorf("invalid NIfTI dimensions %dx%dx%d", width, height, depth)
	}
	if timeCount <= 0 {
		timeCount = 1
	}
	if channelCount <= 0 {
		channelCount = 1
	}
	datatype := int(int16(order.Uint16(header[12:14])))
	dtype, bytesPerVoxel, err := scalarType(datatype)
	if err != nil {
		return Geometry{}, err
	}
	voxOffset := int64At(order, header[168:176])
	if voxOffset < Header2ReadSize {
		voxOffset = Header2ReadSize
	}
	spacingX := spacing2(order, header, 1)
	spacingY := spacing2(order, header, 2)
	spacingZ := spacing2(order, header, 3)
	affine, affineCode := affine2(order, header, spacingX, spacingY, spacingZ)
	sclSlope, sclInter := Rescale2(order, header)
	return Geometry{
		Order:         order,
		Width:         width,
		Height:        height,
		Depth:         depth,
		TimeCount:     timeCount,
		ChannelCount:  channelCount,
		DType:         dtype,
		BytesPerVoxel: bytesPerVoxel,
		VoxelOffset:   voxOffset,
		SpacingX:      spacingX,
		SpacingY:      spacingY,
		SpacingZ:      spacingZ,
		Affine:        affine,
		AffineCode:    affineCode,
		SclSlope:      sclSlope,
		SclInter:      sclInter,
		SpaceUnit:     spaceUnit2(order, header),
	}, nil
}

// affine2 mirrors affine1 at NIfTI-2
// offsets and widths: srow float64 at 400/432/464, qform/sform int32 at 344/348,
// quaternion float64 at 352/360/368, qoffset at 376/384/392, qfac = pixdim[0].
func affine2(order binary.ByteOrder, h []byte, sx, sy, sz float64) ([12]float64, int) {
	var affine [12]float64
	qformCode := int32At(order, h[344:348])
	sformCode := int32At(order, h[348:352])
	if sformCode > 0 {
		nonZero := false
		for c := 0; c < 4; c++ {
			affine[0*4+c] = float64At(order, h[400+c*8:408+c*8])
			affine[1*4+c] = float64At(order, h[432+c*8:440+c*8])
			affine[2*4+c] = float64At(order, h[464+c*8:472+c*8])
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
		b := float64At(order, h[352:360])
		c := float64At(order, h[360:368])
		d := float64At(order, h[368:376])
		a2 := 1.0 - (b*b + c*c + d*d)
		a := 0.0
		if a2 > 0 {
			a = math.Sqrt(a2)
		}
		qfac := float64At(order, h[104:112]) // pixdim[0]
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
			float64At(order, h[376:384]),
			float64At(order, h[384:392]),
			float64At(order, h[392:400]),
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
	affine[0] = sx
	affine[5] = sy
	affine[10] = sz
	return affine, 0
}

func Rescale2(order binary.ByteOrder, header []byte) (float64, float64) {
	slope := float64At(order, header[176:184])
	inter := float64At(order, header[184:192])
	if !finite(slope) || slope == 0 {
		return 1, 0
	}
	if !finite(inter) {
		inter = 0
	}
	return slope, inter
}

// spaceUnit2 reads the spatial bits (0x07) of xyzt_units (int32 at
// offset 500; the unit lives in the low byte), matching the NIfTI-1 decoder.
func spaceUnit2(order binary.ByteOrder, header []byte) string {
	if len(header) < 504 {
		return ""
	}
	switch byte(order.Uint32(header[500:504])) & 0x07 {
	case 1:
		return "m"
	case 2:
		return "mm"
	case 3:
		return "um"
	default:
		return ""
	}
}
