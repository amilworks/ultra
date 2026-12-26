package nifti

import (
	"encoding/binary"
	"errors"
	"fmt"
	"strings"
)

// Geometry is what a header says about the voxels. The 4th
// dimension is time and the 5th is per-voxel channels/components, per the
// NIfTI-1 spec — so a 1200-volume fMRI BOLD series is 1200 timepoints, not 1200
// "channels". Voxels are stored column-major (dim[1]/X fastest), which makes
// each 3D volume a single contiguous slab.
type Geometry struct {
	Order         binary.ByteOrder
	Width         int
	Height        int
	Depth         int
	TimeCount     int
	ChannelCount  int
	DType         string
	BytesPerVoxel int
	VoxelOffset   int64
	SpacingX      float64
	SpacingY      float64
	SpacingZ      float64
	// Affine is the row-major 3x4 voxel->world (RAS+ mm) transform: rows
	// [0..3]=x, [4..7]=y, [8..11]=z; the implicit 4th row is [0 0 0 1]. AffineCode
	// is the NIfTI method that produced it (3=sform, 2=qform, 0=pixdim-only).
	Affine     [12]float64
	AffineCode int
	// SclSlope/SclInter rescale stored codes to physical units (Hounsfield, SUV,
	// etc.): physical = SclSlope*code + SclInter.
	SclSlope  float64
	SclInter  float64
	SpaceUnit string // "m" | "mm" | "um" | "" (from xyzt_units)
}

// VolumeBytes is the byte length of one 3D scalar volume (one timepoint, one
// channel).
func (g Geometry) VolumeBytes() int64 {
	return int64(g.Width) * int64(g.Height) * int64(g.Depth) * int64(g.BytesPerVoxel)
}

// volumeOffset is the byte offset of the (timeIndex, channelIndex) 3D volume
// within the file. Column-major layout means time varies before channel:
// flat plane index = timeIndex + TimeCount*channelIndex.
func (g Geometry) volumeOffset(timeIndex, channelIndex int) int64 {
	plane := int64(timeIndex) + int64(g.TimeCount)*int64(channelIndex)
	return g.VoxelOffset + g.VolumeBytes()*plane
}

// Geometry checks what the header says about the voxels.
func (h Header) Geometry() (Geometry, error) {
	magic := string(h.Magic[:4])
	if magic != fmt.Sprintf("n+%d\x00", h.Version) && magic != fmt.Sprintf("ni%d\x00", h.Version) {
		return Geometry{}, fmt.Errorf("unsupported NIfTI magic %q", strings.TrimRight(magic, "\x00"))
	}
	axes := h.Dimension(0)
	if axes < 2 {
		return Geometry{}, fmt.Errorf("unsupported NIfTI dimension count %d", axes)
	}
	length := func(axis int) int {
		if axis > axes {
			return 1
		}
		return h.Dimension(axis)
	}
	width, height, depth := length(1), length(2), length(3)
	if width == 0 || height == 0 || depth == 0 {
		return Geometry{}, fmt.Errorf("invalid NIfTI dimensions %dx%dx%d", width, height, depth)
	}
	dtype, bytesPerVoxel, err := scalarType(h.DataType)
	if err != nil {
		return Geometry{}, err
	}
	timeCount, channelCount := max(length(4), 1), max(length(5), 1)
	voxelOffset := max(h.VoxOffset, h.Size())
	// Every size and offset that follows from these numbers fits into an int64.
	if float64(width)*float64(height)*float64(depth)*float64(timeCount)*float64(channelCount)*float64(bytesPerVoxel)+float64(voxelOffset) > 1<<62 {
		return Geometry{}, errors.New("the NIfTI header claims more voxels than a file can hold")
	}
	affine, affineCode := h.affine()
	slope, intercept := h.Rescale()
	return Geometry{
		Order:         h.Order,
		Width:         width,
		Height:        height,
		Depth:         depth,
		TimeCount:     timeCount,
		ChannelCount:  channelCount,
		DType:         dtype,
		BytesPerVoxel: bytesPerVoxel,
		VoxelOffset:   voxelOffset,
		SpacingX:      h.spacing(1),
		SpacingY:      h.spacing(2),
		SpacingZ:      h.spacing(3),
		Affine:        affine,
		AffineCode:    affineCode,
		SclSlope:      slope,
		SclInter:      intercept,
		SpaceUnit:     h.spaceUnit(),
	}, nil
}

// ReadGeometry reads the header of a file, packed or not.
func ReadGeometry(path string) (Geometry, error) {
	header, err := HeaderOf(path)
	if err != nil {
		return Geometry{}, err
	}
	return header.Geometry()
}

// DimsOrder names the axes that are longer than 1, the slowest first, and Y and X.
func (g Geometry) DimsOrder() string {
	axes := make([]string, 0, 5)
	if g.TimeCount > 1 {
		axes = append(axes, "T")
	}
	if g.ChannelCount > 1 {
		axes = append(axes, "C")
	}
	if g.Depth > 1 {
		axes = append(axes, "Z")
	}
	axes = append(axes, "Y", "X")
	return strings.Join(axes, "")
}

func (g Geometry) Shape(dimsOrder string) []int {
	shape := make([]int, 0, len(dimsOrder))
	for _, axis := range dimsOrder {
		switch axis {
		case 'T':
			shape = append(shape, g.TimeCount)
		case 'C':
			shape = append(shape, g.ChannelCount)
		case 'Z':
			shape = append(shape, g.Depth)
		case 'Y':
			shape = append(shape, g.Height)
		case 'X':
			shape = append(shape, g.Width)
		}
	}
	return shape
}

func scalarType(datatype int16) (string, int, error) {
	switch datatype {
	case 2:
		return "uint8", 1, nil
	case 4:
		return "int16", 2, nil
	case 16:
		return "float32", 4, nil
	case 512:
		return "uint16", 2, nil
	default:
		return "", 0, fmt.Errorf("unsupported NIfTI scalar datatype %d", datatype)
	}
}
