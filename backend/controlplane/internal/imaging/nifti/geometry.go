package nifti

import (
	"compress/gzip"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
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
// channel). int64 throughout so a 4 GB+ dataset can't overflow the arithmetic.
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

func ParseGeometry(header []byte) (Geometry, error) {
	if len(header) < header1ReadSize {
		return Geometry{}, errors.New("NIfTI file is too small")
	}
	order, version, err := HeaderVersion(header)
	if err != nil {
		return Geometry{}, err
	}
	if version == 2 {
		return parseGeometry2(order, header)
	}
	magic := string(header[344:348])
	if magic != "n+1\x00" && magic != "ni1\x00" {
		return Geometry{}, fmt.Errorf("unsupported NIfTI magic %q", strings.TrimRight(magic, "\x00"))
	}
	dim0 := int16At(order, header[40:42])
	if dim0 < 2 {
		return Geometry{}, fmt.Errorf("unsupported NIfTI dimension count %d", dim0)
	}
	width := dimension1(order, header[42:44])
	height := dimension1(order, header[44:46])
	depth := 1
	if dim0 >= 3 {
		depth = dimension1(order, header[46:48])
	}
	timeCount := 1
	if dim0 >= 4 {
		timeCount = dimension1(order, header[48:50])
	}
	channelCount := 1
	if dim0 >= 5 {
		channelCount = dimension1(order, header[50:52])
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
	datatype := int16At(order, header[70:72])
	dtype, bytesPerVoxel, err := scalarType(datatype)
	if err != nil {
		return Geometry{}, err
	}
	voxOffset := int64(math.Round(float64(float32At(order, header[108:112]))))
	if voxOffset < header1ReadSize {
		voxOffset = header1ReadSize
	}
	spacingX := spacing1(order, header[80:84])
	spacingY := spacing1(order, header[84:88])
	spacingZ := spacing1(order, header[88:92])
	affine, affineCode := affine1(order, header, spacingX, spacingY, spacingZ)
	sclSlope, sclInter := rescale1(order, header)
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
		SpaceUnit:     spaceUnit1(header),
	}, nil
}

// ReadGeometry reads the header of a file.
func ReadGeometry(path string) (Geometry, error) {
	file, err := os.Open(path)
	if err != nil {
		return Geometry{}, err
	}
	defer func() {
		_ = file.Close()
	}()
	var reader io.Reader = file
	if IsGzip(path) {
		gzipReader, err := gzip.NewReader(file)
		if err != nil {
			return Geometry{}, err
		}
		defer func() {
			_ = gzipReader.Close()
		}()
		reader = gzipReader
	}
	header, _, err := ReadHeader(reader)
	if err != nil {
		return Geometry{}, err
	}
	return ParseGeometry(header)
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

// rescale1 reads scl_slope/scl_inter (header[112:120]). Per the
// NIfTI-1 spec a zero (or non-finite) slope means "no rescaling".
func rescale1(order binary.ByteOrder, header []byte) (float64, float64) {
	slope := float64(float32At(order, header[112:116]))
	inter := float64(float32At(order, header[116:120]))
	if !finite(slope) || slope == 0 {
		return 1, 0
	}
	if !finite(inter) {
		inter = 0
	}
	return slope, inter
}

// spaceUnit1 decodes the spatial bits (0x07) of xyzt_units
// (header[123]): 1=meter, 2=millimeter, 3=micron.
func spaceUnit1(header []byte) string {
	if len(header) < 124 {
		return ""
	}
	switch header[123] & 0x07 {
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

func dimension1(order binary.ByteOrder, data []byte) int {
	value := int16At(order, data)
	if value < 0 {
		return 0
	}
	return value
}

func spacing1(order binary.ByteOrder, data []byte) float64 {
	value := float64(float32At(order, data))
	if !finite(value) || value <= 0 {
		return 1
	}
	return value
}

func scalarType(datatype int) (string, int, error) {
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
