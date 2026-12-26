package nifti

import (
	"compress/gzip"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
)

// maxVolumeBytes is the size above which a single 3D scalar volume (one timepoint, one channel) is
// rejected rather than risking an OOM from a malformed or hostile header. A
// 91x109x91 fMRI timepoint is ~3.6 MB; even a 1024^3 float32 anatomical is
// 4 GiB and is refused on purpose.
const maxVolumeBytes = int64(1) << 31 // 2 GiB

// Volume is one timepoint of one channel. Its samples are little-endian.
type Volume struct {
	Width         int
	Height        int
	Depth         int
	TimeCount     int
	TimeIndex     int
	ChannelCount  int
	ChannelIndex  int
	DType         string
	BytesPerVoxel int
	Data          []byte
	RawMin        float64
	RawMax        float64
	SpacingX      float64
	SpacingY      float64
	SpacingZ      float64
	// SclSlope/SclInter rescale stored codes to physical units (HU/SUV):
	// physical = SclSlope*code + SclInter. RawMin/RawMax stay in code space so
	// the raw 3D payload normalizes consistently; physical values are derived.
	SclSlope   float64
	SclInter   float64
	Affine     [12]float64
	AffineCode int
	SpaceUnit  string
	Warnings   []string
}

// Physical converts a stored code value to physical units (Hounsfield/SUV/etc.).
func (v Volume) Physical(code float64) float64 {
	slope := v.SclSlope
	if slope == 0 {
		slope = 1
	}
	return slope*code + v.SclInter
}

// Code inverts the rescale: physical -> stored code, so a physical
// (e.g. Hounsfield) window can be compared against raw code samples.
func (v Volume) Code(physical float64) float64 {
	slope := v.SclSlope
	if slope == 0 {
		slope = 1
	}
	return (physical - v.SclInter) / slope
}

// LooksLikeCT detects Hounsfield-scaled CT from the PHYSICAL
// (rescaled) intensity range, so a CT stored as unsigned codes with
// scl_inter=-1024 is still recognized. The window spans air (~-1000 HU) to
// soft-tissue/bone (>=300 HU).
func (v Volume) LooksLikeCT() bool {
	physMin := v.Physical(v.RawMin)
	physMax := v.Physical(v.RawMax)
	if physMax < physMin {
		physMin, physMax = physMax, physMin
	}
	return physMin <= -300 && physMin >= -1100 && physMax >= 300
}

// DimsOrder and Shape describe the full logical
// dataset (not the single served volume), outermost-first: channels, then time,
// then the spatial Z/Y/X. A 4D fMRI is "TZYX"; a multi-component volume "CZYX";
// both "CTZYX".
func (v Volume) DimsOrder() string {
	order := "ZYX"
	if v.TimeCount > 1 {
		order = "T" + order
	}
	if v.ChannelCount > 1 {
		order = "C" + order
	}
	return order
}

func (v Volume) Shape() []int {
	shape := []int{v.Depth, v.Height, v.Width}
	if v.TimeCount > 1 {
		shape = append([]int{v.TimeCount}, shape...)
	}
	if v.ChannelCount > 1 {
		shape = append([]int{v.ChannelCount}, shape...)
	}
	return shape
}

// Value is the stored code of a voxel.
func (v Volume) Value(x int, y int, z int) float64 {
	if x < 0 || y < 0 || z < 0 || x >= v.Width || y >= v.Height || z >= v.Depth {
		return 0
	}
	offset := ((z*v.Height+y)*v.Width + x) * v.BytesPerVoxel
	return Scalar(v.Data, offset, v.DType, v.BytesPerVoxel)
}

func clampIndex(index, count int) int {
	if count <= 0 || index < 0 {
		return 0
	}
	if index >= count {
		return count - 1
	}
	return index
}

func checkVolumeBytes(length int64) error {
	if length <= 0 {
		return errors.New("invalid NIfTI volume size")
	}
	if length > maxVolumeBytes {
		return fmt.Errorf("NIfTI single-volume size %d bytes exceeds the %d byte limit", length, maxVolumeBytes)
	}
	return nil
}

// LoadVolume reads exactly one 3D scalar volume — the
// timeIndex-th timepoint, channelIndex-th channel — without materializing the
// rest of the 4D payload. For a 4D fMRI this bounds memory at a single ~MB
// timepoint instead of the whole multi-GB series, which is what previously OOM'd
// the control plane on every viewer request.
func LoadVolume(path string, timeIndex int, channelIndex int) (Volume, error) {
	var (
		geom Geometry
		slab []byte
		err  error
	)
	if IsGzip(path) {
		geom, slab, err = streamVolume(path, timeIndex, channelIndex)
	} else {
		geom, slab, err = readVolumeAt(path, timeIndex, channelIndex)
	}
	if err != nil {
		return Volume{}, err
	}
	if geom.BytesPerVoxel > 1 && geom.Order != binary.LittleEndian {
		ToLittleEndian(slab, geom.BytesPerVoxel)
	}
	minValue, maxValue := Range(slab, geom.DType, geom.BytesPerVoxel)
	clampedTime := clampIndex(timeIndex, geom.TimeCount)
	clampedChannel := clampIndex(channelIndex, geom.ChannelCount)
	warnings := []string{}
	if geom.TimeCount > 1 {
		warnings = append(warnings, fmt.Sprintf("NIfTI 4D time series with %d timepoints; serving timepoint %d.", geom.TimeCount, clampedTime))
	}
	return Volume{
		Width:         geom.Width,
		Height:        geom.Height,
		Depth:         geom.Depth,
		TimeCount:     geom.TimeCount,
		TimeIndex:     clampedTime,
		ChannelCount:  geom.ChannelCount,
		ChannelIndex:  clampedChannel,
		DType:         geom.DType,
		BytesPerVoxel: geom.BytesPerVoxel,
		Data:          slab,
		RawMin:        minValue,
		RawMax:        maxValue,
		SpacingX:      geom.SpacingX,
		SpacingY:      geom.SpacingY,
		SpacingZ:      geom.SpacingZ,
		SclSlope:      geom.SclSlope,
		SclInter:      geom.SclInter,
		Affine:        geom.Affine,
		AffineCode:    geom.AffineCode,
		SpaceUnit:     geom.SpaceUnit,
		Warnings:      warnings,
	}, nil
}

// readVolumeAt serves one volume from an uncompressed .nii (or a
// decompressed sidecar) with two small reads: the header, then a single ReadAt
// of the requested slab. Any timepoint costs one ~MB disk read, regardless of
// series length.
func readVolumeAt(path string, timeIndex, channelIndex int) (Geometry, []byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return Geometry{}, nil, err
	}
	defer func() { _ = f.Close() }()
	header, _, err := ReadHeader(f)
	if err != nil {
		return Geometry{}, nil, fmt.Errorf("read NIfTI header: %w", err)
	}
	geom, err := ParseGeometry(header)
	if err != nil {
		return Geometry{}, nil, err
	}
	length := geom.VolumeBytes()
	if err := checkVolumeBytes(length); err != nil {
		return Geometry{}, nil, err
	}
	offset := geom.volumeOffset(clampIndex(timeIndex, geom.TimeCount), clampIndex(channelIndex, geom.ChannelCount))
	if info, statErr := f.Stat(); statErr == nil && offset+length > info.Size() {
		return Geometry{}, nil, fmt.Errorf("NIfTI voxel payload is incomplete: need %d bytes at offset %d", length, offset)
	}
	slab := make([]byte, length)
	if _, err := f.ReadAt(slab, offset); err != nil {
		return Geometry{}, nil, fmt.Errorf("read NIfTI volume: %w", err)
	}
	return geom, slab, nil
}

// streamVolume serves one volume from a .nii.gz by decompressing the
// stream only up to the end of the requested slab and retaining just that slab.
// Memory stays bounded to one volume; the tail of the series is never held.
func streamVolume(path string, timeIndex, channelIndex int) (Geometry, []byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return Geometry{}, nil, err
	}
	defer func() { _ = f.Close() }()
	zr, err := gzip.NewReader(f)
	if err != nil {
		return Geometry{}, nil, err
	}
	defer func() { _ = zr.Close() }()
	header, headerConsumed, err := ReadHeader(zr)
	if err != nil {
		return Geometry{}, nil, fmt.Errorf("read NIfTI header: %w", err)
	}
	geom, err := ParseGeometry(header)
	if err != nil {
		return Geometry{}, nil, err
	}
	length := geom.VolumeBytes()
	if err := checkVolumeBytes(length); err != nil {
		return Geometry{}, nil, err
	}
	offset := geom.volumeOffset(clampIndex(timeIndex, geom.TimeCount), clampIndex(channelIndex, geom.ChannelCount))
	// Skip from the number of header bytes actually consumed (352 for NIfTI-1,
	// 544 for NIfTI-2) to the voxel payload.
	skip := offset - int64(headerConsumed)
	if skip < 0 {
		return Geometry{}, nil, fmt.Errorf("invalid NIfTI voxel offset %d", offset)
	}
	if skip > 0 {
		if _, err := io.CopyN(io.Discard, zr, skip); err != nil {
			return Geometry{}, nil, fmt.Errorf("seek NIfTI volume: %w", err)
		}
	}
	slab := make([]byte, length)
	if _, err := io.ReadFull(zr, slab); err != nil {
		return Geometry{}, nil, fmt.Errorf("read NIfTI volume: %w", err)
	}
	return geom, slab, nil
}

// ToLittleEndian turns the bytes of big-endian samples around, in place.
func ToLittleEndian(data []byte, bytesPerVoxel int) {
	switch bytesPerVoxel {
	case 2:
		for index := 0; index+1 < len(data); index += 2 {
			data[index], data[index+1] = data[index+1], data[index]
		}
	case 4:
		for index := 0; index+3 < len(data); index += 4 {
			data[index], data[index+1], data[index+2], data[index+3] = data[index+3], data[index+2], data[index+1], data[index]
		}
	}
}

// Range gives the lowest and the highest finite sample, 0 and 0 if there is none.
func Range(data []byte, dtype string, bytesPerVoxel int) (float64, float64) {
	if len(data) == 0 || bytesPerVoxel <= 0 {
		return 0, 0
	}
	minValue := 0.0
	maxValue := 0.0
	seenFinite := false
	for index := 0; index+bytesPerVoxel <= len(data); index += bytesPerVoxel {
		value := Scalar(data, index, dtype, bytesPerVoxel)
		if !finite(value) {
			continue
		}
		if !seenFinite || value < minValue {
			minValue = value
		}
		if !seenFinite || value > maxValue {
			maxValue = value
		}
		seenFinite = true
	}
	if !seenFinite {
		return 0, 0
	}
	return minValue, maxValue
}

// Scalar decodes the little-endian sample at an offset.
func Scalar(data []byte, offset int, dtype string, bytesPerVoxel int) float64 {
	if offset < 0 || offset+bytesPerVoxel > len(data) {
		return 0
	}
	switch dtype {
	case "int16":
		return float64(int16(binary.LittleEndian.Uint16(data[offset : offset+2])))
	case "uint16":
		return float64(binary.LittleEndian.Uint16(data[offset : offset+2]))
	case "float32":
		return float64(math.Float32frombits(binary.LittleEndian.Uint32(data[offset : offset+4])))
	default:
		return float64(data[offset])
	}
}
