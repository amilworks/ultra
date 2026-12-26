package nifti

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
)

// maxVolumeBytes is the size of the largest volume that is gone through from end to end. A 91x109x91 fMRI timepoint
// has 3.6 MB; a 1024^3 float32 volume has 4 GiB and is refused on purpose.
const maxVolumeBytes = int64(1) << 31 // 2 GiB

// pieceVoxels is how many voxels are in memory while a volume is gone through.
const pieceVoxels = 1 << 14

// Volume is one timepoint of one channel in an open file. The voxels stay there until they are asked for.
type Volume struct {
	Geometry
	Time, Channel int
	content       content
	start         int64 // of the volume in the content
}

// OpenVolume opens the volume that is nearest to a timepoint and a channel.
func OpenVolume(path string, time, channel int) (*Volume, error) {
	content, err := open(path)
	if err != nil {
		return nil, err
	}
	var geometry Geometry
	header, err := headerOf(content)
	if err == nil {
		geometry, err = header.Geometry()
	}
	if err != nil {
		_ = content.Close()
		return nil, err
	}
	time, channel = nearest(time, geometry.TimeCount), nearest(channel, geometry.ChannelCount)
	return &Volume{
		Geometry: geometry, Time: time, Channel: channel, content: content, start: geometry.volumeOffset(time, channel),
	}, nil
}

func (v *Volume) Close() error { return v.content.Close() }

func nearest(index, count int) int { return max(0, min(index, count-1)) }

func (v *Volume) readAt(data []byte, offset int64) error {
	_, err := v.content.ReadAt(data, v.start+offset)
	switch {
	case err == nil:
		return nil
	case errors.Is(err, io.EOF), errors.Is(err, io.ErrUnexpectedEOF):
		return errors.New("the NIfTI file ends before its voxels do")
	default:
		return fmt.Errorf("read NIfTI voxels: %w", err)
	}
}

func (v *Volume) checkSize() error {
	if size := v.VolumeBytes(); size > maxVolumeBytes {
		return fmt.Errorf("NIfTI single-volume size %d bytes exceeds the %d byte limit", size, maxVolumeBytes)
	}
	return nil
}

// pieces goes through the volume and gives the voxels as they are in the file, with the index of the first one.
func (v *Volume) pieces(visit func(first int64, data []byte)) error {
	if err := v.checkSize(); err != nil {
		return err
	}
	size := v.VolumeBytes()
	data := make([]byte, min(size, int64(pieceVoxels*v.BytesPerVoxel)))
	for offset := int64(0); offset < size; offset += int64(len(data)) {
		data = data[:min(size-offset, int64(len(data)))]
		if err := v.readAt(data, offset); err != nil {
			return err
		}
		visit(offset/int64(v.BytesPerVoxel), data)
	}
	return nil
}

// Codes goes through the volume and gives the codes of the voxels, with the index of the first one.
func (v *Volume) Codes(visit func(first int64, codes []float64)) error {
	codes := make([]float64, pieceVoxels)
	return v.pieces(func(first int64, data []byte) { visit(first, v.decode(data, codes)) })
}

// Range goes through the volume for the range of its codes.
func (v *Volume) Range() (Range, error) {
	var found Range
	err := v.Codes(func(_ int64, codes []float64) { found.add(codes) })
	return found, err
}

// Load reads the volume, little-endian, and finds the range of its codes.
func (v *Volume) Load() ([]byte, Range, error) {
	if err := v.checkSize(); err != nil {
		return nil, Range{}, err
	}
	var found Range
	loaded, codes := make([]byte, 0, v.VolumeBytes()), make([]float64, pieceVoxels)
	err := v.pieces(func(_ int64, data []byte) {
		found.add(v.decode(data, codes))
		if v.Order == binary.BigEndian {
			for voxel := range slices.Chunk(data, v.BytesPerVoxel) {
				slices.Reverse(voxel)
			}
		}
		loaded = append(loaded, data...)
	})
	return loaded, found, err
}

// Plane reads the plane across an axis, x, y or z, that is nearest to an index.
func (v *Volume) Plane(axis string, index int) (plane Plane, err error) {
	width, height := v.PlaneSize(axis)
	plane = Plane{Width: width, Height: height, form: v.Geometry, voxels: make([]byte, width*height*v.BytesPerVoxel)}
	size, row := int64(v.BytesPerVoxel), int64(v.Width)
	layer := row * int64(v.Height)
	switch axis {
	case "x": // a voxel of every row
		next := int64(nearest(index, v.Width))
		err = v.pieces(func(first int64, data []byte) {
			for ; (next-first)*size < int64(len(data)); next += row {
				copy(plane.voxels[next/row*size:], data[(next-first)*size:][:size])
			}
		})
	case "y": // a row of every layer
		start := int64(nearest(index, v.Height)) * row
		for z := int64(0); z < int64(v.Depth) && err == nil; z++ {
			err = v.readAt(plane.voxels[z*row*size:][:row*size], (z*layer+start)*size)
		}
	default: // a layer
		err = v.readAt(plane.voxels, int64(nearest(index, v.Depth))*layer*size)
	}
	return plane, err
}

// decode gives the codes of voxels as they are in the file.
func (g Geometry) decode(data []byte, codes []float64) []float64 {
	codes = codes[:len(data)/g.BytesPerVoxel]
	switch g.DType {
	case "uint8":
		for i := range codes {
			codes[i] = float64(data[i])
		}
	case "int16":
		for i := range codes {
			codes[i] = float64(int16(g.Order.Uint16(data[2*i:])))
		}
	case "uint16":
		for i := range codes {
			codes[i] = float64(g.Order.Uint16(data[2*i:]))
		}
	case "float32":
		for i := range codes {
			codes[i] = float64(math.Float32frombits(g.Order.Uint32(data[4*i:])))
		}
	}
	return codes
}

// Range is the lowest and the highest of some values, 0 and 0 if there are none. Values that are not finite do not
// count.
type Range struct {
	Min, Max float64
	found    bool
}

func (r *Range) add(values []float64) {
	for _, value := range values {
		switch {
		case !finite(value):
		case !r.found:
			*r = Range{Min: value, Max: value, found: true}
		case value < r.Min:
			r.Min = value
		case value > r.Max:
			r.Max = value
		}
	}
}

// LooksLikeCT recognizes Hounsfield units by the range of the physical values: air has -1000, and bone 300 and more.
func (r Range) LooksLikeCT() bool {
	return r.Min >= -1100 && r.Min <= -300 && r.Max >= 300
}
