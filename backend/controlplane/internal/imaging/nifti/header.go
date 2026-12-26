// Package nifti reads the volumes in NIfTI-1 and NIfTI-2 files, packed with gzip or not.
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

// Header is the header of a file. NIfTI-1 has the fields of NIfTI-2 in narrower numbers and another order, so the
// rest of the package only knows the latter.
type Header struct {
	Version int
	Order   binary.ByteOrder
	Fields
}

// Fields are laid out like a NIfTI-2 header and have the names of the standard. What nobody reads has none.
type Fields struct {
	_                    int32 // sizeof_hdr
	Magic                [8]byte
	DataType             int16
	_                    int16 // bitpix
	Dim                  [8]int64
	_                    [3]float64 // intent_p1 to intent_p3
	Pixdim               [8]float64
	VoxOffset            int64
	SclSlope, SclInter   float64
	_                    [4]float64 // cal_max, cal_min, slice_duration, toffset
	_                    [2]int64   // slice_start, slice_end
	_                    [80]byte   // descrip
	_                    [24]byte   // aux_file
	QformCode, SformCode int32
	Quatern              [3]float64 // b, c, d
	Qoffset              [3]float64
	Srow                 [3][4]float64
	_                    int32 // slice_code
	XYZTUnits            int32
	IntentCode           int32
	_                    [16]byte // intent_name
	_                    [16]byte // dim_info, unused_str
}

// fields1 are laid out like a NIfTI-1 header.
type fields1 struct {
	_                    [40]byte // sizeof_hdr to dim_info
	Dim                  [8]int16
	_                    [3]float32 // intent_p1 to intent_p3
	IntentCode           int16
	DataType             int16
	_                    [2]int16 // bitpix, slice_start
	Pixdim               [8]float32
	VoxOffset            float32
	SclSlope, SclInter   float32
	_                    [3]byte // slice_end, slice_code
	XYZTUnits            uint8
	_                    [4]float32 // cal_max, cal_min, slice_duration, toffset
	_                    [2]int32   // glmax, glmin
	_                    [80]byte   // descrip
	_                    [24]byte   // aux_file
	QformCode, SformCode int16
	Quatern              [3]float32
	Qoffset              [3]float32
	Srow                 [3][4]float32
	_                    [16]byte // intent_name
	Magic                [4]byte
}

// A file begins with the size of its header. The four bytes behind the header say whether extensions come before the
// voxels.
const (
	size1     = 348
	size2     = 540
	extension = 4
)

// ReadHeader reads a header with the four bytes behind it, and nothing of what follows.
func ReadHeader(r io.Reader) (Header, error) {
	data := make([]byte, size1+extension, size2+extension)
	if _, err := io.ReadFull(r, data); err != nil {
		return Header{}, fmt.Errorf("read NIfTI header: %w", err)
	}
	for _, order := range []binary.ByteOrder{binary.LittleEndian, binary.BigEndian} {
		switch order.Uint32(data) {
		case size1:
			var fields fields1
			_, err := binary.Decode(data, order, &fields)
			return Header{Version: 1, Order: order, Fields: fields.widened()}, err
		case size2:
			data = data[:size2+extension]
			if _, err := io.ReadFull(r, data[size1+extension:]); err != nil {
				return Header{}, fmt.Errorf("read NIfTI-2 header: %w", err)
			}
			header := Header{Version: 2, Order: order}
			_, err := binary.Decode(data, order, &header.Fields)
			return header, err
		}
	}
	return Header{}, errors.New("NIfTI header size is invalid")
}

func (narrow fields1) widened() Fields {
	wide := Fields{
		DataType:   narrow.DataType,
		VoxOffset:  int64(math.Round(float64(narrow.VoxOffset))),
		SclSlope:   float64(narrow.SclSlope),
		SclInter:   float64(narrow.SclInter),
		QformCode:  int32(narrow.QformCode),
		SformCode:  int32(narrow.SformCode),
		XYZTUnits:  int32(narrow.XYZTUnits),
		IntentCode: int32(narrow.IntentCode),
	}
	copy(wide.Magic[:], narrow.Magic[:])
	for i := range wide.Dim {
		wide.Dim[i] = int64(narrow.Dim[i])
		wide.Pixdim[i] = float64(narrow.Pixdim[i])
	}
	for i := range wide.Srow {
		wide.Quatern[i] = float64(narrow.Quatern[i])
		wide.Qoffset[i] = float64(narrow.Qoffset[i])
		for j := range wide.Srow[i] {
			wide.Srow[i][j] = float64(narrow.Srow[i][j])
		}
	}
	return wide
}

// HeaderOf reads the header of a file, packed or not.
func HeaderOf(path string) (Header, error) {
	file, err := os.Open(path)
	if err != nil {
		return Header{}, err
	}
	defer func() { _ = file.Close() }()
	if !IsGzip(path) {
		return ReadHeader(file)
	}
	unpacked, err := gzip.NewReader(file)
	if err != nil {
		return Header{}, err
	}
	defer func() { _ = unpacked.Close() }()
	return ReadHeader(unpacked)
}

// IsGzip reports whether the name says that the file is packed.
func IsGzip(path string) bool {
	return strings.HasSuffix(strings.ToLower(strings.TrimSpace(path)), ".gz")
}

// Size is how much of the file ReadHeader reads. The voxels begin behind it.
func (h Header) Size() int64 {
	if h.Version == 2 {
		return size2 + extension
	}
	return size1 + extension
}

// Dimension is the length of an axis, or 0 if it cannot be one. Dimension(0) is the number of axes.
func (h Header) Dimension(axis int) int {
	if length := h.Dim[axis]; length >= 0 && length <= math.MaxInt32 {
		return int(length)
	}
	return 0
}

// Rescale says how stored codes become physical units: slope*code + intercept. A slope of 0, or one that is no
// number, means that they are the same.
func (h Header) Rescale() (slope, intercept float64) {
	if !finite(h.SclSlope) || h.SclSlope == 0 {
		return 1, 0
	}
	if !finite(h.SclInter) {
		return h.SclSlope, 0
	}
	return h.SclSlope, h.SclInter
}

func (h Header) spacing(axis int) float64 {
	if spacing := h.Pixdim[axis]; finite(spacing) && spacing > 0 {
		return spacing
	}
	return 1
}

func (h Header) spaceUnit() string {
	switch h.XYZTUnits & 0x07 { // the other bits are the unit of time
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

func finite(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0)
}
