// Package imagingtest builds small image files for tests.
package imagingtest

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"math"
	"os"
	"testing"
)

// WriteUint16Nifti writes a NIfTI-1 file with the given dimension counts. ndim
// selects how many dims are declared (4 => time in dim[4], 5 => channels in
// dim[5]); values are laid out column-major (one contiguous slab per volume).
func WriteUint16Nifti(t *testing.T, path string, ndim, w, h, d, timeCount, channelCount int, values []uint16, gzipped bool) {
	t.Helper()
	const voxOffset = 352
	raw := make([]byte, voxOffset+len(values)*2)
	binary.LittleEndian.PutUint32(raw[0:4], 348)
	binary.LittleEndian.PutUint16(raw[40:42], uint16(ndim))
	binary.LittleEndian.PutUint16(raw[42:44], uint16(w))
	binary.LittleEndian.PutUint16(raw[44:46], uint16(h))
	binary.LittleEndian.PutUint16(raw[46:48], uint16(d))
	binary.LittleEndian.PutUint16(raw[48:50], uint16(timeCount))
	binary.LittleEndian.PutUint16(raw[50:52], uint16(channelCount))
	binary.LittleEndian.PutUint16(raw[70:72], 512) // DT_UINT16
	binary.LittleEndian.PutUint16(raw[72:74], 16)
	for axis := 1; axis <= 3; axis++ {
		binary.LittleEndian.PutUint32(raw[76+axis*4:80+axis*4], math.Float32bits(1))
	}
	binary.LittleEndian.PutUint32(raw[108:112], math.Float32bits(float32(voxOffset)))
	copy(raw[344:348], []byte{'n', '+', '1', 0})
	for i, v := range values {
		binary.LittleEndian.PutUint16(raw[voxOffset+i*2:voxOffset+i*2+2], v)
	}
	if gzipped {
		var buf bytes.Buffer
		zw := gzip.NewWriter(&buf)
		if _, err := zw.Write(raw); err != nil {
			t.Fatalf("gzip write: %v", err)
		}
		if err := zw.Close(); err != nil {
			t.Fatalf("gzip close: %v", err)
		}
		raw = buf.Bytes()
	}
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatalf("write nifti: %v", err)
	}
}

// Uint16s decodes the samples that WriteUint16Nifti wrote.
func Uint16s(data []byte) []uint16 {
	out := make([]uint16, len(data)/2)
	for i := range out {
		out[i] = binary.LittleEndian.Uint16(data[i*2 : i*2+2])
	}
	return out
}

// Nifti1 describes a NIfTI-1 file with uint16 samples that are all 0. Without a size it has one voxel.
type Nifti1 struct {
	Width, Height, Depth int
	SformCode            int16
	Srow                 [12]float32 // row-major 3x4
	QformCode            int16
	QuatB, QuatC, QuatD  float32
	QoffX, QoffY, QoffZ  float32
	Qfac                 float32
	SclSlope, SclInter   float32
	XYZTUnits            byte
}

func (cfg Nifti1) Bytes() []byte {
	const voxOffset = 352
	w, h, d := cfg.Width, cfg.Height, cfg.Depth
	if w == 0 {
		w, h, d = 1, 1, 1
	}
	n := w * h * d
	raw := make([]byte, voxOffset+n*2)
	put16 := func(off int, v uint16) { binary.LittleEndian.PutUint16(raw[off:off+2], v) }
	putf := func(off int, v float32) { binary.LittleEndian.PutUint32(raw[off:off+4], math.Float32bits(v)) }
	binary.LittleEndian.PutUint32(raw[0:4], 348)
	put16(40, 3)
	put16(42, uint16(w))
	put16(44, uint16(h))
	put16(46, uint16(d))
	put16(70, 512) // DT_UINT16
	put16(72, 16)
	putf(76, cfg.Qfac) // pixdim[0] = qfac
	for axis := 1; axis <= 3; axis++ {
		putf(76+axis*4, 1) // pixdim spacing = 1mm
	}
	putf(108, voxOffset)
	putf(112, cfg.SclSlope)
	putf(116, cfg.SclInter)
	raw[123] = cfg.XYZTUnits
	binary.LittleEndian.PutUint16(raw[252:254], uint16(cfg.QformCode))
	binary.LittleEndian.PutUint16(raw[254:256], uint16(cfg.SformCode))
	putf(256, cfg.QuatB)
	putf(260, cfg.QuatC)
	putf(264, cfg.QuatD)
	putf(268, cfg.QoffX)
	putf(272, cfg.QoffY)
	putf(276, cfg.QoffZ)
	for i := 0; i < 4; i++ {
		putf(280+i*4, cfg.Srow[0*4+i])
		putf(296+i*4, cfg.Srow[1*4+i])
		putf(312+i*4, cfg.Srow[2*4+i])
	}
	copy(raw[344:348], []byte{'n', '+', '1', 0})
	return raw
}

// Nifti2 describes a little-endian NIfTI-2 file. Dim are the
// 1-based dimension sizes (dim[1..]); the samples are uint16 if DataType is not set.
type Nifti2 struct {
	Dim         []int64 // dim[1], dim[2], ...
	DataType    int16
	BitPix      int16
	VoxelOffset int64
	SformCode   int32
	Srow        [12]float64 // row-major 3x4
	IntentCode  int32
	XYZTUnits   int32
}

func (cfg Nifti2) Bytes() []byte {
	if cfg.DataType == 0 {
		cfg.DataType = 512 // uint16
		cfg.BitPix = 16
	}
	if cfg.VoxelOffset == 0 {
		cfg.VoxelOffset = 544
	}
	// Size the payload from the SPATIAL dims (dim[1..3]) × bytes-per-voxel — one
	// timepoint's worth, which is all the volume path reads. CIFTI's spatial dims
	// are 1×1×1 so its file stays tiny (the huge matrix dims live in dim[5..6],
	// which the peek path never materializes).
	bytesPerVoxel := int64(2)
	switch cfg.DataType {
	case 2:
		bytesPerVoxel = 1
	case 16:
		bytesPerVoxel = 4
	}
	spatial := int64(1)
	for i := 0; i < len(cfg.Dim) && i < 3; i++ {
		if cfg.Dim[i] > 0 {
			spatial *= cfg.Dim[i]
		}
	}
	total := cfg.VoxelOffset + spatial*bytesPerVoxel + 16
	raw := make([]byte, total)
	le := binary.LittleEndian
	putI16 := func(off int, v int16) { le.PutUint16(raw[off:off+2], uint16(v)) }
	putI32 := func(off int, v int32) { le.PutUint32(raw[off:off+4], uint32(v)) }
	putI64 := func(off int, v int64) { le.PutUint64(raw[off:off+8], uint64(v)) }
	putF64 := func(off int, v float64) { le.PutUint64(raw[off:off+8], math.Float64bits(v)) }

	putI32(0, 540)
	copy(raw[4:12], []byte("n+2\x00\r\n\x1a\n"))
	putI16(12, cfg.DataType)
	putI16(14, cfg.BitPix)
	dim0 := int64(len(cfg.Dim))
	putI64(16, dim0)
	for i, d := range cfg.Dim {
		putI64(16+(i+1)*8, d)
	}
	for i := 1; i <= 3; i++ {
		putF64(104+i*8, 1.0) // pixdim spacing = 1mm
	}
	putI64(168, cfg.VoxelOffset)
	putF64(176, 1.0) // scl_slope
	putF64(184, 0.0) // scl_inter
	putI32(348, cfg.SformCode)
	for i := 0; i < 4; i++ {
		putF64(400+i*8, cfg.Srow[0*4+i])
		putF64(432+i*8, cfg.Srow[1*4+i])
		putF64(464+i*8, cfg.Srow[2*4+i])
	}
	putI32(500, cfg.XYZTUnits)
	putI32(504, cfg.IntentCode)
	return raw
}
