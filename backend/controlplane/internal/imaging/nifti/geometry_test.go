package nifti

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/imagingtest"
)

func TestHeaderLayoutsHaveTheSizesOfTheStandard(t *testing.T) {
	if one, two := binary.Size(fields1{}), binary.Size(Fields{}); one != 348 || two != 540 {
		t.Fatalf("sizes = %d and %d, want 348 and 540", one, two)
	}
}

func TestReadHeaderTellsVersionAndByteOrder(t *testing.T) {
	t.Parallel()
	for name, test := range map[string]struct {
		size    uint32 // sizeof_hdr
		order   binary.ByteOrder
		version int
	}{
		"NIfTI-1":            {348, binary.LittleEndian, 1},
		"NIfTI-2":            {540, binary.LittleEndian, 2},
		"big-endian NIfTI-1": {348, binary.BigEndian, 1},
		"big-endian NIfTI-2": {540, binary.BigEndian, 2},
	} {
		file := make([]byte, 600)
		test.order.PutUint32(file, test.size)
		if header, err := ReadHeader(bytes.NewReader(file)); err != nil || header.Version != test.version || header.Order != test.order {
			t.Errorf("%s = (%d, %v, %v)", name, header.Version, header.Order, err)
		}
	}
	// Garbage.
	if _, err := ReadHeader(bytes.NewReader(bytes.Repeat([]byte{1}, 600))); err == nil {
		t.Errorf("garbage header should error")
	}
}

func geometryOf(t *testing.T, file []byte) Geometry {
	t.Helper()
	header, err := ReadHeader(bytes.NewReader(file))
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	geometry, err := header.Geometry()
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	return geometry
}

func TestParseNifti2SpatialGeometry(t *testing.T) {
	t.Parallel()
	geom := geometryOf(t, imagingtest.Nifti2{
		Dim:       []int64{40, 48, 32}, // W, H, D
		SformCode: 1,
		Srow:      [12]float64{2, 0, 0, -80, 0, 2, 0, -96, 0, 0, 3, -64},
		XYZTUnits: 2, // mm
	}.Bytes())
	if geom.Width != 40 || geom.Height != 48 || geom.Depth != 32 {
		t.Fatalf("dims = %dx%dx%d, want 40x48x32", geom.Width, geom.Height, geom.Depth)
	}
	if geom.DType != "uint16" || geom.BytesPerVoxel != 2 {
		t.Fatalf("dtype = %s/%d, want uint16/2", geom.DType, geom.BytesPerVoxel)
	}
	if geom.AffineCode != 3 {
		t.Fatalf("affineCode = %d, want 3 (sform)", geom.AffineCode)
	}
	// sform's diagonal spacing (2,2,3) must survive the 64-bit read.
	if geom.Affine[0] != 2 || geom.Affine[5] != 2 || geom.Affine[10] != 3 {
		t.Fatalf("affine diagonal = %v %v %v, want 2 2 3", geom.Affine[0], geom.Affine[5], geom.Affine[10])
	}
	if geom.SpaceUnit != "mm" {
		t.Fatalf("spaceUnit = %q, want mm", geom.SpaceUnit)
	}
}

func TestGeometryRefusesSizesThatNoFileHas(t *testing.T) {
	t.Parallel()
	for name, test := range map[string]struct {
		dims   []uint64
		offset uint64
		refuse bool
	}{
		"a large volume":     {[]uint64{1 << 20, 1 << 20, 1 << 10}, 544, false},
		"a volume":           {[]uint64{math.MaxInt32, math.MaxInt32, math.MaxInt32}, 544, true},
		"a series":           {[]uint64{1 << 20, 1 << 20, 1 << 10, 1 << 12}, 544, true},
		"the voxels' offset": {[]uint64{2, 2, 2}, math.MaxInt64, true},
	} {
		file := imagingtest.Nifti2{Dim: make([]int64, len(test.dims))}.Bytes()
		for axis, length := range test.dims {
			binary.LittleEndian.PutUint64(file[24+8*axis:], length)
		}
		binary.LittleEndian.PutUint64(file[168:], test.offset)
		header, err := ReadHeader(bytes.NewReader(file))
		if err != nil {
			t.Fatal(err)
		}
		if geometry, err := header.Geometry(); (err != nil) != test.refuse {
			t.Errorf("%s: %d bytes, error %v", name, geometry.VolumeBytes(), err)
		}
	}
}

func TestReadHeaderReadsNoFurtherThanItsVersion(t *testing.T) {
	t.Parallel()
	// The voxels of a NIfTI-1 file can begin at 352, and those of a NIfTI-2 file at 544.
	for want, file := range map[int64][]byte{
		352: imagingtest.Nifti1{Width: 2, Height: 2, Depth: 2}.Bytes(),
		544: imagingtest.Nifti2{Dim: []int64{8, 8, 8}}.Bytes(),
	} {
		reader := bytes.NewReader(file)
		header, err := ReadHeader(reader)
		if read := reader.Size() - int64(reader.Len()); err != nil || read != want || header.Size() != want {
			t.Errorf("read %d bytes, size %d, error %v, want %d", read, header.Size(), err, want)
		}
	}
}

func TestSformOrientationRAS(t *testing.T) {
	geom := geometryOf(t, imagingtest.Nifti1{
		Width: 1, Height: 1, Depth: 1, SformCode: 1,
		Srow: [12]float32{2, 0, 0, -90, 0, 2, 0, -126, 0, 0, 2, -72},
	}.Bytes())
	if geom.AffineCode != 3 {
		t.Fatalf("affineCode = %d, want 3 (sform)", geom.AffineCode)
	}
	code, ends, planeAxis := Orientation(geom.Affine)
	if code != "RAS" {
		t.Fatalf("orientation = %q, want RAS", code)
	}
	if planeAxis["axial"] != 2 || planeAxis["coronal"] != 1 || planeAxis["sagittal"] != 0 {
		t.Fatalf("planeAxis = %v, want axial=2 coronal=1 sagittal=0", planeAxis)
	}
	if ends[0][1] != "R" || ends[0][0] != "L" {
		t.Fatalf("x-axis ends = %v, want [L R]", ends[0])
	}
}

func TestSformLeftHandedFlip(t *testing.T) {
	// Negative srow_x[0] flips the first voxel axis to point Left -> LAS.
	geom := geometryOf(t, imagingtest.Nifti1{
		Width: 1, Height: 1, Depth: 1, SformCode: 1,
		Srow: [12]float32{-2, 0, 0, 90, 0, 2, 0, -126, 0, 0, 2, -72},
	}.Bytes())
	code, ends, _ := Orientation(geom.Affine)
	if code != "LAS" {
		t.Fatalf("orientation = %q, want LAS", code)
	}
	if ends[0][1] != "L" {
		t.Fatalf("x positive end = %q, want L", ends[0][1])
	}
}

func TestQformQfacFlipsThirdAxis(t *testing.T) {
	// Identity rotation (a=1) with qfac=-1 flips the slice axis -> RAI.
	geom := geometryOf(t, imagingtest.Nifti1{
		Width: 1, Height: 1, Depth: 1, QformCode: 1, Qfac: -1,
	}.Bytes())
	if geom.AffineCode != 2 {
		t.Fatalf("affineCode = %d, want 2 (qform)", geom.AffineCode)
	}
	code, _, planeAxis := Orientation(geom.Affine)
	if code != "RAI" {
		t.Fatalf("orientation = %q, want RAI", code)
	}
	if planeAxis["axial"] != 2 {
		t.Fatalf("axial axis = %d, want 2", planeAxis["axial"])
	}
}

func TestRescaleRecognizesHounsfieldUnits(t *testing.T) {
	// CT stored as unsigned codes with scl_inter=-1024: HU = code - 1024.
	geom := geometryOf(t, imagingtest.Nifti1{
		Width: 1, Height: 1, Depth: 1, SclSlope: 1, SclInter: -1024, XYZTUnits: 2,
	}.Bytes())
	if geom.SclInter != -1024 || geom.SclSlope != 1 {
		t.Fatalf("rescale = slope %v inter %v, want 1/-1024", geom.SclSlope, geom.SclInter)
	}
	if geom.SpaceUnit != "mm" {
		t.Fatalf("space unit = %q, want mm", geom.SpaceUnit)
	}
	vol := Volume{SclSlope: geom.SclSlope, SclInter: geom.SclInter, RawMin: 0, RawMax: 4000}
	if vol.Physical(0) != -1024 || vol.Physical(4000) != 2976 {
		t.Fatalf("physical range = [%v,%v], want [-1024,2976]", vol.Physical(0), vol.Physical(4000))
	}
	if !vol.LooksLikeCT() {
		t.Fatalf("unsigned CT with inter=-1024 should be detected as CT-like")
	}
}

func TestRescaleSlopeScalesPhysicalRange(t *testing.T) {
	// PET-style slope != 1.
	vol := Volume{SclSlope: 2.5, SclInter: 0, RawMin: 0, RawMax: 100}
	if vol.Physical(100) != 250 {
		t.Fatalf("Physical(100) = %v, want 250", vol.Physical(100))
	}
	if vol.Code(250) != 100 {
		t.Fatalf("Code(250) = %v, want 100", vol.Code(250))
	}
}

// TestAffineOfARealFileMatchesNibabel cross-checks the Go affine/orientation
// parse against nibabel's reference output for the real HCP rfMRI:
// AXCODES=LAS, affine=[[-2,0,0,90],[0,2,0,-126],[0,0,2,-72]], scl=NaN (identity),
// units=mm. Opt in via ULTRA_NIFTI_REAL_FILE.
func TestAffineOfARealFileMatchesNibabel(t *testing.T) {
	path := os.Getenv("ULTRA_NIFTI_REAL_FILE")
	if path == "" {
		t.Skip("set ULTRA_NIFTI_REAL_FILE to the rfMRI .nii.gz to cross-check against nibabel")
	}
	vol, err := LoadVolume(path, 0, 0)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	code, _, planeAxis := Orientation(vol.Affine)
	if code != "LAS" {
		t.Fatalf("orientation = %q, want LAS (nibabel ground truth)", code)
	}
	want := [12]float64{-2, 0, 0, 90, 0, 2, 0, -126, 0, 0, 2, -72}
	for i := range want {
		if math.Abs(vol.Affine[i]-want[i]) > 1e-3 {
			t.Fatalf("affine[%d] = %v, want %v", i, vol.Affine[i], want[i])
		}
	}
	// scl_slope/inter are NaN in this file -> must be treated as identity.
	if vol.SclSlope != 1 || vol.SclInter != 0 {
		t.Fatalf("rescale = %v/%v, want identity 1/0 (NaN guard)", vol.SclSlope, vol.SclInter)
	}
	if vol.SpaceUnit != "mm" {
		t.Fatalf("space unit = %q, want mm", vol.SpaceUnit)
	}
	// LAS: i->L (sagittal), j->A (coronal), k->S (axial).
	if planeAxis["sagittal"] != 0 || planeAxis["coronal"] != 1 || planeAxis["axial"] != 2 {
		t.Fatalf("planeAxis = %v, want sagittal=0 coronal=1 axial=2", planeAxis)
	}
	t.Logf("Go parser matches nibabel: orientation=%s affine ok rescale=identity unit=mm", code)
}
