package nifti

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/imagingtest"
)

func TestHeaderVersion(t *testing.T) {
	t.Parallel()
	// NIfTI-1: sizeof_hdr 348.
	h1 := make([]byte, 4)
	binary.LittleEndian.PutUint32(h1, 348)
	if _, v, err := HeaderVersion(h1); err != nil || v != 1 {
		t.Fatalf("NIfTI-1 detection = (%d, %v), want (1, nil)", v, err)
	}
	// NIfTI-2: sizeof_hdr 540.
	h2 := make([]byte, 4)
	binary.LittleEndian.PutUint32(h2, 540)
	if _, v, err := HeaderVersion(h2); err != nil || v != 2 {
		t.Fatalf("NIfTI-2 detection = (%d, %v), want (2, nil)", v, err)
	}
	// Big-endian NIfTI-2.
	h2be := make([]byte, 4)
	binary.BigEndian.PutUint32(h2be, 540)
	if order, v, err := HeaderVersion(h2be); err != nil || v != 2 || order != binary.BigEndian {
		t.Fatalf("big-endian NIfTI-2 = (%v, %d, %v), want (BE, 2, nil)", order, v, err)
	}
	// Garbage.
	if _, _, err := HeaderVersion([]byte{1, 2, 3, 4}); err == nil {
		t.Fatalf("garbage header should error")
	}
}

func TestParseNifti2SpatialGeometry(t *testing.T) {
	t.Parallel()
	cfg := imagingtest.Nifti2{
		Dim:       []int64{40, 48, 32}, // W, H, D
		SformCode: 1,
		Srow:      [12]float64{2, 0, 0, -80, 0, 2, 0, -96, 0, 0, 3, -64},
		XYZTUnits: 2, // mm
	}
	geom, err := ParseGeometry(cfg.Bytes())
	if err != nil {
		t.Fatalf("ParseGeometry(NIfTI-2) failed: %v", err)
	}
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

func TestReadHeaderConsumesPerVersion(t *testing.T) {
	t.Parallel()
	// NIfTI-2 stream consumes the full 544 bytes.
	h2 := imagingtest.Nifti2{Dim: []int64{8, 8, 8}}.Bytes()
	_, consumed, err := ReadHeader(bytes.NewReader(h2))
	if err != nil || consumed != Header2ReadSize {
		t.Fatalf("NIfTI-2 consumed = (%d, %v), want (%d, nil)", consumed, err, Header2ReadSize)
	}
	// NIfTI-1 stream consumes only 352, so a small vox_offset is never over-read.
	h1 := imagingtest.Nifti1{Width: 2, Height: 2, Depth: 2}.Bytes()
	_, consumed1, err := ReadHeader(bytes.NewReader(h1))
	if err != nil || consumed1 != header1ReadSize {
		t.Fatalf("NIfTI-1 consumed = (%d, %v), want (%d, nil)", consumed1, err, header1ReadSize)
	}
}

func parseTestHeader(t *testing.T, cfg imagingtest.Nifti1) Geometry {
	t.Helper()
	geom, err := ParseGeometry(cfg.Bytes())
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	return geom
}

func TestSformOrientationRAS(t *testing.T) {
	geom := parseTestHeader(t, imagingtest.Nifti1{
		Width: 1, Height: 1, Depth: 1, SformCode: 1,
		Srow: [12]float32{2, 0, 0, -90, 0, 2, 0, -126, 0, 0, 2, -72},
	})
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
	geom := parseTestHeader(t, imagingtest.Nifti1{
		Width: 1, Height: 1, Depth: 1, SformCode: 1,
		Srow: [12]float32{-2, 0, 0, 90, 0, 2, 0, -126, 0, 0, 2, -72},
	})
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
	geom := parseTestHeader(t, imagingtest.Nifti1{
		Width: 1, Height: 1, Depth: 1, QformCode: 1, Qfac: -1,
	})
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
	geom := parseTestHeader(t, imagingtest.Nifti1{
		Width: 1, Height: 1, Depth: 1, SclSlope: 1, SclInter: -1024, XYZTUnits: 2,
	})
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
