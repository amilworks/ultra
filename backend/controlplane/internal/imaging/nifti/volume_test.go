package nifti

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/imagingtest"
)

func openVolume(t *testing.T, path string, time, channel int) *Volume {
	t.Helper()
	volume, err := OpenVolume(path, time, channel)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = volume.Close() })
	return volume
}

func loadVolume(t *testing.T, path string, time, channel int) (*Volume, []byte) {
	t.Helper()
	volume := openVolume(t, path, time, channel)
	voxels, _, err := volume.Load()
	if err != nil {
		t.Fatalf("t=%d c=%d: %v", time, channel, err)
	}
	return volume, voxels
}

func TestLoadExtractsExactTimepoint(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "series.nii")
	// 2x1x2 spatial, 3 timepoints; each timepoint is a distinct slab.
	values := []uint16{
		1, 2, 3, 4, // t0
		11, 12, 13, 14, // t1
		21, 22, 23, 24, // t2
	}
	imagingtest.WriteUint16Nifti(t, path, 4, 2, 1, 2, 3, 1, values, false)

	for ti, want := range [][]uint16{{1, 2, 3, 4}, {11, 12, 13, 14}, {21, 22, 23, 24}} {
		vol, voxels := loadVolume(t, path, ti, 0)
		if vol.TimeCount != 3 || vol.Time != ti || vol.ChannelCount != 1 {
			t.Fatalf("t=%d geometry = count:%d idx:%d ch:%d", ti, vol.TimeCount, vol.Time, vol.ChannelCount)
		}
		if got := imagingtest.Uint16s(voxels); !slices.Equal(got, want) {
			t.Fatalf("t=%d data = %v, want %v", ti, got, want)
		}
	}

	// Out-of-range timepoints clamp to the last instead of reading past the file.
	vol, voxels := loadVolume(t, path, 99, 0)
	if vol.Time != 2 || !slices.Equal(imagingtest.Uint16s(voxels), []uint16{21, 22, 23, 24}) {
		t.Fatalf("clamp returned idx %d data %v", vol.Time, imagingtest.Uint16s(voxels))
	}
}

func TestLoadGzipMatchesUncompressed(t *testing.T) {
	dir := t.TempDir()
	plain := filepath.Join(dir, "series.nii")
	gz := filepath.Join(dir, "series.nii.gz")
	values := make([]uint16, 2*2*2*5) // 5 timepoints
	for i := range values {
		values[i] = uint16(i)
	}
	imagingtest.WriteUint16Nifti(t, plain, 4, 2, 2, 2, 5, 1, values, false)
	imagingtest.WriteUint16Nifti(t, gz, 4, 2, 2, 2, 5, 1, values, true)

	// Includes the last timepoint, which exercises the streaming discard-to-offset
	// path on the gzip reader.
	for _, ti := range []int{0, 1, 4} {
		_, plainVoxels := loadVolume(t, plain, ti, 0)
		_, gzVoxels := loadVolume(t, gz, ti, 0)
		if !bytes.Equal(plainVoxels, gzVoxels) {
			t.Fatalf("t=%d gzip slab != uncompressed slab", ti)
		}
		wantFirst := uint16(ti * 8) // 8 voxels per timepoint
		if got := binary.LittleEndian.Uint16(gzVoxels[0:2]); got != wantFirst {
			t.Fatalf("t=%d first voxel = %d, want %d", ti, got, wantFirst)
		}
	}
}

func TestLoadChannelAddressing(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "multichannel.nii")
	// 5D: 2x1x2 spatial, T=1, C=2. Channel slabs are consecutive.
	values := []uint16{
		1, 2, 3, 4, // channel 0
		101, 102, 103, 104, // channel 1
	}
	imagingtest.WriteUint16Nifti(t, path, 5, 2, 1, 2, 1, 2, values, false)

	for ci, want := range [][]uint16{{1, 2, 3, 4}, {101, 102, 103, 104}} {
		vol, voxels := loadVolume(t, path, 0, ci)
		if vol.ChannelCount != 2 || vol.Channel != ci || vol.TimeCount != 1 {
			t.Fatalf("c=%d geometry = ch:%d idx:%d t:%d", ci, vol.ChannelCount, vol.Channel, vol.TimeCount)
		}
		if got := imagingtest.Uint16s(voxels); !slices.Equal(got, want) {
			t.Fatalf("c=%d data = %v, want %v", ci, got, want)
		}
	}
}

// volumeFile is a NIfTI-1 file with a code for every voxel.
func volumeFile(t *testing.T, order binary.ByteOrder, datatype int16, dim []int16, slope, inter float32, code func(voxel int) float64) []byte {
	t.Helper()
	header := fields1{DataType: datatype, VoxOffset: size1 + extension, SclSlope: slope, SclInter: inter}
	header.Dim[0] = int16(copy(header.Dim[1:], dim))
	copy(header.Magic[:], "n+1")
	file, err := binary.Append(nil, order, header)
	if err != nil {
		t.Fatal(err)
	}
	order.PutUint32(file, size1)
	file = append(file, 0, 0, 0, 0)
	voxels := 1
	for _, length := range dim {
		voxels *= int(length)
	}
	for voxel := range voxels {
		var stored any
		switch value := code(voxel); datatype {
		case 2:
			stored = uint8(value)
		case 4:
			stored = int16(value)
		case 16:
			stored = float32(value)
		case 512:
			stored = uint16(value)
		}
		if file, err = binary.Append(file, order, stored); err != nil {
			t.Fatal(err)
		}
	}
	return file
}

func writeVolumeFile(t *testing.T, name string, content []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if IsGzip(name) {
		var packed bytes.Buffer
		writer := gzip.NewWriter(&packed)
		if _, err := writer.Write(content); err != nil {
			t.Fatal(err)
		}
		if err := writer.Close(); err != nil {
			t.Fatal(err)
		}
		content = packed.Bytes()
	}
	if err := os.WriteFile(path, content, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

// Every voxel of every plane is where the standard has it: x is the fastest axis, then y, z, time and channel. The
// volume is larger than what is in memory at a time.
func TestPlanesHoldTheVoxelsOfTheirVolume(t *testing.T) {
	t.Parallel()
	const width, height, depth, times, channels = 37, 41, 19, 2, 2
	const voxels = width * height * depth
	if voxels <= pieceVoxels {
		t.Fatal("the volume is read in one piece")
	}
	scattered := func(voxel int) float64 { return float64((voxel*7919 + voxel/voxels*13) % 251) }
	for name, test := range map[string]struct {
		order    binary.ByteOrder
		datatype int16
		code     func(voxel int) float64
	}{
		"uint8":              {binary.LittleEndian, 2, scattered},
		"int16":              {binary.LittleEndian, 4, func(voxel int) float64 { return 100*scattered(voxel) - 12000 }},
		"big-endian int16":   {binary.BigEndian, 4, func(voxel int) float64 { return 100*scattered(voxel) - 12000 }},
		"uint16":             {binary.LittleEndian, 512, func(voxel int) float64 { return 260 * scattered(voxel) }},
		"float32":            {binary.LittleEndian, 16, func(voxel int) float64 { return scattered(voxel)/8 - 3 }},
		"big-endian float32": {binary.BigEndian, 16, func(voxel int) float64 { return scattered(voxel)/8 - 3 }},
	} {
		file := volumeFile(t, test.order, test.datatype, []int16{width, height, depth, times, channels}, 0, 0, test.code)
		for _, path := range []string{writeVolumeFile(t, "volume.nii", file), writeVolumeFile(t, "volume.nii.gz", file)} {
			volume := openVolume(t, path, 1, 1)
			start := (times + 1) * voxels
			check := func(axis string, index int, voxel func(x, y int) int) {
				plane, err := volume.Plane(axis, index)
				if err != nil {
					t.Fatalf("%s: %s=%d: %v", name, axis, index, err)
				}
				for y := range plane.Height {
					for x, code := range plane.row(y, make([]float64, plane.Width)) {
						if want := test.code(start + voxel(x, y)); code != want {
							t.Fatalf("%s: %s=%d: the pixel at %d,%d has the code %g, want %g", name, axis, index, x, y, code, want)
						}
					}
				}
			}
			// The planes of a packed file are also read from the last to the first.
			for x := width - 1; x >= 0; x -= 12 {
				check("x", x, func(col, row int) int { return (row*height+col)*width + x })
			}
			for y := height - 1; y >= 0; y -= 20 {
				check("y", y, func(col, row int) int { return (row*height+y)*width + col })
			}
			for z := range depth {
				check("z", z, func(col, row int) int { return (z*height+row)*width + col })
			}
			check("z", depth+5, func(col, row int) int { return ((depth-1)*height+row)*width + col })

			loaded, codes, err := volume.Load()
			found, rangeErr := volume.Range()
			if err != nil || rangeErr != nil || codes != found {
				t.Fatalf("%s: range %+v, error %v when it is loaded, range %+v, error %v when it is not", name, codes, err, found, rangeErr)
			}
			want := Range{found: true, Min: test.code(start), Max: test.code(start)}
			little := volume.Geometry
			little.Order = binary.LittleEndian
			for voxel, code := range little.decode(loaded, make([]float64, voxels)) {
				if code != test.code(start+voxel) {
					t.Fatalf("%s: voxel %d has the code %g, want %g", name, voxel, code, test.code(start+voxel))
				}
				want.Min, want.Max = min(want.Min, code), max(want.Max, code)
			}
			if codes != want {
				t.Errorf("%s: range %+v, want %+v", name, codes, want)
			}
		}
	}
}

func TestRangeLeavesOutWhatIsNotFinite(t *testing.T) {
	t.Parallel()
	nan, inf := math.NaN(), math.Inf(1)
	for name, test := range map[string]struct {
		codes []float64
		want  [2]float64
	}{
		"numbers between": {[]float64{nan, 3, inf, -2, -inf, 1}, [2]float64{-2, 3}},
		"no number":       {[]float64{nan, inf, nan, -inf, nan, nan}, [2]float64{0, 0}},
	} {
		file := volumeFile(t, binary.LittleEndian, 16, []int16{3, 2, 1}, 0, 0, func(voxel int) float64 { return test.codes[voxel] })
		volume := openVolume(t, writeVolumeFile(t, "volume.nii", file), 0, 0)
		whole, err := volume.Range()
		if err != nil {
			t.Fatal(err)
		}
		plane, err := volume.Plane("z", 0)
		if err != nil {
			t.Fatal(err)
		}
		for part, got := range map[string]Range{"volume": whole, "plane": plane.Range()} {
			if got.Min != test.want[0] || got.Max != test.want[1] {
				t.Errorf("%s: the range of the %s is %g to %g, want %v", name, part, got.Min, got.Max, test.want)
			}
		}
	}
}

func TestAPlaneIsDrawnInPhysicalUnits(t *testing.T) {
	t.Parallel()
	codes := []float64{math.Inf(-1), -10, 0, 10, 20, 30, math.Inf(1), math.NaN()}
	for name, test := range map[string]struct {
		slope, inter float32
		window       Range
		gamma        float64
		negative     bool
		want         []uint8
	}{
		"the codes":          {1, 0, Range{Min: 0, Max: 20}, 1, false, []uint8{0, 0, 0, 128, 255, 255, 255, 0}},
		"scaled":             {2, 100, Range{Min: 100, Max: 140}, 1, false, []uint8{0, 0, 0, 128, 255, 255, 255, 0}},
		"with a falling one": {-2, 100, Range{Min: 60, Max: 100}, 1, false, []uint8{255, 255, 255, 128, 0, 0, 0, 0}},
		"negative":           {1, 0, Range{Min: 0, Max: 20}, 1, true, []uint8{255, 255, 255, 127, 0, 0, 0, 255}},
		"with a gamma":       {1, 0, Range{Min: 0, Max: 40}, 2, false, []uint8{0, 0, 0, 128, 180, 221, 255, 0}},
		"with one value":     {1, 0, Range{Min: 10, Max: 10}, 1, false, []uint8{0, 0, 0, 0, 255, 255, 255, 0}},
	} {
		file := volumeFile(t, binary.LittleEndian, 16, []int16{int16(len(codes)), 1, 1}, test.slope, test.inter, func(voxel int) float64 { return codes[voxel] })
		plane, err := openVolume(t, writeVolumeFile(t, "volume.nii", file), 0, 0).Plane("z", 0)
		if err != nil {
			t.Fatal(err)
		}
		if got := plane.Draw(test.window, test.gamma, test.negative).Pix; !slices.Equal(got, test.want) {
			t.Errorf("%s: drawn as %v, want %v", name, got, test.want)
		}
	}
}

func TestAFileThatEndsEarlyHasOnlyThePlanesBefore(t *testing.T) {
	t.Parallel()
	file := volumeFile(t, binary.LittleEndian, 2, []int16{4, 3, 5}, 0, 0, func(voxel int) float64 { return float64(voxel) })
	file = file[:len(file)-13] // the last layer and a voxel
	for _, name := range []string{"volume.nii", "volume.nii.gz"} {
		volume := openVolume(t, writeVolumeFile(t, name, file), 0, 0)
		if _, err := volume.Plane("z", 2); err != nil {
			t.Errorf("%s: z=2: %v", name, err)
		}
		for _, axis := range []string{"x", "y", "z"} {
			if _, err := volume.Plane(axis, 3); err == nil || !strings.Contains(err.Error(), "ends before its voxels") {
				t.Errorf("%s: %s=3: error = %v", name, axis, err)
			}
		}
		if _, err := volume.Range(); err == nil {
			t.Errorf("%s: there is a range of voxels that are not there", name)
		}
		if _, _, err := volume.Load(); err == nil {
			t.Errorf("%s: a volume is loaded that is not there", name)
		}
	}
}

func TestAVolumeAboveTheLimitIsNotGoneThrough(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "huge.nii")
	// The header names a volume of 16 GB; the file has a few bytes.
	const voxOffset = 352
	raw := make([]byte, voxOffset+8)
	binary.LittleEndian.PutUint32(raw[0:4], 348)
	binary.LittleEndian.PutUint16(raw[40:42], 3)
	binary.LittleEndian.PutUint16(raw[42:44], 2000)
	binary.LittleEndian.PutUint16(raw[44:46], 2000)
	binary.LittleEndian.PutUint16(raw[46:48], 2000) // 2000^3 * 2 bytes ~= 16 GB
	binary.LittleEndian.PutUint16(raw[70:72], 512)
	binary.LittleEndian.PutUint16(raw[72:74], 16)
	binary.LittleEndian.PutUint32(raw[108:112], math.Float32bits(float32(voxOffset)))
	copy(raw[344:348], []byte{'n', '+', '1', 0})
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatalf("write: %v", err)
	}
	volume := openVolume(t, path, 0, 0)
	if _, _, err := volume.Load(); err == nil || !strings.Contains(err.Error(), "limit") {
		t.Errorf("Load: error = %v", err)
	}
	if _, err := volume.Range(); err == nil || !strings.Contains(err.Error(), "limit") {
		t.Errorf("Range: error = %v", err)
	}
}

// TestLoadBoundsTheMemoryOfARealFile proves the bounded reader holds only one
// timepoint (~MB) in memory even for the real 4.33 GB 4D fMRI, including the
// worst-case last timepoint. Opt in by pointing ULTRA_NIFTI_REAL_FILE at the
// uploaded .nii.gz; skipped otherwise so CI stays hermetic.
func TestLoadBoundsTheMemoryOfARealFile(t *testing.T) {
	path := os.Getenv("ULTRA_NIFTI_REAL_FILE")
	if path == "" {
		t.Skip("set ULTRA_NIFTI_REAL_FILE to the rfMRI .nii.gz to run the memory bound check")
	}

	const maxHeapDelta = int64(128) << 20 // 128 MiB ceiling for one ~3.6 MB slab
	for _, ti := range []int{0, 1199} {
		runtime.GC()
		var before runtime.MemStats
		runtime.ReadMemStats(&before)

		vol, voxels := loadVolume(t, path, ti, 0)

		var after runtime.MemStats
		runtime.ReadMemStats(&after)
		delta := int64(after.HeapAlloc) - int64(before.HeapAlloc)
		t.Logf("t=%d: timepoints=%d volume=%dx%dx%d slab=%d bytes heapDelta=%.1f MiB",
			ti, vol.TimeCount, vol.Width, vol.Height, vol.Depth, len(voxels), float64(delta)/(1<<20))
		if delta > maxHeapDelta {
			t.Fatalf("t=%d heap delta %.1f MiB exceeds %.0f MiB — not bounded to one timepoint",
				ti, float64(delta)/(1<<20), float64(maxHeapDelta)/(1<<20))
		}
		runtime.KeepAlive(voxels)
	}
}
