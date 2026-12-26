package nifti

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/imagingtest"
)

func TestLoadVolumeExtractsExactTimepoint(t *testing.T) {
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
		vol, err := LoadVolume(path, ti, 0)
		if err != nil {
			t.Fatalf("t=%d: %v", ti, err)
		}
		if vol.TimeCount != 3 || vol.TimeIndex != ti || vol.ChannelCount != 1 {
			t.Fatalf("t=%d geometry = count:%d idx:%d ch:%d", ti, vol.TimeCount, vol.TimeIndex, vol.ChannelCount)
		}
		if got := imagingtest.Uint16s(vol.Data); !slices.Equal(got, want) {
			t.Fatalf("t=%d data = %v, want %v", ti, got, want)
		}
	}

	// Out-of-range timepoints clamp to the last instead of reading past the file.
	vol, err := LoadVolume(path, 99, 0)
	if err != nil {
		t.Fatalf("clamp: %v", err)
	}
	if vol.TimeIndex != 2 || !slices.Equal(imagingtest.Uint16s(vol.Data), []uint16{21, 22, 23, 24}) {
		t.Fatalf("clamp returned idx %d data %v", vol.TimeIndex, imagingtest.Uint16s(vol.Data))
	}
}

func TestLoadVolumeGzipMatchesUncompressed(t *testing.T) {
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
		plainVol, err := LoadVolume(plain, ti, 0)
		if err != nil {
			t.Fatalf("plain t=%d: %v", ti, err)
		}
		gzVol, err := LoadVolume(gz, ti, 0)
		if err != nil {
			t.Fatalf("gzip t=%d: %v", ti, err)
		}
		if !bytes.Equal(plainVol.Data, gzVol.Data) {
			t.Fatalf("t=%d gzip slab != uncompressed slab", ti)
		}
		wantFirst := uint16(ti * 8) // 8 voxels per timepoint
		if got := binary.LittleEndian.Uint16(gzVol.Data[0:2]); got != wantFirst {
			t.Fatalf("t=%d first voxel = %d, want %d", ti, got, wantFirst)
		}
	}
}

func TestLoadVolumeChannelAddressing(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "multichannel.nii")
	// 5D: 2x1x2 spatial, T=1, C=2. Channel slabs are consecutive.
	values := []uint16{
		1, 2, 3, 4, // channel 0
		101, 102, 103, 104, // channel 1
	}
	imagingtest.WriteUint16Nifti(t, path, 5, 2, 1, 2, 1, 2, values, false)

	for ci, want := range [][]uint16{{1, 2, 3, 4}, {101, 102, 103, 104}} {
		vol, err := LoadVolume(path, 0, ci)
		if err != nil {
			t.Fatalf("c=%d: %v", ci, err)
		}
		if vol.ChannelCount != 2 || vol.ChannelIndex != ci || vol.TimeCount != 1 {
			t.Fatalf("c=%d geometry = ch:%d idx:%d t:%d", ci, vol.ChannelCount, vol.ChannelIndex, vol.TimeCount)
		}
		if got := imagingtest.Uint16s(vol.Data); !slices.Equal(got, want) {
			t.Fatalf("c=%d data = %v, want %v", ci, got, want)
		}
	}
}

func TestLoadVolumeRejectsOversizeVolume(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "huge.nii")
	// Declare a single-volume size far over the 2 GiB cap with a tiny file, so a
	// malformed/hostile header is rejected instead of attempting a giant alloc.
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
	if _, err := LoadVolume(path, 0, 0); err == nil {
		t.Fatalf("expected oversize volume to be rejected")
	}
}

// TestLoadVolumeBoundsTheMemoryOfARealFile proves the bounded reader holds only one
// timepoint (~MB) in memory even for the real 4.33 GB 4D fMRI, including the
// worst-case last timepoint. Opt in by pointing ULTRA_NIFTI_REAL_FILE at the
// uploaded .nii.gz; skipped otherwise so CI stays hermetic.
func TestLoadVolumeBoundsTheMemoryOfARealFile(t *testing.T) {
	path := os.Getenv("ULTRA_NIFTI_REAL_FILE")
	if path == "" {
		t.Skip("set ULTRA_NIFTI_REAL_FILE to the rfMRI .nii.gz to run the memory bound check")
	}

	const maxHeapDelta = int64(128) << 20 // 128 MiB ceiling for one ~3.6 MB slab
	for _, ti := range []int{0, 1199} {
		runtime.GC()
		var before runtime.MemStats
		runtime.ReadMemStats(&before)

		vol, err := LoadVolume(path, ti, 0)
		if err != nil {
			t.Fatalf("t=%d: %v", ti, err)
		}

		var after runtime.MemStats
		runtime.ReadMemStats(&after)
		delta := int64(after.HeapAlloc) - int64(before.HeapAlloc)
		t.Logf("t=%d: timepoints=%d volume=%dx%dx%d slab=%d bytes heapDelta=%.1f MiB",
			ti, vol.TimeCount, vol.Width, vol.Height, vol.Depth, len(vol.Data), float64(delta)/(1<<20))
		if delta > maxHeapDelta {
			t.Fatalf("t=%d heap delta %.1f MiB exceeds %.0f MiB — not bounded to one timepoint",
				ti, float64(delta)/(1<<20), float64(maxHeapDelta)/(1<<20))
		}
		runtime.KeepAlive(vol)
	}
}
