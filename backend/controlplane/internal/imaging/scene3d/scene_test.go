package scene3d

import (
	"path/filepath"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/imagingtest"
)

func TestPeekGoesByTheNameFirst(t *testing.T) {
	t.Parallel()

	splat := writeFile(t, "splat", imagingtest.Splat(4))
	for _, name := range []string{"scene.ply", "SCENE.PLY"} {
		if info, ok := Peek(name, splat); !ok || info.Format != "ply" || info.Kind != "splat" || !info.HasPly {
			t.Fatalf("Peek(%q) = %+v ok=%t, want a splat", name, info, ok)
		}
	}
	// Compact containers are not advertised until their derive path is implemented:
	// they must not reach the PLY parser because of their ending.
	for _, name := range []string{"scan.tif", "volume.nii.gz", "notes.txt", "plywood.txt", "model.ply.gz", "cloud.splat", "drone.spz", "web.ksplat", "packed.sog"} {
		if info, ok := Peek(name, splat); ok {
			t.Fatalf("Peek(%q) = %+v, want no scene", name, info)
		}
	}
	if info, ok := Peek("drone.spz", filepath.Join(t.TempDir(), "nonexistent.spz")); ok {
		t.Fatalf("Peek(missing) = %+v, want no scene", info)
	}

	info, ok := Peek("fake.ply", writeFile(t, "fake.ply", []byte("this is not a PLY file at all")))
	if !ok || info.Kind != "unknown" || info.UnsupportedReason == "" {
		t.Fatalf("malformed named PLY = %+v ok=%t, want a recognized unsupported scene", info, ok)
	}
}

func TestPeekCoversPlyAndColmap(t *testing.T) {
	t.Parallel()

	scenes := []struct{ name, path, format, kind string }{
		{"drone.ply", writeFile(t, "drone.ply", imagingtest.PointCloud(4)), "ply", "pointcloud"},
		// COLMAP reports its own kind, not a splat/pointcloud guess.
		{"office-scan", colmapModelDir(t, "sparse/0/cameras.bin", "sparse/0/images.bin", "sparse/0/points3D.bin"), "colmap", "colmap"},
		{"office.zip", writeFile(t, "office.zip", imagingtest.ColmapZip(t, "sparse/0/cameras.bin", "sparse/0/images.bin")), "colmap", "colmap"},
		{"bundle.zip", writeFile(t, "bundle.zip", imagingtest.ColmapZip(t, "cameras.bin", "images.bin", "fused.ply")), "reconstruction_bundle", "reconstruction"},
	}
	for _, scene := range scenes {
		info, ok := Peek(scene.name, scene.path)
		if !ok || info.Format != scene.format || info.Kind != scene.kind || info.HasColmap == info.HasPly {
			t.Errorf("Peek(%s) = %+v ok=%t, want %s/%s", scene.name, info, ok, scene.format, scene.kind)
		}
	}
	if info, ok := Peek("docs", colmapModelDir(t, "docs/reports/field-notes/images.txt")); ok {
		t.Errorf("Peek accepted a tree that merely contains an images.txt: %+v", info)
	}
}
