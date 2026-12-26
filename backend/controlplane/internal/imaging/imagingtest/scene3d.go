package imagingtest

import (
	"archive/zip"
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The PLY fixtures below reproduce the property layouts of the two MEASURED reference
// files (backend/contracts/scene3d/CONTRACT.md Appendix A).
const (
	SplatStride      = 236
	PointCloudStride = 27
)

// SplatHeader writes Postshot's layout: x/y/z, DC colour, restCount f_rest_*
// coefficients, opacity, log scales and a rotation quat — and NO normals, which
// is why the real stride is 236 and not INRIA's 248.
func SplatHeader(vertexCount int64, restCount int, comment string) string {
	var builder strings.Builder
	builder.WriteString("ply\nformat binary_little_endian 1.0\n")
	if comment != "" {
		builder.WriteString("comment " + comment + "\n")
	}
	fmt.Fprintf(&builder, "element vertex %d\n", vertexCount)
	for _, axis := range []string{"x", "y", "z"} {
		builder.WriteString("property float " + axis + "\n")
	}
	for index := 0; index < 3; index++ {
		fmt.Fprintf(&builder, "property float f_dc_%d\n", index)
	}
	for index := 0; index < restCount; index++ {
		fmt.Fprintf(&builder, "property float f_rest_%d\n", index)
	}
	builder.WriteString("property float opacity\n")
	for index := 0; index < 3; index++ {
		fmt.Fprintf(&builder, "property float scale_%d\n", index)
	}
	for index := 0; index < 4; index++ {
		fmt.Fprintf(&builder, "property float rot_%d\n", index)
	}
	builder.WriteString("end_header\n")
	return builder.String()
}

// PointCloudHeader writes the dense-point layout: coordinates, normals and
// uchar RGB — 27 bytes per vertex.
func PointCloudHeader(vertexCount int64) string {
	var builder strings.Builder
	builder.WriteString("ply\nformat binary_little_endian 1.0\n")
	fmt.Fprintf(&builder, "element vertex %d\n", vertexCount)
	for _, name := range []string{"x", "y", "z", "nx", "ny", "nz"} {
		builder.WriteString("property float " + name + "\n")
	}
	for _, name := range []string{"red", "green", "blue"} {
		builder.WriteString("property uchar " + name + "\n")
	}
	builder.WriteString("end_header\n")
	return builder.String()
}

// Splat is a whole splat file: its header and exactly as many zeroed records as it declares.
func Splat(vertexCount int64) []byte {
	header := SplatHeader(vertexCount, 45, "postshot.anti_aliasing=1")
	return append([]byte(header), make([]byte, SplatStride*vertexCount)...)
}

// PointCloud is a whole point-cloud file, like Splat.
func PointCloud(vertexCount int64) []byte {
	return append([]byte(PointCloudHeader(vertexCount)), make([]byte, PointCloudStride*vertexCount)...)
}

// WriteColmapModel materializes a reconstruction as a directory tree. Member
// CONTENT is deliberately meaningless: recognition is structural, and a probe
// that needed real records would have to walk a variable-stride images.bin.
func WriteColmapModel(t *testing.T, root string, relatives ...string) string {
	t.Helper()
	for _, relative := range relatives {
		path := filepath.Join(root, filepath.FromSlash(relative))
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatalf("mkdir %s: %v", relative, err)
		}
		if err := os.WriteFile(path, []byte("colmap"), 0o600); err != nil {
			t.Fatalf("write %s: %v", relative, err)
		}
	}
	return root
}

// ColmapZip is an archive with the same meaningless members.
func ColmapZip(t *testing.T, names ...string) []byte {
	t.Helper()
	var buffer bytes.Buffer
	writer := zip.NewWriter(&buffer)
	for _, name := range names {
		entry, err := writer.Create(name)
		if err != nil {
			t.Fatalf("zip create %s: %v", name, err)
		}
		if _, err := entry.Write([]byte("colmap")); err != nil {
			t.Fatalf("zip write %s: %v", name, err)
		}
	}
	if err := writer.Close(); err != nil {
		t.Fatalf("zip close: %v", err)
	}
	return buffer.Bytes()
}
