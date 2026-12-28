package scene3d

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/imagingtest"
)

// The two MEASURED reference files (backend/contracts/scene3d/CONTRACT.md Appendix A). Rendered at their real
// vertex counts the splat header is byte-identical to the source's 1512-byte header, so the stride and data-offset
// assertions here are ground truth, not self-agreement.
//
//	fused_model1_superpoint.ply           2,068,089 verts, stride 27
//	willaGlobalonlyDrone-deleted_env-1.ply 14,469,103 splats, stride 236, offset 1512
const (
	referencePointCloudVertices = int64(2_068_089)
	referenceSplatVertices      = int64(14_469_103)
	referenceSplatDataOffset    = int64(1512)
)

func TestParsePlyMatchesMeasuredReferenceLayouts(t *testing.T) {
	t.Parallel()

	splat, err := parsePly([]byte(imagingtest.SplatHeader(referenceSplatVertices, 45, "postshot.anti_aliasing=1")))
	if err != nil {
		t.Fatalf("parsePly rejected the reference splat header: %v", err)
	}
	if splat.Species != "splat" {
		t.Fatalf("splat species = %q, want splat", splat.Species)
	}
	if splat.StrideBytes != imagingtest.SplatStride {
		t.Fatalf("splat stride = %d, want %d (Postshot omits nx/ny/nz)", splat.StrideBytes, imagingtest.SplatStride)
	}
	if splat.DataOffset != referenceSplatDataOffset {
		t.Fatalf("splat data offset = %d, want %d", splat.DataOffset, referenceSplatDataOffset)
	}
	if splat.VertexCount != referenceSplatVertices {
		t.Fatalf("splat vertex count = %d, want %d", splat.VertexCount, referenceSplatVertices)
	}
	if splat.PropertyCount != 59 {
		t.Fatalf("splat property count = %d, want 59", splat.PropertyCount)
	}
	if splat.DeclaredSHDegree != 3 {
		t.Fatalf("splat declared SH = degree %d, want 3 from 45 f_rest_*", splat.DeclaredSHDegree)
	}
	if splat.Writer != "postshot" {
		t.Fatalf("splat writer = %q, want postshot", splat.Writer)
	}

	points, err := parsePly([]byte(imagingtest.PointCloudHeader(referencePointCloudVertices)))
	if err != nil {
		t.Fatalf("parsePly rejected the reference point-cloud header: %v", err)
	}
	if points.Species != "pointcloud" {
		t.Fatalf("point-cloud species = %q, want pointcloud", points.Species)
	}
	if points.StrideBytes != imagingtest.PointCloudStride {
		t.Fatalf("point-cloud stride = %d, want %d", points.StrideBytes, imagingtest.PointCloudStride)
	}
	if points.VertexCount != referencePointCloudVertices {
		t.Fatalf("point-cloud vertex count = %d, want %d", points.VertexCount, referencePointCloudVertices)
	}
	if points.DeclaredSHDegree != 0 || points.Writer != "" {
		t.Fatalf("point cloud = degree %d writer %q, want 0 and no writer", points.DeclaredSHDegree, points.Writer)
	}
}

// A hardcoded layout misreads every field of a file whose writer emits a
// different property set, so stride and offset must move with the header.
func TestParsePlyDerivesLayoutFromTheHeader(t *testing.T) {
	t.Parallel()

	inria := "ply\nformat binary_little_endian 1.0\nelement vertex 7\n" +
		"property float x\nproperty float y\nproperty float z\n" +
		"property float nx\nproperty float ny\nproperty float nz\n"
	for index := 0; index < 3; index++ {
		inria += fmt.Sprintf("property float f_dc_%d\n", index)
	}
	for index := 0; index < 45; index++ {
		inria += fmt.Sprintf("property float f_rest_%d\n", index)
	}
	inria += "property float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\n" +
		"property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\nend_header\n"
	withNormals, err := parsePly([]byte(inria))
	if err != nil || withNormals.StrideBytes != 248 {
		t.Fatalf("INRIA-style stride = %d (%v), want 248", withNormals.StrideBytes, err)
	}

	// Degree 0 (no f_rest_* at all) is a real, shippable file, not an error.
	degreeZero, err := parsePly([]byte(imagingtest.SplatHeader(7, 0, "")))
	if err != nil || degreeZero.StrideBytes != imagingtest.SplatStride-45*4 || degreeZero.DeclaredSHDegree != 0 {
		t.Fatalf("degree-0 splat = stride %d degree %d (%v), want stride %d degree 0",
			degreeZero.StrideBytes, degreeZero.DeclaredSHDegree, err, imagingtest.SplatStride-45*4)
	}

	// Degree 1 and 2 allocations round-trip through the (d+1)^2-1 identity.
	for restCount, wantDegree := range map[int]int{9: 1, 24: 2} {
		info, err := parsePly([]byte(imagingtest.SplatHeader(7, restCount, "")))
		if err != nil || info.DeclaredSHDegree != wantDegree {
			t.Fatalf("%d f_rest_* -> degree %d (%v), want %d", restCount, info.DeclaredSHDegree, err, wantDegree)
		}
	}

	// A comment shifts the data offset by exactly its own length.
	base, _ := parsePly([]byte(imagingtest.SplatHeader(7, 45, "")))
	commented, _ := parsePly([]byte(imagingtest.SplatHeader(7, 45, "postshot.anti_aliasing=1")))
	if delta := commented.DataOffset - base.DataOffset; delta != int64(len("comment postshot.anti_aliasing=1\n")) {
		t.Fatalf("comment shifted the data offset by %d bytes, want %d", delta, len("comment postshot.anti_aliasing=1\n"))
	}

	// CRLF headers parse identically to LF ones.
	crlf, err := parsePly([]byte(strings.ReplaceAll(imagingtest.PointCloudHeader(7), "\n", "\r\n")))
	if err != nil || crlf.StrideBytes != imagingtest.PointCloudStride {
		t.Fatalf("CRLF header stride = %d (%v), want %d", crlf.StrideBytes, err, imagingtest.PointCloudStride)
	}
	if crlf.DataOffset != int64(len(imagingtest.PointCloudHeader(7))+strings.Count(imagingtest.PointCloudHeader(7), "\n")) {
		t.Fatalf("CRLF data offset = %d, want the byte length of the CRLF header", crlf.DataOffset)
	}

	// The Python worker can address a vertex element after a fixed-width prefix.
	// Admission must compute the same offset instead of rejecting a file the worker
	// can decode.
	prefixedHeader := "ply\nformat binary_little_endian 1.0\nelement camera 2\nproperty float focal\n" +
		"element vertex 3\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
	prefixed, err := parsePly([]byte(prefixedHeader))
	if err != nil || prefixed.DataOffset != int64(len(prefixedHeader)+8) {
		t.Fatalf("fixed-prefix data offset = %d (%v), want %d", prefixed.DataOffset, err, len(prefixedHeader)+8)
	}
}

func TestParsePlyRejectsHeadersItCannotDescribeExactly(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name   string
		header string
	}{
		{name: "not-a-ply", header: "PK\x03\x04not a ply at all\n"},
		{name: "no-end-header", header: "ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\n"},
		{name: "unknown-scalar-type", header: "ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float16 x\nproperty float y\nproperty float z\nend_header\n"},
		{
			name: "vertex-list-property",
			header: "ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n" +
				"property list uchar int extra\nend_header\n",
		},
		{
			name: "variable-width-element-before-vertex",
			header: "ply\nformat binary_little_endian 1.0\nelement camera 2\nproperty list uchar float calibration\n" +
				"element vertex 3\nproperty float x\nproperty float y\nproperty float z\nend_header\n",
		},
		{
			name: "two-vertex-elements",
			header: "ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n" +
				"element vertex 4\nproperty float x\nend_header\n",
		},
		{name: "no-coordinates", header: "ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty uchar red\nend_header\n"},
		{name: "ascii", header: "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nend_header\n"},
		{
			name: "partial-splat-schema",
			header: "ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n" +
				"property float f_dc_0\nproperty float opacity\nproperty float scale_0\nproperty float rot_0\nend_header\n",
		},
		{name: "unknown-byte-order", header: "ply\nformat binary_middle_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nend_header\n"},
		{name: "no-vertex-element", header: "ply\nformat binary_little_endian 1.0\nelement face 3\nproperty list uchar int vertex_indices\nend_header\n"},
	}
	for _, test := range tests {
		test := test
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			if info, err := parsePly([]byte(test.header)); err == nil {
				t.Fatalf("parsePly accepted %s: %+v", test.name, info)
			}
		})
	}
}

func TestPeekPlyBoundsTheReadAndVerifiesThePayloadIsPresent(t *testing.T) {
	t.Parallel()

	full := imagingtest.Splat(4)
	info, err := peekPly(writeFile(t, "scene.ply", full))
	if err != nil || info.StrideBytes != imagingtest.SplatStride || info.VertexCount != 4 {
		t.Fatalf("peekPly(complete) = %+v, %v", info, err)
	}
	if _, err := peekPly(writeFile(t, "truncated.ply", full[:len(full)-1])); err == nil {
		t.Fatal("peekPly accepted a truncated splat file")
	}

	// A header that does not end inside the peek window is rejected rather than
	// read further: the sniff must stay O(1) against a multi-gigabyte source.
	oversized := "ply\nformat binary_little_endian 1.0\n" +
		strings.Repeat("comment padding to push end_header past the sniff window\n", 2000) +
		"element vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
	if int64(len(oversized)) <= plyHeaderMaxBytes {
		t.Fatalf("oversized fixture is %d bytes, expected more than the %d-byte window", len(oversized), plyHeaderMaxBytes)
	}
	if _, err := peekPly(writeFile(t, "oversized.ply", []byte(oversized))); err == nil {
		t.Fatal("peekPly accepted a header longer than its bounded read")
	}

	if _, err := peekPly(filepath.Join(t.TempDir(), "missing.ply")); err == nil {
		t.Fatal("peekPly accepted a missing file")
	}
}

// TestPeekPlyAgainstRealReferenceFiles validates the sniff against the actual
// measured sources (Appendix A) rather than against fixtures we wrote ourselves.
// Skipped unless the env vars point at them:
//
//	ULTRA_SCENE3D_SPLAT_FIXTURE=<dir>/willaGlobalonlyDrone-deleted_env-1.ply
//	ULTRA_SCENE3D_POINTS_FIXTURE=<dir>/fused_model1_superpoint.ply
func TestPeekPlyAgainstRealReferenceFiles(t *testing.T) {
	t.Parallel()

	if path := os.Getenv("ULTRA_SCENE3D_SPLAT_FIXTURE"); path != "" {
		info, err := peekPly(path)
		if err != nil {
			t.Fatalf("peekPly(%q) rejected the reference splat file: %v", path, err)
		}
		if info.Species != "splat" || info.StrideBytes != imagingtest.SplatStride ||
			info.DataOffset != referenceSplatDataOffset || info.VertexCount != referenceSplatVertices {
			t.Fatalf("reference splat = %+v, want splat/%d/%d/%d",
				info, imagingtest.SplatStride, referenceSplatDataOffset, referenceSplatVertices)
		}
		if info.DeclaredSHDegree != 3 || info.Writer != "postshot" {
			t.Fatalf("reference splat declared degree %d writer %q, want 3/postshot", info.DeclaredSHDegree, info.Writer)
		}
	} else {
		t.Log("set ULTRA_SCENE3D_SPLAT_FIXTURE to validate against the real splat file")
	}

	if path := os.Getenv("ULTRA_SCENE3D_POINTS_FIXTURE"); path != "" {
		info, err := peekPly(path)
		if err != nil {
			t.Fatalf("peekPly(%q) rejected the reference point cloud: %v", path, err)
		}
		if info.Species != "pointcloud" || info.StrideBytes != imagingtest.PointCloudStride ||
			info.VertexCount != referencePointCloudVertices {
			t.Fatalf("reference point cloud = %+v, want pointcloud/%d/%d",
				info, imagingtest.PointCloudStride, referencePointCloudVertices)
		}
		if info.DataOffset != 248 {
			t.Fatalf("reference point-cloud data offset = %d, want 248", info.DataOffset)
		}
	} else {
		t.Log("set ULTRA_SCENE3D_POINTS_FIXTURE to validate against the real point cloud")
	}
}
