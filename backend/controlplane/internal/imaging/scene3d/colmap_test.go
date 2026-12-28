package scene3d

import (
	"archive/zip"
	"bytes"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/imagingtest"
)

func writeFile(t *testing.T, name string, content []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, content, 0o600); err != nil {
		t.Fatalf("write %s: %v", name, err)
	}
	return path
}

func colmapModelDir(t *testing.T, relatives ...string) string {
	t.Helper()
	return imagingtest.WriteColmapModel(t, t.TempDir(), relatives...)
}

func TestPeekColmapRecognizesModelsAtEveryKnownRoot(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name             string
		members          []string
		wantModelPath    string
		wantRecordFormat string
		wantPoints3D     bool
		wantCameras      string
		wantPoints3DName string
	}{
		{
			name:             "at-the-resource-root",
			members:          []string{"cameras.bin", "images.bin", "points3D.bin"},
			wantRecordFormat: "bin",
			wantPoints3D:     true,
			wantCameras:      "cameras.bin",
			wantPoints3DName: "points3D.bin",
		},
		{
			name:             "sparse-0",
			members:          []string{"sparse/0/cameras.bin", "sparse/0/images.bin", "sparse/0/points3D.bin"},
			wantModelPath:    "sparse/0",
			wantRecordFormat: "bin",
			wantPoints3D:     true,
			wantCameras:      "cameras.bin",
			wantPoints3DName: "points3D.bin",
		},
		{
			name:             "sparse",
			members:          []string{"sparse/cameras.txt", "sparse/images.txt", "sparse/points3D.txt"},
			wantModelPath:    "sparse",
			wantRecordFormat: "txt",
			wantPoints3D:     true,
			wantCameras:      "cameras.txt",
			wantPoints3DName: "points3D.txt",
		},
		{
			name:             "dense-sparse",
			members:          []string{"dense/sparse/cameras.bin", "dense/sparse/images.bin"},
			wantModelPath:    "dense/sparse",
			wantRecordFormat: "bin",
			wantCameras:      "cameras.bin",
		},
		{
			// A pose-only model is a real COLMAP output; it renders as frusta and must
			// be recognized, with the missing geometry stated rather than implied.
			name:             "cameras-and-images-only",
			members:          []string{"cameras.bin", "images.bin"},
			wantRecordFormat: "bin",
			wantCameras:      "cameras.bin",
		},
		{
			name:             "half-converted-model-is-still-a-model",
			members:          []string{"cameras.bin", "images.txt"},
			wantRecordFormat: "mixed",
			wantCameras:      "cameras.bin",
		},
	}
	for _, test := range tests {
		test := test
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			info, ok := peekColmap(colmapModelDir(t, test.members...))
			if !ok {
				t.Fatalf("peekColmap rejected %v", test.members)
			}
			if info.Variant != "directory" || info.ModelPath != test.wantModelPath {
				t.Fatalf("variant/modelPath = %q/%q, want directory/%q", info.Variant, info.ModelPath, test.wantModelPath)
			}
			if info.RecordFormat != test.wantRecordFormat || info.CamerasName != test.wantCameras {
				t.Fatalf("recordFormat/cameras = %q/%q, want %q/%q",
					info.RecordFormat, info.CamerasName, test.wantRecordFormat, test.wantCameras)
			}
			if info.HasPoints3D != test.wantPoints3D || info.Points3DName != test.wantPoints3DName {
				t.Fatalf("points3D = %t/%q, want %t/%q",
					info.HasPoints3D, info.Points3DName, test.wantPoints3D, test.wantPoints3DName)
			}
			if info.HasRigs || info.HasFrames {
				t.Fatalf("legacy model reported rigs=%t frames=%t, want neither", info.HasRigs, info.HasFrames)
			}
		})
	}
}

// Modern COLMAP writes rigs.bin/frames.bin beside the model. A legacy model has
// neither, and their presence must never turn a model into a non-model.
func TestPeekColmapToleratesRigsAndFrames(t *testing.T) {
	t.Parallel()

	modern := colmapModelDir(t,
		"sparse/0/cameras.bin", "sparse/0/images.bin", "sparse/0/points3D.bin",
		"sparse/0/rigs.bin", "sparse/0/frames.bin",
		"sparse/0/project.ini", "database.db", "images/DSC_0001.jpg",
	)
	info, ok := peekColmap(modern)
	if !ok {
		t.Fatal("peekColmap rejected a modern model carrying rigs.bin + frames.bin")
	}
	if !info.HasRigs || !info.HasFrames {
		t.Fatalf("rigs=%t frames=%t, want both reported", info.HasRigs, info.HasFrames)
	}
	if info.ModelPath != "sparse/0" || !info.HasPoints3D {
		t.Fatalf("model = %+v, want sparse/0 with points3D", info)
	}
}

func TestPeekColmapRejectsTreesThatOnlyLookLikeModels(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		members []string
	}{
		{
			// The decoy: a file called images.txt buried in an unrelated tree. Probing
			// only the four roots COLMAP actually writes is what refuses this.
			name: "images-txt-in-a-deep-unrelated-tree",
			members: []string{
				"docs/reports/2024/field-notes/images.txt",
				"docs/reports/2024/field-notes/cameras.txt",
				"README.md",
			},
		},
		{name: "images-without-cameras", members: []string{"sparse/0/images.bin", "sparse/0/points3D.bin"}},
		{name: "cameras-without-images", members: []string{"cameras.bin", "points3D.bin"}},
		{name: "points3d-alone", members: []string{"sparse/0/points3D.bin"}},
		{
			// Split across two roots: neither root is a model, and the pair must not be
			// stitched into one.
			name:    "cameras-and-images-in-different-roots",
			members: []string{"sparse/cameras.bin", "dense/sparse/images.bin"},
		},
		{name: "one-level-too-deep", members: []string{"sparse/0/1/cameras.bin", "sparse/0/1/images.bin"}},
		{name: "empty-directory"},
	}
	for _, test := range tests {
		test := test
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			if info, ok := peekColmap(colmapModelDir(t, test.members...)); ok {
				t.Fatalf("peekColmap accepted %s: %+v", test.name, info)
			}
		})
	}

	// A directory whose model members are directories, not files, is not a model.
	nested := colmapModelDir(t, "cameras.bin/inner", "images.bin/inner")
	if _, ok := peekColmap(nested); ok {
		t.Fatal("peekColmap accepted directories named cameras.bin / images.bin")
	}

	// Non-archive regular files and missing paths stop at the magic/stat check.
	if _, ok := peekColmap(writeFile(t, "scene.ply", imagingtest.Splat(4))); ok {
		t.Fatal("peekColmap accepted a PLY file")
	}
	if _, ok := peekColmap(writeFile(t, "tiny.bin", []byte("PK"))); ok {
		t.Fatal("peekColmap accepted a 2-byte file")
	}
	if _, ok := peekColmap(filepath.Join(t.TempDir(), "missing")); ok {
		t.Fatal("peekColmap accepted a missing path")
	}
}

// zipBombDeclaredBytes is what the bomb member CLAIMS to hold. Inflating it
// costs this much memory; reading the central directory costs nothing.
const zipBombDeclaredBytes = int64(64 << 20)

// zipBombBytes builds a real model archive whose first member declares 64
// MiB of zeroes (stored in ~64 KB) and whose compressed stream is then SHREDDED.
// Every header and the whole central directory stay intact, so a probe that reads
// only names is unaffected — while any implementation that inflates a member to
// decide what the archive is both burns 64 MiB and fails outright. The corruption
// is what turns "we do not inflate" from a claim into an assertion.
func zipBombBytes(t *testing.T) []byte {
	t.Helper()
	var buffer bytes.Buffer
	writer := zip.NewWriter(&buffer)
	bomb, err := writer.Create("bomb.bin")
	if err != nil {
		t.Fatalf("zip create bomb: %v", err)
	}
	zeros := make([]byte, 1<<20)
	for written := int64(0); written < zipBombDeclaredBytes; written += int64(len(zeros)) {
		if _, err := bomb.Write(zeros); err != nil {
			t.Fatalf("zip write bomb: %v", err)
		}
	}
	for _, name := range []string{"sparse/0/cameras.bin", "sparse/0/images.bin", "sparse/0/points3D.bin"} {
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
	raw := buffer.Bytes()
	// The bomb's deflate stream begins a few dozen bytes in and runs for ~64 KB,
	// so this lands squarely inside it and nowhere near a header.
	for offset := 128; offset < 1024 && offset < len(raw); offset++ {
		raw[offset] ^= 0xFF
	}
	return raw
}

func TestPeekColmapZipReadsTheCentralDirectoryOnly(t *testing.T) {
	t.Parallel()

	// A model at any depth inside the archive is found; the members must share a
	// directory, and exactly one model must exist before it can be derived.
	nested := writeFile(t, "reconstruction.zip", imagingtest.ColmapZip(t,
		"office-scan/sparse/0/cameras.bin",
		"office-scan/sparse/0/images.bin",
		"office-scan/sparse/0/points3D.bin",
		"office-scan/database.db",
		"office-scan/images/DSC_0001.jpg",
	))
	info, ok := peekColmap(nested)
	if !ok {
		t.Fatal("peekColmap rejected a zipped model nested under a wrapper folder")
	}
	if info.Variant != "zip" || info.ModelPath != "office-scan/sparse/0" {
		t.Fatalf("variant/modelPath = %q/%q, want zip/office-scan/sparse/0", info.Variant, info.ModelPath)
	}
	if info.ModelCount != 1 || len(info.ModelPaths) != 1 || info.ModelPaths[0] != info.ModelPath {
		t.Fatalf("unique model inventory = count %d paths %v", info.ModelCount, info.ModelPaths)
	}
	if info.RecordFormat != "bin" || !info.HasPoints3D || info.Points3DName != "points3D.bin" {
		t.Fatalf("zip model = %+v, want bin records with points3D.bin", info)
	}

	atRoot := writeFile(t, "model.zip", imagingtest.ColmapZip(t, "cameras.txt", "images.txt"))
	rootInfo, ok := peekColmap(atRoot)
	if !ok || rootInfo.ModelPath != "" || rootInfo.RecordFormat != "txt" || rootInfo.HasPoints3D {
		t.Fatalf("archive-root model = %+v (ok=%t), want modelPath \"\" txt without points3D", rootInfo, ok)
	}

	ambiguous := writeFile(t, "two-models.zip", imagingtest.ColmapZip(t,
		"deep/wrapper/sparse/0/cameras.bin", "deep/wrapper/sparse/0/images.bin",
		"sparse/cameras.bin", "sparse/images.bin",
	))
	if info, ok := peekColmap(ambiguous); !ok || info.ModelCount != 2 || info.ModelPath != "" ||
		strings.Join(info.ModelPaths, ",") != "sparse,deep/wrapper/sparse/0" {
		t.Fatalf("two-model archive = %+v (ok=%t), want an explicit two-model ambiguity", info, ok)
	}

	// Members split across directories are not a model, however suggestive the names.
	split := writeFile(t, "split.zip", imagingtest.ColmapZip(t, "a/cameras.bin", "b/images.bin", "c/points3D.bin"))
	if info, ok := peekColmap(split); ok {
		t.Fatalf("peekColmap stitched a model out of members in different archive directories: %+v", info)
	}

	// A traversal member never becomes a model path handed to the derive job.
	traversal := writeFile(t, "traversal.zip", imagingtest.ColmapZip(t, "../escape/cameras.bin", "../escape/images.bin"))
	if info, ok := peekColmap(traversal); ok {
		t.Fatalf("peekColmap accepted a traversal model path: %+v", info)
	}
}

// The zip-bomb guard: recognition must cost the central directory and nothing
// else. The archive's first member declares 64 MiB and its compressed stream is
// deliberately corrupt, so an implementation that inflates anything fails here.
func TestPeekColmapZipNeverInflatesAMember(t *testing.T) {
	t.Parallel()

	raw := zipBombBytes(t)
	if int64(len(raw)) > (1 << 20) {
		t.Fatalf("bomb archive is %d bytes; the fixture must stay far smaller than the %d bytes it declares",
			len(raw), zipBombDeclaredBytes)
	}
	path := writeFile(t, "bomb.zip", raw)

	started := time.Now()
	info, ok := peekColmap(path)
	elapsed := time.Since(started)
	if !ok {
		t.Fatal("peekColmap rejected a valid model because of an unrelated bomb member")
	}
	if info.Variant != "zip" || info.ModelPath != "sparse/0" {
		t.Fatalf("bomb archive model = %+v, want the zip model at sparse/0", info)
	}
	if elapsed > 2*time.Second {
		t.Fatalf("peekColmap took %s on a %d-byte archive; it is not reading names only", elapsed, len(raw))
	}

	// Proof that the assertion above has teeth: the bomb member genuinely cannot be
	// inflated, and its declared size is what an inflating probe would have paid.
	reader, err := zip.OpenReader(path)
	if err != nil {
		t.Fatalf("open bomb archive: %v", err)
	}
	defer func() { _ = reader.Close() }()
	var bomb *zip.File
	for _, entry := range reader.File {
		if entry.Name == "bomb.bin" {
			bomb = entry
		}
	}
	if bomb == nil {
		t.Fatal("bomb.bin is missing from the fixture")
	}
	if int64(bomb.UncompressedSize64) != zipBombDeclaredBytes {
		t.Fatalf("bomb declares %d bytes, want %d", bomb.UncompressedSize64, zipBombDeclaredBytes)
	}
	stream, err := bomb.Open()
	if err == nil {
		_, err = io.Copy(io.Discard, stream)
		_ = stream.Close()
	}
	if err == nil {
		t.Fatal("the bomb member inflated cleanly, so this test cannot prove peekColmap avoided inflating it")
	}
}

// The archive probe refuses an archive with a hostile member count BEFORE
// archive/zip parses the central directory: that parse is eager and this code
// runs on every viewer, manifest and chunk request.
func TestPeekColmapZipRefusesArchivesPastItsBoundedProbe(t *testing.T) {
	t.Parallel()

	names := []string{"cameras.bin", "images.bin", "points3D.bin"}
	for index := 0; index <= zipMaxEntries; index++ {
		names = append(names, fmt.Sprintf("images/frame_%06d.jpg", index))
	}
	oversized := writeFile(t, "oversized.zip", imagingtest.ColmapZip(t, names...))
	if info, ok := peekColmap(oversized); ok {
		t.Fatalf("peekColmap parsed an archive with %d entries: %+v", len(names), info)
	}
	// The same model in a small archive is recognized, so the refusal above is the
	// bound doing its job and not a broken probe.
	if _, ok := peekColmap(writeFile(t, "small.zip", imagingtest.ColmapZip(t, "cameras.bin", "images.bin", "points3D.bin"))); !ok {
		t.Fatal("peekColmap rejected the same model in a small archive")
	}
}
