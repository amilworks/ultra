package httpapi

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// uploadNamedFileForProxyTest uploads arbitrary bytes under a chosen filename and
// returns the assigned file_id, so tests can exercise format-specific routing.
func uploadNamedFileForProxyTest(t *testing.T, router http.Handler, filename string, content []byte) string {
	t.Helper()
	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	part, err := writer.CreateFormFile("files", filename)
	if err != nil {
		t.Fatalf("CreateFormFile: %v", err)
	}
	if _, err := part.Write(content); err != nil {
		t.Fatalf("write multipart file: %v", err)
	}
	if err := writer.Close(); err != nil {
		t.Fatalf("close multipart writer: %v", err)
	}
	req := httptest.NewRequest(http.MethodPost, "/v2/uploads", &body)
	req.Header.Set("Content-Type", writer.FormDataContentType())
	setProxyOwnerHeaders(req)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("upload status = %d body=%s", rec.Code, rec.Body.String())
	}
	var resp struct {
		Uploaded []struct {
			FileID string `json:"file_id"`
		} `json:"uploaded"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode upload response: %v", err)
	}
	if len(resp.Uploaded) != 1 || resp.Uploaded[0].FileID == "" {
		t.Fatalf("upload response = %+v, want one uploaded file", resp)
	}
	return resp.Uploaded[0].FileID
}

func uploadedResourceRecordForTest(t *testing.T, mem *store.MemoryStore, fileID string) resourceRecord {
	t.Helper()
	resource, err := mem.GetResourceForUser(context.Background(), fileID, "field-researcher", "smithsonian")
	if err != nil {
		t.Fatal(err)
	}
	return resourceRecord{
		FileID:       fileID,
		OriginalName: resource.OriginalName,
		ContentType:  resource.ContentType,
		SizeBytes:    resource.SizeBytes,
		SHA256:       resource.SHA256,
	}
}

func uploadedSourcePathForTest(t *testing.T, root, fileID string) string {
	t.Helper()
	matches, err := filepath.Glob(filepath.Join(root, fileID+"__*"))
	if err != nil || len(matches) != 1 {
		t.Fatalf("uploaded source matches = %v, err=%v", matches, err)
	}
	return matches[0]
}

func setAuthoritativeImageAxesForTest(
	t *testing.T,
	mem *store.MemoryStore,
	fileID string,
	timeCount int,
	channelCount int,
	depth int,
) {
	t.Helper()
	_, err := mem.UpdateResourceForUser(context.Background(), domain.UpdateResourceInput{
		ResourceID: fileID,
		UserID:     "field-researcher",
		OrgID:      "smithsonian",
		Patch: domain.JSONMap{"image_header": domain.JSONMap{
			"time_count":    timeCount,
			"channel_count": channelCount,
			"depth":         depth,
			"warnings":      []any{},
		}},
	})
	if err != nil {
		t.Fatalf("set authoritative image axes: %v", err)
	}
}

func derivativeViewerInfoForTest(tCount, channelCount, depth, height, width, tileSize int) map[string]any {
	channelNames := make([]any, channelCount)
	for index := range channelNames {
		channelNames[index] = fmt.Sprintf("channel-%d", index)
	}
	var tileScheme any
	viewer := map[string]any{}
	if tileSize > 0 {
		tileScheme = map[string]any{"tile_size": tileSize, "format": "png", "levels": []any{
			map[string]any{"level": 0, "width": width, "height": height, "downsample": 1},
		}}
		viewer["tile_scheme"] = tileScheme
	}
	if depth > 1 {
		viewer["atlas_scheme"] = map[string]any{"columns": 2, "rows": 2}
	}
	return map[string]any{
		"dims_order":       "TCZYX",
		"axis_sizes":       map[string]any{"T": tCount, "C": channelCount, "Z": depth, "Y": height, "X": width},
		"dtype":            "uint8",
		"channel_names":    channelNames,
		"physical_spacing": map[string]any{"x": 1.0, "y": 1.0, "z": 1.0},
		"metadata": map[string]any{
			"spacing_units": map[string]any{"x": "pixel", "y": "pixel", "z": "voxel"},
		},
		"viewer":      viewer,
		"tile_scheme": tileScheme,
	}
}

func writeStrictDerivativeForTest(
	t *testing.T,
	root, _ string,
	record resourceRecord,
	viewerInfo map[string]any,
	capabilities derivativeCapabilities,
	artifactBytes []byte,
) string {
	t.Helper()
	semantics, ok := viewerDerivativeSemantics(viewerInfo)
	if !ok {
		t.Fatalf("invalid strict derivative test viewer info: %#v", viewerInfo)
	}
	seriesName := ""
	if semantics.Scene.ID != nil {
		seriesName = *semantics.Scene.ID
	}
	artifactDigest := fmt.Sprintf("%x", sha256.Sum256(artifactBytes))
	artifactBasename := fmt.Sprintf("%s__pyramid.sha256-%s.tif", record.FileID, artifactDigest)
	derivedDir := filepath.Join(root, "derived")
	if err := os.MkdirAll(derivedDir, 0o755); err != nil {
		t.Fatal(err)
	}
	artifactPath := filepath.Join(derivedDir, artifactBasename)
	if err := os.WriteFile(artifactPath, artifactBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	manifest := derivativeManifest{
		Schema:             derivedPyramidManifestSchema,
		ConversionContract: derivedPyramidConversionSchema,
		Request:            &derivativeManifestRequest{},
		ConversionSpec: derivativePublicationSpec{
			Requested: derivativeConversionSpec{
				TileSize: 512, Compression: "lzw", Layout: "topdirs", Format: "auto",
			},
			Effective: derivativeConversionSpec{
				TileSize: 512, Compression: "lzw", Layout: "topdirs", Format: "bigtiff",
			},
			ProducerRevision:  derivedPyramidProducerRevision,
			ConverterRevision: derivedPyramidConverterRevision,
		},
		Producer: derivativeProducer{
			Reader: "libbioimage", SeriesCount: semantics.Scene.Count,
			SeriesIndex: semantics.Scene.Index, SeriesName: seriesName,
		},
		Source: derivativeManifestSource{
			SHA256:    record.SHA256,
			SizeBytes: record.SizeBytes,
		},
		Semantics: semantics,
		Artifact: derivativeArtifact{
			Basename:  artifactBasename,
			SizeBytes: int64(len(artifactBytes)),
			SHA256:    artifactDigest,
		},
		Capabilities: capabilities,
	}
	if semantics.AxisSizes.T > 1 || semantics.AxisSizes.Z > 1 {
		manifest.ConversionSpec.Effective.Format = "ome-bigtiff"
	}
	manifestBytes, err := json.Marshal(manifest)
	if err != nil {
		t.Fatal(err)
	}
	// A new file takes the place of the old one, as in the image worker. Linux could give two writes to one file the
	// same time.
	staged := filepath.Join(derivedDir, "staged.json")
	if err := os.WriteFile(staged, manifestBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(staged, filepath.Join(derivedDir, derivedPyramidManifestName(record.FileID))); err != nil {
		t.Fatal(err)
	}
	return artifactPath
}

func writeCommittedThumbnailDerivativeForTest(
	t *testing.T,
	root string,
	sourcePath string,
	record resourceRecord,
) string {
	t.Helper()
	viewerInfo := derivativeViewerInfoForTest(1, 1, 1, 8, 8, 512)
	return writeStrictDerivativeForTest(
		t,
		root,
		sourcePath,
		record,
		viewerInfo,
		derivativeCapabilities{Thumbnail: true},
		[]byte("committed thumbnail derivative for "+record.FileID),
	)
}
