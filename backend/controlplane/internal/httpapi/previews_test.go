package httpapi

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/imagingtest"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestResourceThumbnailMetadataIsConservative(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	write := func(fileID, name string, body []byte) domain.ResourceRecord {
		t.Helper()
		storageName := fileID + "__" + resources.SafeFilename(name)
		if err := os.WriteFile(filepath.Join(root, storageName), body, 0o600); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
		return domain.ResourceRecord{
			ResourceID: fileID, OriginalName: name, ContentType: "application/octet-stream",
			SizeBytes: int64(len(body)), SHA256: fmt.Sprintf("%x", sha256.Sum256(body)), StoragePath: storageName,
			SourceType: "upload", ResourceKind: "file", OwnerUserID: "alice", CreatedAt: domain.Now(),
		}
	}
	pngResource := write("file_png", "image.png", testPNGBytes(t, 12, 8))
	pngRecord := (ServerDeps{}).resourceRecordFromCatalog(root, pngResource)
	if !pngRecord.HasThumbnail || pngRecord.ThumbnailURL != "/v2/resources/file_png/thumbnail" {
		t.Fatalf("PNG thumbnail metadata = has:%v url:%q", pngRecord.HasThumbnail, pngRecord.ThumbnailURL)
	}
	if pngRecord.ThumbnailInteraction != "static" {
		t.Fatalf("PNG thumbnail interaction = %q, want static", pngRecord.ThumbnailInteraction)
	}
	if pngRecord.PreviewURL != "/v2/uploads/file_png/preview" {
		t.Fatalf("PNG preview URL = %q", pngRecord.PreviewURL)
	}

	_, ciftiBytes := imagingtest.WriteCifti(t, "metadata.dtseries.nii", 8, 300, func(row, col int) float32 {
		return float32(row + col)
	})
	ciftiRecord := (ServerDeps{}).resourceRecordFromCatalog(root, write("file_cifti", "metadata.dtseries.nii", ciftiBytes))
	if !ciftiRecord.HasThumbnail || ciftiRecord.ThumbnailURL != "/v2/resources/file_cifti/thumbnail" {
		t.Fatalf("CIFTI thumbnail metadata = has:%v url:%q", ciftiRecord.HasThumbnail, ciftiRecord.ThumbnailURL)
	}
	if ciftiRecord.ThumbnailInteraction != "static" {
		t.Fatalf("CIFTI thumbnail interaction = %q, want static", ciftiRecord.ThumbnailInteraction)
	}
	genericCiftiResource := write("file_cifti_generic", "connectome-data", ciftiBytes)
	genericCiftiResource.ContentType = "application/x-nifti"
	genericCifti := (ServerDeps{}).resourceRecordFromCatalog(root, genericCiftiResource)
	if !genericCifti.HasThumbnail || genericCifti.ThumbnailInteraction != "static" {
		t.Fatalf("generic-name CIFTI thumbnail metadata = %+v, want static", genericCifti)
	}
	_, scalarCiftiBytes := imagingtest.WriteCiftiWithOptions(t, "metadata.dscalar.nii", 8, 3, imagingtest.CiftiOptions{
		RowRole: "brain_models", ColRole: "scalars", Dim7: 1,
	}, func(row, col int) float32 { return float32(row + col) })
	scalarCifti := (ServerDeps{}).resourceRecordFromCatalog(root, write("file_dscalar", "metadata.dscalar.nii", scalarCiftiBytes))
	if scalarCifti.HasThumbnail || scalarCifti.ThumbnailURL != "" {
		t.Fatalf("dscalar advertised carpet thumbnail capability: %+v", scalarCifti)
	}

	niftiBytes := testNifti1Uint16Bytes(t, 2, 2, 2, []uint16{0, 1, 2, 3, 4, 5, 6, 7})
	niftiRecord := (ServerDeps{}).resourceRecordFromCatalog(root, write("file_nifti", "brain.nii", niftiBytes))
	if !niftiRecord.HasThumbnail || niftiRecord.ThumbnailInteraction != "static" {
		t.Fatalf("NIfTI thumbnail metadata = %+v, want admitted static thumbnail", niftiRecord)
	}
	gzipCifti := (ServerDeps{}).resourceRecordFromCatalog(root, write("file_cifti_gz", "metadata.dtseries.nii.gz", []byte("gzip")))
	if gzipCifti.HasThumbnail || gzipCifti.ThumbnailURL != "" {
		t.Fatalf("gzip CIFTI advertised thumbnail: %+v", gzipCifti)
	}

	jpegBytes := testJPEGBytes(t, 8, 6)
	pngBytes := testPNGBytes(t, 4, 4)
	malformedPNG := append([]byte(nil), pngBytes...)
	malformedPNG[29] ^= 0xff // Corrupt the bounded IHDR checksum.
	if jpegRecord := (ServerDeps{}).resourceRecordFromCatalog(root, write("file_jpeg", "photo.jpg", jpegBytes)); !jpegRecord.HasThumbnail || jpegRecord.ThumbnailInteraction != "static" {
		t.Fatalf("valid JPEG thumbnail metadata = %+v", jpegRecord)
	}
	invalidRasters := []struct {
		fileID string
		name   string
		body   []byte
	}{
		{fileID: "file_truncated_png", name: "truncated.png", body: pngBytes[:len(pngBytes)-4]},
		{fileID: "file_malformed_png", name: "malformed.png", body: malformedPNG},
		{fileID: "file_truncated_jpeg", name: "truncated.jpg", body: jpegBytes[:len(jpegBytes)-2]},
		{fileID: "file_malformed_jpeg", name: "malformed.jpg", body: []byte{0xff, 0xd8, 0x00, 0xff, 0xd9}},
	}
	for _, invalid := range invalidRasters {
		record := (ServerDeps{}).resourceRecordFromCatalog(root, write(invalid.fileID, invalid.name, invalid.body))
		if record.HasThumbnail || record.ThumbnailURL != "" {
			t.Fatalf("invalid native raster %s advertised thumbnail: %+v", invalid.name, record)
		}
	}

	for index, name := range []string{"report.pdf", "slides.ppt", "slides.pptx", "letter.doc", "letter.docx"} {
		record := (ServerDeps{}).resourceRecordFromCatalog(root, write("file_doc_"+strconv.Itoa(index), name, []byte("binary")))
		if record.ResourceKind != "document" || record.HasThumbnail || record.ThumbnailURL != "" {
			t.Fatalf("binary document metadata for %s = kind:%q has:%v url:%q", name, record.ResourceKind, record.HasThumbnail, record.ThumbnailURL)
		}
	}

	videoResource := write("file_video", "clip.mp4", []byte("\x00\x00\x00\x18ftypmp42____moovdata"))
	if record := (ServerDeps{}).resourceRecordFromCatalog(root, videoResource); record.HasThumbnail {
		t.Fatal("video advertised a thumbnail without the image service")
	}
	if record := (ServerDeps{ImageServiceURL: "http://image-service"}).resourceRecordFromCatalog(root, videoResource); !record.HasThumbnail || record.ThumbnailInteraction != "video_hover" {
		t.Fatalf("video thumbnail metadata = %+v, want video_hover with configured service", record)
	}
	scientificBytes := testOmeTIFFStackBytes(t, 2, 2, 2, 1, []string{"DAPI"}, []uint16{0, 1, 2, 3, 4, 5, 6, 7})
	scientificResource := write("file_czi", "cells.ome.tiff", scientificBytes)
	if record := (ServerDeps{}).resourceRecordFromCatalog(root, scientificResource); record.HasThumbnail {
		t.Fatal("scientific resource advertised a thumbnail without its service")
	}
	if record := (ServerDeps{ImageServiceURL: "http://image-service"}).resourceRecordFromCatalog(root, scientificResource); record.HasThumbnail {
		t.Fatal("scientific resource advertised a thumbnail without a ready derivative")
	}
	writeCommittedThumbnailDerivativeForTest(
		t,
		root,
		filepath.Join(root, scientificResource.StoragePath),
		resourceRecordFromCatalogState(scientificResource, true),
	)
	if record := (ServerDeps{ImageServiceURL: "http://image-service"}).resourceRecordFromCatalog(root, scientificResource); !record.HasThumbnail || record.ThumbnailInteraction != "z_scrub" {
		t.Fatalf("scientific thumbnail metadata = %+v, want ready z-scrub", record)
	}
}

func TestLegacyUploadResourceThumbnailMetadataIsConservative(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	pngPath := filepath.Join(root, "file_png__image.png")
	if err := os.WriteFile(pngPath, testPNGBytes(t, 10, 5), 0o600); err != nil {
		t.Fatalf("write legacy PNG: %v", err)
	}
	pngRecord, err := uploadResourceFromPathWithDeps(ServerDeps{}, root, pngPath)
	if err != nil {
		t.Fatalf("legacy PNG metadata: %v", err)
	}
	if !pngRecord.HasThumbnail || pngRecord.ThumbnailURL != "/v2/resources/file_png/thumbnail" {
		t.Fatalf("legacy PNG thumbnail metadata = %+v", pngRecord)
	}
	pdfPath := filepath.Join(root, "file_pdf__report.pdf")
	if err := os.WriteFile(pdfPath, []byte("%PDF"), 0o600); err != nil {
		t.Fatalf("write legacy PDF: %v", err)
	}
	pdfRecord, err := uploadResourceFromPathWithDeps(ServerDeps{}, root, pdfPath)
	if err != nil {
		t.Fatalf("legacy PDF metadata: %v", err)
	}
	if pdfRecord.ResourceKind != "document" || pdfRecord.HasThumbnail || pdfRecord.ThumbnailURL != "" {
		t.Fatalf("legacy PDF metadata = %+v", pdfRecord)
	}
}

func TestResourceKindClassifiesBinaryAndTextDocuments(t *testing.T) {
	t.Parallel()
	for _, name := range []string{"report.pdf", "slides.ppt", "slides.pptx", "letter.doc", "letter.docx"} {
		if got := resourceKindForContent(name, "application/octet-stream"); got != "document" {
			t.Errorf("resourceKindForContent(%q, octet-stream) = %q, want document", name, got)
		}
	}
	for _, tc := range []struct{ name, contentType string }{
		{name: "report", contentType: "application/pdf"},
		{name: "slides", contentType: "application/vnd.openxmlformats-officedocument.presentationml.presentation"},
		{name: "notes.txt", contentType: "application/octet-stream"},
		{name: "notes", contentType: "text/plain"},
	} {
		if got := resourceKindForContent(tc.name, tc.contentType); got != "document" {
			t.Errorf("resourceKindForContent(%q, %q) = %q, want document", tc.name, tc.contentType, got)
		}
	}
}

func TestAnAdjustedSixteenBitPhotoUsesTheWholeRangeOfGray(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Store:      store.NewMemoryStore(),
		UploadRoot: uploadRoot,
	})
	fileID := writeTestUploadFile(
		t,
		router,
		"dim-specimen.png",
		testGray16PNGBytes(t, 4, 1, []uint16{1000, 1001, 1002, 1003}),
	)

	displayReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/display?gamma=1", nil)
	displayReq.Header.Set("X-Ultra-User-Id", "test-user")
	displayReq.Header.Set("X-Ultra-Org-Id", "test-org")
	displayRec := httptest.NewRecorder()
	router.ServeHTTP(displayRec, displayReq)
	if displayRec.Code != http.StatusOK {
		t.Fatalf("display status = %d body=%s", displayRec.Code, displayRec.Body.String())
	}
	displayImage, format, err := image.Decode(bytes.NewReader(displayRec.Body.Bytes()))
	if err != nil {
		t.Fatalf("decode display PNG: %v", err)
	}
	if format != "png" {
		t.Fatalf("display format = %q, want png", format)
	}
	dark := color.GrayModel.Convert(displayImage.At(0, 0)).(color.Gray).Y
	bright := color.GrayModel.Convert(displayImage.At(3, 0)).(color.Gray).Y
	if dark > 5 || bright < 250 {
		t.Fatalf("display gray range = dark %d bright %d, want auto-windowed 8-bit contrast", dark, bright)
	}
}

func TestASixteenBitPhotoHonorsTheRequestedWindow(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Store:      store.NewMemoryStore(),
		UploadRoot: uploadRoot,
	})
	fileID := writeTestUploadFile(
		t,
		router,
		"windowed-specimen.png",
		testGray16PNGBytes(t, 4, 1, []uint16{1000, 1001, 1002, 1003}),
	)

	displayReq := httptest.NewRequest(
		http.MethodGet,
		"/v2/uploads/"+fileID+"/display?enhancement=hounsfield:1001.5:1",
		nil,
	)
	displayReq.Header.Set("X-Ultra-User-Id", "test-user")
	displayReq.Header.Set("X-Ultra-Org-Id", "test-org")
	displayRec := httptest.NewRecorder()
	router.ServeHTTP(displayRec, displayReq)
	if displayRec.Code != http.StatusOK {
		t.Fatalf("display status = %d body=%s", displayRec.Code, displayRec.Body.String())
	}
	displayImage, format, err := image.Decode(bytes.NewReader(displayRec.Body.Bytes()))
	if err != nil {
		t.Fatalf("decode display PNG: %v", err)
	}
	if format != "png" {
		t.Fatalf("display format = %q, want png", format)
	}
	belowWindow := color.GrayModel.Convert(displayImage.At(1, 0)).(color.Gray).Y
	aboveWindow := color.GrayModel.Convert(displayImage.At(2, 0)).(color.Gray).Y
	if belowWindow > 5 || aboveWindow < 250 {
		t.Fatalf("requested window mapped pixels to %d/%d, want low/high contrast split", belowWindow, aboveWindow)
	}
}

func TestUploadedImageDisplayCanSelectRGBChannel(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Store:      store.NewMemoryStore(),
		UploadRoot: uploadRoot,
	})
	fileID := writeTestUploadFile(
		t,
		router,
		"three-channel.png",
		testRGBPNGBytes(t, 2, 1, []color.RGBA{
			{R: 200, G: 10, B: 0, A: 255},
			{R: 0, G: 180, B: 20, A: 255},
		}),
	)

	displayReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/display?channels=1", nil)
	displayReq.Header.Set("X-Ultra-User-Id", "test-user")
	displayReq.Header.Set("X-Ultra-Org-Id", "test-org")
	displayRec := httptest.NewRecorder()
	router.ServeHTTP(displayRec, displayReq)
	if displayRec.Code != http.StatusOK {
		t.Fatalf("display status = %d body=%s", displayRec.Code, displayRec.Body.String())
	}
	displayImage, format, err := image.Decode(bytes.NewReader(displayRec.Body.Bytes()))
	if err != nil {
		t.Fatalf("decode display PNG: %v", err)
	}
	if format != "png" {
		t.Fatalf("display format = %q, want png", format)
	}
	first := color.RGBAModel.Convert(displayImage.At(0, 0)).(color.RGBA)
	second := color.RGBAModel.Convert(displayImage.At(1, 0)).(color.RGBA)
	if first.R != 10 || first.G != 10 || first.B != 10 || second.R != 180 || second.G != 180 || second.B != 180 {
		t.Fatalf("selected green channel pixels = %#v %#v, want grayscale 10 and 180", first, second)
	}
}

func TestTheHistogramOfAPhotoPreservesSixteenBitValues(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Store:      store.NewMemoryStore(),
		UploadRoot: uploadRoot,
	})
	fileID := writeTestUploadFile(
		t,
		router,
		"histology-intensity.png",
		testGray16PNGBytes(t, 4, 1, []uint16{1000, 1001, 1002, 1003}),
	)

	histogramReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/histogram?bins=8", nil)
	histogramReq.Header.Set("X-Ultra-User-Id", "test-user")
	histogramReq.Header.Set("X-Ultra-Org-Id", "test-org")
	histogramRec := httptest.NewRecorder()
	router.ServeHTTP(histogramRec, histogramReq)
	if histogramRec.Code != http.StatusOK {
		t.Fatalf("histogram status = %d body=%s", histogramRec.Code, histogramRec.Body.String())
	}
	var response struct {
		FileID    string `json:"file_id"`
		Bins      int    `json:"bins"`
		DType     string `json:"dtype"`
		Source    string `json:"source"`
		Histogram struct {
			Bins           []int     `json:"bins"`
			Edges          []float64 `json:"edges"`
			Min            float64   `json:"min"`
			Max            float64   `json:"max"`
			ChannelIndices []int     `json:"channel_indices"`
			TimeIndex      int       `json:"time_index"`
		} `json:"histogram"`
		SampleCount int `json:"sample_count"`
	}
	if err := json.Unmarshal(histogramRec.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode histogram response: %v", err)
	}
	if response.FileID != fileID || response.Bins != 8 || response.Source != "decoded-image" {
		t.Fatalf("histogram identity = %+v, want decoded 8-bin histogram for upload", response)
	}
	if response.DType != "uint16" {
		t.Fatalf("dtype = %q, want uint16", response.DType)
	}
	if response.Histogram.Min != 1000 || response.Histogram.Max != 1003 {
		t.Fatalf("histogram range = %f..%f, want original uint16 source range", response.Histogram.Min, response.Histogram.Max)
	}
	if response.SampleCount != 4 {
		t.Fatalf("sample_count = %d, want four pixels", response.SampleCount)
	}
	if len(response.Histogram.Bins) != 8 || len(response.Histogram.Edges) != 9 {
		t.Fatalf("histogram sizes = bins %d edges %d, want 8 and 9", len(response.Histogram.Bins), len(response.Histogram.Edges))
	}
	total := 0
	nonzero := 0
	for _, count := range response.Histogram.Bins {
		total += count
		if count > 0 {
			nonzero++
		}
	}
	if total != 4 || nonzero != 4 {
		t.Fatalf("histogram counts = %v, want four source samples in four bins", response.Histogram.Bins)
	}
	if len(response.Histogram.ChannelIndices) != 1 || response.Histogram.ChannelIndices[0] != 0 || response.Histogram.TimeIndex != 0 {
		t.Fatalf("histogram axes = channels %v t=%d, want channel 0 time 0", response.Histogram.ChannelIndices, response.Histogram.TimeIndex)
	}
}

func TestUploadHistogramPreservesCompositeChannelSelection(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Store:      store.NewMemoryStore(),
		UploadRoot: uploadRoot,
	})
	fileID := writeTestUploadFile(
		t,
		router,
		"composite.png",
		testRGBPNGBytes(t, 2, 1, []color.RGBA{
			{R: 200, G: 10, B: 20, A: 255},
			{R: 30, G: 180, B: 220, A: 255},
		}),
	)

	req := httptest.NewRequest(
		http.MethodGet,
		"/v2/uploads/"+fileID+"/histogram?bins=8&channels=0,2",
		nil,
	)
	req.Header.Set("X-Ultra-User-Id", "test-user")
	req.Header.Set("X-Ultra-Org-Id", "test-org")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("histogram status = %d body=%s", rec.Code, rec.Body.String())
	}
	var response struct {
		Channels  []int `json:"channels"`
		Histogram struct {
			ChannelIndices []int `json:"channel_indices"`
		} `json:"histogram"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode histogram response: %v", err)
	}
	want := []int{0, 2}
	if !reflect.DeepEqual(response.Channels, want) ||
		!reflect.DeepEqual(response.Histogram.ChannelIndices, want) {
		t.Fatalf(
			"histogram channels = %v payload=%v, want %v",
			response.Channels,
			response.Histogram.ChannelIndices,
			want,
		)
	}
}

func testPNGBytes(t *testing.T, width int, height int) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			img.Set(x, y, color.RGBA{R: uint8(40 * x), G: uint8(60 * y), B: 120, A: 255})
		}
	}
	var buffer bytes.Buffer
	if err := png.Encode(&buffer, img); err != nil {
		t.Fatalf("encode test PNG: %v", err)
	}
	return buffer.Bytes()
}

func testJPEGBytes(t *testing.T, width int, height int) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			img.Set(x, y, color.RGBA{R: uint8(20 * x), G: uint8(30 * y), B: 100, A: 255})
		}
	}
	var buffer bytes.Buffer
	if err := jpeg.Encode(&buffer, img, &jpeg.Options{Quality: 85}); err != nil {
		t.Fatalf("encode test JPEG: %v", err)
	}
	return buffer.Bytes()
}

func testRGBPNGBytes(t *testing.T, width int, height int, pixels []color.RGBA) []byte {
	t.Helper()
	if width <= 0 || height <= 0 {
		t.Fatalf("invalid test PNG dimensions %dx%d", width, height)
	}
	if len(pixels) != width*height {
		t.Fatalf("invalid test PNG pixel count %d, want %d", len(pixels), width*height)
	}
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			img.SetRGBA(x, y, pixels[y*width+x])
		}
	}
	var buffer bytes.Buffer
	if err := png.Encode(&buffer, img); err != nil {
		t.Fatalf("encode test RGB PNG: %v", err)
	}
	return buffer.Bytes()
}

func slicesEqualInts(left []int, right []int) bool {
	if len(left) != len(right) {
		return false
	}
	for index := range left {
		if left[index] != right[index] {
			return false
		}
	}
	return true
}
