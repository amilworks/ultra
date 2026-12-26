package httpapi

import (
	"bytes"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestOmeTiffUploadViewerKeepsScientificMetadata(t *testing.T) {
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
		"large-specimen.ome.tiff",
		testOmeTIFFStackBytes(t, 2, 1, 2, 3, []string{"DAPI", "EGFP", "Brightfield"}, []uint16{
			10, 20, // z0 c0
			30, 40, // z0 c1
			50, 60, // z0 c2
			70, 80, // z1 c0
			90, 100, // z1 c1
			600, 900, // z1 c2
		}),
	)
	matches, err := filepath.Glob(filepath.Join(uploadRoot, fileID+"__*"))
	if err != nil || len(matches) != 1 {
		t.Fatalf("uploaded OME-TIFF matches = %v err=%v, want one file", matches, err)
	}
	record, err := uploadResourceFromPathWithDeps(ServerDeps{}, uploadRoot, matches[0])
	if err != nil {
		t.Fatalf("parse uploaded OME-TIFF resource: %v", err)
	}
	descriptor, err := uploadImageDescriptorForPath(matches[0], record.ContentType)
	if err != nil || descriptor.OME == nil {
		t.Fatalf("OME-TIFF descriptor = %+v err=%v, want parsed OME metadata", descriptor, err)
	}
	if record.ContentType != "image/tiff" || record.ResourceKind != "image" {
		t.Fatalf("parsed OME-TIFF record = %+v, want image/tiff image", record)
	}

	listReq := httptest.NewRequest(http.MethodGet, "/v2/resources?limit=20&kind=image&q=ome", nil)
	listReq.Header.Set("X-Ultra-User-Id", "test-user")
	listReq.Header.Set("X-Ultra-Org-Id", "test-org")
	listRec := httptest.NewRecorder()
	router.ServeHTTP(listRec, listReq)
	if listRec.Code != http.StatusOK {
		t.Fatalf("list resources status = %d body=%s", listRec.Code, listRec.Body.String())
	}
	var listResponse struct {
		Count     int              `json:"count"`
		Resources []resourceRecord `json:"resources"`
	}
	if err := json.Unmarshal(listRec.Body.Bytes(), &listResponse); err != nil {
		t.Fatalf("decode resources response: %v", err)
	}
	if listResponse.Count != 1 || len(listResponse.Resources) != 1 {
		t.Fatalf("resources = %+v, want one OME-TIFF image", listResponse)
	}
	if listResponse.Resources[0].ResourceKind != "image" || listResponse.Resources[0].ContentType != "image/tiff" {
		t.Fatalf("OME-TIFF resource classification = %+v, want image/tiff image", listResponse.Resources[0])
	}

	viewerReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/viewer", nil)
	viewerReq.Header.Set("X-Ultra-User-Id", "test-user")
	viewerReq.Header.Set("X-Ultra-Org-Id", "test-org")
	viewerRec := httptest.NewRecorder()
	router.ServeHTTP(viewerRec, viewerReq)
	if viewerRec.Code != http.StatusOK {
		t.Fatalf("viewer status = %d body=%s", viewerRec.Code, viewerRec.Body.String())
	}
	var viewerResponse struct {
		Kind           string `json:"kind"`
		Modality       string `json:"modality"`
		BackendMode    string `json:"backend_mode"`
		DimsOrder      string `json:"dims_order"`
		IsMultichannel bool   `json:"is_multichannel"`
		AxisSizes      struct {
			X int `json:"X"`
			Y int `json:"Y"`
			Z int `json:"Z"`
			C int `json:"C"`
			T int `json:"T"`
		} `json:"axis_sizes"`
		Metadata struct {
			Reader      string   `json:"reader"`
			DimsOrder   string   `json:"dims_order"`
			ArrayShape  []int    `json:"array_shape"`
			ArrayDType  string   `json:"array_dtype"`
			Warnings    []string `json:"warnings"`
			ContentType string   `json:"content_type"`
		} `json:"metadata"`
		Viewer struct {
			Status              string   `json:"status"`
			Available           []string `json:"available_surfaces"`
			DisplayCapabilities []string `json:"display_capabilities"`
			AssetPreparation    struct {
				Status          string `json:"status"`
				NativeSupported bool   `json:"native_supported"`
				TilePyramid     string `json:"tile_pyramid"`
			} `json:"asset_preparation"`
		} `json:"viewer"`
	}
	if err := json.Unmarshal(viewerRec.Body.Bytes(), &viewerResponse); err != nil {
		t.Fatalf("decode viewer response: %v", err)
	}
	if viewerResponse.Kind != "image" || viewerResponse.Modality != "microscopy" {
		t.Fatalf("viewer identity = %+v, want microscopy image", viewerResponse)
	}
	if viewerResponse.AxisSizes.X != 2 || viewerResponse.AxisSizes.Y != 1 {
		t.Fatalf("viewer axis sizes = %+v, want real TIFF dimensions", viewerResponse.AxisSizes)
	}
	if viewerResponse.AxisSizes.C != 3 || viewerResponse.AxisSizes.Z != 2 || viewerResponse.AxisSizes.T != 1 {
		t.Fatalf("viewer axis sizes = %+v, want parsed OME stack dimensions", viewerResponse.AxisSizes)
	}
	if !viewerResponse.IsMultichannel {
		t.Fatalf("is_multichannel = false, want true for OME channel stack")
	}
	if viewerResponse.DimsOrder != "ZCYX" || viewerResponse.Metadata.DimsOrder != "ZCYX" {
		t.Fatalf("viewer dims order = %q metadata=%q, want ZCYX", viewerResponse.DimsOrder, viewerResponse.Metadata.DimsOrder)
	}
	if viewerResponse.Metadata.ArrayDType != "uint16" {
		t.Fatalf("array_dtype = %q, want uint16", viewerResponse.Metadata.ArrayDType)
	}
	if !slicesEqualInts(viewerResponse.Metadata.ArrayShape, []int{2, 3, 1, 2}) {
		t.Fatalf("array_shape = %v, want [2 3 1 2]", viewerResponse.Metadata.ArrayShape)
	}
	if viewerResponse.Metadata.Reader != "ome-tiff+xml+go-image" {
		t.Fatalf("viewer metadata = %+v, want TIFF reader metadata", viewerResponse.Metadata)
	}
	if viewerResponse.Viewer.Status != "ready" || viewerResponse.Viewer.AssetPreparation.TilePyramid != "deferred" {
		t.Fatalf("viewer prep = %+v, want OME stack slice delivery", viewerResponse.Viewer)
	}
	if viewerResponse.Viewer.AssetPreparation.NativeSupported {
		t.Fatalf("native_supported = true, want false until full multiscale OME pyramid serving is prepared")
	}
	if len(viewerResponse.Viewer.Available) != 2 || viewerResponse.Viewer.Available[0] != "2d" || viewerResponse.Viewer.Available[1] != "metadata" {
		t.Fatalf("available surfaces = %v, want 2d + metadata for OME-TIFF stack", viewerResponse.Viewer.Available)
	}
	for _, capability := range []string{"channel_visibility", "channel_color", "channel_lut_transport"} {
		if !sliceContains(viewerResponse.Viewer.DisplayCapabilities, capability) {
			t.Fatalf("display capabilities = %v, want %s", viewerResponse.Viewer.DisplayCapabilities, capability)
		}
	}

	displayReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/slice?axis=z&z=1&channels=2&window_min=600&window_max=900", nil)
	displayReq.Header.Set("X-Ultra-User-Id", "test-user")
	displayReq.Header.Set("X-Ultra-Org-Id", "test-org")
	displayRec := httptest.NewRecorder()
	router.ServeHTTP(displayRec, displayReq)
	if displayRec.Code != http.StatusNotImplemented {
		t.Fatalf("scientific slice status = %d body=%s, want 501 without image service", displayRec.Code, displayRec.Body.String())
	}
}

func TestOmeTiffUploadViewerReadsLargeImageDescription(t *testing.T) {
	path := filepath.Join(t.TempDir(), "large-description.ome.tiff")
	padding := strings.Repeat("x", 17*1024*1024)
	image := testOmeTIFFStackBytesWithDescriptionPadding(t, 1, 1, 1, 2, []string{"DAPI", "Brightfield"}, []uint16{
		10, 900,
	}, padding)
	if err := os.WriteFile(path, image, 0o600); err != nil {
		t.Fatal(err)
	}

	descriptor, err := uploadImageDescriptorForPath(path, "image/tiff")
	if err != nil || descriptor.OME == nil {
		t.Fatalf("OME-TIFF descriptor = %+v err=%v, want parsed metadata from large ImageDescription", descriptor, err)
	}
	if descriptor.ChannelCount != 2 || descriptor.Depth != 1 || descriptor.Width != 1 || descriptor.Height != 1 {
		t.Fatalf("OME-TIFF descriptor dimensions = %+v, want 1x1 z1 c2", descriptor)
	}
	if got := descriptor.OME.Channels[1].Name; got != "Brightfield" {
		t.Fatalf("OME channel[1] = %q, want Brightfield", got)
	}
}

func TestOmeTiffDisplayAutoWindowsSixteenBitPreview(t *testing.T) {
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
		"dim-specimen.ome.tiff",
		testGray16TIFFBytes(t, 4, 1, []uint16{1000, 1001, 1002, 1003}),
	)

	displayReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/display", nil)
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

func TestOmeTiffDisplayHonorsRequestedWindow(t *testing.T) {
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
		"windowed-specimen.ome.tiff",
		testGray16TIFFBytes(t, 4, 1, []uint16{1000, 1001, 1002, 1003}),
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

func TestOmeTiffUploadHistogramPreservesSixteenBitValues(t *testing.T) {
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
		"histology-intensity.ome.tiff",
		testGray16TIFFBytes(t, 4, 1, []uint16{1000, 1001, 1002, 1003}),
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

func testOmeTIFFStackBytes(t *testing.T, width int, height int, depth int, channels int, channelNames []string, values []uint16) []byte {
	t.Helper()
	return testOmeTIFFStackBytesWithDescriptionPadding(t, width, height, depth, channels, channelNames, values, "")
}

func testOmeTIFFStackBytesWithDescriptionPadding(t *testing.T, width int, height int, depth int, channels int, channelNames []string, values []uint16, descriptionPadding string) []byte {
	t.Helper()
	if width <= 0 || height <= 0 || depth <= 0 || channels <= 0 {
		t.Fatalf("invalid OME-TIFF dimensions %dx%dx%d c=%d", width, height, depth, channels)
	}
	planePixels := width * height
	planeCount := depth * channels
	if len(values) != planeCount*planePixels {
		t.Fatalf("invalid OME-TIFF pixel count %d, want %d", len(values), planeCount*planePixels)
	}
	if len(channelNames) != channels {
		t.Fatalf("channelNames length = %d, want %d", len(channelNames), channels)
	}

	var ome strings.Builder
	ome.WriteString(`<?xml version="1.0" encoding="UTF-8"?>`)
	if descriptionPadding != "" {
		ome.WriteString(`<!--`)
		ome.WriteString(descriptionPadding)
		ome.WriteString(`-->`)
	}
	ome.WriteString(`<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"><Image ID="Image:0" Name="fixture"><Pixels ID="Pixels:0" DimensionOrder="XYCZT" Type="uint16" SizeT="1"`)
	fmt.Fprintf(&ome, ` SizeC="%d" SizeZ="%d" SizeY="%d" SizeX="%d" PhysicalSizeX="0.5" PhysicalSizeXUnit="um" PhysicalSizeY="0.5" PhysicalSizeYUnit="um" PhysicalSizeZ="1.25" PhysicalSizeZUnit="um">`, channels, depth, height, width)
	for channelIndex, name := range channelNames {
		fmt.Fprintf(&ome, `<Channel ID="Channel:0:%d" Name="%s" Color="%d" SamplesPerPixel="1"/>`, channelIndex, name, 0x00ffffff)
	}
	for z := 0; z < depth; z++ {
		for c := 0; c < channels; c++ {
			ifd := z*channels + c
			fmt.Fprintf(&ome, `<TiffData IFD="%d" FirstT="0" FirstZ="%d" FirstC="%d" PlaneCount="1"/>`, ifd, z, c)
		}
	}
	ome.WriteString(`</Pixels></Image></OME>`)
	return testTIFFPagesBytes(t, width, height, planeCount, ome.String(), values)
}

// testTIFFPagesBytes writes uncompressed 16-bit pages one after the other. An empty text leaves the
// first page without an ImageDescription.
func testTIFFPagesBytes(t *testing.T, width int, height int, planeCount int, text string, values []uint16) []byte {
	t.Helper()
	planePixels := width * height
	var description []byte
	firstIFDEntries := 9
	if text != "" {
		description = []byte(text + "\x00")
		firstIFDEntries = 10
	}

	const headerSize = 8
	const otherIFDEntries = 9
	firstIFDSize := 2 + firstIFDEntries*12 + 4
	otherIFDSize := 2 + otherIFDEntries*12 + 4
	ifdOffsets := make([]int, planeCount)
	nextIFDOffset := headerSize
	for index := range ifdOffsets {
		ifdOffsets[index] = nextIFDOffset
		if index == 0 {
			nextIFDOffset += firstIFDSize
		} else {
			nextIFDOffset += otherIFDSize
		}
	}
	descriptionOffset := nextIFDOffset
	dataOffset := descriptionOffset + len(description)
	pixelBytes := planePixels * 2
	output := make([]byte, dataOffset+planeCount*pixelBytes)
	output[0] = 'I'
	output[1] = 'I'
	put16 := func(offset int, value int) {
		output[offset] = byte(value)
		output[offset+1] = byte(value >> 8)
	}
	put32 := func(offset int, value int) {
		output[offset] = byte(value)
		output[offset+1] = byte(value >> 8)
		output[offset+2] = byte(value >> 16)
		output[offset+3] = byte(value >> 24)
	}
	put16(2, 42)
	put32(4, ifdOffsets[0])
	copy(output[descriptionOffset:], description)

	writeIFD := func(pageIndex int, includeDescription bool) {
		entryCount := otherIFDEntries
		if includeDescription {
			entryCount = firstIFDEntries
		}
		base := ifdOffsets[pageIndex]
		put16(base, entryCount)
		entryOffset := base + 2
		addEntry := func(tag int, dataType int, count int, value int) {
			put16(entryOffset, tag)
			put16(entryOffset+2, dataType)
			put32(entryOffset+4, count)
			if dataType == 3 && count == 1 {
				put16(entryOffset+8, value)
				put16(entryOffset+10, 0)
			} else {
				put32(entryOffset+8, value)
			}
			entryOffset += 12
		}
		addEntry(256, 4, 1, width)
		addEntry(257, 4, 1, height)
		addEntry(258, 3, 1, 16)
		addEntry(259, 3, 1, 1)
		addEntry(262, 3, 1, 1)
		if includeDescription {
			addEntry(270, 2, len(description), descriptionOffset)
		}
		addEntry(273, 4, 1, dataOffset+pageIndex*pixelBytes)
		addEntry(277, 3, 1, 1)
		addEntry(278, 4, 1, height)
		addEntry(279, 4, 1, pixelBytes)
		nextOffset := 0
		if pageIndex+1 < len(ifdOffsets) {
			nextOffset = ifdOffsets[pageIndex+1]
		}
		put32(entryOffset, nextOffset)
	}
	for pageIndex := range ifdOffsets {
		writeIFD(pageIndex, pageIndex == 0 && text != "")
	}
	for index, value := range values {
		put16(dataOffset+index*2, int(value))
	}
	return output
}

func testGray16TIFFBytes(t *testing.T, width int, height int, values []uint16) []byte {
	t.Helper()
	if width <= 0 || height <= 0 {
		t.Fatalf("invalid test TIFF dimensions %dx%d", width, height)
	}
	if values != nil && len(values) != width*height {
		t.Fatalf("invalid test TIFF pixel count %d, want %d", len(values), width*height)
	}
	const entryCount = 9
	const headerSize = 8
	const ifdSize = 2 + entryCount*12 + 4
	dataOffset := headerSize + ifdSize
	pixelBytes := width * height * 2
	output := make([]byte, dataOffset+pixelBytes)
	output[0] = 'I'
	output[1] = 'I'
	put16 := func(offset int, value int) {
		output[offset] = byte(value)
		output[offset+1] = byte(value >> 8)
	}
	put32 := func(offset int, value int) {
		output[offset] = byte(value)
		output[offset+1] = byte(value >> 8)
		output[offset+2] = byte(value >> 16)
		output[offset+3] = byte(value >> 24)
	}
	put16(2, 42)
	put32(4, 8)
	put16(8, entryCount)
	entryOffset := 10
	addEntry := func(tag int, dataType int, count int, value int) {
		put16(entryOffset, tag)
		put16(entryOffset+2, dataType)
		put32(entryOffset+4, count)
		if dataType == 3 && count == 1 {
			put16(entryOffset+8, value)
			put16(entryOffset+10, 0)
		} else {
			put32(entryOffset+8, value)
		}
		entryOffset += 12
	}
	addEntry(256, 4, 1, width)      // ImageWidth
	addEntry(257, 4, 1, height)     // ImageLength
	addEntry(258, 3, 1, 16)         // BitsPerSample
	addEntry(259, 3, 1, 1)          // Compression: none
	addEntry(262, 3, 1, 1)          // PhotometricInterpretation: BlackIsZero
	addEntry(273, 4, 1, dataOffset) // StripOffsets
	addEntry(277, 3, 1, 1)          // SamplesPerPixel
	addEntry(278, 4, 1, height)     // RowsPerStrip
	addEntry(279, 4, 1, pixelBytes) // StripByteCounts
	put32(entryOffset, 0)
	for index, value := range values {
		put16(dataOffset+index*2, int(value))
	}
	return output
}
