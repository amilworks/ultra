package httpapi

import (
	"bytes"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestTheCatalogKeepsWhatAnOmeTiffFileSays(t *testing.T) {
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

	header := uploadImageHeaderMetadataForPath(matches[0], record)
	for field, want := range map[string]any{
		"reader": "ome-tiff+xml+go-image", "width": 2.0, "height": 1.0, "depth": 2.0, "time_count": 1.0, "channel_count": 3.0,
		"dims_order": "ZCYX", "array_shape": []any{2.0, 3.0, 1.0, 2.0}, "array_dtype": "uint16", "scene_count": 1.0,
	} {
		if !reflect.DeepEqual(header[field], want) {
			t.Errorf("%s = %v, want %v", field, header[field], want)
		}
	}
	microscopy, _ := header["microscopy"].(domain.JSONMap)
	if names := microscopy["channel_names"]; !reflect.DeepEqual(names, []string{"DAPI", "EGFP", "Brightfield"}) {
		t.Errorf("channel names = %v", names)
	}
}

func TestTheCatalogReadsALargeImageDescription(t *testing.T) {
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
	if got := descriptor.OME.ChannelNames[1]; got != "Brightfield" {
		t.Fatalf("OME channel[1] = %q, want Brightfield", got)
	}
}

func testGray16PNGBytes(t *testing.T, width int, height int, values []uint16) []byte {
	t.Helper()
	img := image.NewGray16(image.Rect(0, 0, width, height))
	for index, value := range values {
		img.SetGray16(index%width, index/width, color.Gray16{Y: value})
	}
	var buffer bytes.Buffer
	if err := png.Encode(&buffer, img); err != nil {
		t.Fatalf("encode test PNG: %v", err)
	}
	return buffer.Bytes()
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
