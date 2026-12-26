package httpapi

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image/color"
	"image/png"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestNiftiUploadViewerServesScalarVolume(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Store:      store.NewMemoryStore(),
		UploadRoot: uploadRoot,
	})
	values := []uint16{
		10, 20, 30, 40,
		50, 60, 70, 80,
		90, 100, 110, 120,
	}
	fileID := writeTestUploadFile(t, router, "brain-volume.nii", testNifti1Uint16Bytes(t, 2, 2, 3, values))

	viewerReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/viewer", nil)
	viewerReq.Header.Set("X-Ultra-User-Id", "test-user")
	viewerReq.Header.Set("X-Ultra-Org-Id", "test-org")
	viewerRec := httptest.NewRecorder()
	router.ServeHTTP(viewerRec, viewerReq)
	if viewerRec.Code != http.StatusOK {
		t.Fatalf("viewer status = %d body=%s", viewerRec.Code, viewerRec.Body.String())
	}
	var viewerResponse struct {
		Kind        string `json:"kind"`
		Modality    string `json:"modality"`
		BackendMode string `json:"backend_mode"`
		DimsOrder   string `json:"dims_order"`
		IsVolume    bool   `json:"is_volume"`
		AxisSizes   struct {
			X int `json:"X"`
			Y int `json:"Y"`
			Z int `json:"Z"`
			C int `json:"C"`
			T int `json:"T"`
		} `json:"axis_sizes"`
		ServiceURLs struct {
			ScalarVolume string `json:"scalar_volume"`
			Slice        string `json:"slice"`
			Preview      string `json:"preview"`
		} `json:"service_urls"`
		DisplayDefaults struct {
			FusionMethod string `json:"fusion_method"`
		} `json:"display_defaults"`
		Metadata struct {
			Reader     string  `json:"reader"`
			ArrayShape []int   `json:"array_shape"`
			ArrayDType string  `json:"array_dtype"`
			ArrayMin   float64 `json:"array_min"`
			ArrayMax   float64 `json:"array_max"`
		} `json:"metadata"`
		Viewer struct {
			DefaultSurface   string   `json:"default_surface"`
			Available        []string `json:"available_surfaces"`
			VolumeMode       string   `json:"volume_mode"`
			RenderPolicy     string   `json:"render_policy"`
			DeliveryMode     string   `json:"delivery_mode"`
			FirstPaintMode   string   `json:"first_paint_mode"`
			TexturePolicy    string   `json:"texture_policy"`
			AssetPreparation struct {
				NativeSupported      bool   `json:"native_supported"`
				VolumeRepresentation string `json:"volume_representation"`
			} `json:"asset_preparation"`
		} `json:"viewer"`
	}
	if err := json.Unmarshal(viewerRec.Body.Bytes(), &viewerResponse); err != nil {
		t.Fatalf("decode viewer response: %v", err)
	}
	if viewerResponse.Kind != "image" || viewerResponse.Modality != "medical" || viewerResponse.BackendMode != "scalar" {
		t.Fatalf("viewer identity = %+v, want scalar medical image", viewerResponse)
	}
	if !viewerResponse.IsVolume || viewerResponse.DimsOrder != "ZYX" {
		t.Fatalf("volume flags = is_volume:%v dims:%q, want true ZYX", viewerResponse.IsVolume, viewerResponse.DimsOrder)
	}
	if viewerResponse.AxisSizes.X != 2 || viewerResponse.AxisSizes.Y != 2 || viewerResponse.AxisSizes.Z != 3 || viewerResponse.AxisSizes.C != 1 || viewerResponse.AxisSizes.T != 1 {
		t.Fatalf("axis sizes = %+v, want X=2 Y=2 Z=3 C=1 T=1", viewerResponse.AxisSizes)
	}
	if viewerResponse.ServiceURLs.ScalarVolume != "/v2/uploads/"+fileID+"/scalar-volume" {
		t.Fatalf("scalar volume URL = %q, want V2 scalar-volume URL", viewerResponse.ServiceURLs.ScalarVolume)
	}
	if viewerResponse.DisplayDefaults.FusionMethod != "a" {
		t.Fatalf("fusion default = %q, want composite volume projection", viewerResponse.DisplayDefaults.FusionMethod)
	}
	if viewerResponse.Metadata.Reader != "nifti-1" || viewerResponse.Metadata.ArrayDType != "uint16" {
		t.Fatalf("metadata = %+v, want NIfTI uint16 metadata", viewerResponse.Metadata)
	}
	if len(viewerResponse.Metadata.ArrayShape) != 3 || viewerResponse.Metadata.ArrayShape[0] != 3 || viewerResponse.Metadata.ArrayShape[1] != 2 || viewerResponse.Metadata.ArrayShape[2] != 2 {
		t.Fatalf("array_shape = %v, want [3 2 2]", viewerResponse.Metadata.ArrayShape)
	}
	if viewerResponse.Metadata.ArrayMin != 10 || viewerResponse.Metadata.ArrayMax != 120 {
		t.Fatalf("array range = %f..%f, want 10..120", viewerResponse.Metadata.ArrayMin, viewerResponse.Metadata.ArrayMax)
	}
	if viewerResponse.Viewer.DefaultSurface != "volume" || viewerResponse.Viewer.VolumeMode != "scalar" || viewerResponse.Viewer.DeliveryMode != "scalar" {
		t.Fatalf("viewer mode = %+v, want scalar volume default", viewerResponse.Viewer)
	}
	if len(viewerResponse.Viewer.Available) != 4 || viewerResponse.Viewer.Available[0] != "2d" || viewerResponse.Viewer.Available[1] != "mpr" || viewerResponse.Viewer.Available[2] != "volume" || viewerResponse.Viewer.Available[3] != "metadata" {
		t.Fatalf("available surfaces = %v, want 2d/mpr/volume/metadata", viewerResponse.Viewer.Available)
	}
	if !viewerResponse.Viewer.AssetPreparation.NativeSupported || viewerResponse.Viewer.AssetPreparation.VolumeRepresentation != "scalar" {
		t.Fatalf("asset preparation = %+v, want native scalar volume", viewerResponse.Viewer.AssetPreparation)
	}

	volumeReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/scalar-volume", nil)
	volumeReq.Header.Set("X-Ultra-User-Id", "test-user")
	volumeReq.Header.Set("X-Ultra-Org-Id", "test-org")
	volumeRec := httptest.NewRecorder()
	router.ServeHTTP(volumeRec, volumeReq)
	if volumeRec.Code != http.StatusOK {
		t.Fatalf("scalar-volume status = %d body=%s", volumeRec.Code, volumeRec.Body.String())
	}
	if got := volumeRec.Header().Get("Content-Type"); got != "application/octet-stream" {
		t.Fatalf("scalar-volume content type = %q, want application/octet-stream", got)
	}
	header := volumeRec.Header()
	if header.Get("x-volume-width") != "2" || header.Get("x-volume-height") != "2" || header.Get("x-volume-depth") != "3" {
		t.Fatalf("volume dimension headers = width:%q height:%q depth:%q", header.Get("x-volume-width"), header.Get("x-volume-height"), header.Get("x-volume-depth"))
	}
	if header.Get("x-volume-dtype") != "uint16" || header.Get("x-volume-bytes-per-voxel") != "2" {
		t.Fatalf("volume dtype headers = dtype:%q bytes:%q", header.Get("x-volume-dtype"), header.Get("x-volume-bytes-per-voxel"))
	}
	if header.Get("x-volume-raw-min") != "10" || header.Get("x-volume-raw-max") != "120" {
		t.Fatalf("volume range headers = min:%q max:%q", header.Get("x-volume-raw-min"), header.Get("x-volume-raw-max"))
	}
	if len(volumeRec.Body.Bytes()) != len(values)*2 {
		t.Fatalf("scalar-volume byte length = %d, want %d", len(volumeRec.Body.Bytes()), len(values)*2)
	}
	for index, want := range values {
		got := binary.LittleEndian.Uint16(volumeRec.Body.Bytes()[index*2 : index*2+2])
		if got != want {
			t.Fatalf("voxel[%d] = %d, want %d", index, got, want)
		}
	}

	for _, rawQuery := range []string{
		"channel=-1", "channel=1.5", "channel=0&channel=0", "channel=0&c=0",
		"channel=0,1", "channels=0", "channel=1", "t=1", "t=", "time=0&timepoint=0",
		"sampling=linear", "sampling=box&sampling=box",
	} {
		req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/scalar-volume?"+rawQuery, nil)
		req.Header.Set("X-Ultra-User-Id", "test-user")
		req.Header.Set("X-Ultra-Org-Id", "test-org")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != http.StatusBadRequest {
			t.Errorf("query %q status=%d body=%s, want 400", rawQuery, rec.Code, rec.Body.String())
		}
	}

	nearestReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/scalar-volume?sampling=nearest", nil)
	nearestReq.Header.Set("X-Ultra-User-Id", "test-user")
	nearestReq.Header.Set("X-Ultra-Org-Id", "test-org")
	nearestRec := httptest.NewRecorder()
	router.ServeHTTP(nearestRec, nearestReq)
	if nearestRec.Code != http.StatusOK || nearestRec.Header().Get("x-volume-sampling") != "nearest" {
		t.Fatalf("nearest response status=%d sampling=%q body=%s", nearestRec.Code, nearestRec.Header().Get("x-volume-sampling"), nearestRec.Body.String())
	}
}

func TestNiftiUploadViewerServesFloat32ScalarVolume(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Store:      store.NewMemoryStore(),
		UploadRoot: uploadRoot,
	})
	values := []float32{-1.5, 0.5, 2.5, 4.5}
	fileID := writeTestUploadFile(t, router, "float-brain.nii", testNifti1Float32Bytes(t, 2, 2, 1, values))

	viewerReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/viewer", nil)
	viewerReq.Header.Set("X-Ultra-User-Id", "test-user")
	viewerReq.Header.Set("X-Ultra-Org-Id", "test-org")
	viewerRec := httptest.NewRecorder()
	router.ServeHTTP(viewerRec, viewerReq)
	if viewerRec.Code != http.StatusOK {
		t.Fatalf("viewer status = %d body=%s", viewerRec.Code, viewerRec.Body.String())
	}
	var viewerResponse struct {
		Metadata struct {
			ArrayDType string  `json:"array_dtype"`
			ArrayMin   float64 `json:"array_min"`
			ArrayMax   float64 `json:"array_max"`
		} `json:"metadata"`
	}
	if err := json.Unmarshal(viewerRec.Body.Bytes(), &viewerResponse); err != nil {
		t.Fatalf("decode viewer response: %v", err)
	}
	if viewerResponse.Metadata.ArrayDType != "float32" {
		t.Fatalf("array_dtype = %q, want float32", viewerResponse.Metadata.ArrayDType)
	}
	if viewerResponse.Metadata.ArrayMin != -1.5 || viewerResponse.Metadata.ArrayMax != 4.5 {
		t.Fatalf("array range = %f..%f, want -1.5..4.5", viewerResponse.Metadata.ArrayMin, viewerResponse.Metadata.ArrayMax)
	}

	volumeReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/scalar-volume", nil)
	volumeReq.Header.Set("X-Ultra-User-Id", "test-user")
	volumeReq.Header.Set("X-Ultra-Org-Id", "test-org")
	volumeRec := httptest.NewRecorder()
	router.ServeHTTP(volumeRec, volumeReq)
	if volumeRec.Code != http.StatusOK {
		t.Fatalf("scalar-volume status = %d body=%s", volumeRec.Code, volumeRec.Body.String())
	}
	header := volumeRec.Header()
	if header.Get("x-volume-dtype") != "float32" || header.Get("x-volume-bytes-per-voxel") != "4" {
		t.Fatalf("volume dtype headers = dtype:%q bytes:%q", header.Get("x-volume-dtype"), header.Get("x-volume-bytes-per-voxel"))
	}
	if header.Get("x-volume-raw-min") != "-1.5" || header.Get("x-volume-raw-max") != "4.5" {
		t.Fatalf("volume range headers = min:%q max:%q", header.Get("x-volume-raw-min"), header.Get("x-volume-raw-max"))
	}
	if len(volumeRec.Body.Bytes()) != len(values)*4 {
		t.Fatalf("scalar-volume byte length = %d, want %d", len(volumeRec.Body.Bytes()), len(values)*4)
	}
	for index, want := range values {
		got := math.Float32frombits(binary.LittleEndian.Uint32(volumeRec.Body.Bytes()[index*4 : index*4+4]))
		if got != want {
			t.Fatalf("voxel[%d] = %f, want %f", index, got, want)
		}
	}

	sliceReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/slice?axis=z&z=0&window_min=-1.5&window_max=4.5", nil)
	sliceReq.Header.Set("X-Ultra-User-Id", "test-user")
	sliceReq.Header.Set("X-Ultra-Org-Id", "test-org")
	sliceRec := httptest.NewRecorder()
	router.ServeHTTP(sliceRec, sliceReq)
	if sliceRec.Code != http.StatusOK {
		t.Fatalf("slice status = %d body=%s", sliceRec.Code, sliceRec.Body.String())
	}
	img, err := png.Decode(bytes.NewReader(sliceRec.Body.Bytes()))
	if err != nil {
		t.Fatalf("decode slice png: %v", err)
	}
	gotFirst := color.GrayModel.Convert(img.At(0, 0)).(color.Gray).Y
	gotLast := color.GrayModel.Convert(img.At(1, 1)).(color.Gray).Y
	if gotFirst != 0 || gotLast != 255 {
		t.Fatalf("windowed float32 slice endpoints = %d..%d, want 0..255", gotFirst, gotLast)
	}
}

func TestNiftiUploadViewerUsesCTLikeVolumeDefaults(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Store:      store.NewMemoryStore(),
		UploadRoot: uploadRoot,
	})
	values := []float32{-1024, -700, 40, 1200}
	fileID := writeTestUploadFile(t, router, "ct-head.nii", testNifti1Float32Bytes(t, 2, 2, 1, values))

	viewerReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/viewer", nil)
	viewerReq.Header.Set("X-Ultra-User-Id", "test-user")
	viewerReq.Header.Set("X-Ultra-Org-Id", "test-org")
	viewerRec := httptest.NewRecorder()
	router.ServeHTTP(viewerRec, viewerReq)
	if viewerRec.Code != http.StatusOK {
		t.Fatalf("viewer status = %d body=%s", viewerRec.Code, viewerRec.Body.String())
	}
	var viewerResponse struct {
		DisplayDefaults struct {
			Enhancement            string  `json:"enhancement"`
			FusionMethod           string  `json:"fusion_method"`
			ScalarColormap         string  `json:"scalar_colormap"`
			VolumeSignalFloor      float64 `json:"volume_signal_floor"`
			VolumeDensity          float64 `json:"volume_density"`
			VolumeLighting         bool    `json:"volume_lighting"`
			VolumeLightingStrength float64 `json:"volume_lighting_strength"`
			VolumeViewPreset       string  `json:"volume_view_preset"`
			VolumeCameraMode       string  `json:"volume_camera_mode"`
		} `json:"display_defaults"`
	}
	if err := json.Unmarshal(viewerRec.Body.Bytes(), &viewerResponse); err != nil {
		t.Fatalf("decode viewer response: %v", err)
	}
	defaults := viewerResponse.DisplayDefaults
	if defaults.Enhancement != "hounsfield:40.000:80.000" {
		t.Fatalf("enhancement = %q, want CT brain window 40/80", defaults.Enhancement)
	}
	if defaults.FusionMethod != "a" || defaults.ScalarColormap != "grayscale" {
		t.Fatalf("projection/color defaults = %+v, want composite grayscale", defaults)
	}
	if defaults.VolumeSignalFloor != 0.12 || defaults.VolumeDensity != 1.75 {
		t.Fatalf("transfer defaults = floor:%f density:%f, want 0.12/1.75", defaults.VolumeSignalFloor, defaults.VolumeDensity)
	}
	if !defaults.VolumeLighting || defaults.VolumeLightingStrength != 0.72 {
		t.Fatalf("lighting defaults = enabled:%v strength:%f, want enabled 0.72", defaults.VolumeLighting, defaults.VolumeLightingStrength)
	}
	if defaults.VolumeViewPreset != "iso" || defaults.VolumeCameraMode != "orthographic" {
		t.Fatalf("camera defaults = preset:%q mode:%q, want iso orthographic", defaults.VolumeViewPreset, defaults.VolumeCameraMode)
	}
}

func TestNiftiUploadViewerServesSignedInt16ScalarVolume(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Store:      store.NewMemoryStore(),
		UploadRoot: uploadRoot,
	})
	values := []int16{-1024, -256, 0, 512}
	fileID := writeTestUploadFile(t, router, "signed-brain.nii", testNifti1Int16Bytes(t, 2, 2, 1, values))

	viewerReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/viewer", nil)
	viewerReq.Header.Set("X-Ultra-User-Id", "test-user")
	viewerReq.Header.Set("X-Ultra-Org-Id", "test-org")
	viewerRec := httptest.NewRecorder()
	router.ServeHTTP(viewerRec, viewerReq)
	if viewerRec.Code != http.StatusOK {
		t.Fatalf("viewer status = %d body=%s", viewerRec.Code, viewerRec.Body.String())
	}
	var viewerResponse struct {
		Metadata struct {
			ArrayDType string  `json:"array_dtype"`
			ArrayMin   float64 `json:"array_min"`
			ArrayMax   float64 `json:"array_max"`
		} `json:"metadata"`
	}
	if err := json.Unmarshal(viewerRec.Body.Bytes(), &viewerResponse); err != nil {
		t.Fatalf("decode viewer response: %v", err)
	}
	if viewerResponse.Metadata.ArrayDType != "int16" {
		t.Fatalf("array_dtype = %q, want int16", viewerResponse.Metadata.ArrayDType)
	}
	if viewerResponse.Metadata.ArrayMin != -1024 || viewerResponse.Metadata.ArrayMax != 512 {
		t.Fatalf("array range = %f..%f, want -1024..512", viewerResponse.Metadata.ArrayMin, viewerResponse.Metadata.ArrayMax)
	}

	volumeReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/scalar-volume", nil)
	volumeReq.Header.Set("X-Ultra-User-Id", "test-user")
	volumeReq.Header.Set("X-Ultra-Org-Id", "test-org")
	volumeRec := httptest.NewRecorder()
	router.ServeHTTP(volumeRec, volumeReq)
	if volumeRec.Code != http.StatusOK {
		t.Fatalf("scalar-volume status = %d body=%s", volumeRec.Code, volumeRec.Body.String())
	}
	header := volumeRec.Header()
	if header.Get("x-volume-dtype") != "int16" || header.Get("x-volume-bytes-per-voxel") != "2" {
		t.Fatalf("volume dtype headers = dtype:%q bytes:%q", header.Get("x-volume-dtype"), header.Get("x-volume-bytes-per-voxel"))
	}
	if header.Get("x-volume-raw-min") != "-1024" || header.Get("x-volume-raw-max") != "512" {
		t.Fatalf("volume range headers = min:%q max:%q", header.Get("x-volume-raw-min"), header.Get("x-volume-raw-max"))
	}
	if len(volumeRec.Body.Bytes()) != len(values)*2 {
		t.Fatalf("scalar-volume byte length = %d, want %d", len(volumeRec.Body.Bytes()), len(values)*2)
	}
	for index, want := range values {
		got := int16(binary.LittleEndian.Uint16(volumeRec.Body.Bytes()[index*2 : index*2+2]))
		if got != want {
			t.Fatalf("voxel[%d] = %d, want %d", index, got, want)
		}
	}

	sliceReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/slice?axis=z&z=0&window_min=-1024&window_max=512", nil)
	sliceReq.Header.Set("X-Ultra-User-Id", "test-user")
	sliceReq.Header.Set("X-Ultra-Org-Id", "test-org")
	sliceRec := httptest.NewRecorder()
	router.ServeHTTP(sliceRec, sliceReq)
	if sliceRec.Code != http.StatusOK {
		t.Fatalf("slice status = %d body=%s", sliceRec.Code, sliceRec.Body.String())
	}
	img, err := png.Decode(bytes.NewReader(sliceRec.Body.Bytes()))
	if err != nil {
		t.Fatalf("decode slice png: %v", err)
	}
	gotFirst := color.GrayModel.Convert(img.At(0, 0)).(color.Gray).Y
	gotLast := color.GrayModel.Convert(img.At(1, 1)).(color.Gray).Y
	if gotFirst != 0 || gotLast != 255 {
		t.Fatalf("windowed int16 slice endpoints = %d..%d, want 0..255", gotFirst, gotLast)
	}
}

func TestNiftiUploadHistogramServesSignedInt16ScalarVolume(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Store:      store.NewMemoryStore(),
		UploadRoot: uploadRoot,
	})
	values := []int16{-1024, -256, 0, 512}
	fileID := writeTestUploadFile(t, router, "signed-histogram.nii", testNifti1Int16Bytes(t, 2, 2, 1, values))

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
	if response.FileID != fileID || response.Bins != 8 || response.Source != "scalar-volume" {
		t.Fatalf("histogram identity = %+v, want scalar 8-bin histogram for upload", response)
	}
	if response.DType != "int16" {
		t.Fatalf("dtype = %q, want int16", response.DType)
	}
	if response.Histogram.Min != -1024 || response.Histogram.Max != 512 {
		t.Fatalf("histogram range = %f..%f, want signed source range", response.Histogram.Min, response.Histogram.Max)
	}
	if response.SampleCount != 4 {
		t.Fatalf("sample_count = %d, want four voxels", response.SampleCount)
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
		t.Fatalf("histogram counts = %v, want four signed samples in four bins", response.Histogram.Bins)
	}
	if len(response.Histogram.ChannelIndices) != 1 || response.Histogram.ChannelIndices[0] != 0 || response.Histogram.TimeIndex != 0 {
		t.Fatalf("histogram axes = channels %v t=%d, want channel 0 time 0", response.Histogram.ChannelIndices, response.Histogram.TimeIndex)
	}
}

func TestNiftiUploadViewerServesSelectedScalarTimepoint(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Store:      store.NewMemoryStore(),
		UploadRoot: uploadRoot,
	})
	// A 2-volume series: the NIfTI 4th dimension is time, so this is two
	// timepoints (not two channels). Each timepoint is one contiguous slab.
	timepointValues := []uint16{
		10, 20, 30, 40,
		100, 200, 300, 400,
	}
	fileID := writeTestUploadFile(t, router, "two-timepoint-volume.nii", testNifti1Uint16TimeBytes(t, 2, 1, 2, 2, timepointValues))

	viewerReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/viewer", nil)
	viewerReq.Header.Set("X-Ultra-User-Id", "test-user")
	viewerReq.Header.Set("X-Ultra-Org-Id", "test-org")
	viewerRec := httptest.NewRecorder()
	router.ServeHTTP(viewerRec, viewerReq)
	if viewerRec.Code != http.StatusOK {
		t.Fatalf("viewer status = %d body=%s", viewerRec.Code, viewerRec.Body.String())
	}
	var viewerResponse struct {
		DimsOrder      string `json:"dims_order"`
		IsTimeseries   bool   `json:"is_timeseries"`
		IsMultichannel bool   `json:"is_multichannel"`
		AxisSizes      struct {
			X int `json:"X"`
			Y int `json:"Y"`
			Z int `json:"Z"`
			C int `json:"C"`
			T int `json:"T"`
		} `json:"axis_sizes"`
		SelectedIndices struct {
			T int `json:"T"`
		} `json:"selected_indices"`
		Metadata struct {
			ArrayShape []int    `json:"array_shape"`
			Warnings   []string `json:"warnings"`
		} `json:"metadata"`
		Viewer struct {
			DisplayCapabilities []string `json:"display_capabilities"`
		} `json:"viewer"`
	}
	if err := json.Unmarshal(viewerRec.Body.Bytes(), &viewerResponse); err != nil {
		t.Fatalf("decode viewer response: %v", err)
	}
	if viewerResponse.DimsOrder != "TZYX" || !viewerResponse.IsTimeseries || viewerResponse.IsMultichannel {
		t.Fatalf("viewer dims/timeseries/multichannel = %q/%v/%v, want TZYX true false", viewerResponse.DimsOrder, viewerResponse.IsTimeseries, viewerResponse.IsMultichannel)
	}
	if viewerResponse.AxisSizes.X != 2 || viewerResponse.AxisSizes.Y != 1 || viewerResponse.AxisSizes.Z != 2 || viewerResponse.AxisSizes.T != 2 || viewerResponse.AxisSizes.C != 1 {
		t.Fatalf("axis sizes = %+v, want X=2 Y=1 Z=2 T=2 C=1", viewerResponse.AxisSizes)
	}
	if !sliceContains(viewerResponse.Viewer.DisplayCapabilities, "time_navigation") {
		t.Fatalf("display capabilities = %v, want time_navigation", viewerResponse.Viewer.DisplayCapabilities)
	}
	if len(viewerResponse.Metadata.ArrayShape) != 4 || viewerResponse.Metadata.ArrayShape[0] != 2 || viewerResponse.Metadata.ArrayShape[1] != 2 || viewerResponse.Metadata.ArrayShape[2] != 1 || viewerResponse.Metadata.ArrayShape[3] != 2 {
		t.Fatalf("array_shape = %v, want [2 2 1 2] (T,Z,Y,X)", viewerResponse.Metadata.ArrayShape)
	}

	volumeReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/scalar-volume?t=1", nil)
	volumeReq.Header.Set("X-Ultra-User-Id", "test-user")
	volumeReq.Header.Set("X-Ultra-Org-Id", "test-org")
	volumeRec := httptest.NewRecorder()
	router.ServeHTTP(volumeRec, volumeReq)
	if volumeRec.Code != http.StatusOK {
		t.Fatalf("scalar-volume status = %d body=%s", volumeRec.Code, volumeRec.Body.String())
	}
	header := volumeRec.Header()
	if header.Get("x-volume-time") != "1" || header.Get("x-volume-time-count") != "2" {
		t.Fatalf("time headers = idx:%q count:%q, want 1/2", header.Get("x-volume-time"), header.Get("x-volume-time-count"))
	}
	for name, want := range map[string]string{
		"x-volume-source-width":   "2",
		"x-volume-source-height":  "1",
		"x-volume-source-depth":   "2",
		"x-volume-downsample-x":   "1",
		"x-volume-downsample-y":   "1",
		"x-volume-downsample-z":   "1",
		"x-volume-preview-policy": "native-exact-v1",
	} {
		if got := header.Get(name); got != want {
			t.Fatalf("%s = %q, want %q", name, got, want)
		}
	}
	if header.Get("x-volume-raw-min") != "100" || header.Get("x-volume-raw-max") != "400" {
		t.Fatalf("timepoint range headers = min:%q max:%q, want 100..400", header.Get("x-volume-raw-min"), header.Get("x-volume-raw-max"))
	}
	selectedValues := []uint16{100, 200, 300, 400}
	if len(volumeRec.Body.Bytes()) != len(selectedValues)*2 {
		t.Fatalf("scalar-volume byte length = %d, want %d", len(volumeRec.Body.Bytes()), len(selectedValues)*2)
	}
	for index, want := range selectedValues {
		got := binary.LittleEndian.Uint16(volumeRec.Body.Bytes()[index*2 : index*2+2])
		if got != want {
			t.Fatalf("selected timepoint voxel[%d] = %d, want %d", index, got, want)
		}
	}

	sliceReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/slice?axis=z&z=1&t=1&window_min=100&window_max=400", nil)
	sliceReq.Header.Set("X-Ultra-User-Id", "test-user")
	sliceReq.Header.Set("X-Ultra-Org-Id", "test-org")
	sliceRec := httptest.NewRecorder()
	router.ServeHTTP(sliceRec, sliceReq)
	if sliceRec.Code != http.StatusOK {
		t.Fatalf("slice status = %d body=%s", sliceRec.Code, sliceRec.Body.String())
	}
	img, err := png.Decode(bytes.NewReader(sliceRec.Body.Bytes()))
	if err != nil {
		t.Fatalf("decode slice png: %v", err)
	}
	gotFirst := color.GrayModel.Convert(img.At(0, 0)).(color.Gray).Y
	gotLast := color.GrayModel.Convert(img.At(1, 0)).(color.Gray).Y
	if gotFirst != 170 || gotLast != 255 {
		t.Fatalf("selected timepoint slice pixels = %d,%d, want 170,255", gotFirst, gotLast)
	}
}

func TestNiftiUploadSliceServesExactMPRPlanesAndTimeAliases(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{Version: "test-version", Store: store.NewMemoryStore(), UploadRoot: uploadRoot})
	values := []uint16{
		0, 10, 20, 30, 40, 50,
		60, 70, 80, 90, 100, 110,
		100, 110, 120, 130, 140, 150,
		160, 170, 180, 190, 200, 210,
	}
	fileID := writeTestUploadFile(t, router, "mpr-time-series.nii", testNifti1Uint16TimeBytes(t, 3, 2, 2, 2, values))

	cases := []struct {
		name       string
		query      string
		wantWidth  int
		wantHeight int
		wantFirst  uint8
		wantLast   uint8
	}{
		{name: "sagittal x with t", query: "axis=x&x=2&t=1", wantWidth: 2, wantHeight: 2, wantFirst: 46, wantLast: 255},
		{name: "coronal y with time", query: "axis=y&y=1&time=1", wantWidth: 3, wantHeight: 2, wantFirst: 70, wantLast: 255},
		{name: "axial z with timepoint", query: "axis=z&z=1&timepoint=1", wantWidth: 3, wantHeight: 2, wantFirst: 139, wantLast: 255},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/slice?"+tc.query+"&window_min=100&window_max=210", nil)
			req.Header.Set("X-Ultra-User-Id", "test-user")
			req.Header.Set("X-Ultra-Org-Id", "test-org")
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)
			if rec.Code != http.StatusOK {
				t.Fatalf("slice status = %d body=%s", rec.Code, rec.Body.String())
			}
			img, err := png.Decode(bytes.NewReader(rec.Body.Bytes()))
			if err != nil {
				t.Fatalf("decode slice png: %v", err)
			}
			if got := img.Bounds().Dx(); got != tc.wantWidth {
				t.Fatalf("slice width = %d, want %d", got, tc.wantWidth)
			}
			if got := img.Bounds().Dy(); got != tc.wantHeight {
				t.Fatalf("slice height = %d, want %d", got, tc.wantHeight)
			}
			gotFirst := color.GrayModel.Convert(img.At(0, 0)).(color.Gray).Y
			gotLast := color.GrayModel.Convert(img.At(tc.wantWidth-1, tc.wantHeight-1)).(color.Gray).Y
			if gotFirst != tc.wantFirst || gotLast != tc.wantLast {
				t.Fatalf("slice corner pixels = %d,%d, want %d,%d", gotFirst, gotLast, tc.wantFirst, tc.wantLast)
			}
		})
	}
}

func TestNiftiUploadSliceRejectsInexactMPRSelectors(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{Version: "test-version", Store: store.NewMemoryStore(), UploadRoot: uploadRoot})
	values := make([]uint16, 3*2*2*2)
	fileID := writeTestUploadFile(t, router, "strict-mpr.nii", testNifti1Uint16TimeBytes(t, 3, 2, 2, 2, values))

	cases := []string{
		"x=1",
		"axis=q&z=0",
		"axis=x",
		"axis=y",
		"axis=z",
		"axis=x&x=1&y=0",
		"axis=x&x=1&x=2",
		"axis=z&z=-1",
		"axis=z&z=2",
		"axis=y&y=2",
		"axis=x&x=3",
		"axis=z&z=0&t=-1",
		"axis=z&z=0&t=2",
		"axis=z&z=0&t=one",
		"axis=z&z=0&t=0&t=1",
		"axis=z&z=0&t=0&time=0",
	}
	for _, query := range cases {
		t.Run(query, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/slice?"+query, nil)
			req.Header.Set("X-Ultra-User-Id", "test-user")
			req.Header.Set("X-Ultra-Org-Id", "test-org")
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)
			if rec.Code != http.StatusUnprocessableEntity {
				t.Fatalf("slice status = %d body=%s", rec.Code, rec.Body.String())
			}
		})
	}
}

func TestNiftiUploadViewerServesSelectedScalarChannel(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Store:      store.NewMemoryStore(),
		UploadRoot: uploadRoot,
	})
	// A genuine multi-component volume uses the NIfTI 5th dimension for channels
	// (dim[5]); the 4th stays singleton (T=1).
	channelValues := []uint16{
		10, 20, 30, 40,
		100, 200, 300, 400,
	}
	fileID := writeTestUploadFile(t, router, "two-channel-volume.nii", testNifti1Uint16ChannelBytes(t, 2, 1, 2, 2, channelValues))

	viewerReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/viewer", nil)
	viewerReq.Header.Set("X-Ultra-User-Id", "test-user")
	viewerReq.Header.Set("X-Ultra-Org-Id", "test-org")
	viewerRec := httptest.NewRecorder()
	router.ServeHTTP(viewerRec, viewerReq)
	if viewerRec.Code != http.StatusOK {
		t.Fatalf("viewer status = %d body=%s", viewerRec.Code, viewerRec.Body.String())
	}
	var viewerResponse struct {
		DimsOrder      string `json:"dims_order"`
		IsMultichannel bool   `json:"is_multichannel"`
		IsTimeseries   bool   `json:"is_timeseries"`
		AxisSizes      struct {
			X int `json:"X"`
			Y int `json:"Y"`
			Z int `json:"Z"`
			C int `json:"C"`
			T int `json:"T"`
		} `json:"axis_sizes"`
		DisplayDefaults struct {
			Channels      []int    `json:"channels"`
			ChannelColors []string `json:"channel_colors"`
			VolumeChannel int      `json:"volume_channel"`
		} `json:"display_defaults"`
		Metadata struct {
			ArrayShape []int `json:"array_shape"`
		} `json:"metadata"`
		Viewer struct {
			DisplayCapabilities []string `json:"display_capabilities"`
		} `json:"viewer"`
	}
	if err := json.Unmarshal(viewerRec.Body.Bytes(), &viewerResponse); err != nil {
		t.Fatalf("decode viewer response: %v", err)
	}
	if viewerResponse.DimsOrder != "CZYX" || !viewerResponse.IsMultichannel || viewerResponse.IsTimeseries {
		t.Fatalf("viewer dims/multichannel/timeseries = %q/%v/%v, want CZYX true false", viewerResponse.DimsOrder, viewerResponse.IsMultichannel, viewerResponse.IsTimeseries)
	}
	if viewerResponse.AxisSizes.X != 2 || viewerResponse.AxisSizes.Y != 1 || viewerResponse.AxisSizes.Z != 2 || viewerResponse.AxisSizes.C != 2 || viewerResponse.AxisSizes.T != 1 {
		t.Fatalf("axis sizes = %+v, want X=2 Y=1 Z=2 C=2 T=1", viewerResponse.AxisSizes)
	}
	if !slicesEqualInts(viewerResponse.DisplayDefaults.Channels, []int{0}) || viewerResponse.DisplayDefaults.VolumeChannel != 0 || len(viewerResponse.DisplayDefaults.ChannelColors) != 2 {
		t.Fatalf("display defaults = %+v, want single visible channel 0 with two colors", viewerResponse.DisplayDefaults)
	}
	if !sliceContains(viewerResponse.Viewer.DisplayCapabilities, "channel_visibility") {
		t.Fatalf("display capabilities = %v, want channel_visibility", viewerResponse.Viewer.DisplayCapabilities)
	}
	if sliceContains(viewerResponse.Viewer.DisplayCapabilities, "channel_lut_transport") {
		t.Fatalf("NIfTI display capabilities = %v, must not advertise channel LUT transport", viewerResponse.Viewer.DisplayCapabilities)
	}
	if len(viewerResponse.Metadata.ArrayShape) != 4 || viewerResponse.Metadata.ArrayShape[0] != 2 || viewerResponse.Metadata.ArrayShape[1] != 2 || viewerResponse.Metadata.ArrayShape[2] != 1 || viewerResponse.Metadata.ArrayShape[3] != 2 {
		t.Fatalf("array_shape = %v, want [2 2 1 2] (C,Z,Y,X)", viewerResponse.Metadata.ArrayShape)
	}

	volumeReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/scalar-volume?channel=1", nil)
	volumeReq.Header.Set("X-Ultra-User-Id", "test-user")
	volumeReq.Header.Set("X-Ultra-Org-Id", "test-org")
	volumeRec := httptest.NewRecorder()
	router.ServeHTTP(volumeRec, volumeReq)
	if volumeRec.Code != http.StatusOK {
		t.Fatalf("scalar-volume status = %d body=%s", volumeRec.Code, volumeRec.Body.String())
	}
	header := volumeRec.Header()
	if header.Get("x-volume-channel") != "1" {
		t.Fatalf("x-volume-channel = %q, want 1", header.Get("x-volume-channel"))
	}
	if header.Get("x-volume-raw-min") != "100" || header.Get("x-volume-raw-max") != "400" {
		t.Fatalf("channel range headers = min:%q max:%q, want 100..400", header.Get("x-volume-raw-min"), header.Get("x-volume-raw-max"))
	}
	selectedValues := []uint16{100, 200, 300, 400}
	if len(volumeRec.Body.Bytes()) != len(selectedValues)*2 {
		t.Fatalf("scalar-volume byte length = %d, want %d", len(volumeRec.Body.Bytes()), len(selectedValues)*2)
	}
	for index, want := range selectedValues {
		got := binary.LittleEndian.Uint16(volumeRec.Body.Bytes()[index*2 : index*2+2])
		if got != want {
			t.Fatalf("selected channel voxel[%d] = %d, want %d", index, got, want)
		}
	}
}

// ctScanFixtureXML mirrors the live BisQue view=full payload: the modality and
// numeric age tags are serialized as child <tag> elements. Ages 7 and 100 are
// the lexical-comparison traps ("7" > "50", "100" < "50").
func ctScanFixtureXML(root string) string {
	rows := []struct {
		uniq, name, modality, age string
	}{
		{"chest44", "ct_chest_age44.nii.gz", "CT", "44"},
		{"head52", "ct_head_age52.nii.gz", "CT", "52"},
		{"abd61", "ct_abdomen_age61.nii.gz", "CT", "61"},
		{"pelvis7", "ct_pelvis_age7.nii.gz", "CT", "7"},
		{"spine100", "ct_spine_age100.nii.gz", "CT", "100"},
		{"knee50", "ct_knee_age50.nii.gz", "CT", "50"},
	}
	var b strings.Builder
	b.WriteString("<resource>")
	for _, row := range rows {
		b.WriteString(`<image uri="` + root + `/data_service/` + row.uniq + `" name="` + row.name + `" resource_uniq="` + row.uniq + `">`)
		b.WriteString(`<tag name="modality" value="` + row.modality + `"/>`)
		b.WriteString(`<tag name="age" type="number" value="` + row.age + `"/>`)
		b.WriteString(`</image>`)
	}
	b.WriteString("</resource>")
	return b.String()
}

func testNifti1Uint16Bytes(t *testing.T, width int, height int, depth int, values []uint16) []byte {
	t.Helper()
	if width <= 0 || height <= 0 || depth <= 0 {
		t.Fatalf("invalid NIfTI dimensions %dx%dx%d", width, height, depth)
	}
	voxelCount := width * height * depth
	if len(values) != voxelCount {
		t.Fatalf("NIfTI fixture has %d values, want %d", len(values), voxelCount)
	}
	const headerSize = 348
	const voxOffset = 352
	output := make([]byte, voxOffset+voxelCount*2)
	binary.LittleEndian.PutUint32(output[0:4], uint32(headerSize))
	binary.LittleEndian.PutUint16(output[40:42], 3)
	binary.LittleEndian.PutUint16(output[42:44], uint16(width))
	binary.LittleEndian.PutUint16(output[44:46], uint16(height))
	binary.LittleEndian.PutUint16(output[46:48], uint16(depth))
	binary.LittleEndian.PutUint16(output[70:72], 512)
	binary.LittleEndian.PutUint16(output[72:74], 16)
	for axis := 1; axis <= 3; axis++ {
		binary.LittleEndian.PutUint32(output[76+axis*4:80+axis*4], math.Float32bits(1))
	}
	binary.LittleEndian.PutUint32(output[108:112], math.Float32bits(float32(voxOffset)))
	copy(output[344:348], []byte{'n', '+', '1', 0})
	for index, value := range values {
		binary.LittleEndian.PutUint16(output[voxOffset+index*2:voxOffset+index*2+2], value)
	}
	return output
}

// testNifti1Uint16TimeBytes builds a 4D NIfTI (dim[0]=4) whose 4th dimension is
// time — the fMRI layout. Timepoint volumes are stored as consecutive slabs.
func testNifti1Uint16TimeBytes(t *testing.T, width int, height int, depth int, timepoints int, values []uint16) []byte {
	t.Helper()
	if width <= 0 || height <= 0 || depth <= 0 || timepoints <= 0 {
		t.Fatalf("invalid NIfTI dimensions %dx%dx%dx%d", width, height, depth, timepoints)
	}
	voxelCount := width * height * depth * timepoints
	if len(values) != voxelCount {
		t.Fatalf("NIfTI fixture has %d values, want %d", len(values), voxelCount)
	}
	const headerSize = 348
	const voxOffset = 352
	output := make([]byte, voxOffset+voxelCount*2)
	binary.LittleEndian.PutUint32(output[0:4], uint32(headerSize))
	binary.LittleEndian.PutUint16(output[40:42], 4)
	binary.LittleEndian.PutUint16(output[42:44], uint16(width))
	binary.LittleEndian.PutUint16(output[44:46], uint16(height))
	binary.LittleEndian.PutUint16(output[46:48], uint16(depth))
	binary.LittleEndian.PutUint16(output[48:50], uint16(timepoints))
	binary.LittleEndian.PutUint16(output[70:72], 512)
	binary.LittleEndian.PutUint16(output[72:74], 16)
	for axis := 1; axis <= 3; axis++ {
		binary.LittleEndian.PutUint32(output[76+axis*4:80+axis*4], math.Float32bits(1))
	}
	binary.LittleEndian.PutUint32(output[108:112], math.Float32bits(float32(voxOffset)))
	copy(output[344:348], []byte{'n', '+', '1', 0})
	for index, value := range values {
		binary.LittleEndian.PutUint16(output[voxOffset+index*2:voxOffset+index*2+2], value)
	}
	return output
}

// testNifti1Uint16ChannelBytes builds a genuine multi-component NIfTI: the 4th
// dimension is singleton time and the 5th (dim[5]) carries channels.
func testNifti1Uint16ChannelBytes(t *testing.T, width int, height int, depth int, channels int, values []uint16) []byte {
	t.Helper()
	if width <= 0 || height <= 0 || depth <= 0 || channels <= 0 {
		t.Fatalf("invalid NIfTI dimensions %dx%dx%dx%d", width, height, depth, channels)
	}
	voxelCount := width * height * depth * channels
	if len(values) != voxelCount {
		t.Fatalf("NIfTI fixture has %d values, want %d", len(values), voxelCount)
	}
	const headerSize = 348
	const voxOffset = 352
	output := make([]byte, voxOffset+voxelCount*2)
	binary.LittleEndian.PutUint32(output[0:4], uint32(headerSize))
	binary.LittleEndian.PutUint16(output[40:42], 5)
	binary.LittleEndian.PutUint16(output[42:44], uint16(width))
	binary.LittleEndian.PutUint16(output[44:46], uint16(height))
	binary.LittleEndian.PutUint16(output[46:48], uint16(depth))
	binary.LittleEndian.PutUint16(output[48:50], 1)
	binary.LittleEndian.PutUint16(output[50:52], uint16(channels))
	binary.LittleEndian.PutUint16(output[70:72], 512)
	binary.LittleEndian.PutUint16(output[72:74], 16)
	for axis := 1; axis <= 3; axis++ {
		binary.LittleEndian.PutUint32(output[76+axis*4:80+axis*4], math.Float32bits(1))
	}
	binary.LittleEndian.PutUint32(output[108:112], math.Float32bits(float32(voxOffset)))
	copy(output[344:348], []byte{'n', '+', '1', 0})
	for index, value := range values {
		binary.LittleEndian.PutUint16(output[voxOffset+index*2:voxOffset+index*2+2], value)
	}
	return output
}

func testNifti1Int16Bytes(t *testing.T, width int, height int, depth int, values []int16) []byte {
	t.Helper()
	if width <= 0 || height <= 0 || depth <= 0 {
		t.Fatalf("invalid NIfTI dimensions %dx%dx%d", width, height, depth)
	}
	voxelCount := width * height * depth
	if len(values) != voxelCount {
		t.Fatalf("NIfTI fixture has %d values, want %d", len(values), voxelCount)
	}
	const headerSize = 348
	const voxOffset = 352
	output := make([]byte, voxOffset+voxelCount*2)
	binary.LittleEndian.PutUint32(output[0:4], uint32(headerSize))
	binary.LittleEndian.PutUint16(output[40:42], 3)
	binary.LittleEndian.PutUint16(output[42:44], uint16(width))
	binary.LittleEndian.PutUint16(output[44:46], uint16(height))
	binary.LittleEndian.PutUint16(output[46:48], uint16(depth))
	binary.LittleEndian.PutUint16(output[70:72], 4)
	binary.LittleEndian.PutUint16(output[72:74], 16)
	for axis := 1; axis <= 3; axis++ {
		binary.LittleEndian.PutUint32(output[76+axis*4:80+axis*4], math.Float32bits(1))
	}
	binary.LittleEndian.PutUint32(output[108:112], math.Float32bits(float32(voxOffset)))
	copy(output[344:348], []byte{'n', '+', '1', 0})
	for index, value := range values {
		binary.LittleEndian.PutUint16(output[voxOffset+index*2:voxOffset+index*2+2], uint16(value))
	}
	return output
}

func testNifti1Float32Bytes(t *testing.T, width int, height int, depth int, values []float32) []byte {
	t.Helper()
	if width <= 0 || height <= 0 || depth <= 0 {
		t.Fatalf("invalid NIfTI dimensions %dx%dx%d", width, height, depth)
	}
	voxelCount := width * height * depth
	if len(values) != voxelCount {
		t.Fatalf("NIfTI fixture has %d values, want %d", len(values), voxelCount)
	}
	const headerSize = 348
	const voxOffset = 352
	output := make([]byte, voxOffset+voxelCount*4)
	binary.LittleEndian.PutUint32(output[0:4], uint32(headerSize))
	binary.LittleEndian.PutUint16(output[40:42], 3)
	binary.LittleEndian.PutUint16(output[42:44], uint16(width))
	binary.LittleEndian.PutUint16(output[44:46], uint16(height))
	binary.LittleEndian.PutUint16(output[46:48], uint16(depth))
	binary.LittleEndian.PutUint16(output[70:72], 16)
	binary.LittleEndian.PutUint16(output[72:74], 32)
	for axis := 1; axis <= 3; axis++ {
		binary.LittleEndian.PutUint32(output[76+axis*4:80+axis*4], math.Float32bits(1))
	}
	binary.LittleEndian.PutUint32(output[108:112], math.Float32bits(float32(voxOffset)))
	copy(output[344:348], []byte{'n', '+', '1', 0})
	for index, value := range values {
		binary.LittleEndian.PutUint32(output[voxOffset+index*4:voxOffset+index*4+4], math.Float32bits(value))
	}
	return output
}

func TestNiftiScalarVolumeCatalogBoundsPrecedeStorageResolution(t *testing.T) {
	for _, configured := range []bool{false, true} {
		configured := configured
		t.Run(fmt.Sprintf("image_service_configured_%t", configured), func(t *testing.T) {
			imageServiceCalls := 0
			imageService := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				imageServiceCalls++
				http.Error(w, "scalar volume must not reach image service", http.StatusInternalServerError)
			}))
			defer imageService.Close()

			mem := store.NewMemoryStore()
			root := t.TempDir()
			imageServiceURL := ""
			if configured {
				imageServiceURL = imageService.URL
			}
			router := NewRouter(ServerDeps{
				Version:         "test-version",
				Runs:            runcontrol.NewService(mem, eventbus.NewMemoryBus()),
				Store:           mem,
				UploadRoot:      root,
				ImageServiceURL: imageServiceURL,
			})
			fileID := uploadNamedFileForProxyTest(
				t,
				router,
				"series.nii",
				testNifti1Uint16TimeBytes(t, 2, 1, 1, 2, []uint16{10, 20, 30, 40}),
			)
			setAuthoritativeImageAxesForTest(t, mem, fileID, 2, 1, 1)
			if err := os.Remove(uploadedSourcePathForTest(t, root, fileID)); err != nil {
				t.Fatalf("remove uploaded source: %v", err)
			}

			for _, rawQuery := range []string{"t=2", "channel=1"} {
				req := httptest.NewRequest(
					http.MethodGet,
					"/v2/uploads/"+fileID+"/scalar-volume?"+rawQuery,
					nil,
				)
				setProxyOwnerHeaders(req)
				rec := httptest.NewRecorder()
				router.ServeHTTP(rec, req)
				if rec.Code != http.StatusBadRequest {
					t.Fatalf("authorized %s status = %d body=%s, want 400 before storage", rawQuery, rec.Code, rec.Body.String())
				}
			}

			unauthorized := httptest.NewRequest(
				http.MethodGet,
				"/v2/uploads/"+fileID+"/scalar-volume?t=2",
				nil,
			)
			unauthorized.Header.Set("X-Ultra-User-Id", "other-researcher")
			unauthorized.Header.Set("X-Ultra-Org-Id", "smithsonian")
			unauthorizedRec := httptest.NewRecorder()
			router.ServeHTTP(unauthorizedRec, unauthorized)
			if unauthorizedRec.Code != http.StatusNotFound {
				t.Fatalf("unauthorized out-of-range status = %d body=%s, want hidden 404", unauthorizedRec.Code, unauthorizedRec.Body.String())
			}

			valid := httptest.NewRequest(
				http.MethodGet,
				"/v2/uploads/"+fileID+"/scalar-volume?t=1",
				nil,
			)
			setProxyOwnerHeaders(valid)
			validRec := httptest.NewRecorder()
			router.ServeHTTP(validRec, valid)
			if validRec.Code != http.StatusNotFound {
				t.Fatalf("authorized valid missing-storage status = %d body=%s, want 404", validRec.Code, validRec.Body.String())
			}
			if imageServiceCalls != 0 {
				t.Fatalf("image service calls = %d, want zero for native NIfTI", imageServiceCalls)
			}
		})
	}
}

func TestV2UploadScalarVolumeForwardsHeaders(t *testing.T) {
	t.Parallel()

	raw := bytes.Repeat([]byte{1, 2, 3, 4}, 8)
	var viewerPath, scalarPath, scalarChannel, scalarTime, scalarSampling string
	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/viewerinfo":
			viewerPath = r.URL.Query().Get("path")
			writeJSON(w, http.StatusOK, map[string]any{
				"axis_sizes": map[string]any{"T": 2, "C": 3, "Z": 8},
			})
		case "/scalar-volume":
			scalarPath = r.URL.Query().Get("path")
			scalarChannel = r.URL.Query().Get("channel")
			scalarTime = r.URL.Query().Get("t")
			scalarSampling = r.URL.Query().Get("sampling")
			w.Header().Set("Content-Type", "application/octet-stream")
			w.Header().Set("x-volume-width", "2")
			w.Header().Set("x-volume-height", "2")
			w.Header().Set("x-volume-depth", "8")
			w.Header().Set("x-volume-dtype", "float32")
			w.Header().Set("x-volume-bytes-per-voxel", "4")
			_, _ = w.Write(raw)
		default:
			http.NotFound(w, r)
		}
	}))
	defer imageSvc.Close()

	mem := store.NewMemoryStore()
	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:           mem,
		UploadRoot:      uploadRoot,
		ImageServiceURL: imageSvc.URL,
	})
	fileID := uploadNamedFileForProxyTest(t, router, "vol.tif", testPNGBytes(t, 4, 4))
	derivedDir := filepath.Join(uploadRoot, "derived")
	if err := os.MkdirAll(derivedDir, 0o755); err != nil {
		t.Fatalf("create derived dir: %v", err)
	}
	if err := os.WriteFile(
		filepath.Join(derivedDir, derivedPyramidName(fileID)),
		[]byte("display derivative"),
		0o644,
	); err != nil {
		t.Fatalf("create derived pyramid fixture: %v", err)
	}

	req := httptest.NewRequest(
		http.MethodGet,
		"/v2/uploads/"+fileID+"/scalar-volume?channel=2&t=1&sampling=nearest",
		nil,
	)
	setProxyOwnerHeaders(req)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("scalar-volume status = %d body=%s", rec.Code, rec.Body.String())
	}
	if rec.Header().Get("x-volume-dtype") != "float32" || rec.Header().Get("x-volume-depth") != "8" {
		t.Fatalf("x-volume-* headers not forwarded: %v", rec.Header())
	}
	if !bytes.Equal(rec.Body.Bytes(), raw) {
		t.Fatalf("scalar-volume body not proxied")
	}
	if scalarPath == "" || scalarPath != viewerPath {
		t.Fatalf(
			"scalar-volume path = %q, viewer-info source path = %q",
			scalarPath,
			viewerPath,
		)
	}
	if strings.Contains(scalarPath, "__pyramid") {
		t.Fatalf("scalar-volume used display derivative %q instead of source", scalarPath)
	}
	if scalarChannel != "2" || scalarTime != "1" {
		t.Fatalf(
			"scalar-volume selection channel=%q t=%q, want channel=2 t=1",
			scalarChannel,
			scalarTime,
		)
	}
	if scalarSampling != "nearest" {
		t.Fatalf("scalar-volume sampling = %q, want nearest", scalarSampling)
	}
}

func TestV2UploadScalarVolumeRejectsAmbiguousOrOutOfRangeIndices(t *testing.T) {
	t.Parallel()

	scalarRequests := 0
	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/viewerinfo":
			writeJSON(w, http.StatusOK, map[string]any{
				"axis_sizes": map[string]any{"T": 2, "C": 3, "Z": 8},
			})
		case "/scalar-volume":
			scalarRequests++
			http.Error(w, "must not reach scalar decoder", http.StatusInternalServerError)
		default:
			http.NotFound(w, r)
		}
	}))
	defer imageSvc.Close()

	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:           mem,
		UploadRoot:      t.TempDir(),
		ImageServiceURL: imageSvc.URL,
	})
	fileID := uploadNamedFileForProxyTest(t, router, "vol.ome.tiff", testPNGBytes(t, 4, 4))

	for _, rawQuery := range []string{
		"channel=-1",
		"channel=1.5",
		"channel=1&channel=2",
		"channel=1&c=1",
		"channel=3",
		"t=2",
		"time=1&timepoint=1",
		"t=",
	} {
		t.Run(rawQuery, func(t *testing.T) {
			req := httptest.NewRequest(
				http.MethodGet,
				"/v2/uploads/"+fileID+"/scalar-volume?"+rawQuery,
				nil,
			)
			setProxyOwnerHeaders(req)
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)
			if rec.Code != http.StatusBadRequest {
				t.Fatalf(
					"query %q status = %d body=%s, want 400",
					rawQuery,
					rec.Code,
					rec.Body.String(),
				)
			}
		})
	}
	if scalarRequests != 0 {
		t.Fatalf("invalid selections reached scalar decoder %d times", scalarRequests)
	}
}

func TestConfiguredNiftiScalarVolumeRejectsMalformedSelectorsBeforeDecode(t *testing.T) {
	t.Parallel()

	scalarRequests := 0
	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		scalarRequests++
		http.Error(w, "NIfTI must use the native loader", http.StatusInternalServerError)
	}))
	defer imageSvc.Close()

	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:           mem,
		UploadRoot:      t.TempDir(),
		ImageServiceURL: imageSvc.URL,
	})
	fileID := uploadNamedFileForProxyTest(
		t,
		router,
		"volume.nii",
		testNifti1Uint16Bytes(t, 2, 2, 2, []uint16{1, 2, 3, 4, 5, 6, 7, 8}),
	)

	for _, rawQuery := range []string{
		"channel=-1", "channel=1.5", "channel=0&channel=0", "channel=0&c=0",
		"channel=0,1", "channels=0", "channel=1", "t=1", "t=", "time=0&timepoint=0",
		"sampling=linear", "sampling=box&sampling=box",
	} {
		t.Run(rawQuery, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/scalar-volume?"+rawQuery, nil)
			setProxyOwnerHeaders(req)
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)
			if rec.Code != http.StatusBadRequest {
				t.Fatalf("query %q status=%d body=%s, want 400", rawQuery, rec.Code, rec.Body.String())
			}
		})
	}
	if scalarRequests != 0 {
		t.Fatalf("configured NIfTI selectors reached image service %d times", scalarRequests)
	}
}
