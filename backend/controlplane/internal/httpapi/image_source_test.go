package httpapi

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/imagingtest"
)

func TestImageFormatOf(t *testing.T) {
	t.Parallel()

	matrix, _ := imagingtest.WriteCifti(t, "rest.dtseries.nii", 4, 30, func(row, col int) float32 { return float32(row) })
	volume := filepath.Join(t.TempDir(), "brain.nii")
	if err := os.WriteFile(volume, testNifti1Int16Bytes(t, 2, 2, 2, make([]int16, 8)), 0o600); err != nil {
		t.Fatal(err)
	}
	model := t.TempDir()
	for _, name := range []string{"cameras.txt", "images.txt", "points3D.txt"} {
		if err := os.WriteFile(filepath.Join(model, name), nil, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	for _, file := range []struct {
		name, contentType, path string
		want                    imageFormat
	}{
		{name: "photo.JPG", want: formatPhoto},
		{name: "photo", contentType: "image/png", want: formatPhoto},
		{name: "page.tiff", want: formatTIFF},
		{name: "stack.ome.tif", contentType: "image/tiff", want: formatTIFF},
		{name: "cells.czi", want: formatMicroscope},
		{name: "cells.lif_15", want: formatMicroscope},
		{name: "cells.dv", contentType: "video/x-dv", want: formatMicroscope},
		{name: "brain.nii.gz", want: formatNifti},
		{name: "renamed.nii", path: matrix, want: formatCifti},
		{name: "rest.dtseries.nii", path: volume, want: formatNifti},
		{name: "scan.ome.zarr", want: formatOMEZarr},
		{name: "scan.zarr_3", want: formatOMEZarr},
		{name: "room.ply", want: formatScene},
		{name: "room", path: model, want: formatScene},
		{name: "clip.mp4", want: formatVideo},
		{name: "slide.svs", want: formatOther},
		{name: "grains.h5", want: formatOther},
		{name: "picture.heic", contentType: "image/heic", want: formatOther},
		{name: "unknown", want: formatOther},
		{name: "table.csv", want: formatNone},
		{name: "drawing.svg", contentType: "image/svg+xml", want: formatNone},
		{name: "report.pdf", want: formatNone},
		{name: "files.zip", want: formatNone},
	} {
		if got := imageFormatOf(resourceRecord{OriginalName: file.name, ContentType: file.contentType}, file.path); got != file.want {
			t.Errorf("%s (%s) is format %d, want %d", file.name, file.contentType, got, file.want)
		}
	}
}

// readerStub stands in for one of the two services: it answers every request and remembers what it was asked.
type readerStub struct {
	url  string
	info map[string]any // the answer to /viewerinfo

	mu    sync.Mutex
	asked []string
}

func newReaderStub(t *testing.T, info map[string]any) *readerStub {
	stub := &readerStub{info: info}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		stub.mu.Lock()
		stub.asked = append(stub.asked, r.URL.Path)
		stub.mu.Unlock()
		switch {
		case r.URL.Path == "/viewerinfo":
			writeJSON(w, http.StatusOK, stub.info)
		case r.URL.Path == "/scalar-volume":
			w.Header().Set("Content-Type", "application/octet-stream")
			_, _ = w.Write([]byte("voxels"))
		case r.URL.Path == "/histogram", strings.HasPrefix(r.URL.Path, "/hdf5/"):
			writeJSON(w, http.StatusOK, map[string]any{})
		default:
			w.Header().Set("Content-Type", "image/png")
			_, _ = w.Write(testPNGBytes(t, 4, 4))
		}
	}))
	t.Cleanup(server.Close)
	stub.url = server.URL
	return stub
}

func (stub *readerStub) take() []string {
	stub.mu.Lock()
	defer stub.mu.Unlock()
	defer func() { stub.asked = nil }()
	return stub.asked
}

// TestImagesAreReadByTheReadersInTheTable sends every request for a file of every format, with both services, with one
// of them and with none, and compares who answered with imageReaders.
func TestImagesAreReadByTheReadersInTheTable(t *testing.T) {
	t.Parallel()

	_, matrix := imagingtest.WriteCifti(t, "rest.dtseries.nii", 4, 30, func(row, col int) float32 { return float32(row) })
	files := [imageFormatCount]struct {
		name    string
		content []byte
	}{
		formatPhoto:      {"photo.png", testPNGBytes(t, 8, 6)},
		formatTIFF:       {"page.tif", testGray16TIFFBytes(t, 8, 6, make([]uint16, 48))},
		formatMicroscope: {"cells.czi", []byte("content")},
		formatNifti:      {"brain.nii", testNifti1Int16Bytes(t, 2, 2, 2, make([]int16, 8))},
		formatCifti:      {"rest.dtseries.nii", matrix},
		formatOMEZarr:    {"scan.ome.zarr", []byte("content")},
		formatScene:      {"room.ply", imagingtest.PointCloud(5)},
		formatVideo:      {"clip.mp4", []byte("content")},
		formatOther:      {"grains.h5", []byte("content")},
		formatNone:       {"table.csv", []byte("content")},
	}
	// What each operation asks of the control plane, and what the control plane then asks of a service.
	operations := [imageOperationCount]struct{ route, endpoint string }{
		opViewer:          {"viewer", "/viewerinfo"},
		opSlice:           {"slice", "/slice"},
		opTile:            {"tiles/z/0/0/0", "/tile"},
		opAtlas:           {"atlas", "/atlas"},
		opVolume:          {"scalar-volume", "/scalar-volume"},
		opHistogram:       {"histogram", "/histogram"},
		opVolumeHistogram: {"histogram?scope=volume", "/histogram"},
		opThumbnail:       {"thumbnail", "/thumbnail"},
		opPreview:         {"preview?t=0", "/slice"},
		opVideo:           {"video-exports", ""}, // the size is known from the upload
		opHDF5:            {"hdf5/dataset?dataset_path=/a", "/hdf5/dataset"},
	}
	info := derivativeViewerInfoForTest(1, 1, 1, 6, 8, 512)

	for _, deployed := range []string{"SN", "S", "N", ""} {
		t.Run("services "+deployed, func(t *testing.T) {
			t.Parallel()
			image, ngff := newReaderStub(t, info), newReaderStub(t, info)
			imageURL, ngffURL := "", ""
			if strings.ContainsRune(deployed, readerImage) {
				imageURL = image.url
			}
			if strings.ContainsRune(deployed, readerNgff) {
				ngffURL = ngff.url
			}
			control := newImagingTest(t, imageURL, ngffURL)
			for format, file := range files {
				fileID := uploadNamedFileForProxyTest(t, control.router, file.name, file.content)
				if format == int(formatTIFF) || format == int(formatMicroscope) || format == int(formatOther) {
					writeDerivativeByBioioForTest(t, control, fileID, info)
				}
				for operation, request := range operations {
					readers := strings.TrimSpace(imageReaders[format][operation])
					want := ""
					for _, reader := range readers {
						if reader == readerGo || strings.ContainsRune(deployed, reader) {
							want = string(reader)
							break
						}
					}
					answer := askForImage(t, control, fileID, file.name, imageOperation(operation), request.route)
					asked := map[string][]string{"S": image.take(), "N": ngff.take()}
					endpoint := request.endpoint
					if format == int(formatVideo) && operation == int(opThumbnail) {
						endpoint = "/video-poster"
					}
					where := fmt.Sprintf("%s of %s, read by %q: status %d, asked %v", request.route, file.name, readers, answer.Code, asked)

					for service, endpoints := range asked {
						if endpoint != "" && slices.Contains(endpoints, endpoint) != (service == want) {
							t.Errorf("%s, want %q to answer", where, want)
						}
						if service != want && want != "G" && len(endpoints) > 0 {
							t.Errorf("%s, want nothing asked of %s", where, service)
						}
					}
					wantStatus := http.StatusOK
					switch {
					case want == "" && operation == int(opViewer) && readers != "N":
						if !strings.Contains(answer.Body.String(), `"kind":"unsupported"`) {
							t.Errorf("%s, want the card that says so: %s", where, answer.Body)
						}
					case want == "" && readers == "":
						wantStatus = http.StatusUnsupportedMediaType
					case want == "" && (readers == "N" || operation == int(opThumbnail)):
						wantStatus = http.StatusServiceUnavailable
					case want == "":
						wantStatus = http.StatusNotImplemented
					case operation == int(opVideo) && format == int(formatNifti):
						wantStatus = http.StatusAccepted
					case operation == int(opVideo):
						wantStatus = http.StatusUnprocessableEntity // one plane is no film
					case endpoint == "/histogram" && want != "G":
						wantStatus = http.StatusBadGateway // the stand-in sends no evidence
					}
					if answer.Code != wantStatus {
						t.Errorf("%s, want status %d: %s", where, wantStatus, answer.Body)
					}
				}
			}
		})
	}
}

// OME-Zarr is a folder that only the ngff-service opens. Nobody does what that service does not offer.
func TestTheImageServiceIsNotAskedAboutOMEZarr(t *testing.T) {
	t.Parallel()

	info := derivativeViewerInfoForTest(1, 2, 3, 6, 8, 512)
	image, ngff := newReaderStub(t, info), newReaderStub(t, info)
	for ngffURL, offered := range map[string]int{ngff.url: http.StatusOK, "": http.StatusServiceUnavailable} {
		control := newImagingTest(t, image.url, ngffURL)
		fileID := uploadNamedFileForProxyTest(t, control.router, "scan.ome.zarr", []byte("content"))
		for route, want := range map[string]int{
			"viewer": offered, "slice": offered, "tiles/z/0/0/0": offered, "preview": offered, "display": offered,
			"atlas": http.StatusUnsupportedMediaType, "scalar-volume": http.StatusUnsupportedMediaType,
			"histogram": http.StatusUnsupportedMediaType, "histogram?scope=volume": http.StatusUnsupportedMediaType,
			"hdf5/dataset?dataset_path=/a": http.StatusUnsupportedMediaType,
		} {
			answer := getAsOwner(t, control.router, "/v2/uploads/"+fileID+"/"+route, nil)
			if answer.Code != want {
				t.Errorf("%s with ngff-service %q: status = %d, want %d: %s", route, ngffURL, answer.Code, want, answer.Body)
			}
		}
	}
	if asked := image.take(); len(asked) > 0 {
		t.Errorf("the image service was asked %v", asked)
	}
}

// The viewer waits for the pixels of whatever it is told to show. So it must be told when there are none.
func TestTheViewerIsNotSentToAnImageThatNobodyReads(t *testing.T) {
	t.Parallel()

	failing := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "restarting", http.StatusServiceUnavailable)
	}))
	defer failing.Close()
	files := map[string][]byte{
		"photo.png": testPNGBytes(t, 8, 1), "dot.png": testPNGBytes(t, 1, 1), "broken.png": []byte("content"),
		"page.tif":      testGray16TIFFBytes(t, 8, 6, make([]uint16, 48)),
		"float.ome.tif": testFloatOmeTIFFBytes(t, 8, 6, 1), "broken.tif": []byte("content"),
		"slide.svs": []byte("content"), "clip.mp4": []byte("content"), "scan.unknown": []byte("content"),
	}
	for name, content := range files {
		goReads := name == "photo.png" || name == "dot.png" || name == "page.tif"
		for service, imageServiceURL := range map[string]string{"none": "", "failing": failing.URL} {
			control := newImagingTest(t, imageServiceURL, "")
			fileID := uploadNamedFileForProxyTest(t, control.router, name, content)
			control.jobs.jobs = nil // some formats are converted as soon as they arrive
			answer := getAsOwner(t, control.router, "/v2/uploads/"+fileID+"/viewer", nil)
			wantStatus, wantText := http.StatusOK, `"kind":"image"`
			switch {
			case !goReads && service == "none":
				wantText = `"kind":"unsupported"`
			case !goReads:
				wantStatus, wantText = http.StatusServiceUnavailable, "image service"
			}
			if answer.Code != wantStatus || !strings.Contains(answer.Body.String(), wantText) {
				t.Errorf("%s, image service %s: status = %d, want %d and %s: %s", name, service, answer.Code, wantStatus, wantText, answer.Body)
			}
			if len(control.jobs.jobs) > 0 {
				t.Errorf("%s, image service %s: a conversion was queued", name, service)
			}
		}
	}
}

func askForImage(t *testing.T, control imagingTest, fileID, name string, operation imageOperation, route string) *httptest.ResponseRecorder {
	t.Helper()
	switch {
	case operation == opVideo:
		request := httptest.NewRequest(http.MethodPost, "/v2/uploads/"+fileID+"/"+route,
			strings.NewReader(`{"mode":"z_sweep","profile":"preview","channels":[0]}`))
		request.Header.Set("Content-Type", "application/json")
		setProxyOwnerHeaders(request)
		answer := httptest.NewRecorder()
		control.router.ServeHTTP(answer, request)
		return answer
	case operation == opThumbnail:
		answer := getAsOwner(t, control.router, "/v2/resources/"+fileID+"/"+route, nil)
		// The list of files must promise exactly what the route gives.
		var listed resourceResponse
		if err := json.Unmarshal(getAsOwner(t, control.router, "/v2/resources/"+fileID, nil).Body.Bytes(), &listed); err != nil {
			t.Fatal(err)
		}
		if listed.Resource.HasThumbnail != (answer.Code == http.StatusOK) {
			t.Errorf("%s: has_thumbnail is %v, but the thumbnail answers %d", name, listed.Resource.HasThumbnail, answer.Code)
		}
		return answer
	case operation == opSlice && isNiftiUpload(name, ""):
		route += "?axis=z&z=0"
	}
	return getAsOwner(t, control.router, "/v2/uploads/"+fileID+"/"+route, nil)
}

// writeDerivativeByBioioForTest publishes the copy that the worker makes of a file which the image service cannot read.
func writeDerivativeByBioioForTest(t *testing.T, control imagingTest, fileID string, info map[string]any) {
	t.Helper()
	semantics, ok := viewerDerivativeSemantics(info)
	if !ok {
		t.Fatal("the viewer info has no semantics")
	}
	writeStrictDerivativeForTest(t, control.root, uploadedSourcePathForTest(t, control.root, fileID),
		uploadedResourceRecordForTest(t, control.store, fileID), info, derivativeCapabilitiesForViewer(info, semantics), []byte("copy of "+fileID))
	path := derivedPyramidManifestPath(control.root, fileID)
	manifest, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	manifest = []byte(strings.Replace(string(manifest), `"reader":"libbioimage"`, `"reader":"bioio"`, 1))
	if err := os.WriteFile(path, manifest, 0o600); err != nil {
		t.Fatal(err)
	}
}
