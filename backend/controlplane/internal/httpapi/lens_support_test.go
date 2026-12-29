package httpapi

import (
	"cmp"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/config"
)

const (
	lensTestAsStore  = `{"supported": true, "format": "ome-zarr"}`
	lensTestAsNifti  = `{"supported": true, "format": "nifti"}`
	lensTestDisabled = `{"supported": false, "reason": "disabled"}`
	lensTestNoFormat = `{"supported": false, "reason": "format"}`
)

// viewer asks which viewer opens a file.
func (server *lensTestServer) viewer(id string) (status int, descriptor map[string]any) {
	server.t.Helper()
	answer := server.get(id, "viewer")
	if err := json.Unmarshal(answer.Body.Bytes(), &descriptor); err != nil {
		server.t.Fatalf("viewer = %d %s", answer.Code, answer.Body)
	}
	return answer.Code, descriptor
}

// lensTestUploads has a file for each kind of viewer, by name.
func lensTestUploads(t *testing.T) map[string][]byte {
	t.Helper()
	cifti := lensTestNifti{datatype: 16, intent: 3002, dims: []int64{1, 1, 1, 1, 2, 3}, samples: make([]byte, 24)}
	return map[string][]byte{
		"photo.png":         testPNGBytes(t, 4, 4),
		"stack.ome.tif":     testOmeTIFFStackBytes(t, 2, 2, 2, 1, []string{"DAPI"}, []uint16{1, 2, 3, 4, 5, 6, 7, 8}),
		"brain.nii":         lensTestSeries(t),
		"brain.nii.gz":      lensTestGzip(t, testNifti1Uint16Bytes(t, 2, 2, 2, []uint16{1, 2, 3, 4, 5, 6, 7, 8})),
		"rest.dtseries.nii": cifti.write(t, 2),
		"cloud.ply":         plyFixtureBytes(plyPointCloudHeader, 15, 4),
		"microscope.czi":    []byte("ZISRAWFILE"),
		"notes.txt":         []byte("three lines\nof\ntext"),
		"packed.ome.zarr":   []byte("a file, not a directory"),
	}
}

func TestViewerSaysWhetherTheLensEngineOpensTheFile(t *testing.T) {
	wants := map[string]string{
		"photo.png":         lensTestDisabled,
		"stack.ome.tif":     lensTestDisabled,
		"brain.nii":         lensTestAsNifti,
		"brain.nii.gz":      lensTestAsNifti,
		"rest.dtseries.nii": lensTestNoFormat,
		"cloud.ply":         lensTestNoFormat,
		"microscope.czi":    lensTestDisabled,
		"packed.ome.zarr":   lensTestNoFormat,
		"bundle":            lensTestAsStore,
	}
	// The image service either describes a file or cannot decode it.
	for _, status := range []int{0, http.StatusOK, http.StatusUnsupportedMediaType, http.StatusInternalServerError} {
		t.Run(fmt.Sprintf("image service %d", status), func(t *testing.T) {
			server := newLensTestServer(t, withLensTestImageService(t, status))
			ids := map[string]string{"bundle": server.uploadBundle("scan.ome.zarr", lensTestStore())}
			for name, content := range lensTestUploads(t) {
				ids[name] = server.upload(name, content)
			}
			for name, want := range wants {
				code, descriptor := server.viewer(ids[name])
				if code != http.StatusOK {
					// A plain file with the name of a store has no viewer without its service.
					if name != "packed.ome.zarr" {
						t.Errorf("viewer of %s = %d %v", name, code, descriptor)
					}
					continue
				}
				checkLensJSON(t, "lens of "+name, lensTestJSON(t, descriptor["lens"]), want)
				if descriptor["file_id"] != ids[name] {
					t.Errorf("file_id of %s = %v", name, descriptor["file_id"])
				}
			}
		})
	}
}

func TestViewerNamesTheFormatThatTheLensEngineReads(t *testing.T) {
	server := newLensTestServer(t,
		withLensTestFormats(lensFormatTIFF, lensFormatPNG, lensFormatJPEG, lensFormatConverted))
	info, copied, _ := lensTestCopy(t)
	cells := server.upload("cells.nd2", []byte("what a microscope wrote"))
	server.copied(cells, "bioio", "uint16", info, copied)
	for format, id := range map[string]string{
		"tiff":      server.upload("stack.ome.tif", lensTestUploads(t)["stack.ome.tif"]),
		"png":       server.upload("photo.png", testPNGBytes(t, 4, 4)),
		"jpeg":      server.upload("photo.JPG", testJPEGBytes(t, 4, 4)),
		"converted": cells,
	} {
		_, descriptor := server.viewer(id)
		checkLensJSON(t, "lens", lensTestJSON(t, descriptor["lens"]), fmt.Sprintf(`{"supported": true, "format": %q}`, format))
	}
}

// withLensTestImageService adds a fake image service that also serves OME-Zarr. Without a
// status there is none.
func withLensTestImageService(t *testing.T, status int) func(*ServerDeps) {
	if status == 0 {
		return func(*ServerDeps) {}
	}
	service := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = w.Write([]byte(`{
			"kind": "image", "axis_sizes": {"T": 1, "C": 1, "Z": 1, "Y": 4, "X": 4}, "metadata": {"reader": "fake"}
		}`))
	}))
	t.Cleanup(service.Close)
	return func(deps *ServerDeps) {
		deps.ImageServiceURL = service.URL
		deps.NgffServiceURL = service.URL
	}
}

func TestViewerFollowsTheSettingsOfTheLensEngine(t *testing.T) {
	for name, test := range map[string]struct {
		enabled             bool
		formats             []string
		volume, bundle, png string
	}{
		"switched off":       {false, []string{"ome-zarr", "nifti"}, lensTestDisabled, lensTestDisabled, lensTestDisabled},
		"both formats":       {true, []string{"ome-zarr", "nifti"}, lensTestAsNifti, lensTestAsStore, lensTestDisabled},
		"without NIfTI":      {true, []string{"ome-zarr"}, lensTestDisabled, lensTestAsStore, lensTestDisabled},
		"without OME-Zarr":   {true, []string{"nifti"}, lensTestAsNifti, lensTestDisabled, lensTestDisabled},
		"in capital letters": {true, []string{"OME-Zarr", "NIFTI"}, lensTestAsNifti, lensTestAsStore, lensTestDisabled},
		"an unknown format":  {true, []string{"dicom"}, lensTestDisabled, lensTestDisabled, lensTestDisabled},
		"without a format":   {true, nil, lensTestDisabled, lensTestDisabled, lensTestDisabled},
	} {
		t.Run(name, func(t *testing.T) {
			server := newLensTestServer(t, func(deps *ServerDeps) {
				deps.LensEngineEnabled = test.enabled
				deps.LensEngineFormats = test.formats
			}, withLensTestImageService(t, http.StatusOK))
			for id, want := range map[string]string{
				server.upload("brain.nii", lensTestSeries(t)):         test.volume,
				server.uploadBundle("scan.ome.zarr", lensTestStore()): test.bundle,
				server.upload("photo.png", testPNGBytes(t, 4, 4)):     test.png,
			} {
				_, descriptor := server.viewer(id)
				checkLensJSON(t, "lens", lensTestJSON(t, descriptor["lens"]), want)

				// The document gives the same reason. The store sends whoever is still there to the document.
				address := lensContent(uploadedResourceRecordForTest(t, server.memory, id).SHA256)
				document := server.get(id, "lens")
				object := server.get(id, "lens/store/"+address+"/zarr.json")
				if want == lensTestAsNifti || want == lensTestAsStore {
					if document.Code != http.StatusOK || object.Code != http.StatusOK {
						t.Errorf("document = %d, object = %d, want 200", document.Code, object.Code)
					}
					continue
				}
				reason := descriptor["lens"].(map[string]any)["reason"]
				if got, want := document.Body.String(), fmt.Sprintf(`{"error":"lens_unsupported","reason":"%s"}`, reason); document.Code != http.StatusUnsupportedMediaType || strings.TrimSpace(got) != want {
					t.Errorf("document = %d %s, want 415 %s", document.Code, got, want)
				}
				if object.Code != http.StatusNotFound || object.Header().Get("X-Ultra-Lens") != "superseded" {
					t.Errorf("object = %d %q, want 404 superseded", object.Code, object.Header().Get("X-Ultra-Lens"))
				}
			}
		})
	}
}

// TestViewerIsTheSameWithoutTheLensEngine compares the answers of two servers that share
// their files, one with the engine and one without.
func TestViewerIsTheSameWithoutTheLensEngine(t *testing.T) {
	for _, status := range []int{0, http.StatusOK, http.StatusUnsupportedMediaType} {
		t.Run(fmt.Sprintf("image service %d", status), func(t *testing.T) {
			service := withLensTestImageService(t, status)
			with := newLensTestServer(t, service)
			without := newLensTestServer(t, service, func(deps *ServerDeps) {
				deps.LensEngineEnabled = false
				deps.Store, deps.UploadRoot = with.memory, with.root
			})
			for name, content := range lensTestUploads(t) {
				id := with.upload(name, content)
				gotStatus, got := without.viewer(id)
				wantStatus, want := with.viewer(id)
				delete(got, "lens")
				delete(want, "lens")
				if gotStatus != wantStatus || !reflect.DeepEqual(got, want) {
					t.Errorf("%s = %d %v, want %d %v", name, gotStatus, got, wantStatus, want)
				}
			}
		})
	}
}

// TestViewerLeadsToTheLensEngineWhereThePreviousViewerFails covers files only the engine
// can show. An error would keep the interface from ever asking it.
func TestViewerLeadsToTheLensEngineWhereThePreviousViewerFails(t *testing.T) {
	bundle := func(server *lensTestServer) string { return server.uploadBundle("scan.ome.zarr", lensTestStore()) }
	line := func(server *lensTestServer) string {
		// The previous viewer needs a second dimension.
		return server.upload("line.nii", lensTestNifti{
			datatype: 2, dims: []int64{4}, samples: []byte{1, 2, 3, 4},
		}.write(t, 1))
	}
	noStoreService := func(deps *ServerDeps) { deps.NgffServiceURL = "" }
	const ofTheServer = "The server could not open this file."
	for name, test := range map[string]struct {
		upload  func(*lensTestServer) string
		service int
		change  func(*ServerDeps)
		lens    string
		without int
		message string // It is shown if the engine refuses the file too.
	}{
		"a store without its service":    {bundle, http.StatusOK, noStoreService, lensTestAsStore, http.StatusServiceUnavailable, ofTheServer},
		"a store with a failing service": {bundle, http.StatusInternalServerError, nil, lensTestAsStore, http.StatusBadGateway, ofTheServer},
		"a volume the previous one rejects": {line, 0, nil, lensTestAsNifti, http.StatusUnsupportedMediaType,
			"This file could not be opened: unsupported NIfTI dimension count 1."},
	} {
		t.Run(name, func(t *testing.T) {
			changes := []func(*ServerDeps){withLensTestImageService(t, test.service)}
			if test.change != nil {
				changes = append(changes, test.change)
			}
			with := newLensTestServer(t, changes...)
			without := newLensTestServer(t, append(changes, func(deps *ServerDeps) {
				deps.LensEngineEnabled = false
				deps.Store, deps.UploadRoot = with.memory, with.root
			})...)
			id := test.upload(with)
			var status int
			var descriptor map[string]any
			log := lensTestLog(func() { status, descriptor = with.viewer(id) })
			// What a service says about its failure is not for the user.
			if isLogged := strings.Contains(log, "the previous viewer failed"); isLogged != (test.message == ofTheServer) {
				t.Errorf("log = %q", log)
			}
			if status != http.StatusOK || descriptor["kind"] != "unsupported" || descriptor["message"] != test.message {
				t.Errorf("viewer = %d %v, want 200, the kind unsupported and %q", status, descriptor, test.message)
			}
			checkLensJSON(t, "lens", lensTestJSON(t, descriptor["lens"]), test.lens)
			with.document(id)
			if status, descriptor := without.viewer(id); status != test.without || descriptor["error"] == nil {
				t.Errorf("viewer without the engine = %d %v, want the error %d as before", status, descriptor, test.without)
			}
		})
	}
}

func TestTheMessageOfTheViewerNamesNoPath(t *testing.T) {
	server := newLensTestServer(t)
	id := server.upload("scan.nii", lensTestNifti{datatype: 2, dims: []int64{2, 2, 2}, samples: lensTestSamples(8)}.write(t, 1))
	if err := cmp.Or(os.Remove(server.stored(id)), os.Mkdir(server.stored(id), 0o755)); err != nil {
		t.Fatal(err)
	}
	if _, descriptor := server.viewer(id); descriptor["message"] != "This file could not be opened: is a directory." {
		t.Errorf("message = %q", descriptor["message"])
	}
}

// The names stand in several places. The ones that are used if nobody sets any have to be the ones that
// the engine knows.
func TestLensOpensAllFormatsUnlessToldOtherwise(t *testing.T) {
	const setting = "ULTRA_CONTROL_LENS_ENGINE_FORMATS"
	t.Setenv(setting, "") // puts the value of the shell back after the test
	if err := os.Unsetenv(setting); err != nil {
		t.Fatal(err)
	}
	if got := config.Load().LensEngineFormats; !slices.Equal(got, lensFormats) {
		t.Errorf("the settings open %q, the engine knows %q", got, lensFormats)
	}
	for list, want := range map[string][]string{
		"ome-zarr,NIFTI,Converted": nil, "tif,png,jpg": {"tif", "jpg"}, "": nil,
	} {
		t.Setenv(setting, list)
		deps := ServerDeps{LensEngineFormats: config.Load().LensEngineFormats}
		if got := deps.unknownLensFormats(); !slices.Equal(got, want) {
			t.Errorf("of %q the unknown ones are %q, want %q", list, got, want)
		}
	}
}

func TestTheLogNamesFormatsThatDoNotExist(t *testing.T) {
	for _, test := range []struct {
		enabled bool
		formats []string
		warns   bool
	}{{true, []string{"nifti", "tif"}, true}, {true, lensFormats, false}, {false, []string{"tif"}, false}} {
		log := lensTestLog(func() {
			newLensTestServer(t, withLensTestFormats(test.formats...), func(deps *ServerDeps) {
				deps.LensEngineEnabled = test.enabled
			})
		})
		if warns := strings.Contains(log, "unknown=[tif]"); warns != test.warns {
			t.Errorf("switched on = %v with %q: %s", test.enabled, test.formats, log)
		}
	}
}

// Names are often wrong. What is in the file decides, also about the settings.
func TestLensOpensAPictureWhateverItsNameSays(t *testing.T) {
	const width, height = 60, 45
	for format, content := range map[string][]byte{
		lensFormatTIFF: lensTestTIFF(newLensTestPage(width, height)),
		lensFormatPNG:  testPNGBytes(t, width, height),
		lensFormatJPEG: testJPEGBytes(t, width, height),
	} {
		with := newLensTestServer(t, withLensTestFormats(format))
		without := newLensTestServer(t, withLensTestFormats(slices.DeleteFunc(
			slices.Clone(lensFormats), func(other string) bool { return other == format })...))
		for _, name := range []string{"scan.tif", "scan.png", "scan.jpg"} {
			id := with.upload(name, content)
			_, descriptor := with.viewer(id)
			checkLensJSON(t, format+" called "+name, lensTestJSON(t, descriptor["lens"]),
				fmt.Sprintf(`{"supported": true, "format": %q}`, format))
			if level, _ := with.finest(id, with.document(id), 1); level.shape[3] != height || level.shape[4] != width {
				t.Errorf("%s called %s has the shape %v", format, name, level.shape)
			}

			id = without.upload(name, content)
			_, descriptor = without.viewer(id)
			checkLensJSON(t, format+" called "+name+", switched off", lensTestJSON(t, descriptor["lens"]), lensTestDisabled)
			if got := without.answer(id, "lens"); got != `415 {"error":"lens_unsupported","reason":"disabled"}` {
				t.Errorf("%s called %s, switched off: %s", format, name, got)
			}
		}
	}
}

func TestLensCallsABrokenPictureDamagedWhateverItsNameSays(t *testing.T) {
	const want = `422 {"error":"lens_unreadable","reason":"damaged"}`
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF, lensFormatPNG, lensFormatJPEG))
	figure, photo := testPNGBytes(t, 60, 45), testJPEGBytes(t, 60, 45)
	for _, content := range []string{
		"II*\x00\xff\xff\xff\xff", "MM\x00*\xff\xff\xff\xff", "II+\x00\x08\x00\x00\x00", "MM\x00+\x00\x08\x00\x00",
		string(figure[:len(figure)-30]), string(photo[:len(photo)/2]),
		string(figure[:7]), // too short to say what it is
	} {
		for _, name := range []string{"scan.tif", "scan.png", "scan.jpg"} {
			if got := server.answer(server.upload(name, []byte(content)), "lens"); got != want {
				t.Errorf("%.8q called %s: %s", content, name, got)
			}
		}
	}
}

// It may be in order, and the previous viewer may open it.
func TestLensDoesNotCallAFileOfAnotherKindDamaged(t *testing.T) {
	info, copied, _ := lensTestCopy(t)
	server := newLensTestServer(t,
		withLensTestFormats(lensFormatTIFF, lensFormatPNG, lensFormatJPEG, lensFormatLSM, lensFormatConverted))
	for _, name := range []string{"scan.tif", "scan.png", "scan.jpg", "scan.lsm"} {
		id := server.upload(name, []byte("GIF89a, or so"))
		_, descriptor := server.viewer(id)
		checkLensJSON(t, name, lensTestJSON(t, descriptor["lens"]), lensTestNoFormat)
		if got := server.answer(id, "lens"); got != `415 {"error":"lens_unsupported","reason":"format"}` {
			t.Errorf("%s: %s", name, got)
		}

		server.copied(id, "libbioimage", "uint16", info, copied)
		_, descriptor = server.viewer(id)
		checkLensJSON(t, name+" with a copy", lensTestJSON(t, descriptor["lens"]),
			`{"supported": true, "format": "converted"}`)
		if notes := server.document(id).Ultra.Notes; !slices.Contains(notes, "file:converted") {
			t.Errorf("%s with a copy: notes = %q", name, notes)
		}
	}
}

func TestLensRecognisesAFileByItsNameOrType(t *testing.T) {
	digest := strings.Repeat("a", 64)
	for _, test := range []struct{ name, kind, want string }{
		{"a.png", "", lensFormatPNG}, {"a", "image/png", lensFormatPNG}, {"A.PNG ", "", lensFormatPNG},
		{"a.jpg", "", lensFormatJPEG}, {"a.jpeg", "", lensFormatJPEG}, {"a", " Image/JPEG", lensFormatJPEG},
		{"a.tif", "", lensFormatTIFF}, {"a.tiff", "", lensFormatTIFF}, {"a", "image/tiff", lensFormatTIFF},
		{"a.nii", "", lensFormatNIfTI}, {"a.dscalar.nii", "", ""}, {"a.gif", "image/gif", ""}, {"png", "", ""},
		{"a.czi", "", lensFormatCZI}, {"A.ND2 ", "application/octet-stream", lensFormatND2}, {"a.lif", "", lensFormatLIF},
		{"a.lsm", "image/tiff", lensFormatLSM}, {"a.lif_15", "", ""}, {"a.oib", "", ""},
		{"a.h5", "", lensFormatHDF5}, {"a.HDF5 ", "application/x-hdf5", lensFormatHDF5}, {"a.Dream3D", "", lensFormatHDF5},
		{"a.hdf", "", lensFormatHDF5}, {"a.he5", "", lensFormatHDF5}, {"a.h5ebsd", "", lensFormatHDF5}, {"a.nxs", "", lensFormatHDF5},
		{"a.h5_2", "", lensFormatHDF5}, {"a.h5_v2.tif", "", lensFormatTIFF}, {"a.h5_v2", "", ""}, {"h5", "application/x-hdf5", ""},
		{"a.h5ad", "", ""}, {"a.loom", "", ""}, {"a.ims", "", lensFormatIMS}, {"A.IMS ", "application/x-hdf5", lensFormatIMS},
	} {
		record := resourceRecord{OriginalName: test.name, ContentType: test.kind, SHA256: digest}
		if got := lensFormatOf(record, "/data/"+digest); got != test.want {
			t.Errorf("%q, %q = %q, want %q", test.name, test.kind, got, test.want)
		}
	}
	// Without a digest nothing could name what the samples are of.
	if got := lensFormatOf(resourceRecord{OriginalName: "a.png"}, "/data/a"); got != "" {
		t.Errorf("without a digest = %q", got)
	}
}
