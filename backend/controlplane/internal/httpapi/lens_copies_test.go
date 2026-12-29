package httpapi

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/openapi"
)

// lensTestCopies is a server that would make copies. It knows why it asked for some, and of which files it
// asked the image service.
type lensTestCopies struct {
	*lensTestServer
	queue *recordingDataAgentJobPublisher
	asked []string
	// refuses means that the image service cannot decode anything, and ofCopies is what it answers if it is
	// asked about a copy. That is all right if it is 0.
	refuses  bool
	ofCopies int
}

func newLensTestCopies(t *testing.T, changes ...func(*ServerDeps)) *lensTestCopies {
	t.Helper()
	copies := &lensTestCopies{queue: &recordingDataAgentJobPublisher{}}
	ofSource, _, _ := lensTestCopy(t)
	delete(ofSource, "tile_scheme") // It has no tiles.
	ofCopy, _, _ := lensTestCopy(t)
	ofCopy["dtype"] = "uint16"
	service := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		name := filepath.Base(r.URL.Query().Get("path"))
		copies.asked = append(copies.asked, name)
		w.Header().Set("Content-Type", "application/json")
		switch {
		case strings.Contains(name, "__pyramid") && copies.ofCopies != 0:
			w.WriteHeader(copies.ofCopies)
		case strings.Contains(name, "__pyramid"):
			_ = json.NewEncoder(w).Encode(ofCopy)
		case copies.refuses:
			w.WriteHeader(http.StatusUnsupportedMediaType)
		default:
			_ = json.NewEncoder(w).Encode(ofSource)
		}
	}))
	t.Cleanup(service.Close)
	copies.lensTestServer = newLensTestServer(t, append([]func(*ServerDeps){
		withLensTestFormats(lensFormats...),
		func(deps *ServerDeps) {
			deps.ImageServiceURL, deps.NgffServiceURL, deps.DataAgentJobs = service.URL, service.URL, copies.queue
			deps.LensEngineReplacesCopies = true
		},
	}, changes...)...)
	return copies
}

func withLensTestCopies(deps *ServerDeps) { deps.LensEngineReplacesCopies = false }

// triggers says why copies were asked for since the last time.
func (copies *lensTestCopies) triggers() string {
	var triggers []string
	for _, job := range copies.queue.jobs {
		triggers = append(triggers, job.Metadata["trigger"].(string))
	}
	copies.queue.jobs = nil
	return strings.Join(triggers, " ")
}

// lensTestViewer is what a test wants to know of an answer to /viewer.
type lensTestViewer struct {
	Kind      string
	Decodable *bool
	Preparing string
	Message   string
	Sizes     map[string]int64 `json:"axis_sizes"`
	Lens      lensSupport
	// trigger says why a copy was asked for, and isServed whether the image service was asked something.
	trigger  string
	isServed bool
}

// view asks for the viewer of a file more than two minutes after it was asked for the last time.
func (copies *lensTestCopies) view(id, wish string) (viewer lensTestViewer) {
	copies.t.Helper()
	pyramidDerivationThrottle.mu.Lock()
	delete(pyramidDerivationThrottle.last, id)
	pyramidDerivationThrottle.mu.Unlock()
	copies.asked, copies.queue.jobs = nil, nil
	answer := copies.get(id, "viewer"+wish)
	if err := json.Unmarshal(answer.Body.Bytes(), &viewer); err != nil || answer.Code != http.StatusOK {
		copies.t.Fatalf("viewer%s = %d %s", wish, answer.Code, answer.Body)
	}
	viewer.trigger, viewer.isServed = copies.triggers(), len(copies.asked) > 0
	return viewer
}

// canPrevious reports whether the previous viewer is said to show the file, or to do so if somebody asks for
// that.
func (viewer lensTestViewer) canPrevious() bool {
	return viewer.Kind != "unsupported" && (viewer.Decodable == nil || *viewer.Decodable)
}

const (
	lensTestOptional = "?copy=" + lensCopyOptional
	lensTestAwaited  = "?copy=" + lensCopyAwaited
)

func TestNoCopyIsMadeOfAFileThatTheEngineOpens(t *testing.T) {
	lsm, err := os.ReadFile("../tiff/testdata/lsm.tif")
	if err != nil {
		t.Fatal(err)
	}
	// What follows the end of a PNG is no part of it. Small ones have no copy anyway.
	photo := append(testPNGBytes(t, 40, 30), make([]byte, pyramidPlainImageMinBytes)...)
	copies, before := newLensTestCopies(t), newLensTestCopies(t, withLensTestCopies)
	for name, test := range map[string]struct {
		content []byte
		// canPrevious and canWithoutCopy say whether there is a way to the previous viewer, also if nobody
		// makes copies.
		canPrevious, canWithoutCopy bool
	}{
		"flat.tif":      {lensTestTIFF(newLensTestPage(40, 30)), true, true},
		"scan.lsm":      {lsm, true, true},
		"photo.png":     {photo, true, true},
		"tiles.czi":     {lensTestMicroscope(t, "tiles.czi"), true, false},
		"positions.nd2": {lensTestMicroscope(t, "positions.nd2"), true, false},
		"pictures.lif":  {lensTestMicroscope(t, "pictures.lif"), true, false},
		"brain.ims":     {lensTestHDF5(t, "imaris"), true, true},
	} {
		before.upload(name, test.content)
		if trigger := before.triggers(); trigger != "upload" {
			t.Errorf("%s: with the setting off a copy was asked for by %q, want the upload", name, trigger)
		}
		id := copies.upload(name, test.content)
		if trigger := copies.triggers(); trigger != "" {
			t.Errorf("%s: a copy was asked for by the %s", name, trigger)
		}
		viewer := copies.view(id, lensTestOptional)
		if !viewer.Lens.Supported || !viewer.Lens.Only || viewer.Lens.Format == "" || viewer.trigger != "" {
			t.Errorf("%s: %+v", name, viewer)
		}
		if viewer.isServed {
			t.Errorf("%s: the image service was asked, which can take half a minute", name)
		}
		if viewer.canPrevious() != test.canPrevious {
			t.Errorf("%s: there is a way to the previous viewer: %t", name, viewer.canPrevious())
		}
		writeFailureMarker(t, copies.root, uploadedResourceRecordForTest(t, copies.memory, id), time.Now())
		if viewer := copies.view(id, lensTestOptional); !viewer.Lens.Only || viewer.canPrevious() != test.canWithoutCopy {
			t.Errorf("%s, of which no copy can be made: %+v", name, viewer)
		}
		_, levels := copies.levels(copies.document(id))
		for i, axis := range []string{"C", "T", "Z", "Y", "X"} {
			at := [5]int{1, 0, 2, 3, 4}[i]
			if viewer.Sizes[axis] != levels[0].shape[at] {
				t.Errorf("%s: %d samples along %s, want %d", name, viewer.Sizes[axis], axis, levels[0].shape[at])
			}
		}
	}
}

func TestACopyIsMadeOfAFileThatNeedsOne(t *testing.T) {
	trailing := make([]byte, pyramidPlainImageMinBytes)
	const width = 16384
	const rows = lensPartsBytes/2/width + 1 // more than two of them would fit into memory
	for name, test := range map[string]struct {
		file    string
		content []byte
		change  func(*ServerDeps)
	}{
		"a format that nobody reads": {"cells.oib", []byte("what a microscope wrote"), nil},
		"a file that is cut off":     {"cells.nd2", lensTestMicroscope(t, "positions.nd2")[:200], nil},
		"another format than named":  {"cells.tif", []byte("no TIFF at all"), nil},
		"a format that is off":       {"cells.nd2", lensTestMicroscope(t, "positions.nd2"), withLensTestFormats(lensFormatTIFF, lensFormatConverted)},
		"a photo for the wall":       {"wall.png", append(lensTestPoster(t, width, rows), trailing...), nil},
		"a photo that is no photo":   {"photo.png", append([]byte("no PNG"), trailing...), nil},
		"the engine is off": {"flat.tif", lensTestTIFF(newLensTestPage(40, 30)), func(deps *ServerDeps) {
			deps.LensEngineEnabled = false
		}},
	} {
		copies := newLensTestCopies(t)
		if test.change != nil {
			copies = newLensTestCopies(t, test.change)
		}
		id := copies.upload(test.file, test.content)
		if trigger := copies.triggers(); trigger != "upload" {
			t.Errorf("%s: a copy was asked for by %q, want the upload", name, trigger)
		}
		if viewer := copies.view(id, lensTestOptional); viewer.Lens.Only || viewer.trigger == "" {
			t.Errorf("%s: %+v, want a copy and an answer for the previous viewer", name, viewer)
		}
	}
}

func TestThePreviousViewerGetsTheCopyThatItNeeds(t *testing.T) {
	copies := newLensTestCopies(t)
	flat := copies.upload("flat.tif", lensTestTIFF(newLensTestPage(40, 30)))
	cells := copies.upload("positions.nd2", lensTestMicroscope(t, "positions.nd2"))

	// It shows this one also as long as the copy is made, only slower.
	viewer := copies.view(flat, "")
	if !viewer.canPrevious() || viewer.Preparing != "" || viewer.trigger != "view" || viewer.Lens.Only || !viewer.Lens.Supported {
		t.Errorf("a TIFF: %+v", viewer)
	}
	viewer = copies.view(cells, "")
	if viewer.canPrevious() || viewer.Preparing != copyForPrevious || viewer.trigger != "prefer-bioio" ||
		viewer.Lens.Only || !viewer.Lens.Supported {
		t.Errorf("a file of a microscope: %+v", viewer)
	}
	if !strings.HasPrefix(viewer.Message, "A copy of this file is being made") {
		t.Errorf("the message is %q", viewer.Message)
	}
	// Whoever waits asks again and again. No second conversion begins behind the first one.
	viewer = copies.view(cells, lensTestAwaited)
	if viewer.canPrevious() || viewer.Preparing != copyForPrevious || viewer.trigger != "" {
		t.Errorf("while the copy is made: %+v", viewer)
	}
	if viewer := copies.view(flat, lensTestAwaited); !viewer.canPrevious() || viewer.trigger != "" {
		t.Errorf("a TIFF while the copy is made: %+v", viewer)
	}

	info, tiff, _ := lensTestCopy(t)
	copies.copied(cells, "bioio", "uint16", info, tiff)
	// A service that is away for a moment says nothing about the copy. One that cannot read it does.
	for status, preparing := range map[int]string{
		http.StatusServiceUnavailable: copyForPrevious, http.StatusInternalServerError: copyForPrevious,
		http.StatusUnsupportedMediaType: "", http.StatusUnprocessableEntity: "",
	} {
		copies.ofCopies = status
		for wish, trigger := range map[string]string{"": "prefer-bioio", lensTestAwaited: ""} {
			viewer = copies.view(cells, wish)
			if viewer.canPrevious() || viewer.Preparing != preparing || viewer.trigger != trigger {
				t.Errorf("the service answers %d about the copy, asked with %q: %+v", status, wish, viewer)
			}
		}
	}
	copies.ofCopies = 0
	for _, wish := range []string{"", lensTestAwaited} {
		viewer = copies.view(cells, wish)
		if !viewer.canPrevious() || viewer.Preparing != "" || viewer.trigger != "" || viewer.Sizes["Z"] != 3 {
			t.Errorf("with its copy, asked with %q: %+v", wish, viewer)
		}
	}
	// The engine still shows the file itself, and the way to the previous viewer is open.
	viewer = copies.view(cells, lensTestOptional)
	if !viewer.canPrevious() || !viewer.Lens.Only || viewer.Lens.Format != lensFormatND2 {
		t.Errorf("with its copy, for the engine: %+v", viewer)
	}
}

func TestNobodyWaitsForACopyThatWillNotCome(t *testing.T) {
	cells := lensTestMicroscope(t, "positions.nd2")
	for name, server := range map[string]*lensTestCopies{
		"nobody makes copies": newLensTestCopies(t, func(deps *ServerDeps) { deps.DataAgentJobs = nil }),
		"it has failed":       newLensTestCopies(t),
	} {
		id := server.upload("cells.nd2", cells)
		if name == "it has failed" {
			writeFailureMarker(t, server.root, uploadedResourceRecordForTest(t, server.memory, id), time.Now())
		}
		for _, wish := range []string{"", lensTestAwaited} {
			viewer := server.view(id, wish)
			if viewer.Preparing != "" || viewer.canPrevious() || viewer.trigger != "" ||
				!strings.HasPrefix(viewer.Message, "ND2 files can't be previewed") {
				t.Errorf("%s, asked with %q: %+v", name, wish, viewer)
			}
		}
	}
	server := newLensTestCopies(t)
	id := server.upload("cells.nd2", cells)
	server.queue.err = http.ErrServerClosed
	if viewer := server.view(id, ""); viewer.Preparing != "" {
		t.Errorf("the job could not be sent: %+v", viewer)
	}
	// In the next two minutes nobody tries again.
	for _, wish := range []string{"", lensTestAwaited} {
		var viewer lensTestViewer
		if err := json.Unmarshal(server.get(id, "viewer"+wish).Body.Bytes(), &viewer); err != nil || viewer.Preparing != "" {
			t.Errorf("after a job that could not be sent, asked with %q: %+v %v", wish, viewer, err)
		}
	}
	server.queue.err = nil
	if viewer := server.view(id, ""); viewer.Preparing != copyForPrevious {
		t.Errorf("after the next job was sent: %+v", viewer)
	}
}

// The image service cannot decode every file that has a copy. Then only the engine shows the copy.
func TestTheEngineWaitsForTheCopyOfAFileThatNobodyReads(t *testing.T) {
	info, tiff, _ := lensTestCopy(t)
	for name, test := range map[string]struct {
		change    func(*ServerDeps)
		preparing string
	}{
		"copies are shown":  {func(*ServerDeps) {}, copyForLens},
		"they are not":      {withLensTestFormats(lensFormatTIFF), ""},
		"the engine is off": {func(deps *ServerDeps) { deps.LensEngineEnabled = false }, ""},
	} {
		copies := newLensTestCopies(t, test.change)
		copies.refuses = true
		id := copies.upload("cells.oib", []byte("what a microscope wrote"))
		for wish, trigger := range map[string]string{lensTestOptional: "transcode", lensTestAwaited: ""} {
			viewer := copies.view(id, wish)
			if viewer.canPrevious() || viewer.Preparing != test.preparing || viewer.trigger != trigger || viewer.Lens.Supported {
				t.Errorf("%s, asked with %q: %+v", name, wish, viewer)
			}
		}
		copies.copied(id, "imgcnv", "uint16", info, tiff)
		for wish, trigger := range map[string]string{lensTestOptional: "transcode", lensTestAwaited: ""} {
			viewer := copies.view(id, wish)
			if viewer.canPrevious() || viewer.Preparing != "" || viewer.Lens.Supported != (test.preparing != "") || viewer.Lens.Only {
				t.Errorf("%s, with the copy, asked with %q: %+v", name, wish, viewer)
			}
			if test.preparing != "" {
				trigger = "" // The engine shows the copy that is there.
			}
			if viewer.trigger != trigger {
				t.Errorf("%s, with the copy, asked with %q: another one was asked for by %q, want %q", name, wish, viewer.trigger, trigger)
			}
		}
	}
}

func TestNoCopyIsMadeThatNobodyWouldSee(t *testing.T) {
	imaris := lensTestHDF5(t, "imaris")
	for want, change := range map[string]func(*ServerDeps){"": func(*ServerDeps) {}, "transcode": withLensTestCopies} {
		copies := newLensTestCopies(t, change)
		copies.refuses = true
		id := copies.upload("brain.ims", imaris)
		viewer := copies.view(id, "")
		if viewer.canPrevious() || !viewer.Lens.Supported || viewer.trigger != want || (viewer.Preparing != "") != (want != "") {
			t.Errorf("%+v, want a copy because of %q", viewer, want)
		}
	}
}

// Only the image service knows whether it can decode a file of Imaris, and it is not asked before somebody wants
// to see one in the previous viewer.
func TestThePreviousViewerLearnsWhetherItCanShowImaris(t *testing.T) {
	copies := newLensTestCopies(t)
	id := copies.upload("brain.ims", lensTestHDF5(t, "imaris"))
	for _, refuses := range []bool{false, true} {
		copies.refuses = refuses
		if viewer := copies.view(id, lensTestOptional); !viewer.canPrevious() || !viewer.Lens.Only || viewer.isServed {
			t.Errorf("for the engine: %+v", viewer)
		}
		if refuses {
			copies = newLensTestCopies(t) // Another one, because the server keeps what the service has said.
			copies.refuses = true
			id = copies.upload("brain.ims", lensTestHDF5(t, "imaris"))
		}
		viewer := copies.view(id, "")
		if viewer.canPrevious() == refuses || !viewer.isServed || !viewer.Lens.Supported || viewer.Lens.Only || viewer.Preparing != "" {
			t.Errorf("for the previous viewer, which can show it: %t: %+v", !refuses, viewer)
		}
	}
}

func TestWithoutTheSettingAllAnswersAreForBothViewers(t *testing.T) {
	copies := newLensTestCopies(t, withLensTestCopies)
	for name, content := range map[string][]byte{
		"flat.tif": lensTestTIFF(newLensTestPage(40, 30)), "positions.nd2": lensTestMicroscope(t, "positions.nd2"),
	} {
		id := copies.upload(name, content)
		usual, optional := copies.view(id, ""), copies.view(id, lensTestOptional)
		if got, want := lensTestJSON(t, optional), lensTestJSON(t, usual); got != want || optional.trigger != usual.trigger {
			t.Errorf("%s: %s, want %s", name, got, want)
		}
	}
}

// Other files have an answer of their own, whatever the setting.
func TestOnlyFilesThatWouldHaveACopyGetTheShortAnswer(t *testing.T) {
	var deps ServerDeps
	copies := newLensTestCopies(t, func(theirs *ServerDeps) { deps = *theirs })
	for name, content := range lensTestUploads(t) {
		id := copies.upload(name, content)
		viewer := copies.view(id, lensTestOptional)
		if want := name == "stack.ome.tif"; viewer.Lens.Only != want {
			t.Errorf("%s: %+v", name, viewer)
		}
	}
	id := copies.upload("cells.h5", append(lensTestHDF5(t, "cells"), make([]byte, pyramidPlainImageMinBytes)...))
	if viewer := copies.view(id, lensTestOptional); viewer.Lens.Only || !viewer.Lens.Supported {
		t.Errorf("an HDF5 file has more in it than pictures: %+v", viewer)
	}
	record := uploadedResourceRecordForTest(t, copies.memory, id)
	record.ContentType = "image/x-hdf5" // Whoever sends a file can call it that.
	if _, _, ok := deps.lensAlone(t.Context(), record, uploadedSourcePathForTest(t, copies.root, id)); ok {
		t.Error("an HDF5 file that is said to be an image has more in it than pictures as well")
	}
}

func TestTheShortAnswerIsAsItIsDescribed(t *testing.T) {
	copies := newLensTestCopies(t)
	for name, content := range map[string][]byte{
		"flat.tif": lensTestTIFF(newLensTestPage(40, 30)), "positions.nd2": lensTestMicroscope(t, "positions.nd2"),
	} {
		var fields map[string]json.RawMessage
		answer := copies.get(copies.upload(name, content), "viewer"+lensTestOptional)
		if err := json.Unmarshal(answer.Body.Bytes(), &fields); err != nil {
			t.Fatal(err)
		}
		checkLensContract(t, name, fields["lens"], &openapi.LensSupport{})
		// The previous viewer's part of the interface reads these without asking whether they are there.
		for _, field := range []string{"kind", "file_id", "original_name", "axis_sizes", "service_urls", "dims_order"} {
			if fields[field] == nil {
				t.Errorf("%s: there is no %s in %s", name, field, answer.Body)
			}
		}
		if slices.Contains([]string{"image", "unsupported"}, strings.Trim(string(fields["kind"]), `"`)) == false {
			t.Errorf("%s: kind %s", name, fields["kind"])
		}
	}
}
