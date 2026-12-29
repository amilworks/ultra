package httpapi

import (
	"bytes"
	"encoding/json"
	"net/http"
	"os"
	"regexp"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/openapi"
)

// checkLensContract reads an answer into the type that was generated from api/openapi.yaml, and expects
// that nothing is unknown there and nothing gets lost.
func checkLensContract(t *testing.T, what string, answer []byte, into any) {
	t.Helper()
	decoder := json.NewDecoder(bytes.NewReader(answer))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(into); err != nil {
		t.Errorf("%s: %v in %s", what, err, answer)
		return
	}
	checkLensJSON(t, what, lensTestJSON(t, into), string(answer))
}

// The reader's tests (engine/crates/lens-data/src/document.rs) read the first example too, so neither side
// can give a fact another name.
func TestLensExamplesOfTheContractAreAsTheyAreDescribed(t *testing.T) {
	contract, err := os.ReadFile("../../../../engine/docs/wire.md")
	if err != nil {
		t.Fatal(err)
	}
	for after, into := range map[string]any{"## 1. ": &openapi.LensDocument{}, "**Plates.**": &openapi.LensFacts{}} {
		checkLensContract(t, "the example after "+after+" in wire.md", []byte(lensTestExample(string(contract), after)), into)
	}
}

// lensTestExample is the first example after a text in wire.md, without its comments.
func lensTestExample(contract, after string) string {
	_, contract, _ = strings.Cut(contract, after)
	_, example, _ := strings.Cut(contract, "```jsonc\n")
	example, _, _ = strings.Cut(example, "```")
	return regexp.MustCompile(`(?m)^\s*//.*$`).ReplaceAllString(example, "")
}

func TestLensAnswersAsItIsDescribed(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormats...))
	info, copied, _ := lensTestCopy(t)
	cells := server.upload("cells.nd2", []byte("what a microscope wrote"))
	server.copied(cells, "bioio", "uint16", info, copied)
	displayed := newLensTestPage(40, 30)
	displayed.texts = map[int]string{270: "ImageJ=1.54f\nmin=20.0\nmax=180.0\ncf=0\nc0=-10.0\nc1=0.5\nvunit=mV\n", 42113: "7"}
	volume := server.upload("scan.nii", lensTestSeries(t))
	lsm, err := os.ReadFile("../tiff/testdata/lsm.tif")
	if err != nil {
		t.Fatal(err)
	}
	for name, id := range map[string]string{
		"a volume":         volume,
		"a stack":          server.upload("stack.ome.tif", lensTestUploads(t)["stack.ome.tif"]),
		"a TIFF of ImageJ": server.upload("cells.tif", lensTestTIFF(displayed)),
		"two pictures":     server.upload("slide.tif", lensTestTIFF(newLensTestPage(40, 30), newLensTestPage(20, 25))),
		"a figure":         server.upload("figure.png", testPNGBytes(t, 40, 30)),
		"a video":          server.upload("film.mov", lensTestVideo(t, "turned.mov")),
		"an uneven video":  server.upload("film.mp4", lensTestVideo(t, "uneven.mp4")),
		"stills":           server.upload("film.avi", lensTestVideo(t, "jpeg.avi")),
		"a copy":           cells,
		"tiles":            server.upload("tiles.czi", lensTestMicroscope(t, "tiles.czi")),
		"a stack of Zeiss": server.upload("stack.lsm", lsm),
		"positions":        server.upload("positions.nd2", lensTestMicroscope(t, "positions.nd2")),
		"a folder":         server.upload("pictures.lif", lensTestMicroscope(t, "pictures.lif")),
		"arrays":           server.upload("arrays.h5", lensTestHDF5(t, "arrays")),
		"a store":          server.uploadBundle("scan.ome.zarr", lensTestStore()),
		"a plate":          server.uploadBundle("plate.ome.zarr", lensTestPlate("0.5")),
	} {
		answer := server.get(id, "lens")
		if answer.Code != http.StatusOK {
			t.Fatalf("%s = %d %s", name, answer.Code, answer.Body)
		}
		checkLensContract(t, name, answer.Body.Bytes(), &openapi.LensDocument{})
		_, descriptor := server.viewer(id)
		checkLensContract(t, "the viewer of "+name, []byte(lensTestJSON(t, descriptor["lens"])), &openapi.LensSupport{})
	}
	object := server.document(volume).Store + "0/c/0/0/0/0/0"
	for name, test := range map[string]struct {
		id, path string
		headers  []string
		status   int
		into     any
	}{
		"a file that is not shown": {server.upload("notes.txt", []byte("text")), "lens", nil, 415, &openapi.LensRefusal{}},
		"a broken file":            {server.upload("cut.nii", []byte("no header")), "lens", nil, 422, &openapi.LensRefusal{}},
		"an unknown meaning":       {volume, "lens?semantics=mask", nil, 400, &openapi.V2APIErrorResponse{}},
		"no such picture":          {volume, "lens?image=1", nil, 404, &openapi.V2APIErrorResponse{}},
		"no such object":           {volume, object + "0", nil, 404, &openapi.V2APIErrorResponse{}},
		"no such range":            {volume, object, []string{"Range: bytes=9999999-9999999"}, 416, &openapi.V2APIErrorResponse{}},
	} {
		answer := server.get(test.id, test.path, test.headers...)
		if answer.Code != test.status {
			t.Errorf("%s = %d %s, want %d", name, answer.Code, answer.Body, test.status)
		}
		// By this the reader tells it from a server that does not know such addresses.
		if kind := answer.Header().Get("Content-Type"); kind != "application/json" {
			t.Errorf("%s is %q, want JSON", name, kind)
		}
		checkLensContract(t, name, answer.Body.Bytes(), test.into)
	}
}
