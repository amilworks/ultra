package httpapi

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// What somebody sees who looks at the list of files.

// listed is what the list says of an upload.
func (server *lensTestServer) listed(id string) resourceRecord {
	server.t.Helper()
	answer := server.send(httptest.NewRequest(http.MethodGet, "/v2/resources/"+id, nil), lensTestUser, lensTestOrg)
	var body resourceResponse
	if err := json.Unmarshal(answer.Body.Bytes(), &body); err != nil || answer.Code != http.StatusOK {
		server.t.Fatalf("the list has %d %s", answer.Code, answer.Body)
	}
	return body.Resource
}

func (server *lensTestServer) askThumbnail(id, query string) *httptest.ResponseRecorder {
	request := httptest.NewRequest(http.MethodGet, "/v2/resources/"+id+"/thumbnail"+query, nil)
	return server.send(request, lensTestUser, lensTestOrg)
}

// thumbnail is the small picture at the address in the list. The page may have put another side there.
func (server *lensTestServer) thumbnail(id string, side ...lensConvention) image.Image {
	server.t.Helper()
	address := server.listed(id).ThumbnailURL
	if address == "" {
		server.t.Fatal("the list says that there is no small picture")
	}
	for _, side := range side {
		address = strings.Replace(address, "side=neurological", "side="+string(side), 1)
	}
	answer := server.send(httptest.NewRequest(http.MethodGet, address, nil), lensTestUser, lensTestOrg)
	picture, err := png.Decode(answer.Body)
	if answer.Code != http.StatusOK || err != nil {
		server.t.Fatalf("the small picture at %q = %d %v", address, answer.Code, err)
	}
	return picture
}

// checkNoThumbnail makes sure that the list and the route agree that there is none.
func (server *lensTestServer) checkNoThumbnail(what, id string) {
	server.t.Helper()
	listed, answer := server.listed(id), server.askThumbnail(id, "")
	if listed.HasThumbnail || listed.ThumbnailURL != "" || answer.Code != http.StatusUnsupportedMediaType {
		server.t.Errorf("%s: %v %q, and the route has %d", what, listed.HasThumbnail, listed.ThumbnailURL, answer.Code)
	}
}

func lensTestGrey(picture image.Image, x, y int) uint8 {
	return color.GrayModel.Convert(picture.At(x, y)).(color.Gray).Y
}

// lensTestGreys has the size of a picture and all its pixels, row by row.
func lensTestGreys(picture image.Image) string {
	size, greys := picture.Bounds().Size(), []uint8{}
	for y := range size.Y {
		for x := range size.X {
			greys = append(greys, lensTestGrey(picture, x, y))
		}
	}
	return fmt.Sprintf("%dx%d: %d", size.X, size.Y, greys)
}

// lensTestRight is the matrix of a volume whose axes run to the right, to the front and to the head.
func lensTestRight(x, y, z float64) [12]float64 { return [12]float64{0: x, 5: y, 10: z} }

// lensTestRow is a file with a single row of samples of a patient.
func lensTestRow[Number any](t *testing.T, datatype int, row ...Number) lensTestNifti {
	t.Helper()
	var samples bytes.Buffer
	if err := binary.Write(&samples, binary.LittleEndian, row); err != nil {
		t.Fatal(err)
	}
	return lensTestNifti{
		dims: []int64{int64(len(row)), 1, 1}, datatype: datatype, samples: samples.Bytes(),
		sform: 1, srow: lensTestRight(1, 1, 1),
	}
}

func withoutLensEngine(deps *ServerDeps) { deps.LensEngineEnabled = false }

func TestEveryNumberTypeOfNiftiHasASmallPicture(t *testing.T) {
	server := newLensTestServer(t)
	for datatype, sample := range map[int]func(value int) any{
		2:    func(value int) any { return uint8(value) },
		4:    func(value int) any { return int16(value) },
		8:    func(value int) any { return int32(value) },
		16:   func(value int) any { return float32(value) },
		64:   func(value int) any { return float64(value) },
		256:  func(value int) any { return int8(value) },
		512:  func(value int) any { return uint16(value) },
		768:  func(value int) any { return uint32(value) },
		1024: func(value int) any { return int64(value) },
		1280: func(value int) any { return uint64(value) },
	} {
		for _, order := range []binary.ByteOrder{binary.LittleEndian, binary.BigEndian} {
			var ramp bytes.Buffer
			for value := range 6 {
				if err := binary.Write(&ramp, order, sample(value)); err != nil {
					t.Fatal(err)
				}
			}
			file := lensTestNifti{order: order, dims: []int64{3, 2, 1}, datatype: datatype, samples: ramp.Bytes()}
			for version := 1; version <= 2; version++ {
				plain := file.write(t, version)
				for name, content := range map[string][]byte{"scan.nii": plain, "scan.nii.gz": lensTestGzip(t, plain)} {
					got, want := lensTestGreys(server.thumbnail(server.upload(name, content))), "3x2: [0 51 102 153 204 255]"
					if got != want {
						t.Errorf("type %d, %v, version %d, %s: %s, want %s", datatype, order, version, name, got, want)
					}
				}
			}
		}
	}
}

func TestASmallPictureHasTheProportionsOfTheBody(t *testing.T) {
	for what, server := range map[string]*lensTestServer{
		"on": newLensTestServer(t), "off": newLensTestServer(t, withoutLensEngine),
	} {
		for _, test := range []struct {
			size  [2]int64
			steps [2]float64
			want  image.Point
		}{
			{[2]int64{40, 10}, [2]float64{1, 4}, image.Pt(40, 40)},
			{[2]int64{10, 40}, [2]float64{4, 1}, image.Pt(40, 40)},
			{[2]int64{256, 30}, [2]float64{1, 5}, image.Pt(256, 150)},
			{[2]int64{2000, 1000}, [2]float64{1, 1}, image.Pt(512, 256)},
			{[2]int64{40, 10}, [2]float64{1, 400}, image.Pt(5, 512)},
			{[2]int64{600, 1}, [2]float64{1, 1}, image.Pt(512, 1)},
			{[2]int64{3, 2}, [2]float64{0.1, 0.1}, image.Pt(3, 2)}, // A sample is not made larger.
		} {
			id := server.upload("scan.nii", lensTestNifti{
				dims: []int64{test.size[0], test.size[1], 1}, datatype: 2,
				pixdim:  [8]float64{1, test.steps[0], test.steps[1], 1},
				samples: lensTestSamples(int(test.size[0] * test.size[1])),
			}.write(t, 1))
			if got := server.thumbnail(id).Bounds().Size(); got != test.want {
				t.Errorf("the engine is %s, %v samples of %v: %v, want %v", what, test.size, test.steps, got, test.want)
			}
		}
	}
}

func TestAThinLineSurvivesInASmallPicture(t *testing.T) {
	server := newLensTestServer(t)
	// draw shows the second of three slices, and the others are white.
	draw := func(width int, lines ...int) image.Image {
		row := make([]byte, width)
		for _, line := range lines {
			row[line] = 255
		}
		white := bytes.Repeat([]byte{255}, 8*width)
		return server.thumbnail(server.upload("scan.nii", lensTestNifti{
			dims: []int64{int64(width), 8, 3}, datatype: 2, calMin: 0, calMax: 255,
			samples: slices.Concat(white, bytes.Repeat(row, 8), white),
		}.write(t, 1)))
	}
	// Four samples become a pixel. Each line is at another place in its pixel.
	lines := []int{100, 205, 310, 415}
	picture := draw(2048, append(lines, 1000, 1001, 1002, 1003)...)
	if got := picture.Bounds().Size(); got != image.Pt(512, 2) {
		t.Fatalf("%v pixels", got)
	}
	for x := range 512 {
		want := uint8(0)
		switch {
		case slices.ContainsFunc(lines, func(line int) bool { return line/4 == x }):
			want = 64
		case x == 250:
			want = 255
		}
		if got := lensTestGrey(picture, x, 1); got != want {
			t.Errorf("pixel %d = %d, want %d", x, got, want)
		}
	}
	// Here almost two samples become a pixel, so a line has 131 levels in all, on up to four pixels.
	lines = []int{100, 201, 302, 403, 504, 605, 706, 807}
	picture = draw(1000, lines...)
	for _, line := range lines {
		light, at := 0, line*512/1000
		for x := at - 5; x <= at+5; x++ {
			light += int(lensTestGrey(picture, x, 1))
		}
		if light < 115 || light > 145 {
			t.Errorf("the line at %d has %d levels", line, light)
		}
	}
}

// lensTestCounted is a volume of a patient in which every sample has a number of its own, which is also how
// bright it is.
func lensTestCounted(size [3]int64, affine [12]float64) lensTestNifti {
	file := lensTestNifti{dims: size[:], datatype: 2, sform: 1, srow: affine, calMin: 0, calMax: 255}
	for i := range size[0] * size[1] * size[2] {
		file.samples = append(file.samples, byte(1+i))
	}
	return file
}

// lensTestStoredSlice is a slice of lensTestCounted as it is stored.
func lensTestStoredSlice(size [3]int64, across int, at int64) string {
	right, down := [3]int{1, 0, 0}[across], [3]int{2, 2, 1}[across]
	greys := []uint8{}
	for j := range size[down] {
		for i := range size[right] {
			var place [3]int64
			place[across], place[right], place[down] = at, i, j
			greys = append(greys, uint8(1+place[0]+size[0]*(place[1]+size[1]*place[2])))
		}
	}
	return fmt.Sprintf("%dx%d: %d", size[right], size[down], greys)
}

func TestASmallPictureShowsTheSliceTheViewerOpensWith(t *testing.T) {
	engine, previous := newLensTestServer(t), newLensTestServer(t, withoutLensEngine)
	size := [3]int64{5, 6, 7}
	directions := map[string][12]float64{}
	for name, affine := range lensTestDirections {
		directions[name] = affine
	}
	for what, test := range map[string]struct {
		size   [3]int64
		affine [12]float64
		across int
	}{
		"slices across x":  {size, lensTestRight(5, 1, 1), 0},
		"slices across y":  {size, lensTestRight(1, 5, 1), 1},
		"slices across z":  {size, lensTestRight(1, 1, 5), 2},
		"axial across x":   {size, directions["SRA"], 0},
		"axial across y":   {size, directions["ASR"], 1},
		"axial across z":   {size, directions["RAS"], 2},
		"a single slice":   {[3]int64{1, 6, 7}, lensTestRight(1, 1, 1), 0},
		"a single picture": {[3]int64{5, 6, 1}, directions["ASR"], 2},
	} {
		content := lensTestCounted(test.size, test.affine).write(t, 1)
		want := lensTestStoredSlice(test.size, test.across, test.size[test.across]/2)
		for name, content := range map[string][]byte{"scan.nii": content, "scan.nii.gz": lensTestGzip(t, content)} {
			if got := lensTestGreys(engine.thumbnail(engine.upload(name, content), lensAsStored)); got != want {
				t.Errorf("%s, %s:\n%s, want\n%s", what, name, got, want)
			}
		}
		if test.affine == lensTestRight(5, 1, 1) || test.affine == lensTestRight(1, 5, 1) {
			continue // Seen across z, its samples are longer than wide.
		}
		want = lensTestStoredSlice(test.size, 2, test.size[2]/2)
		if got := lensTestGreys(previous.thumbnail(previous.upload("scan.nii", content))); got != want {
			t.Errorf("%s, in the previous viewer:\n%s, want\n%s", what, got, want)
		}
	}
}

// lensTestMarked is a volume of 3 × 2 × 1 samples of which the first one is bright.
func lensTestMarked(affine [12]float64) lensTestNifti {
	return lensTestNifti{
		dims: []int64{3, 2, 1}, datatype: 2, samples: []byte{200, 0, 0, 0, 0, 0},
		sform: 1, srow: affine,
	}
}

// lensTestSeen is the size of a picture and the place of its only bright pixel.
func lensTestSeen(picture image.Image) string {
	var bright []image.Point
	size := picture.Bounds().Size()
	for y := range size.Y {
		for x := range size.X {
			if lensTestGrey(picture, x, y) > 0 {
				bright = append(bright, image.Pt(x, y))
			}
		}
	}
	return fmt.Sprint(size, bright)
}

func TestASmallPictureFollowsTheChosenSide(t *testing.T) {
	const stored = "(3,2) [(0,0)]"
	wants := map[string][2]string{ // with the left of the patient on the left, and with the right
		"RPI": {"(3,2) [(0,0)]", "(3,2) [(2,0)]"},
		"RAS": {"(3,2) [(0,1)]", "(3,2) [(2,1)]"},
		"LAS": {"(3,2) [(2,1)]", "(3,2) [(0,1)]"},
		"LPS": {"(3,2) [(2,0)]", "(3,2) [(0,0)]"},
		"PIR": {"(3,2) [(2,0)]", "(3,2) [(0,0)]"},
		"ASL": {"(3,2) [(0,1)]", "(3,2) [(2,1)]"},
		"SAL": {"(2,3) [(0,2)]", "(2,3) [(1,2)]"},
		"IPL": {"(2,3) [(1,0)]", "(2,3) [(0,0)]"},
	}
	engine := newLensTestServer(t)
	others := map[string]*lensTestServer{
		"the engine is off":      newLensTestServer(t, withoutLensEngine),
		"it opens no such files": newLensTestServer(t, withLensTestFormats(lensFormatOMEZarr)),
	}
	sides := []lensConvention{lensNeurological, lensRadiological, lensAsStored}
	for name, affine := range lensTestDirections {
		want, ok := wants[name]
		if !ok {
			continue
		}
		file := lensTestMarked(affine)
		for version := 1; version <= 2; version++ {
			content := file.write(t, version)
			for ending, content := range map[string][]byte{".nii": content, ".nii.gz": lensTestGzip(t, content)} {
				id := engine.upload("scan"+ending, content)
				for i, want := range []string{want[0], want[1], stored} {
					if got := lensTestSeen(engine.thumbnail(id, sides[i])); got != want {
						t.Errorf("%s, version %d%s, %s: %s, want %s", name, version, ending, sides[i], got, want)
					}
				}
				picture, err := png.Decode(engine.askThumbnail(id, "").Body)
				if err != nil {
					t.Fatal(err)
				}
				if got := lensTestSeen(picture); got != want[0] {
					t.Errorf("%s, version %d%s, no side: %s, want %s", name, version, ending, got, want[0])
				}
			}
		}
		for when, server := range others {
			id := server.upload("scan.nii", file.write(t, 1))
			for _, side := range sides {
				picture, err := png.Decode(server.askThumbnail(id, "?side="+string(side)).Body)
				if err != nil {
					t.Fatal(err)
				}
				if got := lensTestSeen(picture); got != stored {
					t.Errorf("%s, %s, %s: %s, want %s", name, when, side, got, stored)
				}
			}
		}
	}
}

func TestAnUnknownSideIsRefused(t *testing.T) {
	server := newLensTestServer(t)
	const want = `{"error":"side must be neurological, radiological or as-stored"}`
	for name, content := range map[string][]byte{
		"scan.nii": lensTestMarked(lensTestRight(1, 1, 1)).write(t, 1), "photo.png": testPNGBytes(t, 4, 4),
	} {
		id := server.upload(name, content)
		answer := server.askThumbnail(id, "?v=1&side=left")
		if got := strings.TrimSpace(answer.Body.String()); answer.Code != http.StatusBadRequest || got != want {
			t.Errorf("%s: %d %s, want 400 %s", name, answer.Code, got, want)
		}
		for _, query := range []string{"", "?side=", "?side=radiological", "?v=never&side=as-stored"} {
			if answer := server.askThumbnail(id, query); answer.Code != http.StatusOK {
				t.Errorf("%s%s: %d %s, want 200", name, query, answer.Code, answer.Body)
			}
		}
	}
}

func TestTheAddressOfASmallPictureChangesWithTheSettings(t *testing.T) {
	patient := lensTestMarked(lensTestRight(1, 1, 1))
	nobody := patient
	nobody.sform = 0
	// The viewer refuses a file with so many channels.
	refused := lensTestNifti{
		dims: []int64{2, 1, 1, 1, lensMaxChannels + 1}, datatype: 2, samples: make([]byte, 2*(lensMaxChannels+1)),
		sform: 1, srow: lensTestRight(1, 1, 1),
	}
	// The last time point of this one is missing. The previous viewer shows the first.
	short := patient
	short.dims = []int64{3, 2, 1, 2}
	// The new viewer shows this one from the side, and the previous one a single row of it.
	thin := nobody
	thin.dims = []int64{1, 2, 3}
	engine, packed := newLensTestServer(t), lensTestGzip(t, patient.write(t, 1))
	previous := newLensTestServer(t, withoutLensEngine)
	for _, test := range []struct {
		what    string
		server  *lensTestServer
		name    string
		content []byte
		want    string
	}{
		{"a patient", engine, "scan.nii", patient.write(t, 1), "?v=1&side=neurological"},
		{"a packed patient", engine, "scan.nii.gz", packed, "?v=1&side=neurological"},
		{"without an orientation", engine, "scan.nii", nobody.write(t, 1), "?v=1"},
		{"another slice without an orientation", engine, "scan.nii", thin.write(t, 1), "?v=1&side=neurological"},
		{"the same in the previous viewer", previous, "scan.nii", thin.write(t, 1), "?v=1"},
		{"too many channels", engine, "scan.nii", refused.write(t, 1), "?v=1"},
		{"not all of the file", engine, "scan.nii", short.write(t, 1), "?v=1"},
		{"the engine is off", previous, "scan.nii", patient.write(t, 1), "?v=1"},
		{"another picture", engine, "photo.png", testPNGBytes(t, 4, 4), ""},
	} {
		id := test.server.upload(test.name, test.content)
		listed, want := test.server.listed(id), "/v2/resources/"+id+"/thumbnail"+test.want
		if !listed.HasThumbnail || listed.ThumbnailInteraction != "static" || listed.ThumbnailURL != want {
			t.Errorf("%s: %+v, want %s", test.what, listed, want)
		}
		test.server.thumbnail(id)
	}
}

// The new viewer refuses these files. The previous one shows the first volume of them as it is stored.
func TestAScanThatOnlyThePreviousViewerOpensHasASmallPicture(t *testing.T) {
	marked := lensTestMarked([12]float64{0: -1, 5: -1, 10: 1})
	marked.samples = append(marked.samples, 0, 0, 0, 0, 0, 255) // another volume
	for what, change := range map[string]func(*lensTestNifti){
		"six dimensions":   func(file *lensTestNifti) { file.dims = []int64{3, 2, 1, 1, 1, 2} },
		"seven dimensions": func(file *lensTestNifti) { file.dims = []int64{3, 2, 1, 1, 1, 1, 2} },
		"a matrix":         func(file *lensTestNifti) { file.intent = 3006 },
		"half of a pair":   func(file *lensTestNifti) { file.magic = "ni1" },
	} {
		file := marked
		change(&file)
		plain := file.write(t, 1)
		for when, server := range map[string]*lensTestServer{
			"on": newLensTestServer(t), "off": newLensTestServer(t, withoutLensEngine),
		} {
			for name, content := range map[string][]byte{"scan.nii": plain, "scan.nii.gz": lensTestGzip(t, plain)} {
				id := server.upload(name, content)
				if got, want := server.listed(id).ThumbnailURL, "/v2/resources/"+id+"/thumbnail?v=1"; got != want {
					t.Errorf("%s, the engine is %s, %s: %q, want %q", what, when, name, got, want)
					continue
				}
				if got, want := lensTestSeen(server.thumbnail(id)), "(3,2) [(0,0)]"; got != want {
					t.Errorf("%s, the engine is %s, %s: %s, want %s", what, when, name, got, want)
				}
			}
		}
	}
}

func TestASmallPictureOfAPackedFileLiesAsTheViewerShowsItWithoutTheCache(t *testing.T) {
	t.Setenv("ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE", "false")
	server := newLensTestServer(t)
	plain := lensTestMarked([12]float64{0: -1, 5: -1, 10: 1}).write(t, 1)
	packed := lensTestGzip(t, plain)
	for _, test := range []struct {
		name    string
		content []byte
		want    string
	}{
		{"scan.nii", plain, "(3,2) [(2,0)]"},
		{"scan.nii.gz", packed, "(3,2) [(0,0)]"},
		{"scan.nii", packed, "(3,2) [(0,0)]"},
	} {
		if got := lensTestSeen(server.thumbnail(server.upload(test.name, test.content))); got != test.want {
			t.Errorf("%s, %d bytes: %s, want %s", test.name, len(test.content), got, test.want)
		}
	}
}

func TestAPackedScanIsKnownByItsFirstBytes(t *testing.T) {
	server := newLensTestServer(t)
	plain := lensTestRow(t, 2, uint8(0), 51, 255).write(t, 1)
	for name, content := range map[string][]byte{"scan.nii": lensTestGzip(t, plain), "scan.nii.gz": plain} {
		if got, want := lensTestGreys(server.thumbnail(server.upload(name, content))), "3x1: [0 51 255]"; got != want {
			t.Errorf("%s: %s, want %s", name, got, want)
		}
	}
}

func TestASmallPictureUnpacksNothingToTheDisk(t *testing.T) {
	server := newLensTestServer(t)
	id := server.upload("scan.nii.gz", lensTestGzip(t, lensTestRow(t, 2, uint8(0), 51, 255).write(t, 1)))
	const want = "3x1: [0 51 255]"
	if got := lensTestGreys(server.thumbnail(id)); got != want {
		t.Errorf("%s, want %s", got, want)
	}
	if copies, jobs := server.copies(), server.unpackJobs(); len(copies)+len(jobs) > 0 {
		t.Errorf("there are the copies %q and %d jobs", copies, len(jobs))
	}

	// Nor does it take what lies in the place of a copy for the content of the file.
	other := server.upload("scan.nii.gz", lensTestGzip(t, lensTestRow(t, 2, uint8(0), 51, 255).write(t, 2)))
	place, _ := niftiDecompressedSidecarPath(niftiDecompressedSidecarIdentity{
		root: server.root, resourceID: other,
		sourceSHA256: uploadedResourceRecordForTest(t, server.memory, other).SHA256,
	})
	if err := os.MkdirAll(filepath.Dir(place), 0o755); err != nil {
		t.Fatal(err)
	}
	server.writeFile(place, lensTestRow(t, 2, uint8(255), 51, 0).write(t, 2))
	if got := lensTestGreys(server.thumbnail(other)); got != want {
		t.Errorf("beside something else: %s, want %s", got, want)
	}
}

func TestTheWindowInAFileHoldsInItsSmallPicture(t *testing.T) {
	server := newLensTestServer(t)
	row := lensTestRow(t, 2, uint8(0), 50, 100, 150, 200)
	windowed := row
	windowed.calMin, windowed.calMax = 50, 150
	// The window is one of values, and not of stored numbers.
	scaled := windowed
	scaled.slope, scaled.intercept = 2, -150
	falling := row
	falling.slope, falling.intercept = -1, 100
	for what, test := range map[string]struct {
		file lensTestNifti
		want string
	}{
		"no window":       {row, "5x1: [0 64 128 191 255]"},
		"a window":        {windowed, "5x1: [0 0 128 255 255]"},
		"a scaled window": {scaled, "5x1: [0 0 0 255 255]"},
		"a falling scale": {falling, "5x1: [255 191 128 64 0]"},
	} {
		if got := lensTestGreys(server.thumbnail(server.upload("scan.nii", test.file.write(t, 1)))); got != test.want {
			t.Errorf("%s: %s, want %s", what, got, test.want)
		}
	}
}

func TestCTOpensWithTheBrainInItsSmallPictureToo(t *testing.T) {
	server := newLensTestServer(t)
	whole := lensTestRow(t, 4, int16(-1000), 0, 20, 40, 80, 1000)
	broken := lensTestRow(t, 16, float32(-1000.5), 0, 20, 40, 80, 1000)
	windowed := whole
	windowed.calMin, windowed.calMax = -1000, 1000
	nobody := whole
	nobody.sform = 0
	const brain, everything = "6x1: [0 0 64 128 255 255]", "6x1: [0 128 130 133 138 255]"
	for what, test := range map[string]struct {
		file lensTestNifti
		want string
	}{
		"whole numbers":       {whole, brain},
		"broken numbers":      {broken, brain},
		"a window":            {windowed, everything},
		"no patient":          {nobody, everything},
		"no bone":             {lensTestRow(t, 4, int16(-1000), 0, 200), "3x1: [0 213 255]"},
		"no air":              {lensTestRow(t, 4, int16(-800), 0, 1000), "3x1: [0 113 255]"},
		"lower than CT goes":  {lensTestRow(t, 4, int16(-4096), 0, 4096), "3x1: [0 128 255]"},
		"higher than CT goes": {lensTestRow(t, 8, int32(-1000), 0, 39000), "3x1: [0 6 255]"},
	} {
		if got := lensTestGreys(server.thumbnail(server.upload("scan.nii", test.file.write(t, 1)))); got != test.want {
			t.Errorf("%s: %s, want %s", what, got, test.want)
		}
	}
}

// A slice through a body may show hardly any of the air around it.
func TestCTWithLittleAirIsKnownByItsWholeNumbers(t *testing.T) {
	server := newLensTestServer(t)
	const brain, everything = 128, 133
	for _, test := range []struct {
		slope, intercept float64
		want             uint8
	}{{1, 0, brain}, {1, -1024, brain}, {0.5, 0, everything}, {0.5, 0.5, everything}} {
		row := make([]int16, 64*64)
		for i := range row {
			value := 40.0
			switch {
			case i < 20:
				value = -1000
			case i == 20:
				value = 1000
			}
			row[i] = int16((value - test.intercept) / test.slope)
		}
		file := lensTestRow(t, 4, row...)
		file.dims, file.slope, file.intercept = []int64{64, 64, 1}, test.slope, test.intercept
		picture := server.thumbnail(server.upload("scan.nii", file.write(t, 1)))
		if got := lensTestGrey(picture, 32, 32); got != test.want {
			t.Errorf("40 in steps of %v from %v is %d, want %d", test.slope, test.intercept, got, test.want)
		}
	}
}

// Functional MR has broken numbers as well, and a few of them may lie as low as air does in CT.
func TestNegativeNumbersAloneAreNoCT(t *testing.T) {
	server := newLensTestServer(t)
	row := slices.Repeat([]float32{-150}, 4096)
	row[4095] = 900
	for i := range 20 {
		row[i] = -1200
	}
	file := lensTestRow(t, 16, row...)
	file.dims = []int64{64, 64, 1}
	picture := server.thumbnail(server.upload("scan.nii", file.write(t, 1)))
	if got := lensTestGrey(picture, 32, 32); got != 128 {
		t.Errorf("-150 of -1200 to 900 = %d, want 128", got)
	}
}

func TestWhereThereIsNoValueASmallPictureIsBlack(t *testing.T) {
	server := newLensTestServer(t)
	nan, infinite := float32(math.NaN()), float32(math.Inf(1))
	for what, test := range map[string]struct {
		row  []float32
		want string
	}{
		"some":    {[]float32{nan, 10, 20, infinite, 30, -infinite}, "6x1: [0 0 128 0 255 0]"},
		"nowhere": {[]float32{nan, nan}, "2x1: [0 0]"},
	} {
		id := server.upload("scan.nii", lensTestRow(t, 16, test.row...).write(t, 1))
		if got := lensTestGreys(server.thumbnail(id)); got != test.want {
			t.Errorf("%s: %s, want %s", what, got, test.want)
		}
	}
}

// Without that, a white page would be black, and a slice with nothing in it might be white.
func TestASliceWithOneValueIsAsBrightAsItsNumber(t *testing.T) {
	server := newLensTestServer(t)
	falling := lensTestRow(t, 2, uint8(51), 51)
	falling.slope, falling.intercept = -1, 1000
	for want, file := range map[string]lensTestNifti{
		"2x1: [255 255]": lensTestRow(t, 2, uint8(255), 255),
		"2x1: [0 0]":     lensTestRow(t, 512, uint16(0), 0),
		"2x1: [128 128]": lensTestRow(t, 4, int16(16384), 16384),
		"2x1: [64 64]":   lensTestRow(t, 16, float32(0.25), 0.25),
		"2x1: [51 51]":   falling,
	} {
		if got := lensTestGreys(server.thumbnail(server.upload("scan.nii", file.write(t, 1)))); got != want {
			t.Errorf("%s, want %s", got, want)
		}
	}
}

func TestLabelsStayLabelsInASmallPicture(t *testing.T) {
	server := newLensTestServer(t, withFreeSurfer)
	// Three samples become one, which has the label that most of them have.
	row := append([]uint8{7, 7, 7}, bytes.Repeat([]byte{3, 7, 3}, 511)...)
	labels := lensTestRow(t, 2, row...)
	labels.intent, labels.calMin, labels.calMax = niftiIntentLabels, 5, 6
	want := fmt.Sprintf("512x1: %d", append([]uint8{255}, bytes.Repeat([]byte{109}, 511)...))
	if got := lensTestGreys(server.thumbnail(server.upload("labels.nii", labels.write(t, 1)))); got != want {
		t.Errorf("%s, want %s", got, want)
	}
	// There is nothing between two of them, where there would be in a scan.
	thick := lensTestMgh{size: [4]int32{2, 2, 1, 1}, spacing: [3]float32{1, 3, 1}, samples: []byte{3, 3, 6, 6}}
	thick.cosines = [9]float32{1, 0, 0, 0, -1, 0, 0, 0, 1}
	for name, want := range map[string]string{
		"aseg.mgh":  "2x6: [128 128 128 128 128 128 255 255 255 255 255 255]",
		"brain.mgh": "2x6: [0 0 0 0 85 85 170 170 255 255 255 255]",
	} {
		if got := lensTestGreys(server.thumbnail(server.upload(name, thick.write(t)))); got != want {
			t.Errorf("%s: %s, want %s", name, got, want)
		}
	}
}

func TestAnEmptySliceIsLeftForOneWithSomethingInIt(t *testing.T) {
	server := newLensTestServer(t)
	up, down, nothing := []byte{0, 100, 100, 200}, []byte{200, 100, 100, 0}, make([]byte, 4)
	const isUp, isDown = "2x2: [0 128 128 255]", "2x2: [255 128 128 0]"
	const isBlack, isGrey = "2x2: [0 0 0 0]", "2x2: [51 51 51 51]"
	// Of four slices the one with the number 2 is in the middle, and then come 3 and 1.
	for what, test := range map[string]struct {
		slices        [][]byte
		plain, packed string
	}{
		"something in the middle":  {[][]byte{down, down, up, down}, isUp, isUp},
		"something behind it":      {[][]byte{down, down, nothing, up}, isUp, isUp},
		"something only before it": {[][]byte{up, down, nothing, nothing}, isDown, isBlack},
		"something at the edge":    {[][]byte{up, nothing, nothing, nothing}, isBlack, isBlack},
		// It looks at three slices, of eight at the numbers 4, 6 and 2. A packed file cannot go back.
		"something at the end":      {append(slices.Repeat([][]byte{nothing}, 7), up), isBlack, isBlack},
		"nothing at all":            {[][]byte{nothing, nothing, nothing, nothing}, isBlack, isBlack},
		"nothing in a single slice": {[][]byte{nothing}, isBlack, isBlack},
		// It is not black if it is not 0.
		"one number in each": {[][]byte{{102, 102, 102, 102}, {51, 51, 51, 51}}, isGrey, isGrey},
	} {
		plain := lensTestNifti{
			dims: []int64{2, 2, int64(len(test.slices))}, datatype: 2, samples: slices.Concat(test.slices...),
		}.write(t, 1)
		if got := lensTestGreys(server.thumbnail(server.upload("scan.nii", plain))); got != test.plain {
			t.Errorf("%s: %s, want %s", what, got, test.plain)
		}
		got := lensTestGreys(server.thumbnail(server.upload("scan.nii.gz", lensTestGzip(t, plain))))
		if got != test.packed {
			t.Errorf("%s, packed: %s, want %s", what, got, test.packed)
		}
	}

	// All of them together are no more than may be read.
	for size, want := range map[int64][]int64{4 << 10: {5, 7, 2}, 8 << 10: {5, 7}, 16 << 10: {5}} {
		slice := [5]int64{1, 1, 10, size, 16 << 10} // of 64, 128 and 256 MiB
		picture := &lensPicture{grids: []lensGrid{{shape: slice}}, number: samples.Uint8}
		if _, places, err := picture.thumbnailLevel(2); !slices.Equal(places, want) || err != nil {
			t.Errorf("%d rows: %v %v, want %v", size, places, err, want)
		}
	}
}

func TestAPackedScanWhoseSliceLiesTooFarBackShowsTheStoredOne(t *testing.T) {
	server := newLensTestServer(t)
	size := [3]int64{5, 6, 7}
	// The slices lie across x, and x runs to the left.
	plain := lensTestCounted(size, lensTestRight(-1.5, 1, 1)).write(t, 1)
	packed := lensTestGzip(t, plain)
	thick, stored := lensTestStoredSlice(size, 0, 2), "8x6: "
	// The first slice ends with the volume, and the stored one with the fourth of its seven planes.
	const start = 352
	for _, test := range []struct {
		reach        int64
		name, sees   string
		content      []byte
		hasThumbnail bool
	}{
		{start + 210, "scan.nii.gz", thick, packed, true},
		{start + 209, "scan.nii.gz", stored, packed, true},
		{start + 120, "scan.nii.gz", stored, packed, true},
		{start + 119, "scan.nii.gz", "", packed, false},
		{start, "scan.nii", thick, plain, true}, // Of a plain file nothing has to be read in front of the slice.
	} {
		server.engine.packedReach = test.reach
		id := server.upload(test.name, test.content)
		if !test.hasThumbnail {
			server.checkNoThumbnail(fmt.Sprint(test.reach), id)
			continue
		}
		if got := lensTestGreys(server.thumbnail(id, lensAsStored)); !strings.HasPrefix(got, test.sees) {
			t.Errorf("%s, up to %d: %s, want %s", test.name, test.reach, got, test.sees)
		}
	}
	// Nor is another slice looked at if it lies too far back.
	empty := lensTestNifti{dims: []int64{2, 2, 4}, datatype: 2, samples: append(make([]byte, 15), 255)}.write(t, 1)
	for reach, want := range map[int64]string{start + 16: "2x2: [0 0 0 255]", start + 15: "2x2: [0 0 0 0]"} {
		server.engine.packedReach = reach
		if got := lensTestGreys(server.thumbnail(server.upload("scan.nii.gz", lensTestGzip(t, empty)))); got != want {
			t.Errorf("up to %d: %s, want %s", reach, got, want)
		}
	}
	// It is as upright as the other one: x runs to the left and y to the front.
	server.engine.packedReach = start + 209
	picture := server.thumbnail(server.upload("scan.nii.gz", packed))
	if first, last := lensTestGrey(picture, 7, 5), lensTestGrey(picture, 0, 0); first != 91 || last != 120 {
		t.Errorf("the first sample of the slice = %d and the last one = %d, want 91 and 120", first, last)
	}
}

func TestAScanThatOpensWithTooLargeASliceShowsTheStoredOne(t *testing.T) {
	server := newLensTestServer(t)
	const row, planes = 1 << 14, lensThumbnailBytes>>14 + 1
	header := lensTestNifti{
		dims: []int64{1, row, planes}, datatype: 2, sform: 1, srow: lensTestRight(1, 1, 1),
	}.write(t, 1)
	id := server.upload("scan.nii", header)
	if err := os.Truncate(server.stored(id), int64(len(header))+row*planes); err != nil {
		t.Fatal(err)
	}
	server.accept(id)
	if got, want := server.thumbnail(id).Bounds().Size(), image.Pt(1, thumbnailMaxDimension); got != want {
		t.Errorf("%v pixels, want %v", got, want)
	}
}

func TestALargeSliceOfAPackedScanIsReadForwards(t *testing.T) {
	server := newLensTestServer(t)
	// A slice across x has 1,024 by 4 samples, of which 2 by 2 become one. All of a plane would be too much to
	// have in memory at once.
	size := [3]int64{2100, 1024, 4}
	file := lensTestNifti{dims: size[:], datatype: 2, sform: 1, srow: lensTestRight(5, 1, 1)}
	file.samples = make([]byte, size[0]*size[1]*size[2])
	for row := size[1] * 2; row < size[1]*size[2]; row++ {
		file.samples[row*size[0]+size[0]/2] = 200 // in the last two planes
	}
	plain := file.write(t, 1)
	want := fmt.Sprintf("512x2: %d", slices.Concat(make([]uint8, 512), bytes.Repeat([]byte{255}, 512)))
	for name, content := range map[string][]byte{"scan.nii": plain, "scan.nii.gz": lensTestGzip(t, plain)} {
		if got := lensTestGreys(server.thumbnail(server.upload(name, content), lensAsStored)); got != want {
			t.Errorf("%s: %s", name, got)
		}
	}
}

func TestNothingIsUnpackedForSomebodyWhoHasLeft(t *testing.T) {
	ctx, leave := context.WithCancel(t.Context())
	stream := bytes.NewReader(make([]byte, 4*lensForwardStep))
	forward := &lensForward{ctx: ctx, stream: stream, most: stream.Size()}
	sample := make([]byte, 1)
	if _, err := forward.ReadAt(sample, 2*lensForwardStep-1); err != nil {
		t.Fatal(err)
	}
	leave()
	_, err := forward.ReadAt(sample, 3*lensForwardStep)
	if !errors.Is(err, context.Canceled) || stream.Len() != 2*lensForwardStep {
		t.Errorf("%v, and %d bytes are left, want %d", err, stream.Len(), 2*lensForwardStep)
	}
}

func TestAFreeSurferFileHasASmallPictureIfTheViewerOpensIt(t *testing.T) {
	file := lensTestMgh{size: [4]int32{3, 2, 1, 1}, samples: []byte{200, 0, 0, 0, 0, 0}}
	file.cosines = [9]float32{-1, 0, 0, 0, -1, 0, 0, 0, 1} // to the left, to the back and to the head
	plain := file.write(t)
	files := map[string][]byte{"brain.mgh": plain, "brain.mgz": lensTestGzip(t, plain)}
	check := func(what string, server *lensTestServer, hasOne map[string]bool) {
		for name, content := range files {
			id := server.upload(name, content)
			if !hasOne[name] {
				server.checkNoThumbnail(what+", "+name, id)
				continue
			}
			for side, want := range map[lensConvention]string{
				lensNeurological: "(3,2) [(2,0)]", lensRadiological: "(3,2) [(0,0)]",
			} {
				if got := lensTestSeen(server.thumbnail(id, side)); got != want {
					t.Errorf("%s, %s, %s: %s, want %s", what, name, side, got, want)
				}
			}
		}
	}
	check("on", newLensTestServer(t, withFreeSurfer), map[string]bool{"brain.mgh": true, "brain.mgz": true})
	check("not in the list", newLensTestServer(t), nil)
	check("off", newLensTestServer(t, withFreeSurfer, withoutLensEngine), nil)
	t.Setenv("ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE", "false")
	check("without the cache", newLensTestServer(t, withFreeSurfer), map[string]bool{"brain.mgh": true})
}

func TestAScanWithoutItsSliceHasNoSmallPicture(t *testing.T) {
	server := newLensTestServer(t)
	whole := lensTestCounted([3]int64{4, 4, 4}, lensTestRight(1, 1, 1)).write(t, 1)
	wide := lensTestNifti{dims: []int64{1 << 14, 1<<14 + 1, 1}, datatype: 2}.write(t, 1)
	for what, content := range map[string][]byte{
		"it ends before the slice does": whole[:len(whole)-17],
		"it ends within its header":     whole[:200],
		"it has another header":         bytes.Repeat([]byte{7}, 400),
		"the slice is too large":        wide,
	} {
		server.checkNoThumbnail(what, server.upload("scan.nii", content))
		if what != "it ends before the slice does" { // Of a packed file nobody knows that before it is read.
			server.checkNoThumbnail(what+", packed", server.upload("scan.nii.gz", lensTestGzip(t, content)))
		}
	}
	id := server.upload("scan.nii", wide)
	if err := os.Truncate(server.stored(id), 352+(1<<14+1)<<14); err != nil {
		t.Fatal(err)
	}
	server.accept(id)
	server.checkNoThumbnail("all of it is there, and the slice is too large", id)
	id = server.upload("scan.nii.gz", lensTestGzip(t, whole[:len(whole)-33]))
	if answer := server.askThumbnail(id, ""); answer.Code != http.StatusUnsupportedMediaType {
		t.Errorf("a packed scan that ends too early = %d %s, want 415", answer.Code, answer.Body)
	}
}

func TestASmallPictureIsDrawnOnceForAll(t *testing.T) {
	server := newLensTestServer(t)
	var drawn atomic.Int64
	var arrived, answered sync.WaitGroup
	const people = 10
	arrived.Add(people)
	for range people {
		answered.Go(func() {
			arrived.Done()
			body, err := server.engine.drawThumbnail(t.Context(), "version", "side", func(context.Context) ([]byte, error) {
				arrived.Wait()
				drawn.Add(1)
				return []byte("picture"), nil
			})
			if string(body) != "picture" || err != nil {
				t.Errorf("somebody got %q, %v", body, err)
			}
		})
	}
	answered.Wait()
	if drawn.Load() != 1 {
		t.Fatalf("it was drawn %d times", drawn.Load())
	}

	// Whoever asks for a picture that is there waits for nothing, but every side is a picture of its own.
	id := server.upload("scan.nii", lensTestMarked(lensTestRight(1, 1, 1)).write(t, 1))
	server.thumbnail(id, lensNeurological)
	server.thumbnail(id, lensRadiological)
	defer server.takeProcessors()()
	left, right := server.thumbnail(id, lensNeurological), server.thumbnail(id, lensRadiological)
	if lensTestSeen(left) == lensTestSeen(right) {
		t.Error("both sides are the same picture")
	}
}

func TestSmallPicturesTakeHalfOfTheProcessorsAtMost(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(0))
	for processors, want := range map[int]int{1: 1, 2: 1, 3: 1, 4: 2, 7: 3, 8: 4, 64: lensThumbnailsAtOnce} {
		runtime.GOMAXPROCS(processors)
		engine, slots := newLensEngine(), 0
		for engine.thumbnails.TryAcquire(1) {
			slots++
		}
		if slots != want {
			t.Errorf("with %d processors %d are drawn at a time, want %d", processors, slots, want)
		}
	}
}

func TestSmallPicturesLeaveRoomForThoseWhoLookAtAFile(t *testing.T) {
	server := newLensTestServer(t)
	id := server.upload("scan.nii", lensTestMarked(lensTestRight(1, 1, 1)).write(t, 1))

	// So many are drawn at a time, and the next one has to wait.
	slots := int64(0)
	for server.engine.thumbnails.TryAcquire(1) {
		slots++
	}
	if most := int64(lensThumbnailsAtOnce); slots < 1 || slots > most || slots*lensThumbnailWork > lensMemoryBytes/2 {
		t.Errorf("%d are drawn at a time", slots)
	}
	log := lensTestLog(func() {
		ctx, leave := context.WithTimeout(t.Context(), 20*time.Millisecond)
		defer leave()
		request := httptest.NewRequestWithContext(ctx, http.MethodGet, "/v2/resources/"+id+"/thumbnail", nil)
		if answer := server.send(request, lensTestUser, lensTestOrg); answer.Code != http.StatusServiceUnavailable {
			t.Errorf("for somebody who has left = %d %s", answer.Code, answer.Body)
		}
	})
	if strings.Contains(log, "thumbnail") {
		t.Errorf("the log has somebody who left: %s", log)
	}
	server.engine.thumbnails.Release(slots)

	// They ask to come back if others have taken the memory.
	const others = lensMemoryBytes - lensThumbnailWork + 1
	if !server.engine.memory.tryAcquire(others) {
		t.Fatal("no room for the others")
	}
	answer := server.askThumbnail(id, "")
	if answer.Code != http.StatusServiceUnavailable || answer.Header().Get("Retry-After") != "1" {
		t.Errorf("without memory = %d %v", answer.Code, answer.Header())
	}
	server.engine.memory.release(others)
	server.thumbnail(id)
	if used := server.engine.memory.used; used != 0 {
		t.Errorf("%d bytes are still counted", used)
	}
}
