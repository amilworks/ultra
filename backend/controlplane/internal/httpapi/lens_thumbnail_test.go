package httpapi

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"image"
	"image/color"
	"image/draw"
	"image/gif"
	"image/jpeg"
	"image/png"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/bytecache"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
	encoder "golang.org/x/image/tiff"
	"golang.org/x/sync/semaphore"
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
		answer := server.askThumbnail(id, "?v=2&side=left")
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
		{"a patient", engine, "scan.nii", patient.write(t, 1), "?v=2&side=neurological"},
		{"a packed patient", engine, "scan.nii.gz", packed, "?v=2&side=neurological"},
		{"without an orientation", engine, "scan.nii", nobody.write(t, 1), "?v=2"},
		{"another slice without an orientation", engine, "scan.nii", thin.write(t, 1), "?v=2&side=neurological"},
		{"the same in the previous viewer", previous, "scan.nii", thin.write(t, 1), "?v=2"},
		{"too many channels", engine, "scan.nii", refused.write(t, 1), "?v=2"},
		{"not all of the file", engine, "scan.nii", short.write(t, 1), "?v=2"},
		{"the engine is off", previous, "scan.nii", patient.write(t, 1), "?v=2"},
		{"another picture", engine, "photo.png", testPNGBytes(t, 4, 4), "?v=2"},
	} {
		id := test.server.upload(test.name, test.content)
		listed, want := test.server.listed(id), "/v2/resources/"+id+"/thumbnail"+test.want
		if !listed.HasThumbnail || listed.ThumbnailInteraction != "static" || listed.ThumbnailURL != want {
			t.Errorf("%s: %+v, want %s", test.what, listed, want)
		}
		test.server.thumbnail(id)
	}
}

// Such a scan opens in the new viewer also for whoever prefers the previous one, so in the list it must not lie as
// the previous one would show it.
func TestTheAddressOfASmallPictureSaysIfOnlyTheNewViewerOpensTheScan(t *testing.T) {
	server := newLensTestServer(t, withFreeSurfer)
	check := func(what, id string, isInPrevious bool) {
		t.Helper()
		want := "/v2/resources/" + id + "/thumbnail?v=2&side=neurological"
		if !isInPrevious {
			want += "&viewer=lens"
		}
		if got := server.listed(id).ThumbnailURL; got != want {
			t.Errorf("%s: %s, want %s", what, got, want)
		}
		// The page asks the server for that before it opens a file.
		if _, descriptor := server.viewer(id); (descriptor["decodable"] != false) != isInPrevious {
			t.Errorf("%s: the previous viewer has %v", what, descriptor)
		}
	}
	scan := lensTestMgh{size: [4]int32{1, 1, 1, 1}, samples: []byte{1}}.write(t)
	check("a file of FreeSurfer", server.upload("scan.mgh", scan), false)
	check("a packed file of FreeSurfer", server.upload("scan.mgz", lensTestGzip(t, scan)), false)
	isInPrevious := map[samples.Number]bool{
		samples.Uint8: true, samples.Int16: true, samples.Uint16: true, samples.Float32: true,
	}
	for datatype, number := range lensNiftiTypes {
		file := lensTestNifti{
			dims: []int64{1, 1, 1}, datatype: datatype, samples: make([]byte, number.Bytes()),
			sform: 1, srow: lensTestRight(1, 1, 1),
		}
		for version := 1; version <= 2; version++ {
			what, scan := fmt.Sprintf("%v, version %d", number, version), file.write(t, version)
			check(what, server.upload("scan.nii", scan), isInPrevious[number])
			check(what+", packed", server.upload("scan.nii.gz", lensTestGzip(t, scan)), isInPrevious[number])
		}
	}
	// This volume is larger than the previous viewer allows. The disk has only the beginning of the file.
	large := lensTestNifti{dims: []int64{2048, 1024, 1025}, datatype: 2, sform: 1, srow: lensTestRight(1, 1, 1)}
	id := server.upload("large.nii", large.write(t, 1))
	if err := os.Truncate(server.stored(id), 352+2048*1024*1025); err != nil {
		t.Fatal(err)
	}
	check("more than 2 GiB", id, false)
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
				if got, want := server.listed(id).ThumbnailURL, "/v2/resources/"+id+"/thumbnail?v=2"; got != want {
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
			case i < 24:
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
	copy(row[4090:], slices.Repeat([]float32{900}, 6))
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

// Nobody says what the channels of a volume are, so they are no colours.
func TestAVolumeWithSeveralChannelsShowsTheFirst(t *testing.T) {
	server := newLensTestServer(t)
	for count := range int64(4) {
		file := lensTestRow(t, 2, uint8(10), 30, 110, 7, 7, 7, 7, 7, 0, 7, 0, 7)
		file.dims = []int64{3, 1, 1, 1, count + 1}
		file.samples = file.samples[:3*(count+1)]
		const want = "3x1: #000000 #333333 #ffffff"
		if got := lensTestColors(server.thumbnail(server.upload("scan.nii", file.write(t, 1)))); got != want {
			t.Errorf("%d channels: %s, want %s", count+1, got, want)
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
	for _, test := range []struct {
		channels, rows int64
		want           []int64
	}{
		{1, 4 << 10, []int64{5, 7, 2}}, {1, 8 << 10, []int64{5, 7}}, {1, 20 << 10, []int64{5}}, {1, 20<<10 + 1, nil},
		// Three of them are shown.
		{2, 4 << 10, []int64{5, 7}}, {3, 4 << 10, []int64{5}}, {3, 8 << 10, nil}, {9, 4 << 10, []int64{5}},
	} {
		slice := [5]int64{1, test.channels, 10, test.rows, 16 << 10} // 64 MiB for 4,096 rows
		picture := &lensPicture{grids: []lensGrid{{shape: slice}}, number: samples.Uint8}
		_, places, err := picture.thumbnailLevel(2)
		if !slices.Equal(places, test.want) || (err == nil) != (test.want != nil) {
			t.Errorf("%d channels of %d rows: %v %v, want %v", test.channels, test.rows, places, err, test.want)
		}
	}
}

func TestToDrawTakesNoMoreMemoryThanIsCounted(t *testing.T) {
	inUse := func() int64 {
		var now runtime.MemStats
		runtime.GC()
		runtime.ReadMemStats(&now)
		return int64(now.HeapAlloc)
	}
	// The largest slices of which no sample is left out.
	shape := [5]int64{1, lensThumbnailChannels, 9, 2*thumbnailMaxDimension - 1, 2*thumbnailMaxDimension - 1}
	for _, number := range []samples.Number{samples.Uint16, samples.Float64} {
		for what, empty := range map[string]int64{"something in the middle": -1, "nothing there": shape[2] / 2} {
			_ = inUse() // What earlier tests have left may need two rounds.
			before, most := inUse(), int64(0)
			picture := &lensPicture{
				number: number, order: binary.LittleEndian, together: 1, spacing: [3]float64{1, 1, 1},
				grids: []lensGrid{{shape: shape, chunk: shape}},
			}
			picture.read = func(_ context.Context, _ int, first, _ [5]int64, into []byte) error {
				most = max(most, inUse()-before)
				if first[2] != empty {
					into[0] = 1
				}
				return nil
			}
			if _, _, err := picture.thumbnail(t.Context(), 2, lensAsStored); err != nil {
				t.Fatal(err)
			}
			if most == 0 || most > lensThumbnailWork {
				t.Errorf("%v, %s: %d MiB, and %d are counted", number, what, most>>20, lensThumbnailWork>>20)
			}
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
	const row, rows = 1 << 14, lensThumbnailBytes>>14 + 1
	wide := lensTestNifti{dims: []int64{row, rows, 1}, datatype: 2}.write(t, 1)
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
	if err := os.Truncate(server.stored(id), 352+row*rows); err != nil {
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

// To go through a file with many pages takes a while, and only a few files are gone through at a time.
func TestAFileIsGoneThroughWhenItsSmallPictureIsDrawn(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
		kept := server.upload("cells.tif", lensTestTIFF(newLensTestPage(4, 4)))
		next := server.upload("more cells.tif", lensTestTIFF(newLensTestPage(5, 4)))
		server.thumbnail(kept)
		for server.engine.thumbnails.TryAcquire(1) || server.engine.layouts.slots.TryAcquire(1) {
		}
		const patience = time.Second
		for _, test := range []struct {
			what, id string
			code     int
			after    time.Duration
		}{
			{"one that is kept", kept, http.StatusOK, 0},
			{"one whose turn has not come", next, http.StatusServiceUnavailable, patience},
		} {
			start := time.Now()
			ctx, leave := context.WithTimeout(t.Context(), patience)
			request := httptest.NewRequestWithContext(ctx, http.MethodGet, "/v2/resources/"+test.id+"/thumbnail", nil)
			answer := server.send(request, lensTestUser, lensTestOrg)
			leave()
			if after := time.Since(start); answer.Code != test.code || after != test.after {
				t.Errorf("%s = %d after %v, want %d after %v", test.what, answer.Code, after, test.code, test.after)
			}
		}
	})
}

// A list may have many series of thousands of pages.
func TestAListForgetsNoFileThatPeopleLookAt(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF, lensFormatConverted))
	long := &tiff.Picture{Size: [5]int64{1, 1, lensLayoutPlanes, 1, 1}, Levels: make([]tiff.Level, 1)}
	layouts, originals := server.engine.layouts, server.engine.originals
	list := &lensPictureList[tiff.Picture]{}
	list.add(long, &lensPicture{})
	layouts.put("a file that is open", list)
	originals.put("a file that is open", &tiff.File{Pictures: []*tiff.Picture{long}})
	page := lensTestTIFF(newLensTestPage(4, 4))
	server.thumbnail(server.upload("cells.tif", page))
	copied := server.upload("cells.nd2", []byte("what a microscope wrote"))
	server.copied(copied, "bioio", "uint8", derivativeViewerInfoForTest(1, 1, 1, 4, 4, 512), page)
	server.thumbnail(copied)
	if layouts.get("a file that is open") == nil || originals.get("a file that is open") == nil {
		t.Error("the file that is open has to be read again")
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
	server := newLensTestServer(t, withLensTestFormats(lensFormatNIfTI, lensFormatTIFF))
	files := map[string]string{
		"a scan":  server.upload("scan.nii", lensTestMarked(lensTestRight(1, 1, 1)).write(t, 1)),
		"a photo": server.upload("photo.png", testPNGBytes(t, 4, 4)),
		"a TIFF":  server.upload("cells.tif", lensTestTIFF(newLensTestPage(4, 4))),
	}

	// So many are drawn at a time, and the next one has to wait.
	slots := int64(0)
	for server.engine.thumbnails.TryAcquire(1) {
		slots++
	}
	if most := int64(lensThumbnailsAtOnce); slots < 1 || slots > most || slots*lensThumbnailWork > lensMemoryBytes/2 {
		t.Errorf("%d are drawn at a time", slots)
	}
	for what, id := range files {
		log := lensTestLog(func() {
			ctx, leave := context.WithTimeout(t.Context(), 20*time.Millisecond)
			defer leave()
			request := httptest.NewRequestWithContext(ctx, http.MethodGet, "/v2/resources/"+id+"/thumbnail", nil)
			if answer := server.send(request, lensTestUser, lensTestOrg); answer.Code != http.StatusServiceUnavailable {
				t.Errorf("%s for somebody who has left = %d %s", what, answer.Code, answer.Body)
			}
		})
		if strings.Contains(log, "thumbnail") {
			t.Errorf("%s: the log has somebody who left: %s", what, log)
		}
	}
	server.engine.thumbnails.Release(slots)

	// They ask to come back if others have taken the memory.
	const others = lensMemoryBytes - lensThumbnailWork + 1
	for what, id := range files {
		if !server.engine.memory.tryAcquire(others) {
			t.Fatal("no room for the others")
		}
		answer := server.askThumbnail(id, "")
		if answer.Code != http.StatusServiceUnavailable || answer.Header().Get("Retry-After") != "1" {
			t.Errorf("%s without memory = %d %v", what, answer.Code, answer.Header())
		}
		server.engine.memory.release(others)
		server.thumbnail(id)
		if used := server.engine.memory.used; used != 0 {
			t.Errorf("%s: %d bytes are still counted", what, used)
		}
	}
}

// A list asks for all of its small pictures at once, and whoever comes first gets the memory first.
func TestWhoeverOpensAPhotoWaitsForOneLargePhotoOfAListAtMost(t *testing.T) {
	const width, rows = 16384, lensThumbnailRasterBytes/2/16384 + 1 // Two of them need too much.
	synctest.Test(t, func(t *testing.T) {
		server := newLensTestServer(t)
		engine := server.engine
		engine.thumbnails = semaphore.NewWeighted(lensThumbnailsAtOnce)
		if !engine.rasterWork.TryAcquire(lensRasterWorkBytes) {
			t.Fatal("somebody decodes already")
		}
		ctx, leave := context.WithCancel(t.Context())
		var list sync.WaitGroup
		var drawn atomic.Int64
		for i := range lensThumbnailsAtOnce {
			id := server.upload("poster.png", lensTestPoster(t, width, rows+i))
			request := httptest.NewRequestWithContext(ctx, http.MethodGet, "/v2/resources/"+id+"/thumbnail", nil)
			list.Go(func() {
				if server.send(request, lensTestUser, lensTestOrg).Code == http.StatusOK {
					drawn.Add(1)
				}
			})
		}
		synctest.Wait()
		var isOpen atomic.Bool
		list.Go(func() {
			isOpen.Store(engine.rasterWork.Acquire(ctx, lensRasterWorkBytes) == nil)
		})
		synctest.Wait()
		engine.rasterWork.Release(lensRasterWorkBytes)
		synctest.Wait()
		if !isOpen.Load() || drawn.Load() != 1 {
			t.Errorf("it is open = %v after %d photos of the list, want 1", isOpen.Load(), drawn.Load())
		}
		leave()
		list.Wait()
	})
}

// lensTestColors has the size of a picture and the colours of all its pixels, row by row.
func lensTestColors(picture image.Image) string {
	size := picture.Bounds().Size()
	colors := []string{fmt.Sprintf("%dx%d:", size.X, size.Y)}
	for y := range size.Y {
		for x := range size.X {
			shown := color.NRGBAModel.Convert(picture.At(x, y)).(color.NRGBA)
			colors = append(colors, fmt.Sprintf("#%02x%02x%02x", shown.R, shown.G, shown.B))
		}
	}
	return strings.Join(colors, " ")
}

// lensTestEncoded writes a picture as the kind of file that its name stands for.
func lensTestEncoded(t *testing.T, name string, picture image.Image) []byte {
	t.Helper()
	var file bytes.Buffer
	var err error
	switch filepath.Ext(name) {
	case ".png":
		err = png.Encode(&file, picture)
	case ".jpg":
		err = jpeg.Encode(&file, picture, &jpeg.Options{Quality: 100})
	case ".gif":
		err = gif.Encode(&file, picture, nil)
	case ".tif":
		err = encoder.Encode(&file, picture, nil)
	}
	if err != nil {
		t.Fatal(err)
	}
	return file.Bytes()
}

// lensTestPixels paints a row of pixels.
func lensTestPixels(picture draw.Image, colors ...color.Color) image.Image {
	for x, color := range colors {
		picture.Set(x, 0, color)
	}
	return picture
}

// lensTestLight is a channel of a file, with what OME-XML says of it.
type lensTestLight struct {
	attributes string
	samples    []byte
}

// lensTestLights is an OME-TIFF with a row of samples for each channel.
func lensTestLights(channels ...lensTestLight) []byte {
	width := len(channels[0].samples)
	text := fmt.Sprintf(`<OME><Image><Pixels DimensionOrder="XYCZT" Type="uint8" SizeX="%d" SizeY="1" SizeZ="1"`+
		` SizeC="%d" SizeT="1">`, width, len(channels))
	pages := make([]lensTestPage, len(channels))
	for i, channel := range channels {
		text += "<Channel " + channel.attributes + "/>"
		pages[i] = lensTestPage{width: width, height: 1, samples: channel.samples}
	}
	pages[0].texts = map[int]string{270: text + "<TiffData/></Pixels></Image></OME>"}
	return lensTestTIFF(pages...)
}

// The colours that OME-XML gives to channels, as numbers.
const (
	lensTestRed   = `Color="-16776961"`
	lensTestGreen = `Color="16711935"`
	lensTestBlue  = `Color="65535"`
	lensTestWhite = `Color="-1"`

	lensTestCyan    = `Color="16777215"`
	lensTestMagenta = `Color="-16711681"`
)

// lensTestComposite is a TIFF as ImageJ writes it, with three channels and a window for each. ImageJ leaves
// the colours out if they are red, green and blue.
func lensTestComposite(windows [6]float64, channels ...[]byte) []byte {
	parts := binary.LittleEndian.AppendUint32([]byte("JIJIgnar"), 1) // One part has the ranges.
	pages := make([]lensTestPage, len(channels))
	for i, samples := range channels {
		pages[i] = lensTestPage{width: len(samples), height: 1, samples: samples}
	}
	for _, limit := range windows {
		parts = binary.LittleEndian.AppendUint64(parts, math.Float64bits(limit))
	}
	const says = "ImageJ=1.54f\nimages=3\nchannels=3\nmode=composite\n"
	pages[0].texts = map[int]string{270: says, 50839: string(parts)}
	pages[0].longs = map[int][]uint32{50838: {12, 48}}
	return lensTestTIFF(pages...)
}

func TestTheContrastOfASmallPicture(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	windowed := lensTestPage{width: 5, height: 1, samples: []byte{20, 40, 60, 100, 120}}
	windowed.texts = map[int]string{270: "ImageJ=1.54f\nmin=40.0\nmax=100.0\n"}
	wide, deep := image.Rect(0, 0, 3, 1), image.Rect(0, 0, 2, 1)
	for what, test := range map[string]struct {
		name    string
		content []byte
		want    string
	}{
		"a window in the file": {"cells.tif", lensTestTIFF(windowed), "5x1: #000000 #000000 #555555 #ffffff #ffffff"},
		"colours of 8 bits": {"photo.png", lensTestEncoded(t, ".png", lensTestPixels(image.NewNRGBA(deep),
			color.NRGBA{10, 20, 30, 255}, color.NRGBA{200, 100, 50, 255})), "2x1: #0a141e #c86432"},
		// With a contrast for each of them, what is grey would not be grey.
		"colours of 16 bits": {"photo.png", lensTestEncoded(t, ".png", lensTestPixels(image.NewNRGBA64(wide),
			color.NRGBA64{2000, 1000, 500, 65535}, color.NRGBA64{4000, 0, 1000, 65535},
			color.NRGBA64{800, 800, 800, 65535})), "3x1: #804020 #ff0040 #333333"},
		"a dim photo without colours": {"photo.png", lensTestEncoded(t, ".png", lensTestPixels(image.NewGray(wide),
			color.Gray{20}, color.Gray{40}, color.Gray{120})), "3x1: #000000 #333333 #ffffff"},
		"several channels": {"cells.tif", lensTestLights(
			lensTestLight{lensTestRed, []byte{10, 20, 30}}, lensTestLight{lensTestGreen, []byte{200, 150, 100}},
		), "3x1: #00ff00 #808000 #ff0000"},
		"light of two channels adds up": {"cells.tif", lensTestLights(
			lensTestLight{lensTestCyan, []byte{0, 6, 10}}, lensTestLight{lensTestMagenta, []byte{0, 6, 10}},
		), "3x1: #000000 #9999ff #ffffff"},
		"a window and colours": {"cells.tif", lensTestComposite([6]float64{0, 100, 0, 200, 50, 150},
			[]byte{20, 100}, []byte{40, 100}, []byte{50, 100}), "2x1: #333300 #ff8080"},
		"a photo whose channels have names": {"photo.tif", lensTestLights(
			lensTestLight{`Name="Red"`, []byte{250, 30}}, lensTestLight{`Name="Green"`, []byte{245, 25}},
			lensTestLight{`Name="Blue"`, []byte{235, 20}},
		), "2x1: #faf5eb #1e1914"},
		"a photo whose channels have colours": {"photo.tif", lensTestLights(
			lensTestLight{lensTestRed, []byte{250, 30}}, lensTestLight{lensTestGreen, []byte{245, 25}},
			lensTestLight{lensTestBlue, []byte{235, 20}},
		), "2x1: #faf5eb #1e1914"},
	} {
		if got := lensTestColors(server.thumbnail(server.upload(test.name, test.content))); got != test.want {
			t.Errorf("%s: %s, want %s", what, got, test.want)
		}
	}
	// Colours may be below 0, and none of them is black alone for that.
	picture := &lensPicture{number: samples.Int16, facts: lensFacts{Semantics: lensColour}}
	lights := []*lensLight{{low: -100, high: 20}, {low: 0, high: 300}, {low: 50, high: 60}}
	picture.setWindows(lights)
	for channel, light := range lights {
		if light.low != -100 || light.high != 300 {
			t.Errorf("channel %d is shown from %v to %v, want -100 to 300", channel, light.low, light.high)
		}
	}
}

func TestABrokenPixelMakesNoSmallPictureDark(t *testing.T) {
	const side = 64
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	cells := lensTestPage{width: side, height: side, samples: make([]byte, side*side)}
	for i := range cells.samples {
		cells.samples[i] = byte(i % side / 2) // 0 to 31
	}
	cells.samples[100] = 255
	if got := lensTestGrey(server.thumbnail(server.upload("cells.tif", lensTestTIFF(cells))), side-1, 9); got != 255 {
		t.Errorf("beside a broken pixel the brightest cells have %d", got)
	}
	// Where nearly nothing is, the little that there is has to be seen.
	clear(cells.samples)
	cells.samples[100], cells.samples[101] = 3, 9
	dots := server.thumbnail(server.upload("dots.tif", lensTestTIFF(cells)))
	if dim, bright := lensTestGrey(dots, 100-side, 1), lensTestGrey(dots, 101-side, 1); dim != 85 || bright != 255 {
		t.Errorf("the only two dots have %d and %d, want 85 and 255", dim, bright)
	}
}

// lensTestHeld says in a PNG or JPEG how the camera was held.
func lensTestHeld(photo []byte, orientation byte) []byte {
	// Exif data are a TIFF with a single entry: the tag 274, which is one short number.
	exif := append([]byte("MM\x00\x2a\x00\x00\x00\x08\x00\x01\x01\x12\x00\x03\x00\x00\x00\x01\x00"), orientation)
	exif = append(exif, make([]byte, 6)...)
	u16, u32 := binary.BigEndian.AppendUint16, binary.BigEndian.AppendUint32
	if bytes.HasPrefix(photo, []byte("\xff\xd8")) {
		segment := append([]byte("Exif\x00\x00"), exif...)
		return slices.Concat(photo[:2], u16([]byte{0xff, 0xe1}, uint16(2+len(segment))), segment, photo[2:])
	}
	const header = 33 // The signature and the first chunk, behind which the others may lie.
	chunk := append([]byte("eXIf"), exif...)
	chunk = u32(append(u32(nil, uint32(len(exif))), chunk...), crc32.ChecksumIEEE(chunk))
	return slices.Concat(photo[:header], chunk, photo[header:])
}

func TestAPhotoIsTurnedInItsSmallPicture(t *testing.T) {
	// Of 3 by 2 squares the first one is bright. A JPEG keeps such squares as they are.
	const side = 8
	photo := image.NewNRGBA(image.Rect(0, 0, 3*side, 2*side))
	draw.Draw(photo, photo.Bounds(), image.Black, image.Point{}, draw.Src)
	draw.Draw(photo, image.Rect(0, 0, side, side), image.White, image.Point{}, draw.Src)
	for what, server := range map[string]*lensTestServer{
		"on": newLensTestServer(t), "off": newLensTestServer(t, withoutLensEngine),
	} {
		for _, name := range []string{"photo.png", "photo.jpg"} {
			for orientation, want := range map[byte]string{
				1: "(3,2) [(0,0)]", 3: "(3,2) [(2,1)]", 6: "(2,3) [(1,0)]", 8: "(2,3) [(0,2)]",
			} {
				held := lensTestHeld(lensTestEncoded(t, filepath.Ext(name), photo), orientation)
				picture := server.thumbnail(server.upload(name, held))
				squares := image.NewGray(image.Rectangle{Max: picture.Bounds().Size().Div(side)})
				for at := range squares.Pix {
					x, y := at%squares.Stride, at/squares.Stride
					squares.Set(x, y, picture.At(side*x+side/2, side*y+side/2))
				}
				if got := lensTestSeen(squares); got != want {
					t.Errorf("the engine is %s, %s held as %d: %s, want %s", what, name, orientation, got, want)
				}
			}
		}
	}
}

func TestTIFFFilesHaveASmallPictureWithoutTheImageService(t *testing.T) {
	row := func(samples ...byte) lensTestPage {
		return lensTestPage{width: len(samples), height: 1, samples: samples}
	}
	negative, half := row(0, 51, 255), row(0, 0xbc, 0, 0, 0, 0x3c) // The second one has -1, 0 and 1.
	negative.isNegative = true
	half.width, half.isHalf = 3, true
	drawing := image.NewPaletted(image.Rect(0, 0, 3, 1), color.Palette{
		color.NRGBA{200, 30, 30, 255}, color.NRGBA{30, 30, 200, 255}, color.NRGBA{250, 240, 230, 255},
	})
	copy(drawing.Pix, []byte{2, 0, 1})
	three := image.Rect(0, 0, 3, 1)
	deep := lensTestPixels(image.NewGray16(three), color.Gray16{1000}, color.Gray16{1200}, color.Gray16{2000})
	scan := lensTestPixels(image.NewNRGBA(three),
		color.NRGBA{1, 2, 3, 255}, color.NRGBA{90, 80, 70, 255}, color.NRGBA{255, 0, 255, 255})
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	others := map[string]*lensTestServer{
		"the engine is off": newLensTestServer(t, withLensTestFormats(lensFormatTIFF), withoutLensEngine),
		"it opens no TIFF":  newLensTestServer(t),
	}
	for what, test := range map[string]struct {
		content []byte
		want    string
	}{
		"8 bits":      {lensTestTIFF(row(10, 30, 110)), "3x1: #000000 #333333 #ffffff"},
		"16 bits":     {lensTestEncoded(t, ".tif", deep), "3x1: #000000 #333333 #ffffff"},
		"floats":      {lensTestTIFF(half), "3x1: #000000 #808080 #ffffff"},
		"0 is white":  {lensTestTIFF(negative), "3x1: #ffffff #cccccc #000000"},
		"a palette":   {lensTestEncoded(t, ".tif", drawing), "3x1: #faf0e6 #c81e1e #1e1ec8"},
		"in colours":  {lensTestEncoded(t, ".tif", scan), "3x1: #010203 #5a5046 #ff00ff"},
		"two of them": {lensTestTIFF(row(0, 1, 5), row(5, 1, 0, 0)), "3x1: #000000 #333333 #ffffff"},
		// The slice in the middle, in the only colour that the file has.
		"a stack": {testOmeTIFFStackBytes(t, 2, 2, 3, 1, []string{"GFP"}, []uint16{
			9, 0, 0, 0, 10, 20, 60, 10, 0, 0, 0, 9,
		}), "2x2: #000000 #003333 #00ffff #000000"},
		"one of three colours is white": {lensTestLights(lensTestLight{lensTestBlue, []byte{0, 5, 0}},
			lensTestLight{lensTestWhite, []byte{7, 7, 1}}, lensTestLight{lensTestRed, []byte{0, 0, 9}},
		), "3x1: #000000 #0000ff #ff0000"},
		"three of four colours": {lensTestLights(lensTestLight{lensTestRed, []byte{9, 0, 0, 0}},
			lensTestLight{lensTestGreen, []byte{0, 9, 0, 0}}, lensTestLight{lensTestBlue, []byte{0, 0, 9, 0}},
			lensTestLight{lensTestCyan, []byte{0, 0, 0, 9}},
		), "4x1: #ff0000 #00ff00 #0000ff #000000"},
	} {
		id := server.upload("cells.tif", test.content)
		listed, want := server.listed(id), "/v2/resources/"+id+"/thumbnail?v=2"
		if listed.ThumbnailInteraction != "frames" || listed.ThumbnailURL != want {
			t.Errorf("%s: %q %q, want %q", what, listed.ThumbnailInteraction, listed.ThumbnailURL, want)
		}
		if got := lensTestColors(server.thumbnail(id)); got != test.want {
			t.Errorf("%s: %s, want %s", what, got, test.want)
		}
		for when, server := range others {
			id := server.upload("cells.tif", test.content)
			listed, answer := server.listed(id), server.askThumbnail(id, "")
			if listed.HasThumbnail || answer.Code != http.StatusServiceUnavailable {
				t.Errorf("%s, %s: %v, and the route has %d", what, when, listed.HasThumbnail, answer.Code)
			}
		}
	}
	// If one of the channels has something in the middle, the slice in the middle is not empty.
	for channel, want := range []string{
		"2x2: #000000 #000000 #000000 #00ffff", "2x2: #00ffff #000000 #000000 #000000",
	} {
		planes := slices.Repeat([]uint16{9, 9, 9, 0}, 6) // two channels in each of three slices
		copy(planes[8:], make([]uint16, 8))
		copy(planes[8+4*channel:], [][]uint16{{0, 0, 0, 9}, {9, 0, 0, 0}}[channel])
		id := server.upload("cells.tif", testOmeTIFFStackBytes(t, 2, 2, 3, 2, []string{"a", "b"}, planes))
		if got := lensTestColors(server.thumbnail(id)); got != want {
			t.Errorf("something in channel %d: %s, want %s", channel, got, want)
		}
	}
	// Without a colour the PNG has none either, and is smaller.
	picture := server.thumbnail(server.upload("cells.tif", lensTestTIFF(newLensTestPage(600, 2))))
	if _, isGray := picture.(*image.Gray); !isGray {
		t.Errorf("a file without colours has a small picture of the type %T", picture)
	}
	// Where the slices have a single row the viewer shows them from the side, 2.5 times as thick as a pixel is
	// wide.
	thin := testOmeTIFFStackBytes(t, 2, 1, 4, 1, []string{"GFP"}, slices.Repeat([]uint16{0, 9}, 4))
	want := "2x10:" + strings.Repeat(" #000000 #00ffff", 10)
	if got := lensTestColors(server.thumbnail(server.upload("cells.tif", thin))); got != want {
		t.Errorf("a stack of rows: %s, want %s", got, want)
	}
}

func TestChannelsWithoutColoursHaveThoseOfTheViewer(t *testing.T) {
	text, err := os.ReadFile("../../../../engine/crates/lens-core/src/color/mod.rs")
	if err != nil {
		t.Fatal(err)
	}
	_, colors, _ := strings.Cut(string(text), "pub const CHANNEL_COLORS: [Rgb; 8] = [")
	var first []string
	for line := range strings.Lines(colors) {
		var red, green, blue uint8
		count, _ := fmt.Sscanf(strings.TrimSpace(line), "Rgb([0x%x, 0x%x, 0x%x]),", &red, &green, &blue)
		if count == 3 {
			first = append(first, fmt.Sprintf("#%02x%02x%02x", red, green, blue))
		}
	}
	if len(first) != 8 || !slices.Equal(first[:lensThumbnailChannels], lensFirstColors[:]) {
		t.Errorf("the channels have the colours %q, and in the viewer %q", lensFirstColors, first)
	}

	// Each pixel is bright in one channel.
	light := func(attributes string, channel int) lensTestLight {
		samples := make([]byte, 4)
		samples[channel] = 255
		return lensTestLight{attributes, samples}
	}
	const grey = `Color="-2139062017"`
	deep := testOmeTIFFStackBytes(t, 4, 1, 1, 3, make([]string, 3), []uint16{9, 0, 0, 0, 0, 9, 0, 0, 0, 0, 9, 0})
	deep = bytes.ReplaceAll(deep, []byte(`Color="16777215"`), bytes.Repeat([]byte(" "), len(`Color="16777215"`)))
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	for what, test := range map[string]struct {
		content []byte
		want    string
	}{
		"three with names": {
			lensTestLights(light(`Name="a"`, 0), light(`Name="b"`, 1), light(`Name="c"`, 2)),
			"4x1: #1e90ff #00ff66 #ff3b3b #000000",
		},
		"four": {
			lensTestLights(light("", 0), light("", 1), light("", 2), light("", 3)),
			"4x1: #1e90ff #00ff66 #ff3b3b #000000",
		},
		"one has a colour in the file": {
			lensTestLights(light("", 0), light(lensTestRed, 1), light("", 2)), "4x1: #1e90ff #ff0000 #00ff66 #000000",
		},
		"two": {lensTestLights(light("", 0), light("", 1)), "4x1: #1e90ff #00ff66 #000000 #000000"},
		// Many programs write a photo like that.
		"three of 8 bits": {
			lensTestLights(light("", 0), light("", 1), light("", 2)), "4x1: #ff0000 #00ff00 #0000ff #000000",
		},
		"three of 16 bits": {deep, "4x1: #1e90ff #00ff66 #ff3b3b #000000"},
		// Two would hide each other.
		"nothing but grey": {lensTestLights(light(grey, 0), light(grey, 1)), "4x1: #ffffff #000000 #000000 #000000"},
	} {
		if got := lensTestColors(server.thumbnail(server.upload("cells.tif", test.content))); got != test.want {
			t.Errorf("%s: %s, want %s", what, got, test.want)
		}
	}
}

func TestThreeChannelsAreAColourPictureIfTheyAreOneInTheViewer(t *testing.T) {
	isOne := func(meaning string, planes int64, names string, colors ...string) bool {
		channels := make([]lensChannel, 0, lensThumbnailChannels+1)
		for name := range strings.SplitSeq(names, "|") {
			channels = append(channels, lensChannel{Name: name})
		}
		for i, color := range colors {
			channels[i].Color = color
		}
		picture := &lensPicture{number: samples.Uint8, facts: lensFacts{Semantics: meaning, Channels: channels}}
		picture.grids = []lensGrid{{shape: [5]int64{1, int64(len(channels)), planes, 1, 1}}}
		return picture.isColorPicture()
	}
	// The names are those of the engine's own test: first those of colour pictures, then all others.
	text, err := os.ReadFile("../../../../engine/crates/lens-core/src/names.rs")
	if err != nil {
		t.Fatal(err)
	}
	_, lists, _ := strings.Cut(string(text), "fn a_colour_picture_has_no_names_or_numbers_or_those_of_its_colours()")
	for _, want := range []bool{true, false} {
		var list string
		_, lists, _ = strings.Cut(lists, "for names in [")
		list, lists, _ = strings.Cut(lists, "] {")
		found := regexp.MustCompile(`"(.*?)"`).FindAllStringSubmatch(list, -1)
		if len(found) < 10 {
			t.Errorf("the engine tests only %q", found)
		}
		for _, names := range found {
			if got := isOne("", 1, names[1]); got != want {
				t.Errorf("channels with the names %q are a colour picture: %t, want %t", names[1], got, want)
			}
		}
	}
	for _, test := range []struct {
		meaning string
		planes  int64
		colors  []string
		want    bool
	}{
		{"", 1, lensPureColors[:], true}, {"", 1, []string{"", "#00ff00", ""}, true},
		{"", 1, []string{"", "#00fe00", ""}, false}, {"", 1, []string{"", "#ff0000", ""}, false},
		// Those of a stack are stains if they have colours, and so are those with a contrast.
		{"", 2, nil, true}, {"", 2, lensPureColors[:], false},
		{lensIntensity, 1, nil, true}, {lensIntensity, 1, lensPureColors[:], false},
		{lensLabels, 1, nil, false},
	} {
		if got := isOne(test.meaning, test.planes, "||", test.colors...); got != test.want {
			t.Errorf("%q, %d planes in the colours %q: a colour picture is %t, want %t",
				test.meaning, test.planes, test.colors, got, test.want)
		}
	}
}

func TestASmallPictureIsMadeOfTheCoarsestLevelThatIsLargeEnough(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	for _, test := range []struct {
		sides []int // the longer side of each level
		want  uint8
	}{
		{[]int{2048, 1024, 512, 256}, 30}, {[]int{2048, 1024, 511}, 20}, {[]int{300, 150}, 10},
	} {
		wide, high := make([]lensTestPage, len(test.sides)), make([]lensTestPage, len(test.sides))
		for i, side := range test.sides {
			// Every level has a brightness of its own.
			samples := bytes.Repeat([]byte{byte(10 * (i + 1))}, side*(side/2))
			wide[i] = lensTestPage{width: side, height: side / 2, samples: samples, isReduced: i > 0}
			high[i] = lensTestPage{width: side / 2, height: side, samples: samples, isReduced: i > 0}
		}
		side := min(test.sides[0], thumbnailMaxDimension)
		for size, pages := range map[image.Point][]lensTestPage{{side, side / 2}: wide, {side / 2, side}: high} {
			picture := server.thumbnail(server.upload("slide.tif", lensTestTIFF(pages...)))
			if got := lensTestGrey(picture, 1, 1); picture.Bounds().Size() != size || got != test.want {
				t.Errorf("%v: a pixel of %v is %d, want one of %v with %d",
					test.sides, picture.Bounds().Size(), got, size, test.want)
			}
		}
	}
}

func TestTheImageServiceStillDrawsWhereItCan(t *testing.T) {
	var asked atomic.Int64
	service := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/thumbnail" {
			asked.Add(1)
		}
		w.Header().Set("Content-Type", "image/png")
		_, _ = w.Write(testPNGBytes(t, 9, 9))
	}))
	defer service.Close()
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF, lensFormatPNG, lensFormatConverted),
		func(deps *ServerDeps) { deps.ImageServiceURL = service.URL })
	page := lensTestTIFF(newLensTestPage(8, 8))
	const width, rows = 16384, lensPartsBytes/2/16384 + 1 // More than half of what is kept.
	poster, copied := lensTestPoster(t, width, rows), lensTestTIFF(
		lensTestPage{width: width, height: rows, samples: []byte("its copy")},
		lensTestPage{width: width / 64, height: rows / 64, isReduced: true},
	)
	for what, test := range map[string]struct {
		name              string
		content, copied   []byte
		width, rows       int
		first             string // the interaction before there is a copy, if it is drawn then
		interaction, then string
		isAsked           bool
	}{
		"a stack": {"cells.tif", page, page, 8, 8, "frames", "z_scrub", "", true},
		"a file that nobody reads": {"cells.nd2", []byte("what a microscope wrote"), page, 8, 8,
			"", "z_scrub", "", true},
		"a photo":  {"photo.png", testPNGBytes(t, 8, 8), page, 8, 8, "static", "static", "?v=2", false},
		"a poster": {"poster.png", poster, copied, width, rows, "static", "static", "", true},
	} {
		id := server.upload(test.name, test.content)
		address := "/v2/resources/" + id + "/thumbnail"
		isDrawn := test.first != ""
		if listed := server.listed(id); listed.HasThumbnail != isDrawn ||
			isDrawn && (listed.ThumbnailInteraction != test.first || listed.ThumbnailURL != address+"?v=2") {
			t.Errorf("%s without a copy: %q %q", what, listed.ThumbnailInteraction, listed.ThumbnailURL)
		}
		before := asked.Load()
		if isDrawn {
			server.thumbnail(id)
		}
		if asked.Load() != before {
			t.Errorf("%s without a copy: the image service was asked", what)
		}
		info := derivativeViewerInfoForTest(1, 1, 1, test.rows, test.width, 512)
		server.copied(id, "bioio", "uint8", info, test.copied)
		listed := server.listed(id)
		if listed.ThumbnailInteraction != test.interaction || listed.ThumbnailURL != address+test.then {
			t.Errorf("%s: %q %q, want %q with %q", what, listed.ThumbnailInteraction, listed.ThumbnailURL,
				test.interaction, test.then)
		}
		if size := server.thumbnail(id).Bounds().Size(); (size == image.Pt(9, 9)) != test.isAsked {
			t.Errorf("%s: %v pixels", what, size)
		}
		if isAsked := asked.Load() > before; isAsked != test.isAsked {
			t.Errorf("%s: the image service was asked = %v", what, isAsked)
		}
	}

	// Without the service a poster is drawn from its own samples, although there is a copy of it.
	server = newLensTestServer(t, withLensTestFormats(lensFormatPNG, lensFormatConverted))
	id := server.upload("poster.png", poster)
	server.copied(id, "bioio", "uint8", derivativeViewerInfoForTest(1, 1, 1, rows, width, 512), copied)
	if got := lensTestGrey(server.thumbnail(id), 1, 1); got != 7 {
		t.Errorf("a pixel of a poster with a copy is %d, want 7", got)
	}
}

// Fifty photos in a list would push out what is kept for those who look at pictures.
func TestAPhotoForASmallPictureIsNotKept(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatPNG, lensFormatTIFF))
	const width = 16384
	id := server.upload("poster.png", lensTestPoster(t, width, lensMaxRasterBytes/width)) // the largest one
	for _, step := range []struct {
		what    string
		do      func()
		decoded uint32
	}{
		{"a small picture", func() { server.thumbnail(id) }, 1},
		{"the same again", func() { server.thumbnail(id) }, 0},
		{"the photo itself", func() { server.document(id) }, 1},
		{"a small picture of a photo that is open", func() { server.thumbnail(id) }, 0},
	} {
		if decoded := lensTestCollected(step.do); decoded != step.decoded {
			t.Errorf("%s: decoded %d times, want %d", step.what, decoded, step.decoded)
		}
	}
	if used := server.engine.memory.used; used != 0 || !server.engine.rasterWork.TryAcquire(lensRasterWorkBytes) {
		t.Errorf("some memory did not come back, and %d bytes are still counted", used)
	}
	server.engine.rasterWork.Release(lensRasterWorkBytes)
	// Nor is one that has the name of a TIFF.
	id = server.upload("photo.tif", lensTestPoster(t, 6000, 3000))
	server.thumbnail(id)
	if decoded := lensTestCollected(func() { server.document(id) }); decoded != 1 {
		t.Errorf("a photo with another name was decoded %d times when somebody opened it", decoded)
	}
}

func TestTheStripsForASmallPictureAreNotKept(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	server.engine.parts = bytecache.New[lensPartKey](5 << 20)
	page := newLensTestPage(1024, 1024)
	page.isPacked = true
	id := server.upload("cells.tif", lensTestTIFF(page))
	info, err := os.Stat(server.stored(id))
	if err != nil {
		t.Fatal(err)
	}
	strip := lensPartKey{version: lensVersion(server.digest(id), info, false)}
	look := func() (isUnpacked bool) {
		if _, err := server.engine.kept(t.Context(), strip, 0, func(context.Context) ([]byte, error) {
			isUnpacked = true
			return make([]byte, 1<<20), nil
		}); err != nil {
			t.Fatal(err)
		}
		return isUnpacked
	}
	look()
	if server.thumbnail(id); look() {
		t.Error("whoever looks at a file has to wait for it again after its small picture was drawn")
	}
	for i := range 6 {
		page.samples[i]++ // so that it is another file
		server.thumbnail(server.upload("cells.tif", lensTestTIFF(page)))
	}
	if look() {
		t.Error("what somebody looks at was pushed out by a list")
	}
}

func TestAFileThatCannotBeDrawnHasAnAnswer(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF, lensFormatPNG))
	expect := func(name, id string) {
		t.Helper()
		// Nothing but the header is read for a list, and of a TIFF not even that.
		if listed := server.listed(id); !listed.HasThumbnail {
			t.Errorf("%s: a list says that it has none", name)
		}
		const want = `{"error":"thumbnail is unavailable for this resource"}`
		answer := server.askThumbnail(id, "")
		got := strings.TrimSpace(answer.Body.String())
		if answer.Code != http.StatusUnsupportedMediaType || got != want {
			t.Errorf("%s: %d with %d bytes, want 415 %s", name, answer.Code, len(got), want)
		}
	}
	photo, figure := testJPEGBytes(t, 60, 45), testPNGBytes(t, 60, 45)
	for name, content := range map[string][]byte{
		"damaged.tif": []byte("II*\x00\xff\xff\xff\xff and no more"),
		"cut.jpg":     photo[:len(photo)-2],
		"cut.png":     figure[:len(figure)-30],
	} {
		expect(name, server.upload(name, content))
	}

	// All of its samples are there, but they are too many, and it has no coarser level.
	page := lensTestPage{width: 1 << 14, height: lensThumbnailBytes>>14 + 1}
	slide := lensTestTIFF(page)
	id := server.upload("slide.tif", slide)
	if err := os.Truncate(server.stored(id), int64(len(slide)+page.width*page.height)); err != nil {
		t.Fatal(err)
	}
	server.accept(id)
	expect("a large slide", id)

	large := lensTestGreyPNG(t, 6000, 3000, 7)
	id = server.upload("large.png", large[:len(large)-1000])
	for i := range uint32(2) {
		if decoded := lensTestCollected(func() { expect("a large photo", id) }); decoded != 1-i {
			t.Errorf("request %d for a damaged photo decoded it %d times", i+1, decoded)
		}
	}
}

func TestEveryPhotoThatTheViewerOpensHasASmallPicture(t *testing.T) {
	glass := image.NewNRGBA(image.Rect(0, 0, 3, 1))
	lensTestPixels(glass, color.NRGBA{255, 0, 0, 255}, color.NRGBA{255, 0, 0, 0}, color.NRGBA{0, 0, 0, 51})
	white := lensTestPixels(image.NewGray(image.Rect(0, 0, 8, 8)))
	draw.Draw(white.(draw.Image), white.Bounds(), image.White, image.Point{}, draw.Src)
	plain := lensTestEncoded(t, ".jpg", white)
	for when, server := range map[string]*lensTestServer{
		"on": newLensTestServer(t), "off": newLensTestServer(t, withoutLensEngine),
	} {
		for what, test := range map[string]struct {
			name    string
			content []byte
			want    string // how it begins
		}{
			// Browsers show it on a page, which is white.
			"one with holes":          {"logo.png", lensTestEncoded(t, ".png", glass), "3x1: #ff0000 #ffffff #cccccc"},
			"one of 36 million":       {"photo.png", lensTestPoster(t, 6000, 6000), "512x512: #070707 #070707"},
			"one with a film behind":  {"photo.jpg", append(slices.Clone(plain), make([]byte, 500)...), "8x8: #ffffff"},
			"one with another ending": {"photo.png", plain, "8x8: #ffffff"},
		} {
			got := lensTestColors(server.thumbnail(server.upload(test.name, test.content)))
			if !strings.HasPrefix(got, test.want) {
				t.Errorf("the engine is %s, %s: %.60s, want %s", when, what, got, test.want)
			}
		}
	}
}

func TestOtherPhotosAreDrawnAsBefore(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatPNG, lensFormatJPEG))
	printed, err := os.ReadFile("../raster/testdata/cmyk.jpg")
	if err != nil {
		t.Fatal(err)
	}
	for name, content := range map[string][]byte{
		"drawing.gif": lensTestEncoded(t, ".gif", image.NewGray(image.Rect(0, 0, 9, 9))), "printed.jpg": printed,
	} {
		id := server.upload(name, content)
		listed := server.listed(id)
		if listed.ThumbnailInteraction != "static" || listed.ThumbnailURL != "/v2/resources/"+id+"/thumbnail" {
			t.Errorf("%s: %q %q", name, listed.ThumbnailInteraction, listed.ThumbnailURL)
		}
		server.thumbnail(id)
	}
}

func TestASmallPictureGoesByTheContentOfTheFile(t *testing.T) {
	const want = "2x1: #0a141e #c86432"
	photo := lensTestPixels(image.NewNRGBA(image.Rect(0, 0, 2, 1)),
		color.NRGBA{10, 20, 30, 255}, color.NRGBA{200, 100, 50, 255})
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF, lensFormatPNG))
	previous := newLensTestServer(t, withoutLensEngine)
	for name, kind := range map[string]string{"a TIFF.png": ".tif", "a TIFF.jpg": ".tif", "a PNG.tif": ".png"} {
		content := lensTestEncoded(t, kind, photo)
		id := server.upload(name, content)
		if listed := server.listed(id); listed.ThumbnailURL != "/v2/resources/"+id+"/thumbnail?v=2" {
			t.Errorf("%s: %q %q", name, listed.ThumbnailInteraction, listed.ThumbnailURL)
		}
		if got := lensTestColors(server.thumbnail(id)); got != want {
			t.Errorf("%s: %s, want %s", name, got, want)
		}
		if id := previous.upload(name, content); previous.listed(id).HasThumbnail {
			t.Errorf("%s has a small picture without the engine", name)
		}
	}
}

func TestACopyIsDrawnWithoutTheImageService(t *testing.T) {
	formats := withLensTestFormats(lensFormatConverted, lensFormatPNG)
	server := newLensTestServer(t, formats)
	others := map[string]*lensTestServer{
		"the engine is off":  newLensTestServer(t, formats, withoutLensEngine),
		"it shows no copies": newLensTestServer(t, withLensTestFormats(lensFormatPNG)),
	}
	const width, rows = 16384, lensMaxRasterBytes/16384 + 1 // The photo itself is too large.
	page := lensTestPage{width: 3, height: 1, samples: []byte{10, 30, 110}}
	level := lensTestPage{width: 512, height: 640, samples: bytes.Repeat([]byte{51}, 512*640), isReduced: true}
	for name, test := range map[string]struct {
		content, copied []byte
		width, rows     int
		want            string
	}{
		"cells.nd2": {[]byte("what a microscope wrote"), lensTestTIFF(page), 3, 1, "3x1: #000000 #333333 #ffffff"},
		"poster.png": {append(lensTestClaim(t, width, rows, 8, 0, 0), make([]byte, 1<<20)...),
			lensTestTIFF(lensTestPage{width: width, height: rows, samples: []byte("its copy")}, level),
			width, rows, "410x512: #333333"},
	} {
		info := derivativeViewerInfoForTest(1, 1, 1, test.rows, test.width, 512)
		upload := func(server *lensTestServer) (id string) {
			id = server.upload(name, test.content)
			if server.listed(id).HasThumbnail {
				t.Errorf("%s has a small picture without a copy", name)
			}
			server.copied(id, "bioio", "uint8", info, test.copied)
			return id
		}
		id := upload(server)
		if listed := server.listed(id); listed.ThumbnailURL != "/v2/resources/"+id+"/thumbnail?v=2" {
			t.Errorf("%s: %q %q", name, listed.ThumbnailInteraction, listed.ThumbnailURL)
		}
		if got := lensTestColors(server.thumbnail(id)); !strings.HasPrefix(got, test.want) {
			t.Errorf("%s: %.60s, want %s", name, got, test.want)
		}
		for when, server := range others {
			id := upload(server)
			if server.listed(id).HasThumbnail {
				t.Errorf("%s, %s: it has a small picture", name, when)
			}
			// All of the file would have to be read to compare it with its copy.
			info, err := os.Stat(server.stored(id))
			if err != nil {
				t.Fatal(err)
			}
			if _, isRead := derivativeDigestCache.get(lensVersion(server.stored(id), info, false)); isRead {
				t.Errorf("%s, %s: a list reads the file to no avail", name, when)
			}
		}
	}

	// Another copy gives another picture.
	id := server.upload("cells.nd2", []byte("what a microscope wrote"))
	for _, test := range []struct {
		samples []byte
		want    string
	}{{[]byte{0, 1, 5}, "3x1: #000000 #333333 #ffffff"}, {[]byte{5, 1, 0}, "3x1: #ffffff #333333 #000000"}} {
		page.samples = test.samples
		server.copied(id, "bioio", "uint8", derivativeViewerInfoForTest(1, 1, 1, 1, 3, 512), lensTestTIFF(page))
		if got := lensTestColors(server.thumbnail(id)); got != test.want {
			t.Errorf("%v in the copy: %s, want %s", test.samples, got, test.want)
		}
	}
}

func TestWhereAFileHasNoSampleItsSmallPictureIsBlack(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	gaps := lensTestPage{width: 4, height: 1, samples: []byte{200, 10, 30, 110}}
	gaps.texts = map[int]string{42113: "200"}
	// The second channel has no page for the slice in the middle. 0 is white, but not where there is nothing.
	first := lensTestPage{width: 3, height: 2, samples: []byte{0, 51, 255, 255, 51, 0}, isNegative: true}
	second := first
	first.texts = map[int]string{270: `<OME><Image><Pixels DimensionOrder="XYCZT" Type="uint8" SizeX="3" SizeY="2"` +
		` SizeZ="2" SizeC="2" SizeT="1"><Channel ` + lensTestRed + `/><Channel ` + lensTestBlue + `/>` +
		`<TiffData IFD="0" FirstZ="1" PlaneCount="1"/><TiffData IFD="1" FirstC="1" PlaneCount="1"/>` +
		`</Pixels></Image></OME>`}
	for want, pages := range map[string][]lensTestPage{
		"4x1: #000000 #000000 #333333 #ffffff":                 {gaps},
		"3x2: #ff0000 #cc0000 #000000 #000000 #cc0000 #ff0000": {first, second},
	} {
		if got := lensTestColors(server.thumbnail(server.upload("cells.tif", lensTestTIFF(pages...)))); got != want {
			t.Errorf("%s, want %s", got, want)
		}
	}
}

// frame asks for a frame of a small picture, and how many there are.
func (server *lensTestServer) frame(id, frame string) (drawn image.Image, count, problem string) {
	server.t.Helper()
	answer := server.askThumbnail(id, "?v=2&frame="+frame)
	if answer.Code != http.StatusOK {
		return nil, "", fmt.Sprintf("%d %s", answer.Code, strings.TrimSpace(answer.Body.String()))
	}
	drawn, err := png.Decode(answer.Body)
	if err != nil {
		server.t.Fatal(err)
	}
	return drawn, answer.Header().Get(lensFramesHeader), ""
}

func TestAListCanMoveThroughTheFrames(t *testing.T) {
	const width, height = 40, 30
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF, lensFormatPNG))
	// The third plane has the least and the greatest value of those that are shown at first.
	planes := make([]lensTestPage, 5)
	for z := range planes {
		planes[z] = lensTestPage{width: width, height: height, samples: bytes.Repeat([]byte{byte(40 * z)}, width*height)}
	}
	copy(planes[2].samples, []byte{0, 200})
	for name, description := range map[string]string{
		"slices.tif": "ImageJ=1.54f\nimages=5\nslices=5\n", "times.tif": "ImageJ=1.54f\nimages=5\nframes=5\n",
	} {
		planes[0].texts = map[int]string{270: description}
		id := server.upload(name, lensTestTIFF(planes...))
		first := server.askThumbnail(id, "")
		if got := first.Header().Get(lensFramesHeader); got != "5" {
			t.Errorf("%s: there are %q frames", name, got)
		}
		// Every frame is as bright as the picture that is there first.
		most := 200.0
		if name == "times.tif" {
			most = 255 // The first time point is empty.
		}
		for z := range planes {
			drawn, count, problem := server.frame(id, fmt.Sprint(z))
			if problem != "" || count != "5" {
				t.Fatalf("%s: frame %d: %q frames, %s", name, z, count, problem)
			}
			if got, want := lensTestGrey(drawn, 20, 20), uint8(float64(40*z)/most*255+0.5); got != want {
				t.Errorf("%s: frame %d has %d, want %d", name, z, got, want)
			}
		}
		for frame, want := range map[string]string{
			"5":  `422 {"error":"the file has no such frame"}`,
			"-1": `400 {"error":"frame must be a whole number from 0 on"}`,
			"x":  `400 {"error":"frame must be a whole number from 0 on"}`,
		} {
			if _, _, problem := server.frame(id, frame); problem != want {
				t.Errorf("%s: frame %s: %s, want %s", name, frame, problem, want)
			}
		}
	}
	for name, content := range map[string][]byte{
		"flat.tif": lensTestTIFF(newLensTestPage(width, height)),
		// The viewer shows this one from the side.
		"rows.tif": testOmeTIFFStackBytes(t, 2, 1, 4, 1, []string{"GFP"}, slices.Repeat([]uint16{0, 9}, 4)),
	} {
		if _, count, problem := server.frame(server.upload(name, content), "0"); count != "1" || problem != "" {
			t.Errorf("%s: there are %q frames, %s", name, count, problem)
		}
	}
}

// The level that a small picture is made from can have fewer slices than the file. What a list says of them has
// to be true of the file. And a frame needs nothing but its own slice.
func TestTheFramesAreThoseOfTheFile(t *testing.T) {
	type size = [5]int64
	for name, test := range map[string]struct {
		levels []size
		frames int64
		at     map[int64][2]int64 // the time point and the slice of the level
	}{
		"half as many slices": {
			[]size{{2, 1, 9, 900, 1200}, {2, 1, 4, 450, 600}, {2, 1, 2, 225, 300}}, 9,
			map[int64][2]int64{0: {0, 0}, 2: {0, 0}, 3: {0, 1}, 4: {0, 1}, 5: {0, 2}, 7: {0, 3}, 8: {0, 3}},
		},
		"one slice is left": {[]size{{3, 1, 2, 900, 1200}, {3, 1, 1, 450, 600}}, 2, map[int64][2]int64{0: {0, 0}, 1: {0, 0}}},
		"as many slices":    {[]size{{3, 1, 5, 900, 1200}, {3, 1, 5, 450, 600}}, 5, map[int64][2]int64{0: {0, 0}, 4: {0, 4}}},
		"times":             {[]size{{3, 1, 1, 900, 1200}, {3, 1, 1, 450, 600}}, 3, map[int64][2]int64{0: {0, 0}, 2: {2, 0}}},
	} {
		picture := &lensPicture{number: samples.Uint8, order: binary.LittleEndian, together: 1, spacing: [3]float64{1, 1, 1}}
		for _, level := range test.levels {
			picture.grids = append(picture.grids, lensGrid{level, level})
		}
		var seen [][2]int64
		picture.read = func(_ context.Context, level int, first, size [5]int64, into []byte) error {
			if level != 1 {
				t.Errorf("%s: level %d is read", name, level)
			}
			if at := [2]int64{first[0], first[2]}; !slices.Contains(seen, at) {
				seen = append(seen, at)
			}
			for i := range into {
				into[i] = byte(i)
			}
			return nil
		}
		shown, frames, err := picture.thumbnail(t.Context(), 2, lensAsStored)
		if err != nil || frames.Count != test.frames {
			t.Errorf("%s: %d frames, want %d, %v", name, frames.Count, test.frames, err)
			continue
		}
		for number, want := range test.at {
			seen = nil
			frame, err := picture.frame(t.Context(), number, frames)
			if err != nil || !slices.Equal(seen, [][2]int64{want}) {
				t.Errorf("%s: frame %d shows %v, want %v, %v", name, number, seen, want, err)
				continue
			}
			if got, want := frame.Bounds(), shown.Bounds(); got != want {
				t.Errorf("%s: frame %d is %v large, and the first picture %v", name, number, got, want)
			}
		}
	}
}

func TestAFileWithArraysHasASmallPictureIfThereIsOneInIt(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormats...))
	off := newLensTestServer(t, withLensTestFormats(lensFormats...), withoutLensEngine)
	for name, content := range map[string][]byte{
		"cells.h5": lensTestHDF5(t, "cells"), "brain.ims": lensTestHDF5(t, "imaris"), "tables.h5": lensTestHDF5(t, "tables"),
	} {
		id := server.upload(name, content)
		if got := server.listed(id); !got.HasThumbnail || got.ThumbnailInteraction != "frames" {
			t.Errorf("%s: a list says %v %q", name, got.HasThumbnail, got.ThumbnailInteraction)
		}
		// A list looks into no file, since it can have hundreds of them. So only the route finds out that there
		// is nothing but tables in one.
		if answer := server.askThumbnail(id, ""); (answer.Code == http.StatusOK) != (name != "tables.h5") {
			t.Errorf("%s: %d %s", name, answer.Code, answer.Body)
		}
		if kept := len(server.engine.arrays.kept) + len(server.engine.openArrays.kept); kept > 0 {
			t.Errorf("%s: what is in it is kept, which may push out the files that people look at", name)
		}
		if got := off.listed(off.upload(name, content)); got.HasThumbnail {
			t.Errorf("%s: without the engine a list says that there is a small picture", name)
		}
	}
}
