package httpapi

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"math"
	"net/http"
	"net/http/httptest"
	"testing"
)

// lensTestDirections are the 48 ways in which the axes of a volume can run through a patient. Each
// matrix is a little oblique, as scans are.
func lensTestDirections(yield func(name string, affine [12]float64) bool) {
	const ends = "RLAPSI"
	for _, world := range [][3]int{{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}} {
		for signs := range 8 {
			affine, name := [12]float64{}, ""
			for axis, row := range world {
				isFalling := signs >> axis & 1
				name += ends[2*row+isFalling : 2*row+isFalling+1]
				for other := range 3 {
					affine[4*other+axis] = 0.1 * float64(1+axis+other)
				}
				affine[4*row+axis] = 2 - 4*float64(isFalling)
			}
			if !yield(name, affine) {
				return
			}
		}
	}
}

// Whoever goes to the right or up in a thumbnail has to come to the right, the front or the head of
// the patient: to the one of them that this side of a slice is for.
func TestAnUprightPlaneHasTheLeftOnTheLeftAndTheHeadOrTheFrontAtTheTop(t *testing.T) {
	const width, height = 5, 7
	count := 0
	for name, affine := range lensTestDirections {
		count++
		upright := (&lensSpace{IndexToWorld: affine, Frame: "patient"}).upright()
		size := upright.size(width, height)
		samples := map[image.Point]image.Point{}
		for y := range height {
			for x := range width {
				samples[upright.place(x, y, width, height)] = image.Pt(x, y)
			}
		}
		if len(samples) != size.X*size.Y {
			t.Fatalf("%s: %d places for %d pixels", name, len(samples), size.X*size.Y)
		}
		middle := image.Pt(size.X/2, size.Y/2)
		// along is the way through the patient from one pixel to another.
		along := func(from, to image.Point) (way [3]float64) {
			step := samples[to].Sub(samples[from])
			for row := range way {
				way[row] = affine[4*row]*float64(step.X) + affine[4*row+1]*float64(step.Y)
			}
			return way
		}
		mostly := func(way [3]float64) (axis int) {
			for row := range way {
				if math.Abs(way[row]) > math.Abs(way[axis]) {
					axis = row
				}
			}
			return axis
		}
		right := along(middle, middle.Add(image.Pt(1, 0)))
		up := along(middle, middle.Sub(image.Pt(0, 1)))
		if !(right[mostly(right)] > 0 && up[mostly(up)] > 0 && mostly(up) > mostly(right)) {
			t.Errorf("%s: %v to the right, %v up", name, right, up)
		}
	}
	if count != 48 {
		t.Fatalf("%d ways", count)
	}
}

// lensTestMarked is a volume of 3 × 2 × 1 samples of which the first one is bright.
func lensTestMarked(affine [12]float64) lensTestNifti {
	return lensTestNifti{
		dims: []int64{3, 2, 1}, datatype: 2, samples: []byte{200, 0, 0, 0, 0, 0},
		sform: 1, srow: affine,
	}
}

func (server *lensTestServer) thumbnail(id string) image.Image {
	server.t.Helper()
	request := httptest.NewRequest(http.MethodGet, "/v2/resources/"+id+"/thumbnail", nil)
	answer := server.send(request, lensTestUser, lensTestOrg)
	picture, err := png.Decode(answer.Body)
	if answer.Code != http.StatusOK || err != nil {
		server.t.Fatalf("thumbnail = %d %v", answer.Code, err)
	}
	return picture
}

// lensTestSeen is the size of a picture and the place of its only bright pixel.
func lensTestSeen(t *testing.T, picture image.Image) string {
	t.Helper()
	var bright []image.Point
	size := picture.Bounds().Size()
	for y := range size.Y {
		for x := range size.X {
			if color.GrayModel.Convert(picture.At(x, y)).(color.Gray).Y > 0 {
				bright = append(bright, image.Pt(x, y))
			}
		}
	}
	return fmt.Sprint(size, bright)
}

func TestAThumbnailLiesAsTheViewerThatOpensTheFileShowsIt(t *testing.T) {
	affines := map[string][12]float64{}
	for name, affine := range lensTestDirections {
		affines[name] = affine
	}
	const stored = "(3,2) [(0,0)]"
	wants := map[string]string{
		"RPI": stored,
		"RAS": "(3,2) [(0,1)]",
		"LAS": "(3,2) [(2,1)]",
		"LPS": "(3,2) [(2,0)]",
		"PIR": "(3,2) [(2,0)]",
		"ASL": "(3,2) [(0,1)]",
		"SAL": "(2,3) [(0,2)]",
		"IPL": "(2,3) [(1,0)]",
	}
	engine := newLensTestServer(t)
	others := map[string]*lensTestServer{
		"the engine is off":      newLensTestServer(t, func(deps *ServerDeps) { deps.LensEngineEnabled = false }),
		"it opens no such files": newLensTestServer(t, withLensTestFormats(lensFormatOMEZarr)),
	}
	for name, want := range wants {
		file := lensTestMarked(affines[name])
		for version := 1; version <= 2; version++ {
			content := file.write(t, version)
			for ending, content := range map[string][]byte{".nii": content, ".nii.gz": lensTestGzip(t, content)} {
				title := fmt.Sprintf("%s, version %d%s", name, version, ending)
				if got := lensTestSeen(t, engine.thumbnail(engine.upload("scan"+ending, content))); got != want {
					t.Errorf("%s: %s, want %s", title, got, want)
				}
			}
		}
		for when, server := range others {
			if got := lensTestSeen(t, server.thumbnail(server.upload("scan.nii", file.write(t, 1)))); got != stored {
				t.Errorf("%s, %s: %s, want %s", name, when, got, stored)
			}
		}
	}
}

func TestAThumbnailOfAPackedFileStaysAsStoredWithoutTheCache(t *testing.T) {
	t.Setenv("ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE", "false")
	server := newLensTestServer(t)
	// The first axis runs to the left, and the second to the back.
	plain := lensTestMarked([12]float64{0: -1, 5: -1, 10: 1}).write(t, 1)
	for name, test := range map[string]struct {
		content []byte
		want    string
	}{
		"scan.nii":    {plain, "(3,2) [(2,0)]"},
		"scan.nii.gz": {lensTestGzip(t, plain), "(3,2) [(0,0)]"},
	} {
		if got := lensTestSeen(t, server.thumbnail(server.upload(name, test.content))); got != test.want {
			t.Errorf("%s: %s, want %s", name, got, test.want)
		}
	}
}

func TestAThumbnailStaysAsStoredIfTheFileDoesNotSayWhereLeftIs(t *testing.T) {
	left := [12]float64{0: -1, 5: 1, 10: 1}
	nothing := lensTestMarked(left)
	nothing.sform = 0
	matrix := lensTestMarked(left)
	matrix.intent = 3002
	for name, header := range map[string][]byte{
		"no orientation":   nothing.write(t, 1),
		"not a volume":     matrix.write(t, 2),
		"not a header":     bytes.Repeat([]byte{7}, 400),
		"nothing at all":   nil,
		"half of a header": nothing.write(t, 1)[:200],
	} {
		if got := lensUprightOf(header); got != (lensUpright{}) {
			t.Errorf("%s: %+v", name, got)
		}
	}
	if got := lensUprightOf(lensTestMarked(left).write(t, 1)); got == (lensUpright{}) {
		t.Error("with an orientation it stays as well")
	}
}
