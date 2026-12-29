package httpapi

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/coarse"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// lensTestLevel is a level as the metadata of a store describes it.
type lensTestLevel struct {
	path               string
	scale, translation [5]float64
	shape, chunk       [5]int64
	number, endian     string
}

// levels reads the metadata of a document the way a Zarr reader does.
func (server *lensTestServer) levels(document lensDocument) (kind string, levels []lensTestLevel) {
	server.t.Helper()
	within := ""
	if document.Image != "" {
		within = document.Image + "/"
	}
	var group struct {
		Attributes struct {
			OME struct {
				Multiscales []struct {
					Type     string
					Datasets []struct {
						Path                      string
						CoordinateTransformations []struct {
							Type        string
							Scale       [5]float64
							Translation [5]float64
						}
					}
				}
			}
		}
	}
	server.parse(document, within+"zarr.json", &group)
	multiscale := group.Attributes.OME.Multiscales[0]
	for _, dataset := range multiscale.Datasets {
		level := server.array(document, within+dataset.Path)
		for _, transform := range dataset.CoordinateTransformations {
			switch transform.Type {
			case "scale":
				level.scale = transform.Scale
			case "translation":
				level.translation = transform.Translation
			}
		}
		levels = append(levels, level)
	}
	return multiscale.Type, levels
}

// array reads the metadata of an array.
func (server *lensTestServer) array(document lensDocument, path string) lensTestLevel {
	server.t.Helper()
	var array struct {
		Shape     [5]int64
		DataType  string `json:"data_type"`
		ChunkGrid struct {
			Configuration struct {
				ChunkShape [5]int64 `json:"chunk_shape"`
			}
		} `json:"chunk_grid"`
		Codecs []struct{ Configuration struct{ Endian string } }
	}
	server.parse(document, path+"/zarr.json", &array)
	return lensTestLevel{
		path: path, shape: array.Shape, chunk: array.ChunkGrid.Configuration.ChunkShape,
		number: array.DataType, endian: array.Codecs[0].Configuration.Endian,
	}
}

func (server *lensTestServer) parse(document lensDocument, path string, into any) {
	server.t.Helper()
	if err := json.Unmarshal([]byte(document.Metadata[path]), into); err != nil {
		server.t.Fatalf("%s: %v", path, err)
	}
}

// read puts all chunks of a level together, in the order c t z y x.
func (server *lensTestServer) read(id string, document lensDocument, level lensTestLevel, bytes int64) []byte {
	server.t.Helper()
	shape := level.shape
	array := make([]byte, shape[0]*shape[1]*shape[2]*shape[3]*shape[4]*bytes)
	for index := range lensTestIndices(shape, level.chunk) {
		chunk := server.object(id, document, fmt.Sprintf(
			"%s/c/%d/%d/%d/%d/%d", level.path, index[0], index[1], index[2], index[3], index[4]))
		copyLensTestChunk(server.t, array, chunk, index, shape, level.chunk, bytes)
	}
	return array
}

// lensTestReduced computes a coarser level the slow way: sample by sample, from all of level 0.
func lensTestReduced(base []int16, shape [5]int64, factor [3]int64, choose func([]int16) int16) []int16 {
	var out []int16
	size := [3]int64{shape[4], shape[3], shape[2]}
	for volume := range shape[0] * shape[1] {
		in := base[volume*size[0]*size[1]*size[2]:]
		for z := int64(0); z < size[2]; z += factor[2] {
			for y := int64(0); y < size[1]; y += factor[1] {
				for x := int64(0); x < size[0]; x += factor[0] {
					var covered []int16
					for k := z; k < min(z+factor[2], size[2]); k++ {
						for j := y; j < min(y+factor[1], size[1]); j++ {
							at := (k*size[1] + j) * size[0]
							covered = append(covered, in[at+x:at+min(x+factor[0], size[0])]...)
						}
					}
					out = append(out, choose(covered))
				}
			}
		}
	}
	return out
}

func lensTestMean(covered []int16) int16 {
	sum := 0
	for _, value := range covered {
		sum += int(value)
	}
	return int16(math.Floor(float64(sum)/float64(len(covered)) + 0.5))
}

func lensTestMode(covered []int16) int16 {
	counts := map[int16]int{}
	best := covered[0]
	for _, value := range covered {
		counts[value]++
	}
	for value, count := range counts {
		if count > counts[best] || count == counts[best] && value < best {
			best = value
		}
	}
	return best
}

func TestLensCoarserLevelsAreComputedFromTheFile(t *testing.T) {
	server := newLensTestServer(t)
	// Two time points and two channels of thick slices. The rows are long enough for a level to
	// have several chunks along x, and small enough for one test.
	shape := [5]int64{2, 2, 23, 101, 611}
	base := make([]int16, 2*2*23*101*611)
	raw := make([]byte, 2*len(base))
	for i := range base {
		base[i] = int16((i*7919)%5 - 2)
		if i%3 == 0 {
			base[i] = int16(i % 1999)
		}
		binary.BigEndian.PutUint16(raw[2*i:], uint16(base[i]))
	}
	id := server.upload("scan.nii", lensTestNifti{
		order: binary.BigEndian, datatype: 4, dims: []int64{611, 101, 23, 2, 2},
		pixdim: [8]float64{1, 0.5, 0.5, 2}, units: 2, samples: raw,
	}.write(t, 1))

	wants := []struct {
		factor [3]int64
		shape  [5]int64
	}{
		{[3]int64{1, 1, 1}, shape},
		{[3]int64{2, 2, 1}, [5]int64{2, 2, 23, 51, 306}},
		{[3]int64{4, 4, 1}, [5]int64{2, 2, 23, 26, 153}},
		{[3]int64{8, 8, 2}, [5]int64{2, 2, 12, 13, 77}},
	}
	for _, test := range []struct {
		semantics, kind string
		choose          func([]int16) int16
	}{
		{"", "mean", lensTestMean},
		{"intensity", "mean", lensTestMean},
		{"labels", "mode", lensTestMode},
	} {
		document := server.picture(id, "lens?semantics="+test.semantics)
		if got := document.Ultra.Semantics; got != test.semantics {
			t.Errorf("semantics = %q, want %q", got, test.semantics)
		}
		kind, levels := server.levels(document)
		if kind != test.kind || len(levels) != len(wants) {
			t.Fatalf("%q has %d levels of the kind %q, want %d of %q", test.semantics, len(levels), kind, len(wants), test.kind)
		}
		for i, level := range levels {
			want := wants[i]
			path := "0"
			if i > 0 {
				path = fmt.Sprintf("%s/%d", test.kind, i)
			}
			if level.path != path || level.shape != want.shape || level.number != "int16" {
				t.Fatalf("level %d = %+v, want %v at %s", i, level, want.shape, path)
			}
			for axis, distance := range [3]float64{0.5, 0.5, 2} {
				factor := float64(want.factor[axis])
				if level.scale[4-axis] != distance*factor || level.translation[4-axis] != distance*(factor-1)/2 {
					t.Errorf("level %d: scale %v, translation %v", i, level.scale, level.translation)
				}
			}
			var order binary.ByteOrder = binary.LittleEndian
			if i == 0 {
				order = binary.BigEndian
			}
			if (level.endian == "big") != (order == binary.BigEndian) {
				t.Errorf("level %d is %s-endian", i, level.endian)
			}
			got := server.read(id, document, level, 2)
			for at, sample := range lensTestReduced(base, shape, want.factor, test.choose) {
				if value := int16(order.Uint16(got[2*at:])); value != sample {
					t.Fatalf("%s, level %d, sample %d = %d, want %d", test.semantics, i, at, value, sample)
				}
			}
		}
	}
}

// Where one sample stands for thousands, not even a single row of a level is made at once.
func TestLensPutsTheRowsOfAVeryWidePictureTogether(t *testing.T) {
	shape := [5]int64{1, 1, 1, 5, 600_000}
	base := make([]int16, lensBoxSize(shape))
	raw := make([]byte, 2*len(base))
	for i := range base {
		base[i] = int16(i / 1000 * (i % 7))
		binary.LittleEndian.PutUint16(raw[2*i:], uint16(base[i]))
	}
	picture := &lensPicture{
		number: samples.Int16, order: binary.LittleEndian, together: 1, spacing: [3]float64{1, 1, 1},
		grids: []lensGrid{{shape: shape, chunk: shape}},
		read: func(_ context.Context, _ int, first, size [5]int64, into []byte) error {
			lensCopyBox(into, size, [5]int64{}, raw, shape, first, size, 2)
			return nil
		},
	}
	for rule, choose := range map[coarse.Rule]func([]int16) int16{
		coarse.Average: lensTestMean, coarse.MostFrequent: lensTestMode,
	} {
		levels := picture.computed(rule)
		smallest := levels[len(levels)-1]
		if columns, rows, _ := picture.bandSize(smallest); columns >= smallest.shape[4] || rows != 1 {
			t.Fatalf("%d of %d columns and %d rows are made at once", columns, smallest.shape[4], rows)
		}
		got, err := picture.readChunk(t.Context(), smallest, [5]int64{})
		if err != nil {
			t.Fatal(err)
		}
		want := lensTestReduced(base, shape, *smallest.factor, choose)
		if len(got) != 2*len(want) {
			t.Fatalf("%s has %d bytes for %d samples", smallest.path, len(got), len(want))
		}
		for at, sample := range want {
			if value := int16(binary.LittleEndian.Uint16(got[2*at:])); value != sample {
				t.Fatalf("%s, sample %d = %d, want %d", smallest.path, at, value, sample)
			}
		}
	}
}

// TestLensReadsAnyBoxOfAFile compares boxes of all kinds with the samples one by one: whole
// rows, most of a row, and a small part of it.
func TestLensReadsAnyBoxOfAFile(t *testing.T) {
	// With two bytes a sample, the first has short planes, the second short rows, and the third neither.
	const short, most = lensShortRow / 2, lensBandBytes / lensShortRow
	planes, rows, long := [5]int64{3, 2, 7, 9, 40}, [5]int64{2, 2, 3, 9, short}, [5]int64{2, 1, 3, 5, short + 1}
	// Of these there are more than are read at once.
	manyPlanes, manyRows := [5]int64{1, 1, most + 3, 4, short / 4}, [5]int64{1, 1, 2, most + 3, short}
	for _, test := range []struct{ shape, first, size [5]int64 }{
		{planes, [5]int64{}, planes},
		{planes, [5]int64{1, 1, 2, 3, 0}, [5]int64{2, 1, 4, 5, 40}},
		{planes, [5]int64{0, 1, 6, 8, 1}, [5]int64{1, 1, 1, 1, 39}},
		{planes, [5]int64{2, 0, 1, 1, 5}, [5]int64{1, 2, 3, 8, 20}},
		{planes, [5]int64{0, 0, 0, 0, 33}, [5]int64{3, 2, 7, 9, 7}},
		{planes, [5]int64{2, 1, 6, 8, 39}, [5]int64{1, 1, 1, 1, 1}},
		{rows, [5]int64{}, rows},
		{rows, [5]int64{1, 0, 1, 2, 0}, [5]int64{1, 2, 2, 6, short}},
		{rows, [5]int64{0, 1, 0, 3, 77}, [5]int64{2, 1, 3, 5, 1}},
		{long, [5]int64{1, 0, 0, 1, 700}, [5]int64{1, 1, 3, 4, 3}},
		{long, [5]int64{0, 0, 1, 0, 100}, [5]int64{2, 1, 2, 5, short / 2}},
		{manyPlanes, [5]int64{0, 0, 1, 1, 9}, [5]int64{1, 1, most + 2, 2, 2}},
		{manyPlanes, [5]int64{0, 0, 2, 0, 0}, [5]int64{1, 1, most + 1, 4, short / 4}},
		{manyRows, [5]int64{0, 0, 0, 0, 1000}, [5]int64{1, 1, 2, most + 3, 1}},
		{manyRows, [5]int64{0, 0, 1, 1, 100}, [5]int64{1, 1, 1, most + 2, short / 2}},
	} {
		shape, first, size := test.shape, test.first, test.size
		file := lensTestNifti{datatype: 4, dims: []int64{shape[4], shape[3], shape[2], shape[0], shape[1]}}
		file.samples = lensTestSamples(int(2 * lensBoxSize(shape)))
		raw := file.write(t, 2)
		volume, err := readNiftiVolume(bytes.NewReader(raw))
		if err != nil {
			t.Fatal(err)
		}
		got := make([]byte, 2*lensBoxSize(size))
		if err := volume.read(bytes.NewReader(raw), first, size, got); err != nil {
			t.Fatal(err)
		}
		at := 0
		for time := range size[0] {
			for c := range size[1] {
				for z := range size[2] {
					for y := range size[3] {
						for x := range size[4] {
							// In the file x runs fastest, then y, z, time and channel.
							from := first[1] + c
							from = from*shape[0] + first[0] + time
							from = from*shape[2] + first[2] + z
							from = from*shape[3] + first[3] + y
							from = from*shape[4] + first[4] + x
							if !bytes.Equal(got[at:at+2], file.samples[2*from:2*from+2]) {
								t.Fatalf("box %v of %v in %v: sample %d is wrong", size, first, shape, at/2)
							}
							at += 2
						}
					}
				}
			}
		}
		cut := bytes.NewReader(raw[:len(raw)-1])
		if err := volume.read(cut, [5]int64{}, shape, make([]byte, len(file.samples))); err == nil {
			t.Error("a file that lost its end is read without an error")
		}
	}
}

// A microscope that was stopped too early leaves a file with fewer planes than it announces.
func TestLensShowsThePlanesThatAreThere(t *testing.T) {
	missing := map[[3]int64]bool{{0, 0, 1}: true, {0, 1, 2}: true, {0, 1, 3}: true}
	picture := &lensPicture{
		number: samples.Uint8, order: binary.LittleEndian, together: 1, spacing: [3]float64{1, 1, 1},
		grids: []lensGrid{{shape: [5]int64{1, 2, 4, 2, 3}, chunk: [5]int64{1, 1, 2, 2, 3}}},
		has:   func(t, c, z int64) bool { return !missing[[3]int64{t, c, z}] },
	}
	picture.read = func(_ context.Context, level int, first, size [5]int64, into []byte) error {
		for z := range size[2] {
			if !picture.has(first[0], first[1], first[2]+z) || level != 0 || size[0] != 1 || size[1] != 1 {
				t.Errorf("asked for %v of %v", size, first)
			}
			plane := into[z*size[3]*size[4]:][:size[3]*size[4]]
			copy(plane, bytes.Repeat([]byte{byte(10*first[1] + first[2] + z + 1)}, len(plane)))
		}
		return nil
	}
	rows := func(values ...byte) (planes []byte) {
		for _, value := range values {
			planes = append(planes, bytes.Repeat([]byte{value}, 6)...)
		}
		return planes
	}
	base := lensLevel{lensGrid: picture.grids[0]}
	for index, want := range map[[5]int64][]byte{
		{0, 0, 0}: rows(1, 0), {0, 0, 1}: rows(3, 4), {0, 1, 0}: rows(11, 12), {0, 1, 1}: nil,
	} {
		got, err := picture.readChunk(t.Context(), base, index)
		if want == nil && !errors.Is(err, errLensAbsent) || want != nil && (err != nil || !bytes.Equal(got, want)) {
			t.Errorf("chunk %v = %v, %v, want %v", index, got, err, want)
		}
	}
	used := bytes.Repeat([]byte{255}, 12)
	if err := picture.readBox(t.Context(), 0, [5]int64{}, [5]int64{1, 1, 2, 2, 3}, used); err != nil ||
		!bytes.Equal(used, rows(1, 0)) {
		t.Errorf("read into memory that was used before: %v, %v", used, err)
	}
	// Two planes become one. The planes that are not there are zero in level 0, so they are here.
	halved := lensLevel{
		lensGrid: lensGrid{shape: [5]int64{1, 2, 2, 2, 3}, chunk: [5]int64{1, 1, 1, 2, 3}},
		factor:   &[3]int64{1, 1, 2}, rule: coarse.Average,
	}
	for index, want := range map[[5]int64][]byte{
		{0, 0, 0}: rows(1), {0, 0, 1}: rows(4), {0, 1, 0}: rows(12), {0, 1, 1}: nil,
	} {
		got, err := picture.readChunk(t.Context(), halved, index)
		if want == nil && !errors.Is(err, errLensAbsent) || want != nil && (err != nil || !bytes.Equal(got, want)) {
			t.Errorf("chunk %v of the coarser level = %v, %v, want %v", index, got, err, want)
		}
	}
}

func TestLensAnswersOnlyKnownMeanings(t *testing.T) {
	server := newLensTestServer(t)
	id := server.upload("scan.nii", lensTestSeries(t))
	bundle := server.uploadBundle("scan.ome.zarr", lensTestStore())
	for _, file := range []string{id, bundle} {
		for _, semantics := range []string{"intensity", "labels", "rgb"} {
			document := server.picture(file, "lens?semantics="+semantics)
			if document.Ultra.Semantics != semantics {
				t.Errorf("semantics = %q, want %q", document.Ultra.Semantics, semantics)
			}
		}
		for _, semantics := range []string{"mask", "LABELS", "labels,rgb"} {
			if got := server.get(file, "lens?semantics="+semantics); got.Code != http.StatusBadRequest {
				t.Errorf("semantics %q = %d %s, want 400", semantics, got.Code, got.Body)
			}
		}
	}
}

func TestLensStoreHasTheMetadataOfBothKindsOfLevels(t *testing.T) {
	server := newLensTestServer(t)
	id := server.upload("scan.nii", lensTestNifti{
		datatype: 2, dims: []int64{300, 40, 1}, samples: lensTestSamples(300 * 40),
	}.write(t, 1))
	wide := server.upload("wide.nii", lensTestNifti{
		datatype: 2, dims: []int64{1500, 40, 1}, samples: lensTestSamples(1500 * 40),
	}.write(t, 1))
	labels := server.picture(wide, "lens?semantics=labels")
	means := server.picture(wide, "lens")
	for path, text := range means.Metadata {
		if got := string(server.object(wide, means, path)); got != text {
			t.Errorf("%s = %s, want what the document says: %s", path, got, text)
		}
	}
	for path, text := range labels.Metadata {
		if strings.HasPrefix(path, "mode/") {
			if got := string(server.object(wide, labels, path)); got != text {
				t.Errorf("%s = %s, want what the document says: %s", path, got, text)
			}
		}
	}
	small := server.picture(id, "lens")
	for _, path := range []string{"mean/1/zarr.json", "mean/zarr.json", "mode/1/c/0/0/0/0/0", "mean/0/zarr.json"} {
		if answer := server.get(id, small.Store+path); answer.Code != http.StatusNotFound {
			t.Errorf("%s of a picture without coarser levels = %d, want 404", path, answer.Code)
		}
	}
	for _, path := range []string{"mean/3/zarr.json", "mean/2/c/0/0/0/0/1", "median/1/zarr.json", "mean/01/c/0/0/0/0/0"} {
		if answer := server.get(wide, means.Store+path); answer.Code != http.StatusNotFound {
			t.Errorf("%s = %d, want 404", path, answer.Code)
		}
	}
}

// lensTestHelpers grants every second request, and counts what is out.
type lensTestHelpers struct {
	asked, out atomic.Int64
}

func (helpers *lensTestHelpers) help(int64) func() {
	if helpers.asked.Add(1)%2 == 0 {
		return nil
	}
	helpers.out.Add(1)
	return func() { helpers.out.Add(-1) }
}

func TestLensHelpersComputeTheSameLevel(t *testing.T) {
	shape := [5]int64{1, 2, 37, 800, 900}
	samplesOf := func(at int64) uint16 { return uint16(at * 40503 >> 3) }
	picture := &lensPicture{
		number: samples.Uint16, order: binary.LittleEndian, together: 2,
		grids: []lensGrid{{shape: shape, chunk: shape}},
		// The second channel has no planes from 10 on, so some parts are not there at all.
		has: func(_, c, z int64) bool { return c == 0 || z < 10 },
		read: func(ctx context.Context, _ int, first, size [5]int64, into []byte) error {
			for c := range size[1] {
				for z := range size[2] {
					for y := range size[3] {
						for x := range size[4] {
							at := ((first[1]+c)*37+first[2]+z)*800 + first[3] + y
							binary.LittleEndian.PutUint16(into, samplesOf(at*900+first[4]+x))
							into = into[2:]
						}
					}
				}
			}
			return ctx.Err()
		},
	}
	level := lensLevel{
		lensGrid: lensGrid{shape: [5]int64{1, 2, 19, 400, 450}, chunk: [5]int64{1, 2, 19, 400, 450}},
		factor:   &[3]int64{2, 2, 2}, rule: coarse.Average,
	}
	alone, err := picture.readChunk(t.Context(), level, [5]int64{})
	if err != nil {
		t.Fatal(err)
	}
	var helpers lensTestHelpers
	picture.helper = helpers.help
	together, err := picture.readChunk(t.Context(), level, [5]int64{})
	if err != nil || !bytes.Equal(alone, together) {
		t.Errorf("with help the level has other samples, or the error %v", err)
	}
	if asked := helpers.asked.Load(); asked < 30 {
		t.Errorf("the level was made in %d parts, want one for each of its planes at least", asked)
	}

	// The first error ends the work, and nothing that was lent is kept.
	broken, right := errors.New("broken"), picture.read
	picture.read = func(ctx context.Context, level int, first, size [5]int64, into []byte) error {
		if first[2] == 12 {
			return broken
		}
		return right(ctx, level, first, size, into)
	}
	if _, err := picture.readChunk(t.Context(), level, [5]int64{}); !errors.Is(err, broken) {
		t.Errorf("error = %v, want the one of the file", err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	picture.read = func(ctx context.Context, level int, first, size [5]int64, into []byte) error {
		cancel()
		return right(ctx, level, first, size, into)
	}
	if _, err := picture.readChunk(ctx, level, [5]int64{}); !errors.Is(err, context.Canceled) {
		t.Errorf("error = %v, want that nobody waits any more", err)
	}
	if out := helpers.out.Load(); out != 0 {
		t.Errorf("%d helpers did not come back", out)
	}
}
