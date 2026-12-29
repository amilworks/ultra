package pictures

import (
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"
	"unsafe"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/hdf5"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

func is(t testing.TB, what string, got, want any) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		t.Errorf("%s is %v, not %v", what, got, want)
	}
}

func must[T any](value T, err error) T {
	if err != nil {
		panic(err)
	}
	return value
}

// example is a file that testdata/make.py has written.
func example(name string) []byte {
	packed := must(os.Open("testdata/" + name + ".h5.gz"))
	defer packed.Close()
	return must(io.ReadAll(must(gzip.NewReader(packed))))
}

// shown is what testdata/make.py says about a picture.
type shown struct {
	Size                                          [5]int64
	Number, Digest, Unit                          string
	IsColor, IsLabels, LeavesOutOpacity, IsTurned bool
	Channels, Colors                              []string
	Ranges                                        [][2]float64
	Step                                          *[3]float64
	Units                                         *[3]string
	Interval                                      *tiff.Interval
	Block                                         *Block
	Coarser                                       []shownLevel
}

type shownLevel struct {
	Size           [5]int64
	Number, Digest string
	Scale          [3]float64
	Block          *Block
}

// expected returns the path of the picture that should be first, whether others may be missing, and what is
// said about each.
func expected(data []byte) (first string, isIncomplete bool, all map[string]shown) {
	all = map[string]shown{}
	var visit func(node *hdf5.Node)
	visit = func(node *hdf5.Node) {
		for _, value := range must(node.Attributes()) {
			switch value.Name {
			case "first":
				first = must(value.Texts())[0]
			case "is incomplete":
				isIncomplete = true
			case "shown":
				var facts shown
				if err := json.Unmarshal([]byte(must(value.Texts())[0]), &facts); err != nil {
					panic(err)
				}
				all[node.Path] = facts
			}
		}
		for _, child := range node.Children {
			visit(child)
		}
	}
	visit(must(must(hdf5.Open(context.Background(), bytes.NewReader(data), int64(len(data)))).Tree()))
	return first, isIncomplete, all
}

func opened(t testing.TB, data []byte) *File {
	t.Helper()
	file, err := Open(context.Background(), bytes.NewReader(data), int64(len(data)))
	if err != nil {
		t.Fatal(err)
	}
	return file
}

// part reads a part of a level. If the picture has many arrays, it does that one after the other.
func (picture *Picture) part(ctx context.Context, source io.ReaderAt, level int, first, size [5]int64) ([]byte, error) {
	if picture.pathOf == nil {
		return picture.boxOfPart(ctx, source, Part{}, first, size)
	}
	var all []byte
	for t := range size[0] {
		for c := range size[1] {
			part := picture.Part(level, first[0]+t, first[1]+c)
			samples, err := picture.boxOfPart(
				ctx, source, part, [5]int64{part.T, part.C, first[2], first[3], first[4]}, [5]int64{1, 1, size[2], size[3], size[4]},
			)
			if err != nil {
				return nil, err
			}
			all = append(all, samples...)
		}
	}
	return all, nil
}

func (picture *Picture) boxOfPart(ctx context.Context, source io.ReaderAt, part Part, first, size [5]int64) ([]byte, error) {
	array, err := picture.Open(ctx, source, part, nil)
	if err != nil {
		return nil, err
	}
	into := bytes.Repeat([]byte{99}, int(size[0]*size[1]*size[2]*size[3]*size[4]*picture.Number.Bytes())) // used before
	return into, array.Read(ctx, source, first, size, into, nil)
}

func (picture *Picture) all(data []byte) ([]byte, error) {
	return picture.part(context.Background(), bytes.NewReader(data), 0, [5]int64{}, picture.Size)
}

func (picture *Picture) isLabels(data []byte) bool {
	return must(picture.Open(context.Background(), bytes.NewReader(data), picture.Part(0, 0, 0), nil)).IsLabels
}

func digest(samples []byte) string {
	sum := sha256.Sum256(samples)
	return hex.EncodeToString(sum[:])
}

func TestWhatIsAPicture(t *testing.T) {
	for _, name := range []string{
		"cells", "plane", "arrays", "marks", "stack", "elsewhere", "many", "axes", "maps", "views", "other-levels", "imaris", "gaps",
		"only-names",
	} {
		t.Run(name, func(t *testing.T) {
			data := example(name)
			first, isIncomplete, all := expected(data)
			file := opened(t, data)
			is(t, "the first picture", file.Pictures[0].Path, first)
			is(t, "that some may be missing", file.IsIncomplete, isIncomplete)
			for _, picture := range file.Pictures {
				want, isPicture := all[picture.Path]
				if !isPicture {
					t.Errorf("%s is no picture", picture.Path)
					continue
				}
				delete(all, picture.Path)
				got, err := picture.shown(data)
				if err != nil {
					t.Errorf("%s: %v", picture.Path, err)
					continue
				}
				is(t, picture.Path, got, want)
			}
			for path := range all {
				t.Errorf("%s is not found", path)
			}
		})
	}
}

// shown says about a picture what testdata/make.py says.
func (picture *Picture) shown(data []byte) (shown, error) {
	samples, err := picture.all(data)
	if err != nil {
		return shown{}, err
	}
	found := shown{
		Size: picture.Size, Number: picture.Number.String(), Digest: digest(samples), Unit: picture.Unit,
		IsColor: picture.IsColor, IsLabels: picture.isLabels(data), LeavesOutOpacity: picture.LeavesOutOpacity,
		IsTurned: picture.IsTurned, Interval: picture.Interval, Block: picture.Block,
	}
	if spacing := picture.Spacing; spacing != nil {
		found.Step = &spacing.Step
		if spacing.Unit != [3]string{} {
			found.Units = &spacing.Unit
		}
	}
	var colors []string
	var ranges [][2]float64
	for _, channel := range picture.Channels {
		found.Channels = append(found.Channels, channel.Name)
		colors, ranges = append(colors, channel.Color), append(ranges, channel.Range)
	}
	if strings.Join(colors, "") != "" {
		found.Colors, found.Ranges = colors, ranges
	}
	for i, level := range picture.Coarser {
		samples, err := picture.part(context.Background(), bytes.NewReader(data), i+1, [5]int64{}, level.Size)
		if err != nil {
			return shown{}, err
		}
		found.Coarser = append(found.Coarser, shownLevel{level.Size, picture.Number.String(), digest(samples), level.Scale, level.Block})
	}
	return found, nil
}

func TestTheOthersKeepTheOrderOfTheFile(t *testing.T) {
	var names []string
	for _, picture := range opened(t, example("cells")).Pictures {
		names = append(names, picture.Name)
	}
	is(t, "the list of names", names, []string{
		"IPFColor", "ConfidenceIndex", "EulerAngles", "FeatureIds", "Phases", "Quats", "Tensor", "Without components",
	})
}

func TestNames(t *testing.T) {
	long := strings.Repeat("é", 200)
	for _, test := range []struct{ paths, names []string }{
		{[]string{"/scan"}, []string{"scan"}},
		{[]string{"/a/scan"}, []string{"scan"}},
		{[]string{"/a/scan", "/a/mask"}, []string{"scan", "mask"}},
		{[]string{"/a/one/scan", "/a/one/mask", "/a/two/scan"}, []string{"one/scan", "one/mask", "two/scan"}},
		{[]string{"/ab/scan", "/ac/scan"}, []string{"ab/scan", "ac/scan"}},
		{[]string{"/a/b", "/a/b/c"}, []string{"b", "b/c"}},
		{[]string{"/a", "/b/c"}, []string{"a", "b/c"}},
		{[]string{"/x" + long}, []string{"x" + strings.Repeat("é", 127)}},
	} {
		var pictures []*Picture
		for _, path := range test.paths {
			pictures = append(pictures, &Picture{Path: path})
		}
		setNames(pictures)
		var names []string
		for _, picture := range pictures {
			names = append(names, picture.Name)
		}
		is(t, "the list of names", names, test.names)
	}
}

func TestFilesWithoutAPicture(t *testing.T) {
	for what, test := range map[string]struct {
		data []byte
		want error
	}{
		"only tables":     {example("tables"), ErrNone},
		"no samples":      {example("no-samples"), ErrNone},
		"several kinds":   {example("several-kinds"), errOther},
		"many channels":   {example("many-channels"), errOther},
		"another format":  {[]byte("this is no HDF5 file, but a text"), hdf5.ErrUnsupported},
		"a cut-off file":  {example("arrays")[:5000], hdf5.ErrDamaged},
		"nothing in it":   {nil, hdf5.ErrUnsupported},
		"a file of zeros": {make([]byte, 5000), hdf5.ErrUnsupported},
	} {
		if _, err := Open(context.Background(), bytes.NewReader(test.data), int64(len(test.data))); !errors.Is(err, test.want) {
			t.Errorf("%s gives %v, not %v", what, err, test.want)
		}
	}
}

func TestManyViews(t *testing.T) {
	file := opened(t, example("many-views"))
	is(t, "how many pictures there are", len(file.Pictures), maxPictures)
	is(t, "that some are missing", file.IsIncomplete, true)
}

func TestPartsOfPictures(t *testing.T) {
	random := rand.New(rand.NewPCG(1, 2))
	for _, name := range []string{"cells", "arrays", "marks", "axes", "maps", "views", "imaris"} {
		data := example(name)
		for _, picture := range opened(t, data).Pictures {
			whole := must(picture.all(data))
			bytesEach := picture.Number.Bytes()
			for range 20 {
				var first, size [5]int64
				for axis, length := range picture.Size {
					first[axis] = random.Int64N(length)
					size[axis] = 1 + random.Int64N(length-first[axis])
				}
				var want []byte
				for t := range size[0] {
					for c := range size[1] {
						for z := range size[2] {
							for y := range size[3] {
								at := first[0] + t
								for axis, index := range []int64{first[1] + c, first[2] + z, first[3] + y, first[4]} {
									at = at*picture.Size[axis+1] + index
								}
								want = append(want, whole[at*bytesEach:][:size[4]*bytesEach]...)
							}
						}
					}
				}
				got, err := picture.part(context.Background(), bytes.NewReader(data), 0, first, size)
				if err != nil || !bytes.Equal(got, want) {
					t.Errorf("%s: the part %v at %v is wrong, or an error: %v", picture.Path, size, first, err)
				}
			}
		}
	}
}

func TestPartsOutside(t *testing.T) {
	for _, name := range []string{"marks", "arrays", "axes", "maps", "views", "imaris"} {
		data := example(name)
		source := bytes.NewReader(data)
		for _, picture := range opened(t, data).Pictures {
			array := must(picture.Open(context.Background(), source, picture.Part(0, 0, 0), nil))
			one := [5]int64{1, 1, 1, 1, 1}
			for axis := range 5 {
				for _, change := range []struct{ first, size int64 }{{-1, 1}, {picture.Size[axis], 1}, {0, picture.Size[axis] + 1}, {0, 0}, {0, -1}} {
					first, size := [5]int64{}, one
					first[axis], size[axis] = change.first, change.size
					into := make([]byte, max(change.size, 0)*picture.Number.Bytes())
					if err := array.Read(context.Background(), source, first, size, into, nil); err == nil {
						t.Errorf("%s: %v along axis %d gives no error", picture.Path, change, axis)
					}
				}
			}
			if err := array.Read(context.Background(), source, [5]int64{}, one, make([]byte, 99), nil); err == nil {
				t.Errorf("%s: a buffer of the wrong size gives no error", picture.Path)
			}
			if picture.pathOf == nil {
				continue
			}
			for _, other := range [][5]int64{{1, 0, 0, 0, 0}, {0, 1, 0, 0, 0}} {
				if err := array.Read(context.Background(), source, other, one, make([]byte, picture.Number.Bytes()), nil); err == nil {
					t.Errorf("%s: an array has the samples of %v, which are in another one", picture.Path, other)
				}
			}
		}
	}
}

// interrupted answers with an error of the disk from a certain read on.
type interrupted struct {
	data  *bytes.Reader
	reads int
}

var errDisk = errors.New("the disk does not answer")

func (source *interrupted) ReadAt(into []byte, at int64) (int, error) {
	if source.reads--; source.reads < 0 {
		return 0, errDisk
	}
	return source.data.ReadAt(into, at)
}

// An error of the disk is no reason to say that a file has no picture, or fewer.
func TestErrorsOfTheDiskAreNotAboutTheFile(t *testing.T) {
	for _, name := range []string{"cells", "arrays", "marks", "tables", "maps", "views", "imaris"} {
		data := example(name)
		reads := 0
		for ; ; reads++ {
			source := &interrupted{bytes.NewReader(data), reads}
			file, err := Open(context.Background(), source, int64(len(data)))
			if err == nil {
				for _, picture := range file.Pictures {
					if _, err = picture.Open(context.Background(), source, picture.Part(0, 0, 0), nil); err != nil {
						break
					}
				}
			}
			if err == nil || errors.Is(err, ErrNone) && name == "tables" {
				break
			}
			if !errors.Is(err, errDisk) || isAbout(err) {
				t.Fatalf("%s: if read %d fails, the error is %v", name, reads+1, err)
			}
		}
		if reads < 5 {
			t.Errorf("%s: only %d reads", name, reads)
		}
	}
}

func TestNobodyWaitsAnyMore(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	data := example("cells")
	if _, err := Open(ctx, bytes.NewReader(data), int64(len(data))); !errors.Is(err, context.Canceled) {
		t.Errorf("the error is %v", err)
	}
}

// A picture that cannot be read is left out, but not the first one. Without it, the file would open with
// another one, and nobody would know why.
func TestPicturesThatCannotBeRead(t *testing.T) {
	data := example("arrays")
	whole := opened(t, data)
	is(t, "the first picture", whole.Pictures[0].Name, "scan/volume")

	// withoutFilter gives a filter a number that stands for none. It is 8 bytes before the name.
	withoutFilter := func(name string) []byte {
		if bytes.Count(data, []byte(name+"\x00")) != 1 {
			t.Fatalf("%s is there %d times", name, bytes.Count(data, []byte(name)))
		}
		changed := slices.Clone(data)
		little.PutUint16(changed[bytes.Index(data, []byte(name+"\x00"))-8:], 31999)
		return changed
	}
	file := opened(t, withoutFilter("lzf"))
	is(t, "that some are missing", file.IsIncomplete, true)
	is(t, "how many there are", len(file.Pictures), len(whole.Pictures)-1)
	is(t, "that it is among them", slices.ContainsFunc(file.Pictures, func(picture *Picture) bool {
		return picture.Path == "/photos/packed"
	}), false)

	deflate := withoutFilter("deflate")
	if _, err := Open(context.Background(), bytes.NewReader(deflate), int64(len(deflate))); !errors.Is(err, hdf5.ErrUnsupported) || errors.Is(err, ErrNone) {
		t.Errorf("a first picture with an unknown filter gives %v", err)
	}
}

// The arrays of a recording can be thousands. That one of them is not like the others shows when somebody
// wants to see it.
func TestAnArrayThatIsNotLikeTheOthers(t *testing.T) {
	data := example("changes")
	picture := opened(t, data).Pictures[0]
	is(t, "the size", picture.Size, [5]int64{5, 1, 2, 9, 10})
	for at, want := range []error{nil, nil, errOther, errOther, errOther} {
		_, err := picture.Open(context.Background(), bytes.NewReader(data), picture.Part(0, int64(at), 0), nil)
		is(t, "the error at time point "+strconv.Itoa(at), errors.Is(err, want), true)
	}
}

func TestLevelsOfImaris(t *testing.T) {
	type size = [5]int64
	for what, test := range map[string]struct {
		before, size size
		was, scale   [3]float64
		isBelow      bool
	}{
		"half of all":          {size{1, 1, 8, 64, 100}, size{1, 1, 4, 32, 50}, [3]float64{1, 1, 1}, [3]float64{2, 2, 2}, true},
		"without the last":     {size{1, 1, 9, 65, 101}, size{1, 1, 4, 32, 50}, [3]float64{2, 2, 1}, [3]float64{4, 4, 2}, true},
		"rounded up":           {size{1, 1, 9, 65, 101}, size{1, 1, 5, 33, 51}, [3]float64{1, 1, 1}, [3]float64{2, 2, 2}, true},
		"the depth stays":      {size{1, 1, 8, 64, 100}, size{1, 1, 8, 32, 50}, [3]float64{1, 1, 1}, [3]float64{2, 2, 1}, true},
		"one plane":            {size{1, 1, 1, 64, 100}, size{1, 1, 1, 32, 50}, [3]float64{1, 1, 1}, [3]float64{2, 2, 1}, true},
		"by another number":    {size{1, 1, 8, 90, 100}, size{1, 1, 8, 30, 100}, [3]float64{1, 1, 1}, [3]float64{1, 3, 1}, true},
		"as large as before":   {size{1, 1, 8, 64, 100}, size{1, 1, 8, 64, 100}, [3]float64{1, 1, 1}, [3]float64{1, 1, 1}, false},
		"larger along an axis": {size{1, 1, 8, 64, 100}, size{1, 1, 9, 32, 50}, [3]float64{1, 1, 1}, [3]float64{2, 2, 1}, false},
	} {
		level, before := Level{Size: test.size, Scale: [3]float64{1, 1, 1}}, Level{Size: test.before, Scale: test.was}
		isBelow := level.isBelow(&Level{Size: test.before}, &before)
		is(t, what+": that it is a level", isBelow, test.isBelow)
		if isBelow {
			is(t, what+": the scale", level.Scale, test.scale)
		}
	}
}

func TestWhatImarisSaysOfAChannel(t *testing.T) {
	type texts = map[string]string
	for what, test := range map[string]struct {
		about  texts
		number samples.Number
		want   tiff.Channel
	}{
		"nothing":                  {nil, samples.Uint8, tiff.Channel{}},
		"no name":                  {texts{"Name": "(name not specified)"}, samples.Uint8, tiff.Channel{}},
		"a color":                  {texts{"Color": "0.000 1.000 0.500"}, samples.Uint8, tiff.Channel{Color: "#00ff80"}},
		"a color out of range":     {texts{"Color": "-1 2 0.2"}, samples.Uint8, tiff.Channel{Color: "#00ff33"}},
		"a color with two parts":   {texts{"Color": "1 1"}, samples.Uint8, tiff.Channel{}},
		"a color that is a word":   {texts{"Color": "red green blue"}, samples.Uint8, tiff.Channel{}},
		"a table of colors":        {texts{"Color": "1 1 1", "ColorMode": "TableColor"}, samples.Uint8, tiff.Channel{}},
		"a range":                  {texts{"ColorRange": "10.5 200"}, samples.Uint8, tiff.Channel{Range: [2]float64{10.5, 200}}},
		"all of 8 bits":            {texts{"ColorRange": "0 255"}, samples.Uint8, tiff.Channel{}},
		"all of 16 bits":           {texts{"ColorRange": "0 65535"}, samples.Uint16, tiff.Channel{}},
		"8 of 16 bits":             {texts{"ColorRange": "0 255"}, samples.Uint16, tiff.Channel{Range: [2]float64{0, 255}}},
		"all but the darkest":      {texts{"ColorRange": "1 65535"}, samples.Uint16, tiff.Channel{Range: [2]float64{1, 65535}}},
		"a range with a point":     {texts{"ColorRange": "0 65535"}, samples.Float32, tiff.Channel{Range: [2]float64{0, 65535}}},
		"a range without a length": {texts{"ColorRange": "5 5"}, samples.Uint8, tiff.Channel{}},
		"a range that is none":     {texts{"ColorRange": "NaN 5"}, samples.Uint8, tiff.Channel{}},
		"far too many numbers":     {texts{"Color": strings.Repeat("1 ", 5000)}, samples.Uint8, tiff.Channel{}},
	} {
		is(t, what, imarisChannel(test.about, test.number), test.want)
	}
}

// There can be hundreds of pictures. So only the list is read, until somebody looks at one of them.
func TestAPictureIsReadWhenItIsOpened(t *testing.T) {
	data := example("arrays")
	whole := opened(t, data)
	broken := bytes.ReplaceAll(data, []byte("TREE\x01"), []byte("tree\x01")) // the lists of pieces
	source := bytes.NewReader(broken)
	file := must(Open(context.Background(), source, source.Size()))
	is(t, "how many pictures there are", len(file.Pictures), len(whole.Pictures))
	for i, picture := range file.Pictures {
		_, err := picture.Open(context.Background(), source, Part{}, nil)
		is(t, picture.Path+" being damaged", errors.Is(err, hdf5.ErrDamaged), whole.Pictures[i].Block != nil)
	}

	// The one in the list stays as it is, because others may be opening it, too.
	const path, filter, pieces = int64(len("/scan/volume")), 32 + 4, 16 * 3 * 8 * 7
	first := whole.Pictures[0]
	array := must(first.Open(context.Background(), bytes.NewReader(data), Part{}, nil))
	is(t, "what is kept of it in the list", first.Memory(), path+filter)
	is(t, "what is kept of the open one", array.Memory(), path+filter+filter+pieces)
}

// kept has the pieces that were unpacked, and how often somebody did that.
type kept struct {
	pieces map[int64][]byte
	count  int
}

func (kept *kept) Get(ctx context.Context, at, _ int64, unpack func(context.Context) ([]byte, error)) (piece []byte, err error) {
	if piece, ok := kept.pieces[at]; ok {
		return piece, nil
	}
	kept.count++
	kept.pieces[at], err = unpack(ctx)
	return kept.pieces[at], err
}

// One piece can have many rows of a map. Whoever looks for labels unpacks those in the middle, which are shown
// first anyway.
func TestAPieceIsUnpackedOnce(t *testing.T) {
	data := example("maps")
	pictures := opened(t, data).Pictures
	picture := pictures[slices.IndexFunc(pictures, func(picture *Picture) bool { return picture.Path == "/one/EBSD/Data/Grains" })]
	is(t, "how many rows a piece has", picture.Block.Height, int64(3))
	source, blocks := bytes.NewReader(data), &kept{pieces: map[int64][]byte{}}
	array := must(picture.Open(context.Background(), source, Part{}, blocks))
	is(t, "how many pieces were unpacked to look for labels", blocks.count, 3)
	into := make([]byte, picture.Size[3]*picture.Size[4]*picture.Number.Bytes())
	if err := array.Read(context.Background(), source, [5]int64{}, picture.Size, into, blocks); err != nil {
		t.Error(err)
	}
	is(t, "how many have been unpacked in the end", blocks.count, 3)
}

func TestNamesOfLabels(t *testing.T) {
	for _, name := range []string{
		"FeatureIds", "featureids", "ParentIds", "Cell IDs", "cellIDs", "grain_ids", "PhaseIds", "Phases", "labels", "Label 2", "raw/label",
		"cellmask", "Cell Mask", "masks", "GBMask", "segmentation", "Nuclei_segmentation_3", "LabelsOfCells", "CellMask2D",
	} {
		is(t, "that "+name+" are labels", isNameOfLabels(name), true)
	}
	for _, name := range []string{
		"", "42", "lipids", "Fluids", "GRIDS", "unmasked", "Masked intensity", "phase contrast", "labeled dye", "Euclidean",
	} {
		is(t, "that "+name+" are labels", isNameOfLabels(name), false)
	}
	data := bytes.ReplaceAll(example("cells"), []byte("FeatureIds"), []byte("MaskOfCell"))
	isLabels := map[string]bool{}
	for _, picture := range opened(t, data).Pictures {
		isLabels[picture.Name] = picture.IsLabels
	}
	is(t, "that the masks in a file are labels", isLabels["MaskOfCell"], true)
}

// A part of a text keeps all of it in memory.
func TestNoPartOfALongTextIsKept(t *testing.T) {
	text := strings.Repeat(" ", 1000) + "nm"
	start := uintptr(unsafe.Pointer(unsafe.StringData(text)))
	for what, part := range map[string]string{"a name": shortened(text), "a short name": shortened(text[1000:]), "a unit": plainUnit(text)} {
		if at := uintptr(unsafe.Pointer(unsafe.StringData(part))); at >= start && at < start+uintptr(len(text)) {
			t.Errorf("%s is a part of the text that it comes from", what)
		}
	}
	is(t, "the unit", plainUnit(text), "nm")
}

func TestDistancesThatMakeNoSense(t *testing.T) {
	data := example("cells")
	steps := func(x float32) (bytes []byte) {
		for _, step := range []float32{x, 0.25, 2} {
			bytes = little.AppendUint32(bytes, math.Float32bits(step))
		}
		return bytes
	}
	is(t, "how often the distances are in the file", bytes.Count(data, steps(0.5)), 1)
	for _, step := range []float32{0, -1, 1e-30, 1e30, float32(math.Inf(1)), float32(math.NaN())} {
		picture := opened(t, bytes.Replace(data, steps(0.5), steps(step), 1)).Pictures[0]
		if picture.Spacing != nil {
			t.Errorf("with a step of %v the distances are %v", step, *picture.Spacing)
		}
	}
}

func TestTheMiddleShowsWhetherNumbersAreLabels(t *testing.T) {
	const width = 40
	picture := func(number func(x, y int) uint16) []byte {
		part := make([]byte, 2*width*width)
		for i := range width * width {
			little.PutUint16(part[2*i:], number(i%width, i/width))
		}
		return part
	}
	random := rand.New(rand.NewPCG(1, 2))
	for what, test := range map[string]struct {
		number func(x, y int) uint16
		want   bool
	}{
		"regions":                   {func(x, y int) uint16 { return uint16(x/10 + y/10*4 + 500) }, true},
		"a region on a background":  {func(x, y int) uint16 { return uint16(min(x/20, y/20) * 7) }, true},
		"the same everywhere":       {func(x, y int) uint16 { return 7 }, false},
		"noise of four numbers":     {func(x, y int) uint16 { return uint16(random.IntN(4)) }, false},
		"a few bright dots":         {func(x, y int) uint16 { return uint16(1 - min(1, x%9+y%9)) }, false},
		"a gradient":                {func(x, y int) uint16 { return uint16(x) }, false},
		"more numbers than allowed": {func(x, y int) uint16 { return uint16(x/2 + y/2*20) }, false},
	} {
		is(t, what, areLabels(picture(test.number), samples.Uint16, width), test.want)
	}
}

func TestBrokenFilesNeitherCrashNorHang(t *testing.T) {
	count := 400
	if testing.Short() {
		count = 40
	}
	random := rand.New(rand.NewPCG(3, 4))
	for _, name := range []string{"cells", "plane", "arrays", "marks", "tables", "axes", "maps", "views", "imaris"} {
		whole := example(name)
		for range count {
			data := slices.Clone(whole)
			for range 1 + random.IntN(8) {
				data[random.IntN(len(data))] = byte(random.Uint32())
			}
			if random.IntN(5) == 0 {
				data = data[:random.IntN(len(data))]
			}
			file, err := Open(context.Background(), bytes.NewReader(data), int64(len(data)))
			if err != nil {
				if !isAbout(err) {
					t.Fatalf("%s: %v", name, err)
				}
				continue
			}
			for _, picture := range file.Pictures {
				for level := range 1 + len(picture.Coarser) {
					size := picture.Size
					if level > 0 {
						size = picture.Coarser[level-1].Size
					}
					for axis := range size {
						size[axis] = min(size[axis], 9)
					}
					if _, err := picture.part(context.Background(), bytes.NewReader(data), level, [5]int64{}, size); err != nil && !isAbout(err) {
						t.Fatalf("%s %s: %v", name, picture.Path, err)
					}
				}
			}
		}
	}
}
