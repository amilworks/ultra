package httpapi

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// lensNibabelMgz was written by nibabel 5: 4 x 3 x 2 int16 samples at 2 time points, counted up from 0,
// 800 ms apart. It is independent evidence that the fields are read from the right places.
const lensNibabelMgz = `H4sIAAAAAAACE92QOQrCYBCFvxj3fd9jNO5rbpAESeFxPIK9hZewFAQrK5UcxhvYOz/YiDfwwTfzHlMMPEADwoIuhD6oLBdPhvsAT8x9x5fc7eFyOxu+8o5sldcnCF5XK9g/j/yDNGlDlzYiRIkRJ0GSFGkyZMmRp0CREmUqVKlRp0GTFm0MOph06WHRZ8CQEWMmTJkxZ8GSFba/+X34BpP+kduQAQAA`

// lensTestMgh is a file of FreeSurfer. The zero values stand for a file with an orientation.
type lensTestMgh struct {
	version, kind int32
	size          [4]int32
	noOrientation bool
	spacing       [3]float32
	cosines       [9]float32 // the direction of x, of y and of z
	center        [3]float32
	samples       []byte
	// behind follows the samples.
	behind []byte
}

func (file lensTestMgh) write(t *testing.T) []byte {
	t.Helper()
	if file.version == 0 {
		file.version = 1
	}
	if file.spacing == [3]float32{} {
		file.spacing = [3]float32{1, 1, 1}
	}
	if file.cosines == [9]float32{} {
		file.cosines = [9]float32{-1, 0, 0, 0, 0, -1, 0, 1, 0}
	}
	flag := int16(1)
	if file.noOrientation {
		flag = 0
	}
	var content bytes.Buffer
	for _, field := range []any{
		file.version, file.size, file.kind, int32(0), flag, file.spacing, file.cosines, file.center, [194]byte{},
		file.samples, file.behind,
	} {
		if err := binary.Write(&content, binary.BigEndian, field); err != nil {
			t.Fatal(err)
		}
	}
	return content.Bytes()
}

// lensTestMghEnd is what follows the samples: the time between two frames in milliseconds, four other
// numbers, and the tags.
func lensTestMghEnd(step float32, tags ...any) []byte {
	var end bytes.Buffer
	for _, field := range append([]any{[5]float32{step, 0.2, 3, 0, 256}}, tags...) {
		_ = binary.Write(&end, binary.BigEndian, field)
	}
	return end.Bytes()
}

func withFreeSurfer(deps *ServerDeps) {
	deps.LensEngineFormats = append(slices.Clone(deps.LensEngineFormats), lensFormatFreeSurfer)
}

func TestLensShowsAFreeSurferFileAsNibabelReadsIt(t *testing.T) {
	server := newLensTestServer(t, withFreeSurfer)
	packed, err := base64.StdEncoding.DecodeString(lensNibabelMgz)
	if err != nil {
		t.Fatal(err)
	}
	for name, content := range map[string][]byte{
		"brain.mgz": packed, "brain.mgh": unpackLensTestFile(t, lensNibabelMgz), "brain.mgh.gz": packed,
		// Names are often wrong.
		"plain.mgz": unpackLensTestFile(t, lensNibabelMgz), "PACKED.MGH": packed,
	} {
		id := server.upload(name, content)
		document := server.waitForDocument(id)
		// What image.affine[:3] gives in Python. The header has seven digits of each number.
		checkLensNumbers(t, "index_to_world", document.Ultra.Space.IndexToWorld[:], []float64{
			-2, 0, 0, 90, 0, 1.409539, 1.026060, -126, 0, -0.513030, 2.819078, -72,
		}, 1e-5)
		document.Ultra.Space.IndexToWorld = [12]float64{}
		checkLensJSON(t, "facts", lensTestJSON(t, document.Ultra), `{
			"name": "`+name+`",
			"space": {"index_to_world": [0,0,0,0, 0,0,0,0, 0,0,0,0], "unit": "millimeter", "frame": "patient"},
			"time": {"step": 800, "unit": "millisecond"}
		}`)
		for frame, path := range []string{"0/c/0/0/0/0/0", "0/c/1/0/0/0/0"} {
			chunk := server.object(id, document, path)
			for i := range 24 {
				if got := binary.BigEndian.Uint16(chunk[2*i:]); int(got) != 24*frame+i {
					t.Fatalf("%s: sample %d of frame %d = %d", name, i, frame, got)
				}
			}
		}
	}
}

func TestLensReadsTheTypesOfFreeSurfer(t *testing.T) {
	server := newLensTestServer(t, withFreeSurfer)
	for kind, want := range map[int32]struct {
		name  string
		bytes int
	}{0: {"uint8", 1}, 1: {"int32", 4}, 3: {"float32", 4}, 4: {"int16", 2}, 10: {"uint16", 2}} {
		samples := lensTestSamples(5 * 4 * 3 * want.bytes)
		id := server.upload("scan.mgh", lensTestMgh{kind: kind, size: [4]int32{5, 4, 3, 1}, samples: samples}.write(t))
		document := server.document(id)
		array := document.Metadata["0/zarr.json"]
		if !strings.Contains(array, `"data_type":"`+want.name+`"`) || !strings.Contains(array, `"endian":"big"`) {
			t.Errorf("type %d is described as %s", kind, array)
		}
		if chunk := server.object(id, document, "0/c/0/0/0/0/0"); !bytes.Equal(chunk, samples) {
			t.Errorf("type %d: the chunk differs from the file", kind)
		}
	}
}

func TestLensFindsTheFactsOfAFreeSurferFile(t *testing.T) {
	nan := float32(math.NaN())
	const (
		upright = `"space": {"index_to_world": [-1,0,0,1, 0,0,1,-1, 0,-1,0,1], "unit": "millimeter", "frame": "patient"}`
		labels  = `, "semantics": "labels"`
	)
	text := func(tag int32, content string) []any { return []any{tag, int64(len(content)), []byte(content)} }
	for title, test := range map[string]struct {
		name string
		file lensTestMgh
		want string
	}{
		"no orientation":     {"scan.mgh", lensTestMgh{noOrientation: true}, ``},
		"no usable distance": {"scan.mgh", lensTestMgh{spacing: [3]float32{1, 1, nan}}, ``},
		"two axes the same":  {"scan.mgh", lensTestMgh{cosines: [9]float32{1, 0, 0, 1, 0, 0, 0, 0, 1}}, ``},
		"nothing behind":     {"scan.mgh", lensTestMgh{}, upright},
		"a place and distances": {"scan.mgh",
			lensTestMgh{spacing: [3]float32{2, 3, 4}, cosines: [9]float32{1, 0, 0, 0, 1, 0, 0, 0, 1}, center: [3]float32{10, 20, 30}},
			`"space": {"index_to_world": [2,0,0,8, 0,3,0,17, 0,0,4,26], "unit": "millimeter", "frame": "patient"}`},
		"one frame has no time": {"scan.mgh", lensTestMgh{behind: lensTestMghEnd(2400)}, upright},
		"frames": {"scan.mgh", lensTestMgh{size: [4]int32{2, 2, 2, 2}, behind: lensTestMghEnd(2400)},
			upright + `, "time": {"step": 2400, "unit": "millisecond"}`},
		"frames without a time": {"scan.mgh", lensTestMgh{size: [4]int32{2, 2, 2, 2}, behind: lensTestMghEnd(0)}, upright},
		"frames and a cut end":  {"scan.mgh", lensTestMgh{size: [4]int32{2, 2, 2, 2}, behind: []byte{1, 2, 3}}, upright},

		"other tags":           {"scan.mgh", lensTestMgh{behind: lensTestMghEnd(1, append(text(3, "mri_convert"), text(31, "talairach.xfm")...)...)}, upright},
		"a table of labels":    {"scan.mgh", lensTestMgh{behind: lensTestMghEnd(1, append(text(3, "a command"), text(5, "table")...)...)}, upright + labels},
		"an old table":         {"scan.mgh", lensTestMgh{behind: lensTestMghEnd(1, int32(1), []byte("table"))}, upright + labels},
		"behind an old tag":    {"scan.mgh", lensTestMgh{behind: lensTestMghEnd(1, int32(30), int32(5), []byte("path"), int32(1))}, upright + labels},
		"a tag without an end": {"scan.mgh", lensTestMgh{behind: lensTestMghEnd(1, int32(3), int64(1)<<62, int32(1))}, upright},
		"a negative length":    {"scan.mgh", lensTestMgh{behind: lensTestMghEnd(1, int32(3), int64(-8), int32(1))}, upright},

		"aseg":                     {"aseg.mgh", lensTestMgh{}, upright + labels},
		"aparc+aseg":               {"sub-01_aparc.a2009s+aseg.MGH", lensTestMgh{}, upright + labels},
		"parts of the hippocampus": {"lh.hippoAmygLabels-T1.v22.mgh", lensTestMgh{}, upright + labels},
		"parts of the thalamus":    {"ThalamicNuclei.v13.T1.mgh", lensTestMgh{}, upright + labels},
		"another word":             {"baseg.mgh", lensTestMgh{}, upright},
		"white matter":             {"wm.seg.mgh", lensTestMgh{}, upright},
		"probabilities":            {"aseg.mgh", lensTestMgh{kind: 3}, upright},
	} {
		t.Run(title, func(t *testing.T) {
			server := newLensTestServer(t, withFreeSurfer)
			if test.file.size == [4]int32{} {
				test.file.size = [4]int32{2, 2, 2, 1}
			}
			test.file.samples = make([]byte, 8*test.file.size[3])
			if test.file.kind == 3 {
				test.file.samples = make([]byte, 4*8)
			}
			document := server.document(server.upload(test.name, test.file.write(t)))
			comma := ""
			if test.want != "" {
				comma = ", "
			}
			name := strings.ReplaceAll(test.name, "+", "_") // Uploads have no "+" in their names.
			checkLensJSON(t, "facts", lensTestJSON(t, document.Ultra), `{"name": "`+name+`"`+comma+test.want+`}`)
		})
	}
}

func TestLensRefusesFreeSurferFilesThatAreNoPictures(t *testing.T) {
	const (
		format    = `415 {"error":"lens_unsupported","reason":"format"}`
		dataType  = `415 {"error":"lens_unsupported","reason":"data_type"}`
		badHeader = `422 {"error":"lens_unreadable","reason":"header"}`
		truncated = `422 {"error":"lens_unreadable","reason":"truncated"}`
	)
	valid := lensTestMgh{size: [4]int32{2, 2, 2, 1}, samples: make([]byte, 8)}
	with := func(change func(*lensTestMgh)) []byte {
		file := valid
		change(&file)
		return file.write(t)
	}
	for title, test := range map[string]struct {
		content []byte
		want    string
	}{
		"another version":     {with(func(f *lensTestMgh) { f.version = 2 }), badHeader},
		"little-endian":       {with(func(f *lensTestMgh) { f.version = 1 << 24 }), badHeader},
		"an empty axis":       {with(func(f *lensTestMgh) { f.size[2] = 0 }), badHeader},
		"no frames":           {with(func(f *lensTestMgh) { f.size[3] = -1 }), badHeader},
		"half a header":       {valid.write(t)[:200], badHeader},
		"nothing":             {nil, badHeader},
		"a tensor":            {with(func(f *lensTestMgh) { f.kind = 6 }), dataType},
		"another type":        {with(func(f *lensTestMgh) { f.kind = 99 }), dataType},
		"values on a surface": {with(func(f *lensTestMgh) { f.size = [4]int32{8, 1, 1, 1} }), format},
		"a missing sample":    {with(func(f *lensTestMgh) { f.samples = f.samples[1:] }), truncated},
		"more than there is":  {with(func(f *lensTestMgh) { f.size = [4]int32{math.MaxInt32, math.MaxInt32, math.MaxInt32, 1} }), truncated},
	} {
		t.Run(title, func(t *testing.T) {
			server := newLensTestServer(t, withFreeSurfer)
			id := server.upload("scan.mgh", []byte("placeholder"))
			server.writeFile(server.stored(id), test.content)
			server.accept(id)
			checkLensRefusal(t, server, id, test.want)
		})
	}
	// Version 1.1 differs in nothing that matters here.
	server := newLensTestServer(t, withFreeSurfer)
	server.document(server.upload("scan.mgh", with(func(f *lensTestMgh) { f.version = 257 })))
}

// The copy of a packed file has what stands behind the samples, but no more than any program writes.
func TestTheCopyOfAFreeSurferFileHasItsTags(t *testing.T) {
	server := newLensTestServer(t, withFreeSurfer)
	file := lensTestMgh{size: [4]int32{2, 2, 2, 1}, samples: make([]byte, 8), behind: lensTestMghEnd(1, int32(1))}
	document := server.waitForDocument(server.upload("scan.mgz", lensTestGzip(t, file.write(t))))
	if document.Ultra.Semantics != lensLabels {
		t.Errorf("semantics = %q", document.Ultra.Semantics)
	}
	file.behind = append(file.behind, make([]byte, 5<<20)...)
	id := server.upload("long.mgz", lensTestGzip(t, file.write(t)))
	server.waitForDocument(id)
	for _, name := range server.copies() {
		info, err := os.Stat(filepath.Join(server.root, resourceDerivedDir, name))
		if err != nil {
			t.Fatal(err)
		}
		if strings.HasPrefix(name, id) && info.Size() != 284+8+lensMghMostBehind {
			t.Errorf("the copy has %d bytes", info.Size())
		}
	}
}

// Nothing else reads these files, so nobody is asked, and no conversion is begun that cannot succeed.
func TestTheViewerLeadsFreeSurferFilesToTheLensEngine(t *testing.T) {
	content := lensTestMgh{size: [4]int32{2, 2, 2, 1}, samples: make([]byte, 8)}.write(t)
	for enabled, want := range map[bool]struct{ lens, message string }{
		true:  {`{"supported": true, "format": "freesurfer"}`, "This file could not be shown."},
		false: {lensTestDisabled, "MGH files can't be previewed"},
	} {
		for _, service := range []int{0, http.StatusUnsupportedMediaType} {
			server := newLensTestServer(t, withFreeSurfer, withLensTestImageService(t, service),
				func(deps *ServerDeps) { deps.LensEngineEnabled = enabled })
			id := server.upload("scan.mgh", content)
			code, descriptor := server.viewer(id)
			message, _ := descriptor["message"].(string)
			if code != http.StatusOK || descriptor["kind"] != "unsupported" || !strings.HasPrefix(message, want.message) {
				t.Errorf("the image service has %d: viewer = %d %v", service, code, descriptor)
			}
			checkLensJSON(t, "lens", lensTestJSON(t, descriptor["lens"]), want.lens)
			if kind := uploadedResourceRecordForTest(t, server.memory, id).ContentType; kind != "application/octet-stream" {
				t.Errorf("the type is %q", kind)
			}
		}
	}
}

// Earlier versions kept the type that the browser names, and an upload that they have begun goes on.
func TestAnUploadOfAFreeSurferFileGoesOnWhateverItsTypeWas(t *testing.T) {
	t.Parallel()
	for name, kept := range map[string]string{
		"brain.mgz": "application/vnd.proteus.magazine", "brain.mgh.gz": "application/gzip",
	} {
		memory, router := reuploadTestRouter(t)
		body := uploadSessionCreateBody("upload", "scan", name, kept, []byte("bytes"), "")
		created := createUploadSessionForTest(t, router, body, "u", "o", http.StatusCreated)
		earlier := uploadSessionFileInput(created.Files[0])
		earlier.ContentType = kept
		if _, err := memory.UpsertUploadSessionFile(t.Context(), earlier); err != nil {
			t.Fatal(err)
		}
		createUploadSessionForTest(t, router, body, "u", "o", http.StatusOK)
	}
}
