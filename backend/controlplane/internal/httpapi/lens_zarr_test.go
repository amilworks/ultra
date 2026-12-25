package httpapi

import (
	"fmt"
	"maps"
	"net/http"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// lensTestStoreV2 is an OME-Zarr 0.4 store as zarr-python writes it, in which JSON has a
// bare NaN. The files the document leaves out are there as well.
func lensTestStoreV2() map[string]string {
	array := func(shape string) string {
		return `{
    "chunks": [2, 2],
    "compressor": null,
    "dtype": "<f4",
    "fill_value": NaN,
    "filters": null,
    "order": "C",
    "shape": ` + shape + `,
    "zarr_format": 2,
    "dimension_separator": "/"
}`
	}
	return map[string]string{
		".zgroup": "{\n    \"zarr_format\": 2\n}",
		".zattrs": `{"multiscales": ` + lensTestMultiscales("0", "1") + `,
			"omero": {"channels": [{"window": {"min": NaN, "max": -Infinity}, "label": "\"NaN\" <µ> & \\"}]}}`,
		".zmetadata": `{"metadata": {}}`,
		"0/.zarray":  array("[4, 4]"),
		"0/.zattrs":  `{}`,
		"0/0/0":      strings.Repeat("x", 16),
		"1/.zarray":  array("[2, 2]"),
	}
}

func TestLensDocumentOfABundle(t *testing.T) {
	for name, test := range map[string]struct {
		files    map[string]string
		metadata []string
	}{
		"Zarr v3": {lensTestStore(), []string{"0/zarr.json", "1/zarr.json", "zarr.json"}},
		"Zarr v2": {lensTestStoreV2(), []string{".zattrs", ".zgroup", "0/.zarray", "1/.zarray"}},
	} {
		t.Run(name, func(t *testing.T) {
			server := newLensTestServer(t)
			id := server.uploadBundle("scan.ome.zarr", test.files)
			answer := server.get(id, "lens")
			if kept := answer.Header().Get("Cache-Control"); kept != "no-store" {
				t.Errorf("Cache-Control = %q, want no-store", kept)
			}
			if kind := answer.Header().Get("Content-Type"); kind != "application/json" {
				t.Errorf("Content-Type = %q", kind)
			}
			document := server.document(id)
			if document.Format != "ultra-lens" || document.Version != 1 || document.Image != "" {
				t.Errorf("document = %+v", document)
			}
			checkLensJSON(t, "facts", lensTestJSON(t, document.Ultra), `{}`)
			if got := slices.Sorted(maps.Keys(document.Metadata)); !slices.Equal(got, test.metadata) {
				t.Errorf("metadata = %q, want %q", got, test.metadata)
			}
			for path, text := range document.Metadata {
				if text != test.files[path] {
					t.Errorf("%s = %q, want the text of the file %q", path, text, test.files[path])
				}
			}
		})
	}
}

// lensTestCollection is a store with several pictures, as bioformats2raw writes it.
func lensTestCollection(names ...string) map[string]string {
	files := map[string]string{
		"zarr.json":            `{"zarr_format": 3, "node_type": "group", "attributes": {"ome": {"version": "0.5", "bioformats2raw.layout": 3}}}`,
		"OME/METADATA.ome.xml": `<OME/>`,
	}
	series := make([]string, len(names))
	for i, name := range names {
		series[i] = fmt.Sprintf("%q", fmt.Sprint(i))
		files[fmt.Sprintf("%d/zarr.json", i)] = strings.Replace(
			lensTestGroupV3("0"), `"axes"`, fmt.Sprintf(`"name": %q, "axes"`, name), 1)
		files[fmt.Sprintf("%d/0/zarr.json", i)] = lensTestArrayV3("[4, 4]", "uint8")
		files[fmt.Sprintf("%d/0/c/0/0", i)] = strings.Repeat(string(rune('a'+i)), 4)
	}
	files["OME/zarr.json"] = `{"zarr_format": 3, "node_type": "group", "attributes": {"ome": {"version": "0.5", "series": [` +
		strings.Join(series, ", ") + `]}}}`
	return files
}

func TestLensOpensThePicturesOfACollection(t *testing.T) {
	listed := lensTestCollection("Overview", "", "Detail")
	listed["OME/zarr.json"] = strings.Replace(listed["OME/zarr.json"], `"0", "1", "2"`, `"2", "0", "1/"`, 1)

	for name, test := range map[string]struct {
		files map[string]string
		// images are those of the document, of which the first one is shown.
		images   string
		metadata []string
	}{
		"in the order of the list": {listed,
			`[{"path": "2", "name": "Detail"}, {"path": "0", "name": "Overview"}, {"path": "1"}]`,
			[]string{"2/0/zarr.json", "2/zarr.json"}},
		"by number": {numberedLensTestCollection("Overview", "", "Detail"),
			`[{"path": "0", "name": "Overview"}, {"path": "1"}, {"path": "2", "name": "Detail"}]`,
			[]string{"0/0/zarr.json", "0/zarr.json"}},
		"Zarr v2": {lensTestCollectionV2(),
			`[{"path": "0"}, {"path": "1"}]`,
			[]string{"0/.zattrs", "0/.zgroup", "0/0/.zarray", "0/1/.zarray"}},
	} {
		t.Run(name, func(t *testing.T) {
			server := newLensTestServer(t)
			id := server.uploadBundle("slides.ome.zarr", test.files)
			first := server.document(id)
			checkLensJSON(t, "facts", lensTestJSON(t, first.Ultra), `{"images": `+test.images+`}`)
			if first.Image != first.Ultra.Images[0].Path {
				t.Errorf("image = %q, want the first of %s", first.Image, test.images)
			}
			if got := slices.Sorted(maps.Keys(first.Metadata)); !slices.Equal(got, test.metadata) {
				t.Errorf("metadata = %q, want %q", got, test.metadata)
			}
			other := server.picture(id, "lens?image=1")
			if other.Image != "1" || other.Store != first.Store {
				t.Errorf("image = %q in %q, want 1 in %q", other.Image, other.Store, first.Store)
			}
			checkLensJSON(t, "facts", lensTestJSON(t, other.Ultra), `{"images": `+test.images+`}`)
			for path, text := range other.Metadata {
				if !strings.HasPrefix(path, "1/") || text != test.files[path] {
					t.Errorf("%s is not a file of the picture 1", path)
				}
			}
		})
	}
}

// numberedLensTestCollection has no list of its pictures.
func numberedLensTestCollection(names ...string) map[string]string {
	files := lensTestCollection(names...)
	delete(files, "OME/zarr.json")
	return files
}

// lensTestCollectionV2 has two pictures in Zarr v2.
func lensTestCollectionV2() map[string]string {
	files := map[string]string{
		".zgroup": `{"zarr_format": 2}`, ".zattrs": `{"bioformats2raw.layout": 3}`,
		"OME/.zgroup": `{"zarr_format": 2}`, "OME/.zattrs": `{"series": ["0", "1"]}`,
	}
	for path, text := range lensTestStoreV2() {
		files["0/"+path], files["1/"+path] = text, text
	}
	return files
}

const lensTestBrokenMetadata = `422 {"error":"lens_unreadable","reason":"metadata"}`

// TestLensReportsLostMetadata covers files that were uploaded and are gone. Without them the
// store looks as if it were no picture, or as if another one came first.
func TestLensReportsLostMetadata(t *testing.T) {
	huge := lensTestStore()
	huge["0/zarr.json"] = lensTestArrayV3("[1000000, 1000000]", "uint8")
	for name, test := range map[string]struct {
		files map[string]string
		lost  []string
	}{
		"of a picture":                       {lensTestStore(), []string{"zarr.json"}},
		"of a picture in Zarr v2":            {lensTestStoreV2(), []string{".zattrs"}},
		"of a picture in Zarr v2, all":       {lensTestStoreV2(), []string{".zattrs", ".zgroup"}},
		"of the finest level":                {lensTestStore(), []string{"0/zarr.json"}},
		"of the only level that is not huge": {huge, []string{"1/zarr.json"}},
		"of a collection":                    {lensTestCollection("a", "b"), []string{"zarr.json"}},
		"of the list of pictures":            {lensTestCollection("a", "b"), []string{"OME/zarr.json"}},
		"with the list of pictures":          {lensTestCollection("a", "b"), []string{"OME"}},
		"of the list in Zarr v2":             {lensTestCollectionV2(), []string{"OME/.zattrs"}},
		"of the first picture":               {lensTestCollection("a", "b"), []string{"0/zarr.json"}},
		"with the first picture":             {lensTestCollection("a", "b"), []string{"0"}},
		"of the first picture in Zarr v2":    {lensTestCollectionV2(), []string{"0/.zattrs"}},
		"of the first picture by number":     {numberedLensTestCollection("a", "b"), []string{"0/zarr.json"}},
		"with the first picture by number":   {numberedLensTestCollection("a", "b"), []string{"0"}},
		"of all pictures by number":          {numberedLensTestCollection("a", "b"), []string{"0", "1"}},
	} {
		t.Run(name, func(t *testing.T) {
			server := newLensTestServer(t)
			id := server.uploadBundle("scan.ome.zarr", test.files)
			server.document(id)
			server.lose(id, test.lost...)
			if got := server.answer(id, "lens"); got != lensTestBrokenMetadata {
				t.Errorf("document without %q = %.200s, want %s", test.lost, got, lensTestBrokenMetadata)
			}
		})
	}
}

func TestLensShowsWhatIsLeftOfACollection(t *testing.T) {
	for name, files := range map[string]map[string]string{
		"listed":    lensTestCollection("a", "b", "c"),
		"by number": numberedLensTestCollection("a", "b", "c"),
	} {
		for _, lost := range []string{"1/zarr.json", "1"} {
			t.Run(name+" without "+lost, func(t *testing.T) {
				server := newLensTestServer(t)
				id := server.uploadBundle("slides.ome.zarr", files)
				server.lose(id, lost)
				for path, image := range map[string]string{"lens": "0", "lens?image=2": "2"} {
					document := server.picture(id, path)
					if document.Image != image {
						t.Errorf("%s shows %q, want %q", path, document.Image, image)
					}
					checkLensJSON(t, "facts", lensTestJSON(t, document.Ultra),
						`{"images": [{"path": "0", "name": "a"}, {"path": "1"}, {"path": "2", "name": "c"}]}`)
				}
				if got := server.answer(id, "lens?image=1"); got != lensTestBrokenMetadata {
					t.Errorf("the lost picture = %.200s, want %s", got, lensTestBrokenMetadata)
				}
			})
		}
	}
}

// TestLensConcludesNothingWithoutTheListOfTheUpload covers a store that has lost its list. A
// picture that is complete does not need it.
func TestLensConcludesNothingWithoutTheListOfTheUpload(t *testing.T) {
	for name, test := range map[string]struct {
		files map[string]string
		lost  []string
		want  string
	}{
		"a picture":                      {lensTestStore(), nil, "200"},
		"a picture in Zarr v2":           {lensTestStoreV2(), nil, "200"},
		"a picture without a level":      {lensTestStore(), []string{"1"}, "200"},
		"a picture without its metadata": {lensTestStore(), []string{"zarr.json"}, lensTestBrokenMetadata},
		"pictures by number":             {numberedLensTestCollection("a", "b"), []string{"1"}, lensTestBrokenMetadata},
	} {
		t.Run(name, func(t *testing.T) {
			server := newLensTestServer(t)
			id := server.uploadBundle("scan.ome.zarr", test.files)
			server.lose(id, append(test.lost, treeManifestPath)...)
			if got := server.answer(id, "lens"); !strings.HasPrefix(got, test.want) {
				t.Errorf("document = %.200s, want %s", got, test.want)
			}
		})
	}
}

// The list of a large store has more than a MiB, and every part of the store is looked up in it.
func TestLensReadsTheListOfTheUploadOnce(t *testing.T) {
	server := newLensTestServer(t)
	id := server.uploadBundle("slides.ome.zarr", numberedLensTestCollection("a", "b"))
	store := server.document(id).Store
	server.lose(id, treeManifestPath)
	if got := server.answer(id, "lens?image=2"); !strings.HasPrefix(got, "404 ") {
		t.Errorf("a picture that never was = %s, want 404", got)
	}
	if got := server.get(id, store+"0/0/c/7/7").Header().Get("X-Ultra-Lens"); got != "absent" {
		t.Errorf("a chunk that never was = %q, want absent", got)
	}
}

func TestLensOpensAPictureInsideOfAPicture(t *testing.T) {
	server := newLensTestServer(t)
	files := lensTestStore()
	files["labels/zarr.json"] = `{"zarr_format": 3, "node_type": "group", "attributes": {"ome": {"labels": ["cells"]}}}`
	files["labels/cells/zarr.json"] = lensTestGroupV3("s0")
	files["labels/cells/s0/zarr.json"] = lensTestArrayV3("[4, 4]", "uint32")
	id := server.uploadBundle("scan.ome.zarr", files)
	document := server.picture(id, "lens?image=labels/cells")
	if got, want := slices.Sorted(maps.Keys(document.Metadata)), []string{"labels/cells/s0/zarr.json", "labels/cells/zarr.json"}; !slices.Equal(got, want) || document.Image != "labels/cells" {
		t.Errorf("picture %q with metadata %q, want %q", document.Image, got, want)
	}
	for _, image := range []string{
		"labels", "labels/nuclei", "0", "0/c", "labels/cells/", "/labels/cells", "labels//cells", "./labels/cells",
		"labels/../labels/cells", "..", "../..", "%2e%2e", "%2Fetc", "zarr.json", "cells%00", strings.Repeat("a", 5000),
	} {
		answer := server.get(id, "lens?image="+image)
		if answer.Code != http.StatusNotFound {
			t.Errorf("picture %.40q = %d, want 404", image, answer.Code)
		}
	}
}

func TestLensDocumentNeverReadsAnotherStore(t *testing.T) {
	const mark = "of-another-tenant"
	server := newLensTestServer(t)
	secret := lensTestStore()
	for path := range secret {
		secret[path] = strings.Replace(secret[path], `"zarr_format"`, `"note": "`+mark+`", "zarr_format"`, 1)
	}
	other := server.uploadBundle("b.ome.zarr", secret)
	// A store lies at {root}/bundles/{id}/{name}.
	away := "../../" + other + "/b.ome.zarr"

	attacks := map[string]map[string]string{}
	for _, path := range []string{
		away + "/0", "0/../" + away + "/0", "./" + away + "/0", server.stored(other) + "/0", "/0", "..", " " + away + "/0",
	} {
		files := lensTestStore()
		files["zarr.json"] = lensTestGroupV3(path)
		attacks["level "+path] = files

		coarse := lensTestStore()
		coarse["zarr.json"] = lensTestGroupV3("0", path)
		attacks["coarser level "+path] = coarse
	}
	for _, path := range []string{away, "/0", "0/../../x"} {
		files := lensTestCollection("one")
		files["OME/zarr.json"] = strings.Replace(files["OME/zarr.json"], `["0"]`, fmt.Sprintf(`["0", %q]`, path), 1)
		attacks["series "+path] = files
	}
	number := 0
	for name, files := range attacks {
		number++
		answer := server.get(server.uploadBundle(fmt.Sprintf("a%d.ome.zarr", number), files), "lens")
		if answer.Code != http.StatusNotFound || strings.Contains(answer.Body.String(), mark) {
			t.Errorf("%s = %d %s, want 404", name, answer.Code, answer.Body)
		}
	}

	id := server.uploadBundle("a.ome.zarr", lensTestStore())
	for _, image := range []string{away, "0/../" + away, server.stored(other), strings.ReplaceAll(away, "/", "%2F")} {
		answer := server.get(id, "lens?image="+image)
		if answer.Code != http.StatusNotFound || strings.Contains(answer.Body.String(), mark) {
			t.Errorf("image %s = %d %s, want 404", image, answer.Code, answer.Body)
		}
	}
}

func TestLensNormalisesThePathsOfLevels(t *testing.T) {
	server := newLensTestServer(t)
	files := lensTestStore()
	files["zarr.json"] = lensTestGroupV3("./0/", " 1 ", "")
	document := server.document(server.uploadBundle("scan.ome.zarr", files))
	want := []string{"0/zarr.json", "1/zarr.json", "zarr.json"}
	if got := slices.Sorted(maps.Keys(document.Metadata)); !slices.Equal(got, want) {
		t.Errorf("metadata = %q, want %q", got, want)
	}
}

func TestLensBundleRefusals(t *testing.T) {
	const (
		format    = `415 {"error":"lens_unsupported","reason":"format"}`
		dataType  = `415 {"error":"lens_unsupported","reason":"data_type"}`
		noCoarse  = `415 {"error":"lens_unsupported","reason":"no_coarse_level"}`
		metadata  = `422 {"error":"lens_unreadable","reason":"metadata"}`
		tooLarge  = `422 {"error":"lens_unreadable","reason":"too_large"}`
		shown     = `200`
		megabyte  = 1 << 20
		fiveAxes  = `[{"name":"t","type":"time"},{"name":"c","type":"channel"},{"name":"z","type":"space"},{"name":"y","type":"space"},{"name":"x","type":"space"}]`
		threeAxes = `["c", "y", "x"]`
	)
	with := func(changes map[string]string) map[string]string {
		files := lensTestStore()
		for path, text := range changes {
			if text == "" {
				delete(files, path)
				continue
			}
			files[path] = text
		}
		return files
	}
	axes := func(axes string) string {
		return strings.Replace(lensTestGroupV3("0"),
			`[{"name": "y", "type": "space"}, {"name": "x", "type": "space"}]`, axes, 1)
	}
	padded := func(text string, size int) string {
		return text + strings.Repeat(" ", size-len(text))
	}
	manyLevels := lensTestStore()
	levels := make([]string, 6)
	for i := range levels {
		levels[i] = fmt.Sprint(i)
		manyLevels[levels[i]+"/zarr.json"] = padded(lensTestArrayV3("[4, 4]", "uint8"), megabyte*9/10)
	}
	manyLevels["zarr.json"] = lensTestGroupV3(levels...)

	for name, test := range map[string]struct {
		files map[string]string
		want  string
	}{
		"a group without a picture": {map[string]string{
			"zarr.json": `{"zarr_format": 3, "node_type": "group", "attributes": {}}`, "a/zarr.json": lensTestArrayV3("[4, 4]", "uint8")}, format},
		"an array": {map[string]string{"zarr.json": lensTestArrayV3("[4, 4]", "uint8")}, format},
		"an array in numbers": {map[string]string{
			"zarr.json": `{"zarr_format": 3, "node_type": "group"}`, "0/zarr.json": lensTestArrayV3("[4, 4]", "uint8")}, format},
		"a plate, which lists wells": {map[string]string{
			"zarr.json":       `{"attributes": {"ome": {"plate": {"wells": [{"path": "A/1"}]}}}}`,
			"A/1/zarr.json":   `{"attributes": {"ome": {"well": {"images": [{"path": "0"}]}}}}`,
			"A/1/0/zarr.json": lensTestGroupV3("0"), "A/1/0/0/zarr.json": lensTestArrayV3("[4, 4]", "uint8")}, format},
		"sensor signals":        {map[string]string{".zgroup": `{"zarr_format":2}`, ".zattrs": `{"ultra":{"sensor_series":{}}}`}, format},
		"no metadata at all":    {map[string]string{"readme.txt": "nothing"}, format},
		"a picture of no level": {with(map[string]string{"zarr.json": lensTestGroupV3()}), format},
		"multiscales of another type": {with(map[string]string{
			"zarr.json": `{"attributes": {"ome": {"multiscales": {"datasets": 3}}}}`}), format},

		"complex numbers":        {with(map[string]string{"0/zarr.json": lensTestArrayV3("[4, 4]", "complex64")}), dataType},
		"an extension type":      {with(map[string]string{"0/zarr.json": strings.Replace(lensTestArrayV3("[4, 4]", "x"), `"x"`, `{"name": "numpy.datetime64"}`, 1)}), dataType},
		"no type":                {with(map[string]string{"0/zarr.json": `{"shape": [4, 4]}`}), dataType},
		"complex numbers in v2":  {changedLensTestStoreV2(`"<f4"`, `"<c8"`), dataType},
		"a structured type":      {changedLensTestStoreV2(`"<f4"`, `[["r", "|u1"], ["g", "|u1"]]`), dataType},
		"texts":                  {changedLensTestStoreV2(`"<f4"`, `"|S10"`), dataType},
		"big-endian numbers":     {changedLensTestStoreV2(`"<f4"`, `">u2"`), shown},
		"truth values":           {changedLensTestStoreV2(`"<f4"`, `"|b1"`), shown},
		"half precision numbers": {with(map[string]string{"0/zarr.json": lensTestArrayV3("[4, 4]", "float16")}), shown},

		"one huge level": {with(map[string]string{
			"zarr.json": lensTestGroupV3("0"), "0/zarr.json": lensTestArrayV3("[32769, 16384]", "uint8")}), noCoarse},
		"one level of 512 MiB": {with(map[string]string{
			"zarr.json": lensTestGroupV3("0"), "0/zarr.json": lensTestArrayV3("[32768, 16384]", "uint8")}), shown},
		"a huge level and a coarse one": {with(map[string]string{
			"0/zarr.json": lensTestArrayV3("[1000000, 1000000]", "uint8")}), shown},
		"a huge level and a lost coarse one": {with(map[string]string{
			"0/zarr.json": lensTestArrayV3("[1000000, 1000000]", "uint8"), "1/zarr.json": ""}), noCoarse},
		"sizes that overflow": {with(map[string]string{
			"zarr.json": lensTestGroupV3("0"), "0/zarr.json": lensTestArrayV3("[4294967296, 4294967296]", "uint8")}), noCoarse},
		"many small volumes": {with(map[string]string{
			"zarr.json": axes(fiveAxes), "0/zarr.json": lensTestArrayV3("[1000, 100, 64, 2048, 2048]", "uint8")}), shown},
		"many large volumes": {with(map[string]string{
			"zarr.json": axes(fiveAxes), "0/zarr.json": lensTestArrayV3("[1, 1, 129, 2048, 2048]", "uint8")}), noCoarse},
		"many channels with axes of version 0.3": {with(map[string]string{
			"zarr.json": axes(threeAxes), "0/zarr.json": lensTestArrayV3("[1000, 16384, 16384]", "uint8")}), shown},
		"many bands without axes": {with(map[string]string{
			"zarr.json": axes(`[]`), "0/zarr.json": strings.Replace(
				lensTestArrayV3("[1000, 16384, 16384]", "uint8"), `["y", "x"]`, `["band", "y", "x"]`, 1)}), shown},

		"a level in the directory of its group": {map[string]string{
			".zattrs": `{"multiscales": ` + lensTestMultiscales(".") + `}`,
			".zarray": `{"shape": [4, 4], "dtype": "|u1"}`, "0.0": "chunk"}, shown},
		"without the finest level":  {with(map[string]string{"0/zarr.json": ""}), metadata},
		"without a coarser level":   {with(map[string]string{"1/zarr.json": ""}), shown},
		"a group that is no JSON":   {with(map[string]string{"zarr.json": `{"attributes": `}), metadata},
		"an array that is no JSON":  {with(map[string]string{"0/zarr.json": `nothing`}), metadata},
		"attributes of v2, no JSON": {changedLensTestStoreV2(`{"multiscales"`, `{multiscales`), metadata},
		"bytes that are no text":    {with(map[string]string{"zarr.json": "\xff\xfe" + lensTestGroupV3("0")}), metadata},
		"bytes that are no text inside": {with(map[string]string{
			"0/zarr.json": strings.Replace(lensTestArrayV3("[4, 4]", "uint8"), `"attributes": {}`, "\"attributes\": {\"a\": \"\xc3\"}", 1)}), metadata},

		"a metadata file of 1 MiB":   {with(map[string]string{"0/zarr.json": padded(lensTestArrayV3("[4, 4]", "uint8"), megabyte)}), shown},
		"a metadata file over 1 MiB": {with(map[string]string{"0/zarr.json": padded(lensTestArrayV3("[4, 4]", "uint8"), megabyte+1)}), tooLarge},
		"a group file over 1 MiB":    {with(map[string]string{"zarr.json": padded(lensTestGroupV3("0"), megabyte+1)}), tooLarge},
		"a document over 4 MiB":      {manyLevels, tooLarge},
		"a document over 4 MiB only as JSON": {with(map[string]string{
			"zarr.json":   lensTestGroupV3("0", "1", "2"),
			"0/zarr.json": lensTestArrayV3("[4, 4]", "uint8") + strings.Repeat("\n", megabyte*9/10),
			"1/zarr.json": lensTestArrayV3("[4, 4]", "uint8") + strings.Repeat("\n", megabyte*9/10),
			"2/zarr.json": lensTestArrayV3("[4, 4]", "uint8") + strings.Repeat("\n", megabyte*9/10)}), tooLarge},
	} {
		t.Run(name, func(t *testing.T) {
			server := newLensTestServer(t)
			got := server.answer(server.uploadBundle("scan.ome.zarr", test.files), "lens")
			if got != test.want && !(test.want == shown && strings.HasPrefix(got, "200 ")) {
				t.Errorf("document = %.200s, want %s", got, test.want)
			}
		})
	}
}

func changedLensTestStoreV2(from, to string) map[string]string {
	files := lensTestStoreV2()
	for path := range files {
		files[path] = strings.Replace(files[path], from, to, 1)
	}
	return files
}

// TestLensRefusesChunksTheReaderWouldNotFind covers stores of Zarr v2 in which the names of the
// chunks and the metadata disagree. All chunks would count as empty.
func TestLensRefusesChunksTheReaderWouldNotFind(t *testing.T) {
	const stated = `,
    "dimension_separator": "/"`
	for name, test := range map[string]struct {
		// Of the two levels the second one is the coarser.
		separators [2]string
		chunks     []string
		want       string
	}{
		"in directories":                     {[2]string{stated, stated}, []string{"0/0/0", "0/1/1", "1/0/0"}, "200"},
		"in directories, not stated":         {[2]string{"", stated}, []string{"0/0/0", "0/1/1", "1/0/0"}, lensTestBrokenMetadata},
		"in directories, stated as flat":     {[2]string{strings.Replace(stated, "/", ".", 1), stated}, []string{"0/0/0"}, lensTestBrokenMetadata},
		"in directories without a first one": {[2]string{"", stated}, []string{"0/1/1"}, lensTestBrokenMetadata},
		"of a coarser level":                 {[2]string{stated, ""}, []string{"0/0/0", "1/0/0"}, lensTestBrokenMetadata},
		"flat, not stated":                   {[2]string{"", ""}, []string{"0/0.0", "0/1.1", "1/0.0"}, "200"},
		"none, not stated":                   {[2]string{"", ""}, nil, "200"},
	} {
		t.Run(name, func(t *testing.T) {
			files := lensTestStoreV2()
			delete(files, "0/0/0")
			for level, separator := range test.separators {
				array := fmt.Sprintf("%d/.zarray", level)
				files[array] = strings.Replace(files[array], stated, separator, 1)
			}
			for _, chunk := range test.chunks {
				files[chunk] = strings.Repeat("x", 16)
			}
			// A picture inside of a store is checked in the same way.
			inside := lensTestCollectionV2()
			maps.DeleteFunc(inside, func(path, _ string) bool { return strings.HasPrefix(path, "0/") })
			for path, text := range files {
				inside["0/"+path] = text
			}
			server := newLensTestServer(t)
			for _, files := range []map[string]string{files, inside} {
				got := server.answer(server.uploadBundle("scan.ome.zarr", files), "lens")
				if !strings.HasPrefix(got, test.want) {
					t.Errorf("document = %.200s, want %s", got, test.want)
				}
			}
		})
	}
}

func TestLensCutsALongListOfLevels(t *testing.T) {
	for count, note := range map[int]string{16: `{}`, 17: `{"notes": ["level:ignored:16"]}`, 40: `{"notes": ["level:ignored:16"]}`} {
		server := newLensTestServer(t)
		files := map[string]string{}
		levels := make([]string, count)
		for i := range levels {
			levels[i] = fmt.Sprintf("s%d", i)
			files[levels[i]+"/zarr.json"] = lensTestArrayV3("[4, 4]", "uint8")
		}
		files["zarr.json"] = lensTestGroupV3(levels...)
		document := server.document(server.uploadBundle("scan.ome.zarr", files))
		checkLensJSON(t, "facts", lensTestJSON(t, document.Ultra), note)
		if _, ok := document.Metadata["s15/zarr.json"]; !ok || len(document.Metadata) != 1+16 {
			t.Errorf("%d levels give %d metadata files, want the group and 16 levels", count, len(document.Metadata))
		}
		// The text of the group still lists all of them.
		if document.Metadata["zarr.json"] != files["zarr.json"] {
			t.Error("the text of the group was changed")
		}
	}
}

func TestLensListsManyPicturesWithoutOpeningAll(t *testing.T) {
	server := newLensTestServer(t)
	names := make([]string, 120)
	for i := range names {
		names[i] = fmt.Sprintf("field %d", i)
	}
	document := server.document(server.uploadBundle("plate.ome.zarr", lensTestCollection(names...)))
	images := document.Ultra.Images
	if len(images) != 120 {
		t.Fatalf("%d pictures are listed, want 120", len(images))
	}
	for i, image := range images {
		want := lensImage{Path: fmt.Sprint(i), Name: names[i]}
		if i >= 100 {
			want.Name = ""
		}
		if image != want {
			t.Errorf("picture %d = %+v, want %+v", i, image, want)
		}
	}
}

func TestLensRecognisesABundleByItsDirectory(t *testing.T) {
	server := newLensTestServer(t)
	id := server.uploadBundle("scan.ome.zarr", lensTestStore())
	record := uploadedResourceRecordForTest(t, server.memory, id)
	path := server.stored(id)
	record.OriginalName = "Patient 7, day 3"
	if got := lensFormatOf(record, path); got != "ome-zarr" {
		t.Errorf("renamed bundle = %q, want ome-zarr", got)
	}
	record.SHA256 = ""
	if got := lensFormatOf(record, path); got != "" {
		t.Errorf("bundle without a digest = %q, want none", got)
	}
	record = uploadedResourceRecordForTest(t, server.memory, id)
	if got := lensFormatOf(record, filepath.Join(path, "0")); got != "" {
		t.Errorf("directory inside of a bundle = %q, want none", got)
	}
}
