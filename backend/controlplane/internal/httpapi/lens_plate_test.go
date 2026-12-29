package httpapi

import (
	"fmt"
	"image"
	"image/png"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
)

const (
	lensTestPlateText = `{"name": "Screen 7", "field_count": 4, "rows": [{"name": "A"}, {"name": "B"}],
		"columns": [{"name": "1"}, {"name": "2"}, {"name": "3"}],
		"acquisitions": [{"id": 1601, "name": "Before"}, {"id": 1602}],
		"wells": [{"path": "B/2", "rowIndex": 1, "columnIndex": 1}, {"path": "A/1"}, {"path": "A/2"},
			{"path": "A/3"}, {"path": "B/1"}, {"path": "B/3"}]}`
	lensTestWellOfOne  = `{"images": [{"path": "0", "acquisition": 1601}]}`
	lensTestWellOfFour = `{"images": [{"path": "0", "acquisition": 1601}, {"path": "1", "acquisition": 1601},
		{"path": "2", "acquisition": 1602}, {"path": "3", "acquisition": 1602}]}`
	// What the document says of it. The fields are those of a well.
	lensTestPlateFacts = `{"plate": {"name": "Screen 7", "rows": ["A", "B"], "columns": ["1", "2", "3"],
		"wells": ["A/3", "B/1", "B/2", "B/3"], "acquisitions": [{"id": "1601", "name": "Before"}, {"id": "1602"}],
		"fields": %s}}`
)

// lensTestPlate has six wells, and the list of them is in no order. A1 was never uploaded, A2 has no field,
// A3 has one, and the wells of row B have two of each time that the plate was under the microscope.
func lensTestPlate(version string) map[string]string {
	files := map[string]string{}
	group := func(path, ome string) {
		if version == "0.5" {
			files[lensJoin(path, "zarr.json")] = `{"zarr_format": 3, "node_type": "group", "attributes": {"ome": ` + ome + `}}`
			return
		}
		files[lensJoin(path, ".zgroup")], files[lensJoin(path, ".zattrs")] = `{"zarr_format": 2}`, ome
	}
	picture := lensTestStoreV2()
	if version == "0.5" {
		picture = lensTestStore()
	}
	group("", `{"version": "`+version+`", "plate": `+lensTestPlateText+`}`)
	group("A/2", `{"well": {"images": []}}`)
	for well, fields := range map[string]int{"A/3": 1, "B/1": 4, "B/2": 4, "B/3": 4} {
		if fields == 1 {
			group(well, `{"well": `+lensTestWellOfOne+`}`)
		} else {
			group(well, `{"well": `+lensTestWellOfFour+`}`)
		}
		for field := range fields {
			for path, text := range picture {
				files[fmt.Sprintf("%s/%d/%s", well, field, path)] = text
			}
		}
	}
	return files
}

func lensTestFields(well string) string {
	return fmt.Sprintf(`[{"path": "%[1]s/0", "acquisition": "1601"}, {"path": "%[1]s/1", "acquisition": "1601"},
		{"path": "%[1]s/2", "acquisition": "1602"}, {"path": "%[1]s/3", "acquisition": "1602"}]`, well)
}

func TestLensOpensAPlateInTheMiddleOfItsWells(t *testing.T) {
	for _, version := range []string{"0.4", "0.5"} {
		t.Run(version, func(t *testing.T) {
			server := newLensTestServer(t)
			document := server.document(server.uploadBundle("plate.ome.zarr", lensTestPlate(version)))
			if document.Image != "B/2/0" {
				t.Errorf("image = %q, want B/2/0", document.Image)
			}
			checkLensJSON(t, "facts", lensTestJSON(t, document.Ultra),
				fmt.Sprintf(lensTestPlateFacts, lensTestFields("B/2")))
			for path := range document.Metadata {
				if !strings.HasPrefix(path, "B/2/0/") {
					t.Errorf("%s is not a file of the field", path)
				}
			}
		})
	}
}

func TestLensOpensAWellOrAFieldOfAPlate(t *testing.T) {
	server := newLensTestServer(t)
	files := lensTestPlate("0.5")
	files["B/1/1/labels/cells/zarr.json"] = lensTestGroupV3("0")
	files["B/1/1/labels/cells/0/zarr.json"] = lensTestArrayV3("[4, 4]", "uint32")
	id := server.uploadBundle("plate.ome.zarr", files)
	for asked, want := range map[string]string{
		"B/1": "B/1/0", "B/1/3": "B/1/3", "A/3": "A/3/0", "A/3/2": "A/3/0", "B/1/1/labels/cells": "B/1/1/labels/cells",
	} {
		document := server.picture(id, "lens?image="+asked)
		if document.Image != want {
			t.Errorf("%s opens %q, want %q", asked, document.Image, want)
		}
		fields := `[{"path": "A/3/0", "acquisition": "1601"}]`
		if strings.HasPrefix(asked, "B/1") {
			fields = lensTestFields("B/1")
		}
		checkLensJSON(t, "facts of "+asked, lensTestJSON(t, document.Ultra), fmt.Sprintf(lensTestPlateFacts, fields))
	}
	for _, asked := range []string{"A/1", "A/1/0", "A/2", "A/2/0", "C/1", "A", "A/", "OME", "B/1/1/labels"} {
		if got := server.answer(id, "lens?image="+asked); !strings.HasPrefix(got, "404 ") {
			t.Errorf("%s = %.200s, want 404", asked, got)
		}
	}
}

// bioformats2raw writes both.
func TestLensPrefersAPlateToAListOfPictures(t *testing.T) {
	files := lensTestPlate("0.5")
	files["zarr.json"] = strings.Replace(files["zarr.json"], `"plate"`, `"bioformats2raw.layout": 3, "plate"`, 1)
	files["OME/zarr.json"] = `{"attributes": {"ome": {"series": ["A/3/0", "B/1/0", "B/1/1"]}}}`
	server := newLensTestServer(t)
	document := server.document(server.uploadBundle("plate.ome.zarr", files))
	checkLensJSON(t, "facts", lensTestJSON(t, document.Ultra), fmt.Sprintf(lensTestPlateFacts, lensTestFields("B/2")))
}

// Nothing of the wells beside the one that is open is read. One of 1536 may have got lost, and only whoever
// goes there hears of it.
func TestLensOpensAPlateWithDamagedWells(t *testing.T) {
	for _, lost := range []string{"B/2/zarr.json", "B/2/0/zarr.json", "B/2/0/0/zarr.json", "B/2"} {
		t.Run(lost, func(t *testing.T) {
			server := newLensTestServer(t)
			id := server.uploadBundle("plate.ome.zarr", lensTestPlate("0.5"))
			server.lose(id, lost)
			document := server.document(id)
			if document.Image != "B/3/0" {
				t.Errorf("image = %q, want B/3/0, which is the next from the middle", document.Image)
			}
			checkLensJSON(t, "facts", lensTestJSON(t, document.Ultra),
				fmt.Sprintf(lensTestPlateFacts, lensTestFields("B/3")))
			if got := server.answer(id, "lens?image=B/2"); got != lensTestBrokenMetadata {
				t.Errorf("the damaged well = %.200s, want %s", got, lensTestBrokenMetadata)
			}
		})
	}
	server := newLensTestServer(t)
	id := server.uploadBundle("plate.ome.zarr", lensTestPlate("0.5"))
	server.lose(id, "A", "B")
	if got := server.answer(id, "lens"); got != lensTestBrokenMetadata {
		t.Errorf("a plate without its wells = %.200s, want %s", got, lensTestBrokenMetadata)
	}
}

func TestLensTakesPlatesAsWritersWriteThem(t *testing.T) {
	well := func(files map[string]string, path string) {
		files[path+"/zarr.json"] = `{"attributes": {"ome": {"well": {"images": [{"path": "000001"}, {"path": 7}]}}}}`
		for name, text := range lensTestStore() {
			files[path+"/000001/"+name] = text
		}
	}
	for name, test := range map[string]struct {
		plate string
		wells []string
		want  string
	}{
		"names as numbers, in the order in which they were met": {
			`{"rows": [{"name": 2}, {"name": 1}], "columns": [{"name": 10}, {"name": 9}],
				"acquisitions": [{"id": "0"}], "wells": [{"path": "2/10"}, {"path": "1/9"}, {"path": "2/9"}]}`,
			[]string{"1/9", "2/9", "2/10"},
			`"rows": ["1", "2"], "columns": ["9", "10"], "wells": ["1/9", "2/9", "2/10"], "acquisitions": [{"id": "0"}]`},
		"only paths, as before version 0.4": {
			`{"wells": [{"path": "AA/01"}, {"path": "./B/02/"}, {"path": "B/02"}, {"path": "readme"}, {"path": "B/02/x"}, {"path": "../B/02"}]}`,
			[]string{"AA/01", "B/02"},
			`"rows": ["B", "AA"], "columns": ["01", "02"], "wells": ["B/02", "AA/01"]`},
		"names of treatments": {
			`{"rows": [{"name": "untreated"}, {"name": "drug"}], "columns": [{"name": "1"}], "wells": [{"path": "drug/1"}, {"path": "untreated/1"}]}`,
			[]string{"drug/1", "untreated/1"},
			`"rows": ["untreated", "drug"], "columns": ["1"], "wells": ["untreated/1", "drug/1"]`},
	} {
		t.Run(name, func(t *testing.T) {
			files := map[string]string{"zarr.json": `{"attributes": {"ome": {"plate": ` + test.plate + `}}}`}
			for _, path := range test.wells {
				well(files, path)
			}
			server := newLensTestServer(t)
			document := server.document(server.uploadBundle("plate.ome.zarr", files))
			fields := fmt.Sprintf(`[{"path": %q}]`, document.Image)
			checkLensJSON(t, "facts", lensTestJSON(t, document.Ultra), `{"plate": {`+test.want+`, "fields": `+fields+`}}`)
		})
	}
}

func TestLensStopsLookingForAWellThatHoldsAPicture(t *testing.T) {
	for name, test := range map[string]struct{ empty, bytes int }{
		"after a hundred wells": {empty: lensMaxTriedWells},
		"after 4 MiB of them":   {empty: 5, bytes: 1_000_000},
	} {
		t.Run(name, func(t *testing.T) {
			files := map[string]string{}
			var wells []string
			// The last well in the row is the last one to be tried. It is the one with a picture.
			for number := range test.empty + 1 {
				path := fmt.Sprintf("A/%d", number)
				wells = append(wells, fmt.Sprintf(`{"path": %q}`, path))
				files[path+"/zarr.json"] = `{"attributes": {"ome": {"well": {"images": [{"path": "0"}]}}}}` +
					strings.Repeat(" ", test.bytes)
				files[path+"/tables/zarr.json"] = `{}`
			}
			last := fmt.Sprintf("A/%d", test.empty)
			for path, text := range lensTestStore() {
				files[last+"/0/"+path] = text
			}
			files["zarr.json"] = `{"attributes": {"ome": {"plate": {"wells": [` + strings.Join(wells, ", ") + `]}}}}`
			server := newLensTestServer(t)
			id := server.uploadBundle("plate.ome.zarr", files)
			if got, want := server.answer(id, "lens"), `415 {"error":"lens_unsupported","reason":"format"}`; got != want {
				t.Errorf("document = %.200s, want %s", got, want)
			}
			if document := server.picture(id, "lens?image="+last); document.Image != last+"/0" {
				t.Errorf("%s opens %q", last, document.Image)
			}
		})
	}
}

// The metadata has room for 70,000 mentions of a well, and a well may have as many files.
func TestLensLooksForTheFoldersOfAWellOnce(t *testing.T) {
	var files []string
	for number := range 1000 {
		files = append(files, fmt.Sprintf("A/1/%d", number))
	}
	list := lensTestList(files...)
	zarr := &lensZarrStore{bundle: &lensBundle{list: func() (lensList, error) { return list, nil }}}
	effort := func(mentions int) float64 {
		var text lensPlateText
		wells := strings.Repeat(`{"path": "A/1"},`, mentions)
		if err := parseLensJSON(`{"wells": [`+strings.TrimSuffix(wells, ",")+`]}`, &text); err != nil {
			t.Fatal(err)
		}
		return testing.AllocsPerRun(1, func() {
			if plate, err := zarr.plate(&text); err != nil || len(plate.Wells) != 0 {
				t.Errorf("the plate has the wells %q (%v), want none", plate.Wells, err)
			}
		})
	}
	if once, often := effort(1), effort(100); often > 2*once {
		t.Errorf("a well with 1000 files takes %.0f allocations, and %.0f if it is listed 100 times", once, often)
	}
}

func TestLensPutsTheEdgesOfAPlateInOrder(t *testing.T) {
	for _, test := range []struct{ names, want string }{
		{"10 9 1 11", "1 9 10 11"},
		{"03 10 05", "03 05 10"},
		{"C AB A AA", "A C AA AB"},
		{"b a", "a b"},
		{"1 1  2", "1 2"},
		{"D10 D9", "D10 D9"},
		{"low high 3", "low high 3"},
	} {
		if got := strings.Join(lensEdge(strings.Split(test.names, " ")), " "); got != test.want {
			t.Errorf("%s = %s, want %s", test.names, got, test.want)
		}
	}
}

func TestLensBeginsWithTheWellsInTheMiddle(t *testing.T) {
	plate := &lensPlate{places: map[string][2]int{}}
	for row := range 8 {
		for column := range 12 {
			well := fmt.Sprintf("%c/%d", 'A'+row, column+1)
			plate.Wells = append(plate.Wells, well)
			plate.places[well] = [2]int{row, column}
		}
	}
	wells := plate.fromMiddle()
	if got, want := wells[:4], []string{"D/6", "D/7", "E/6", "E/7"}; !slices.Equal(got, want) {
		t.Errorf("the first wells are %q, want %q", got, want)
	}
	corners := slices.Sorted(slices.Values(wells[92:]))
	if want := []string{"A/1", "A/12", "H/1", "H/12"}; !slices.Equal(corners, want) {
		t.Errorf("the last wells are %q, want %q", corners, want)
	}
}

// The service that draws the small pictures draws one picture of a store. It would refuse the whole store.
func TestThumbnailOfAStoreShowsThePictureThatOpensFirst(t *testing.T) {
	asked := make(chan string, 1)
	service := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		asked <- r.URL.Query().Get("path")
		w.Header().Set("Content-Type", "image/png")
		_ = png.Encode(w, image.NewGray(image.Rect(0, 0, 4, 4)))
	}))
	t.Cleanup(service.Close)
	collection := map[string]string{"OME/.zattrs": `{"series": ["1", "0"]}`, "OME/.zgroup": `{"zarr_format": 2}`,
		".zattrs": `{"bioformats2raw.layout": 3}`, ".zgroup": `{"zarr_format": 2}`}
	for path, text := range lensTestStoreV2() {
		collection["0/"+path], collection["1/"+path] = text, text
	}
	for _, isLensOn := range []bool{true, false} {
		server := newLensTestServer(t, func(deps *ServerDeps) {
			deps.NgffServiceURL, deps.LensEngineEnabled = service.URL, isLensOn
		})
		for name, test := range map[string]struct {
			files map[string]string
			want  string
		}{
			"plate.ome.zarr":      {lensTestPlate("0.4"), "/B/2/0"},
			"plate05.ome.zarr":    {lensTestPlate("0.5"), "/B/2/0"},
			"collection.ome.zarr": {collection, "/1"},
			"picture.ome.zarr":    {lensTestStoreV2(), ""},
		} {
			server.thumbnail(server.uploadBundle(name, test.files))
			want := name + test.want
			if !isLensOn {
				want = name
			}
			if got := <-asked; !strings.HasSuffix(got, want) {
				t.Errorf("Lens is on: %t. The small picture shows %s, want …%s", isLensOn, got, want)
			}
		}
	}
}
