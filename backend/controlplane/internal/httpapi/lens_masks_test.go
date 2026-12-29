package httpapi

import (
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/openapi"
)

// lensTestThreshold is an entry as a viewer sends it. Somebody has set the value by hand: Otsu's is 1.
func lensTestThreshold(channel, time int, value float64, digest string) map[string]any {
	return map[string]any{
		"channel": channel, "t": time, "render_mode": "mask", "expected_revision": 0,
		"threshold_method": "manual", "threshold_value": value, "threshold_foreground": "above",
		"threshold_provenance": map[string]any{
			"method": "otsu-256-v1", "value": 1, "domain": "raw", "foreground": "above", "bins": 256,
			"channel": channel, "t": time, "source_sha256": digest,
			"sample_scope": "volume", "sample_count": 8, "z_samples": []int{0},
			"sampling_algorithm": "scalar-profile-otsu-256-v1", "sampling_strategy": "exact",
		},
	}
}

func (server *lensTestServer) digest(id string) string {
	server.t.Helper()
	return uploadedResourceRecordForTest(server.t, server.memory, id).SHA256
}

// save sends entries as the given user, who saw the file with this digest.
func (server *lensTestServer) save(id, digest, user, org string, entries map[string]any) *httptest.ResponseRecorder {
	server.t.Helper()
	calibration := map[string]any{"version": 1, "source_sha256": digest, "selections": entries}
	body := lensTestJSON(server.t, map[string]any{"metadata": map[string]any{viewerCalibrationKey: calibration}})
	request := httptest.NewRequest(http.MethodPatch, "/v2/resources/"+id, strings.NewReader(body))
	request.Header.Set("Content-Type", "application/json")
	return server.send(request, user, org)
}

// masks are what the document tells the given user of saved thresholds.
func (server *lensTestServer) masks(id, path, user, org string) *lensMasks {
	server.t.Helper()
	answer := server.send(httptest.NewRequest(http.MethodGet, "/v2/uploads/"+id+"/"+path, nil), user, org)
	var document lensDocument
	if err := json.Unmarshal(answer.Body.Bytes(), &document); err != nil || answer.Code != http.StatusOK {
		server.t.Fatalf("GET %s = %d %s", path, answer.Code, answer.Body)
	}
	return document.Ultra.Masks
}

// saved is masks for the owner: channel, time point, threshold and revision of each entry.
func (server *lensTestServer) saved(id, path string) string {
	server.t.Helper()
	var entries []string
	for _, entry := range server.masks(id, path, lensTestUser, lensTestOrg).Saved {
		entries = append(entries, fmt.Sprint(entry["channel"], " ", entry["t"], " ", entry["threshold_value"], " ", entry["revision"]))
	}
	return strings.Join(entries, ", ")
}

func (server *lensTestServer) share(id, user, org string) {
	server.t.Helper()
	body := fmt.Sprintf(`{"grantee_user_id":%q,"grantee_org_id":%q,"role":"read"}`, user, org)
	request := httptest.NewRequest(http.MethodPost, "/v2/resources/"+id+"/shares", strings.NewReader(body))
	request.Header.Set("Content-Type", "application/json")
	if answer := server.send(request, lensTestUser, lensTestOrg); answer.Code != http.StatusCreated {
		server.t.Fatalf("share = %d %s", answer.Code, answer.Body)
	}
}

func TestEverybodySeesAThresholdThatTheOwnerSaves(t *testing.T) {
	server := newLensTestServer(t)
	id := server.uploadBundle("cells.ome.zarr", lensTestStore())
	digest := server.digest(id)
	server.share(id, "bob", "org-b")
	if got := server.masks(id, "lens", "bob", "org-b"); got != nil {
		t.Errorf("nothing is saved, and bob cannot save anything, but he learns %+v", got)
	}
	checkLensJSON(t, "what the owner may do", lensTestJSON(t, server.masks(id, "lens", lensTestUser, lensTestOrg)),
		`{"source_sha256": "`+digest+`", "may_save": true, "saved": []}`)

	entries := map[string]any{"c0:t0": lensTestThreshold(0, 0, 17.9, digest)}
	if answer := server.save(id, digest, "bob", "org-b", entries); answer.Code != http.StatusNotFound {
		t.Errorf("bob's PATCH = %d %s, want 404", answer.Code, answer.Body)
	}
	if answer := server.save(id, digest, lensTestUser, lensTestOrg, entries); answer.Code != http.StatusOK {
		t.Fatalf("PATCH = %d %s", answer.Code, answer.Body)
	}
	want := lensTestThreshold(0, 0, 17, digest)
	delete(want, "expected_revision")
	want["revision"] = 1
	checkLensJSON(t, "what bob sees", lensTestJSON(t, server.masks(id, "lens", "bob", "org-b")),
		`{"source_sha256": "`+digest+`", "may_save": false, "saved": [`+lensTestJSON(t, want)+`]}`)
}

// The engine knows the numbers of its own files. This server has no image service.
func TestAThresholdIsSavedForEveryFileThatTheEngineOpens(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormats...))
	info, copied, _ := lensTestCopy(t)
	cells := server.upload("cells.nd2", []byte("what a microscope wrote"))
	server.copied(cells, "bioio", "uint16", info, copied)
	for name, id := range map[string]string{
		"a store of Zarr v3": server.uploadBundle("new.ome.zarr", lensTestStore()),
		"a store of Zarr v2": server.uploadBundle("old.ome.zarr", lensTestStoreV2()),
		"a volume of NIfTI":  server.upload("scan.nii", lensTestSeries(t)),
		"a TIFF":             server.upload("cells.tif", lensTestTIFF(newLensTestPage(40, 30))),
		"a PNG":              server.upload("figure.png", testPNGBytes(t, 40, 30)),
		"a copy":             cells,
	} {
		digest := server.digest(id)
		answer := server.save(id, digest, lensTestUser, lensTestOrg, map[string]any{
			"c0:t0": lensTestThreshold(0, 0, 12, digest),
		})
		if answer.Code != http.StatusOK || server.saved(id, "lens") != "0 0 12 1" {
			t.Errorf("%s: %d %s, saved %q", name, answer.Code, answer.Body, server.saved(id, "lens"))
		}
	}
}

func TestAThresholdIsTheNumberThatSamplesAreComparedWith(t *testing.T) {
	for _, test := range []struct {
		number      string
		value, want float64
	}{
		{"uint8", 120.9, 120}, {"uint8", -99, -1}, {"uint8", 999, 255},
		{"uint16", 65534.9, 65534}, {"int16", -32768.1, -32769}, {"int16", -0.5, -1},
		{"bool", 0.5, 0}, {"int8", -200, -129}, {"int32", 3e9, 1<<31 - 1}, {"uint32", 4e9, 4e9},
		{"int64", -1e300, -(1<<53 - 1)}, {"uint64", 1e300, 1<<53 - 1},
		{"float32", 0.1, float64(float32(0.1))}, {"float64", 0.1, 0.1}, {"float16", -2.5, -2.5},
	} {
		if got, ok := canonicalMaskThreshold(test.value, test.number); !ok || got != test.want {
			t.Errorf("%v as %s = %v, want %v", test.value, test.number, got, test.want)
		}
	}
	for number, value := range map[string]float64{
		"complex64": 1, "": 1, "uint8": math.NaN(), "float64": math.Inf(1), "float32": 1e39,
	} {
		if got, ok := canonicalMaskThreshold(value, number); ok {
			t.Errorf("%v as %q = %v, want none", value, number, got)
		}
	}
}

func TestAThresholdThatDoesNotFitTheFileIsRefused(t *testing.T) {
	server := newLensTestServer(t)
	id := server.uploadBundle("plate.ome.zarr", lensTestCollection("one", "two"))
	digest := server.digest(id)
	other := strings.Repeat("0", len(digest))
	changed := func(name string, value any) map[string]any {
		entry := lensTestThreshold(0, 0, 5, digest)
		entry[name] = value
		return entry
	}
	otsu := changed("threshold_method", "otsu-256-v1") // whose value would be 1
	inField := lensTestThreshold(0, 0, 5, digest)
	inField["threshold_provenance"].(map[string]any)["image"] = "0"
	for name, test := range map[string]struct {
		digest  string
		entries map[string]any
	}{
		"no such channel":               {digest, map[string]any{"c1:t0": lensTestThreshold(1, 0, 5, digest)}},
		"no such time point":            {digest, map[string]any{"c0:t1": lensTestThreshold(0, 1, 5, digest)}},
		"another content":               {other, map[string]any{"c0:t0": lensTestThreshold(0, 0, 5, other)}},
		"an unknown field":              {digest, map[string]any{"c0:t0": changed("opacity", 1)}},
		"another value than Otsu's":     {digest, map[string]any{"c0:t0": otsu}},
		"no such picture":               {digest, map[string]any{"c0:t0:7": changed("image", "7")}},
		"a path that leaves the store":  {digest, map[string]any{"c0:t0:../x": changed("image", "../x")}},
		"the first picture by its path": {digest, map[string]any{"c0:t0:0": changed("image", "0")}},
		"a picture without a path":      {digest, map[string]any{"c0:t0": changed("image", "")}},
		"a key that names no picture":   {digest, map[string]any{"c0:t0": changed("image", "1")}},
		"a field, but no plate":         {digest, map[string]any{"c0:t0": inField}},
		"a named channel, but no plate": {digest, map[string]any{"c0:t0:DAPI": changed("channel_name", "DAPI")}},
		"two pictures at once": {digest, map[string]any{
			"c0:t0": lensTestThreshold(0, 0, 5, digest), "c0:t0:1": changed("image", "1"),
		}},
		"nothing": {digest, map[string]any{}},
	} {
		if answer := server.save(id, test.digest, lensTestUser, lensTestOrg, test.entries); answer.Code != http.StatusBadRequest {
			t.Errorf("%s: %d %s, want 400", name, answer.Code, answer.Body)
		}
	}
	if saved := server.saved(id, "lens") + server.saved(id, "lens?image=1"); saved != "" {
		t.Errorf("%s was saved", saved)
	}
}

func TestEveryPictureOfAFileHasThresholdsOfItsOwn(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormats...))
	for name, id := range map[string]string{
		"a store": server.uploadBundle("plate.ome.zarr", lensTestCollection("one", "two")),
		"a TIFF":  server.upload("slide.tif", lensTestTIFF(newLensTestPage(40, 30), newLensTestPage(20, 25))),
	} {
		digest := server.digest(id)
		second := lensTestThreshold(0, 0, 20, digest)
		second["image"] = "1"
		for key, entry := range map[string]any{"c0:t0": lensTestThreshold(0, 0, 10, digest), "c0:t0:1": second} {
			if answer := server.save(id, digest, lensTestUser, lensTestOrg, map[string]any{key: entry}); answer.Code != http.StatusOK {
				t.Fatalf("%s: PATCH %s = %d %s", name, key, answer.Code, answer.Body)
			}
		}
		for path, want := range map[string]string{"lens": "0 0 10 1", "lens?image=0": "0 0 10 1", "lens?image=1": "0 0 20 1"} {
			if got := server.saved(id, path); got != want {
				t.Errorf("%s: %s has %q, want %q", name, path, got, want)
			}
		}
	}
}

// The wells are there to be compared. Which field Otsu's threshold is from is said along with it.
func TestAPlateHasOneThresholdForAllOfItsFields(t *testing.T) {
	server := newLensTestServer(t)
	id := server.uploadBundle("plate.ome.zarr", lensTestPlate("0.5"))
	digest := server.digest(id)
	foundIn := func(field string) map[string]any {
		entry := lensTestThreshold(0, 0, 10, digest)
		entry["threshold_provenance"].(map[string]any)["image"] = field
		return entry
	}
	save := func(key string, entry map[string]any) int {
		return server.save(id, digest, lensTestUser, lensTestOrg, map[string]any{key: entry}).Code
	}
	if status := save("c0:t0", foundIn("B/1/3")); status != http.StatusOK {
		t.Fatalf("PATCH = %d", status)
	}
	for _, path := range []string{"lens", "lens?image=B/2/0", "lens?image=B/1/3", "lens?image=A/3"} {
		saved := server.masks(id, path, lensTestUser, lensTestOrg).Saved
		if len(saved) != 1 || saved[0]["threshold_value"] != 10.0 || saved[0]["image"] != nil {
			t.Fatalf("%s has %v, want the threshold of the plate", path, saved)
		}
		if field := saved[0]["threshold_provenance"].(map[string]any)["image"]; field != "B/1/3" {
			t.Errorf("%s says that Otsu's threshold is from %v, want B/1/3", path, field)
		}
	}
	alone := foundIn("B/1/3")
	alone["image"] = "B/1/3"
	if status := save("c0:t0:B/1/3", alone); status != http.StatusBadRequest {
		t.Errorf("a threshold for one field alone = %d, want 400", status)
	}
	if status := save("c0:t0", foundIn("../secret")); status != http.StatusBadRequest {
		t.Errorf("a path that leaves the store = %d, want 400", status)
	}
}

// lensTestThree makes a field of a plate one with three channels, or three time points, of 16 bits.
func lensTestThree(files map[string]string, field, axis, kind string) {
	files[field+"/zarr.json"] = strings.Replace(lensTestGroupV3("0"), `"axes": [`,
		fmt.Sprintf(`"axes": [{"name": %q, "type": %q}, `, axis, kind), 1)
	array := strings.Replace(lensTestArrayV3("[3, 4, 4]", "uint16"), `[2, 2]`, `[1, 2, 2]`, 1)
	files[field+"/0/zarr.json"] = strings.Replace(array, `["y", "x"]`, fmt.Sprintf(`[%q, "y", "x"]`, axis), 1)
}

// They need not be alike. Those of a later staining have other channels, and often other numbers.
func TestAThresholdOfAPlateIsCheckedAgainstTheFieldThatItIsFrom(t *testing.T) {
	files := lensTestPlate("0.5")
	lensTestThree(files, "B/1/2", "c", "channel")
	lensTestThree(files, "B/1/3", "t", "time")
	server := newLensTestServer(t)
	id := server.uploadBundle("plate.ome.zarr", files)
	digest := server.digest(id)
	from := func(field string, channel, time int) map[string]any {
		entry := lensTestThreshold(channel, time, 1000, digest)
		entry["threshold_provenance"].(map[string]any)["image"] = field
		return entry
	}
	for _, test := range []struct {
		name    string
		entries map[string]any
		status  int
	}{
		{"a time point that not all fields have", map[string]any{
			"c0:t0": from("B/1/0", 0, 0), "c0:t2": from("B/1/3", 0, 2),
		}, http.StatusOK},
		{"a channel that no other field has", map[string]any{"c1:t0": from("B/1/2", 1, 0)}, http.StatusOK},
		{"a channel that it does not have", map[string]any{"c2:t0": from("B/1/0", 2, 0)}, http.StatusBadRequest},
	} {
		if answer := server.save(id, digest, lensTestUser, lensTestOrg, test.entries); answer.Code != test.status {
			t.Errorf("%s: %d %s, want %d", test.name, answer.Code, answer.Body, test.status)
		}
	}
	if got, want := server.saved(id, "lens?image=B/1/2"), "0 0 1000 1, 1 0 1000 1"; got != want {
		t.Errorf("saved %q, want %q", got, want)
	}
}

// Some plates are stained again and again. Each time adds a field to every well, with other channels at the
// same places.
func TestAPlateHasOneThresholdForAllChannelsOfAName(t *testing.T) {
	files := lensTestPlate("0.5")
	lensTestThree(files, "B/1/2", "c", "channel")
	server := newLensTestServer(t)
	id := server.uploadBundle("plate.ome.zarr", files)
	digest := server.digest(id)
	named := func(name any, field string) map[string]any {
		entry := lensTestThreshold(0, 0, 10, digest)
		entry["channel_name"] = name
		entry["threshold_provenance"].(map[string]any)["image"] = field
		return entry
	}
	save := func(key string, entry map[string]any) int {
		return server.save(id, digest, lensTestUser, lensTestOrg, map[string]any{key: entry}).Code
	}
	for key, entry := range map[string]map[string]any{
		"c0:t0:DAPI": named("DAPI", "B/1/0"), "c0:t0:CD45: red": named("CD45: red", "B/1/2"),
	} {
		if status := save(key, entry); status != http.StatusOK {
			t.Fatalf("%s = %d", key, status)
		}
	}
	var names []any
	for _, entry := range server.masks(id, "lens?image=B/1/2", lensTestUser, lensTestOrg).Saved {
		names = append(names, entry["channel_name"], entry["revision"])
	}
	if got, want := fmt.Sprint(names), "[CD45: red 1 DAPI 1]"; got != want {
		t.Errorf("saved for %s, want %s", got, want)
	}
	for key, entry := range map[string]map[string]any{
		"c0:t0": named("DAPI", "B/1/0"), "c0:t0:GFP": named("DAPI", "B/1/0"),
		"c0:t0:": named("", "B/1/0"), "c0:t0:7": named(7, "B/1/0"),
	} {
		if status := save(key, entry); status != http.StatusBadRequest {
			t.Errorf("%s for %v = %d, want 400", key, entry["channel_name"], status)
		}
	}
}

// The previous viewer shows the first picture of a file only, and would drop everything that is saved if
// it did not understand one entry.
func TestThePreviousViewerLearnsOnlyOfThresholdsThatItCanShow(t *testing.T) {
	entry := func(value float64) map[string]any {
		entry := lensTestThreshold(0, 0, value, "digest")
		delete(entry, "expected_revision")
		entry["revision"] = 1
		return entry
	}
	ofAnother := entry(20)
	ofAnother["image"] = "1"
	core := testScalarMaskViewerInfo(1, 1, 5, "uint16")
	injectControlPlaneViewerFields(core, resourceRecord{
		OriginalName: "slide.tif", ContentType: "image/tiff", SHA256: "digest",
		Metadata: domain.JSONMap{viewerCalibrationKey: map[string]any{
			"version": 1, "source_sha256": "digest",
			"selections": map[string]any{"c0:t0": entry(10), "c0:t0:1": ofAnother},
		}},
	})
	checkLensJSON(t, "what the previous viewer reads", lensTestJSON(t, core["viewer_calibrations"]),
		`{"version": 1, "source_sha256": "digest", "selections": {"c0:t0": `+lensTestJSON(t, entry(10))+`}}`)
}

func TestTwoWhoSaveAtOnceDoNotOverwriteEachOther(t *testing.T) {
	server := newLensTestServer(t)
	id := server.uploadBundle("cells.ome.zarr", lensTestStore())
	digest := server.digest(id)
	for _, test := range []struct {
		value    float64
		revision int
		status   int
		saved    string
	}{
		{10, 0, http.StatusOK, "0 0 10 1"},
		{20, 0, http.StatusConflict, "0 0 10 1"}, // has not seen the first one
		{20, 1, http.StatusOK, "0 0 20 2"},
	} {
		entry := lensTestThreshold(0, 0, test.value, digest)
		entry["expected_revision"] = test.revision
		answer := server.save(id, digest, lensTestUser, lensTestOrg, map[string]any{"c0:t0": entry})
		if answer.Code != test.status || server.saved(id, "lens") != test.saved {
			t.Errorf("%v after revision %d: %d, saved %q, want %d and %q",
				test.value, test.revision, answer.Code, server.saved(id, "lens"), test.status, test.saved)
		}
	}
}

func TestAThresholdCannotBeSavedWhileTheFileIsPrepared(t *testing.T) {
	server := newLensTestServer(t)
	server.engine.patience = 10 * time.Millisecond
	id := server.upload("scan.nii.gz", lensTestGzip(t, lensTestSeries(t)))
	digest := server.digest(id)
	release := server.holdUnpacking(id)
	entries := map[string]any{"c0:t0": lensTestThreshold(0, 0, 5, digest)}
	answer := server.save(id, digest, lensTestUser, lensTestOrg, entries)
	if answer.Code != http.StatusServiceUnavailable || answer.Header().Get("Retry-After") != "1" {
		t.Errorf("PATCH = %d, Retry-After %q, want 503 and 1", answer.Code, answer.Header().Get("Retry-After"))
	}
	release()
	server.waitForDocument(id)
	if answer := server.save(id, digest, lensTestUser, lensTestOrg, entries); answer.Code != http.StatusOK {
		t.Errorf("PATCH = %d %s", answer.Code, answer.Body)
	}
}

func TestSavedThresholdsKeepNoPictureFromOpening(t *testing.T) {
	const times = 3000
	server := newLensTestServer(t)
	store := lensTestStore()
	// Three texts of nearly 1 MiB each leave room for the document, and not for what is saved.
	padding := fmt.Sprintf(`"attributes": {"padding": %q}`, strings.Repeat("x", 1<<20-1000))
	store["zarr.json"] = strings.ReplaceAll(lensTestGroupV3("0", "1", "2"), `"axes": [`, `"axes": [{"name": "t", "type": "time"}, `)
	for level := range 3 {
		array := lensTestArrayV3(fmt.Sprintf("[%d, 4, 4]", times), "uint8")
		array = strings.Replace(array, `"chunk_shape": [2, 2]`, `"chunk_shape": [1, 2, 2]`, 1)
		array = strings.Replace(array, `"dimension_names": ["y", "x"]`, `"dimension_names": ["t", "y", "x"]`, 1)
		store[fmt.Sprintf("%d/zarr.json", level)] = strings.Replace(array, `"attributes": {}`, padding, 1)
	}
	id := server.uploadBundle("series.ome.zarr", store)
	digest := server.digest(id)
	entries := map[string]any{}
	for time := range times {
		entries[fmt.Sprintf("c0:t%d", time)] = lensTestThreshold(0, time, 5, digest)
	}
	if answer := server.save(id, digest, lensTestUser, lensTestOrg, entries); answer.Code != http.StatusOK {
		t.Fatalf("PATCH = %d %.200s", answer.Code, answer.Body)
	}
	if masks := server.masks(id, "lens", lensTestUser, lensTestOrg); masks != nil {
		t.Errorf("the document has %d saved thresholds and more than %d bytes", len(masks.Saved), lensDocumentBytes)
	}
}

func TestTheExampleOfSavedThresholdsIsAsItIsDescribed(t *testing.T) {
	contract, err := os.ReadFile("../../../../engine/docs/wire.md")
	if err != nil {
		t.Fatal(err)
	}
	example := lensTestExample(string(contract), "One more fact, `masks`")
	checkLensContract(t, "the example of saved thresholds", []byte(example), &openapi.LensFacts{})
}
