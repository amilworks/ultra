package httpapi

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"syscall"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func TestLensStoreSendsABundleAsItWasUploaded(t *testing.T) {
	server := newLensTestServer(t)
	files := lensTestStore()
	id := server.uploadBundle("scan.ome.zarr", files)
	document := server.document(id)
	for path, content := range files {
		answer := server.get(id, document.Store+path, "Accept-Encoding: gzip, deflate, br, zstd")
		if answer.Code != http.StatusOK || answer.Body.String() != content {
			t.Errorf("%s = %d %q, want the uploaded %q", path, answer.Code, answer.Body, content)
		}
		checkLensObjectHeaders(t, path, answer)
	}
}

func checkLensObjectHeaders(t *testing.T, path string, answer *httptest.ResponseRecorder) {
	t.Helper()
	for name, want := range map[string]string{
		"Content-Type":           "application/octet-stream",
		"X-Content-Type-Options": "nosniff",
		"Cache-Control":          "private, max-age=604800, immutable",
		"Content-Encoding":       "",
		"X-Ultra-Lens":           "",
	} {
		if got := answer.Header().Get(name); got != want {
			t.Errorf("%s of %s = %q, want %q", name, path, got, want)
		}
	}
}

func TestLensStoreSendsRanges(t *testing.T) {
	server := newLensTestServer(t)
	shard := lensTestSamples(1000)
	files := lensTestStore()
	files["0/c/0/0"] = string(shard)
	bundle := server.uploadBundle("sharded.ome.zarr", files)
	// Two of the three planes make a chunk. The last one has a chunk of its own, half of which
	// is not in the file.
	const plane = 100_000
	samples := lensTestSamples(3 * plane)
	volume := server.upload("volume.nii", lensTestNifti{
		datatype: 2, dims: []int64{1000, 100, 3}, samples: samples,
	}.write(t, 1))
	chunk := append(bytes.Clone(samples[2*plane:]), make([]byte, plane)...)

	for _, object := range []struct {
		id, path string
		content  []byte
	}{
		{bundle, server.document(bundle).Store + "0/c/0/0", shard},
		{volume, server.document(volume).Store + "0/c/0/0/1/0/0", chunk},
	} {
		size := len(object.content)
		for _, test := range []struct {
			asked    string
			from, to int // of the bytes sent, nothing if both are 0
		}{
			{asked: "bytes=0-9", from: 0, to: 10},
			{asked: "bytes=500-500", from: 500, to: 501},
			{asked: "bytes=990-1009", from: 990, to: min(1010, size)},
			{asked: fmt.Sprintf("bytes=%d-%d", size-1, size-1), from: size - 1, to: size},
			{asked: "bytes=-16", from: size - 16, to: size},
			{asked: fmt.Sprintf("bytes=-%d", size+1), from: 0, to: size},
			{asked: fmt.Sprintf("bytes=%d-%d", size, size+1)},
			{asked: "bytes=-0"},
			{asked: "bytes=9-0"},
			{asked: "bytes=0-"},
			{asked: "bytes=0-1,4-5"},
			{asked: "bytes=99999999999999999999-99999999999999999999"},
			{asked: "bytes=0-99999999999999999999"},
			{asked: "bytes=-99999999999999999999"},
			{asked: "bytes="},
			{asked: "0-9"},
		} {
			answer := server.get(object.id, object.path, "Range: "+test.asked)
			if test.to == 0 {
				var refusal map[string]string
				if err := json.Unmarshal(answer.Body.Bytes(), &refusal); err != nil || refusal["error"] == "" ||
					answer.Code != http.StatusRequestedRangeNotSatisfiable ||
					answer.Header().Get("Content-Range") != fmt.Sprintf("bytes */%d", size) {
					t.Errorf("%s = %d %s with %v, want 416 and a reason", test.asked, answer.Code, answer.Body, answer.Header())
				}
				if kept := answer.Header().Get("Cache-Control"); strings.Contains(kept, "immutable") {
					t.Errorf("the refusal of %s may be kept: %q", test.asked, kept)
				}
				continue
			}
			if answer.Code != http.StatusPartialContent {
				t.Errorf("%s = %d, want 206", test.asked, answer.Code)
			}
			if !bytes.Equal(answer.Body.Bytes(), object.content[test.from:test.to]) {
				t.Errorf("%s sent %d other bytes", test.asked, answer.Body.Len())
			}
			want := fmt.Sprintf("bytes %d-%d/%d", test.from, test.to-1, size)
			if got := answer.Header().Get("Content-Range"); got != want {
				t.Errorf("Content-Range of %s = %q, want %q", test.asked, got, want)
			}
			// Otherwise a browser does not keep it.
			if tag := answer.Header().Get("ETag"); !strings.HasPrefix(tag, `"`) {
				t.Errorf("ETag of %s = %q, want one that is not weak", test.asked, tag)
			}
			checkLensObjectHeaders(t, test.asked, answer)
		}
	}
}

func TestLensAnEmptyObjectHasNoRange(t *testing.T) {
	for asked, size := range map[string]int64{"bytes=0-0": 0, "bytes=-1": 0} {
		if hasLensRange(asked, size) {
			t.Errorf("%s is a range of nothing", asked)
		}
	}
}

func TestLensStoreTellsAnEmptyChunkFromALostOne(t *testing.T) {
	server := newLensTestServer(t)
	id := server.uploadBundle("scan.ome.zarr", lensTestStore())
	document := server.document(id)

	for _, path := range []string{"0/c/0/1", "0/c/7/7", "2/zarr.json", "0/c", "0/c/0/0/0", strings.Repeat("a", 200)} {
		answer := server.get(id, document.Store+path)
		if answer.Code != http.StatusNotFound || answer.Header().Get("X-Ultra-Lens") != "absent" {
			t.Errorf("%s = %d %q, want 404 absent", path, answer.Code, answer.Header().Get("X-Ultra-Lens"))
		}
		if kept := answer.Header().Get("Cache-Control"); kept != "private, max-age=604800, immutable" {
			t.Errorf("Cache-Control of the absent %s = %q", path, kept)
		}
	}

	// The list from the upload names both, so they must not look like empty tissue.
	if err := os.Remove(filepath.Join(server.stored(id), "0/c/1/1")); err != nil {
		t.Fatal(err)
	}
	if err := os.RemoveAll(filepath.Join(server.stored(id), "1")); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{"0/c/1/1", "1/c/0/0"} {
		answer := server.get(id, document.Store+path)
		if answer.Code != http.StatusInternalServerError || answer.Header().Get("X-Ultra-Lens") != "" {
			t.Errorf("lost %s = %d %q, want 500 without a state", path, answer.Code, answer.Header().Get("X-Ultra-Lens"))
		}
		if strings.Contains(answer.Body.String(), server.root) {
			t.Errorf("the answer names the place on the server: %s", answer.Body)
		}
		if kept := answer.Header().Get("Cache-Control"); kept != "no-store" {
			t.Errorf("Cache-Control of the lost %s = %q, want no-store", path, kept)
		}
	}
}

// A browser keeps what it gets for a week, also if somebody repairs the store in the meantime.
func TestLensStoreSendsNoFileOfAnotherSize(t *testing.T) {
	const path, never = "0/c/0/0", "0/c/0/1"
	server := newLensTestServer(t)
	files := lensTestStore()
	id := server.uploadBundle("scan.ome.zarr", files)
	store, whole := server.document(id).Store, files[path]
	refuse := func(name, path, content string) {
		t.Helper()
		server.writeFile(filepath.Join(server.stored(id), path), []byte(content))
		for _, headers := range [][]string{nil, {"Range: bytes=0-0"}} {
			answer := server.get(id, store+path, headers...)
			if kept := answer.Header().Get("Cache-Control"); answer.Code != http.StatusInternalServerError || kept != "no-store" {
				t.Errorf("%s, %q = %d, Cache-Control %q, want 500 and no-store", name, headers, answer.Code, kept)
			}
		}
	}
	refuse("cut", path, whole[:len(whole)-1])
	refuse("emptied", path, "")
	refuse("longer", path, whole+"\x00")
	refuse("never uploaded", never, whole)
	server.writeFile(filepath.Join(server.stored(id), path), []byte(whole))
	if got := server.get(id, store+path); got.Code != http.StatusOK || got.Body.String() != whole {
		t.Errorf("after the repair = %d %q", got.Code, got.Body)
	}
}

func TestLensStoreNeverCallsAChunkEmptyWithoutTheListOfTheUpload(t *testing.T) {
	const missing = "0/c/0/1"
	for name, damage := range map[string]func(path string, manifest []byte) error{
		"gone": func(path string, _ []byte) error { return os.Remove(path) },
		"cut": func(path string, manifest []byte) error {
			return os.WriteFile(path, manifest[:len(manifest)/2], 0o644)
		},
		"empty": func(path string, _ []byte) error { return os.WriteFile(path, nil, 0o644) },
		"without an entry": func(path string, raw []byte) error {
			var manifest bundleTreeManifest
			if err := json.Unmarshal(raw, &manifest); err != nil {
				return err
			}
			manifest.Entries = manifest.Entries[1:]
			shorter, err := json.Marshal(manifest)
			if err != nil {
				return err
			}
			return os.WriteFile(path, shorter, 0o644)
		},
		"a link": func(path string, manifest []byte) error {
			if err := os.WriteFile(path+".kept", manifest, 0o644); err != nil {
				return err
			}
			if err := os.Remove(path); err != nil {
				return err
			}
			return os.Symlink(path+".kept", path)
		},
	} {
		t.Run(name, func(t *testing.T) {
			server := newLensTestServer(t)
			files := lensTestStore()
			id := server.uploadBundle("scan.ome.zarr", files)
			document := server.document(id)
			path := filepath.Join(server.stored(id), treeManifestPath)
			manifest, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			if err := damage(path, manifest); err != nil {
				t.Fatal(err)
			}
			answer := server.get(id, document.Store+missing)
			if answer.Code != http.StatusInternalServerError || answer.Header().Get("X-Ultra-Lens") != "" {
				t.Errorf("missing chunk = %d %q, want 500", answer.Code, answer.Header().Get("X-Ultra-Lens"))
			}
			// What is there does not depend on the list.
			if got := server.object(id, document, "0/c/0/0"); string(got) != files["0/c/0/0"] {
				t.Errorf("stored chunk = %q, want %q", got, files["0/c/0/0"])
			}
		})
	}
}

func TestLensStoreAddressNamesTheContent(t *testing.T) {
	server := newLensTestServer(t)
	content := lensTestNifti{datatype: 2, dims: []int64{2, 2, 2}, samples: lensTestSamples(8)}.write(t, 1)
	volume := server.upload("a.nii", content)
	bundle := server.uploadBundle("b.ome.zarr", lensTestStore())
	other := server.upload("c.nii", lensTestNifti{datatype: 2, dims: []int64{2, 2, 2}, samples: make([]byte, 8)}.write(t, 1))

	manifest, err := os.ReadFile(filepath.Join(server.stored(bundle), treeManifestPath))
	if err != nil {
		t.Fatal(err)
	}
	for id, source := range map[string][]byte{volume: content, bundle: manifest} {
		digest := sha256.Sum256(source)
		address := sha256.Sum256([]byte(hex.EncodeToString(digest[:]) + ":10"))
		if got, want := server.document(id).Store, "lens/store/"+hex.EncodeToString(address[:])[:16]+"/"; got != want {
			t.Errorf("store = %q, want %q", got, want)
		}
	}

	for id, path := range map[string]string{
		volume: server.document(other).Store + "0/c/0/0/0/0/0",
		bundle: "lens/store/0123456789abcdef/0/c/0/0",
		other:  strings.ToUpper(server.document(other).Store) + "zarr.json",
	} {
		answer := server.get(id, strings.Replace(path, "LENS/STORE", "lens/store", 1))
		if answer.Code != http.StatusNotFound || answer.Header().Get("X-Ultra-Lens") != "superseded" {
			t.Errorf("%s = %d %q, want 404 superseded", path, answer.Code, answer.Header().Get("X-Ultra-Lens"))
		}
		if kept := answer.Header().Get("Cache-Control"); kept != "no-store" {
			t.Errorf("Cache-Control of a superseded address = %q, want no-store", kept)
		}
	}
}

// lensTestPathAttacks try to reach the file "secret" outside of a store, or to give an
// object a second address.
var lensTestPathAttacks = []string{
	"../secret", "../../secret", "../../../secret", "../../../../secret", "0/../../secret",
	"0/../../../secret", "%2e%2e/secret", "%2e%2e%2fsecret", "..%2f..%2fsecret", "%2e%2e%2f%2e%2e%2f%2e%2e%2fsecret",
	"%252e%252e%252fsecret", "..%5c..%5csecret", "/etc/hosts", "%2fetc%2fhosts", "0//zarr.json",
	"0%2fzarr.json", "./zarr.json", "0/./zarr.json", "0/../zarr.json", "zarr.json/", "zarr.json%00", "zarr.json%0a",
	"%20zarr.json", "",
}

func TestLensStoreRefusesPathsThatLeaveIt(t *testing.T) {
	server := newLensTestServer(t)
	bundle := server.uploadBundle("scan.ome.zarr", lensTestStore())
	volume := server.upload("scan.nii", lensTestNifti{
		datatype: 2, dims: []int64{2, 2, 2}, samples: lensTestSamples(8),
	}.write(t, 1))
	const secret = "another tenant's data"
	for _, directory := range []string{
		server.root, filepath.Join(server.root, "bundles"), filepath.Dir(server.stored(bundle)),
	} {
		server.writeFile(filepath.Join(directory, "secret"), []byte(secret))
	}
	for _, id := range []string{bundle, volume} {
		address := server.document(id).Store
		for _, path := range lensTestPathAttacks {
			answer := server.get(id, address+path)
			if answer.Code != http.StatusNotFound || answer.Header().Get("X-Ultra-Lens") != "" {
				t.Errorf("%q = %d %q, want a plain 404", path, answer.Code, answer.Header().Get("X-Ultra-Lens"))
			}
			if strings.Contains(answer.Body.String(), secret) {
				t.Errorf("%q reaches a file outside of the store", path)
			}
		}
	}
}

func TestLensStoreKeepsTheListOfTheUploadToItself(t *testing.T) {
	server := newLensTestServer(t)
	id := server.uploadBundle("scan.ome.zarr", lensTestStore())
	if _, err := os.Stat(filepath.Join(server.stored(id), treeManifestPath)); err != nil {
		t.Fatal(err)
	}
	answer := server.get(id, server.document(id).Store+treeManifestPath)
	if answer.Code != http.StatusNotFound || answer.Header().Get("X-Ultra-Lens") != "" {
		t.Errorf("the list = %d %q, want a plain 404", answer.Code, answer.Header().Get("X-Ultra-Lens"))
	}
}

func TestLensStoreDoesNotFollowLinks(t *testing.T) {
	server := newLensTestServer(t)
	id := server.uploadBundle("scan.ome.zarr", lensTestStore())
	other := server.uploadBundle("other.ome.zarr", lensTestStore())
	document := server.document(id)
	directory := server.stored(id)
	replace := func(path, target string) {
		t.Helper()
		if err := os.RemoveAll(filepath.Join(directory, path)); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(target, filepath.Join(directory, path)); err != nil {
			t.Fatal(err)
		}
	}
	replace("0/c/0/0", filepath.Join(server.stored(other), "0/c/1/1")) // to another store
	replace("0/c/1", "0")                                              // inside the store
	replace("1", filepath.Join(server.stored(other), "1"))
	for _, path := range []string{"0/c/0/0", "0/c/1/0", "0/c/1/1", "1/zarr.json", "1/c/0/0"} {
		answer := server.get(id, document.Store+path)
		if answer.Code != http.StatusNotFound || answer.Header().Get("X-Ultra-Lens") != "" {
			t.Errorf("%s = %d %q, want a plain 404", path, answer.Code, answer.Header().Get("X-Ultra-Lens"))
		}
	}
	if got := server.get(id, "lens").Code; got != http.StatusNotFound {
		t.Errorf("document with metadata behind a link = %d, want 404", got)
	}

	// The upload itself is a link: a store, and a single file.
	volume := server.upload("scan.nii", lensTestNifti{
		datatype: 2, dims: []int64{2, 2, 2}, samples: lensTestSamples(8),
	}.write(t, 1))
	for linked, want := range map[string]struct {
		status int
		state  string
	}{
		other:  {http.StatusUnsupportedMediaType, "superseded"}, // to the platform a link is no bundle
		volume: {http.StatusNotFound, ""},
	} {
		address := server.document(linked).Store
		path := server.stored(linked)
		if err := os.Rename(path, path+".moved"); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(path+".moved", path); err != nil {
			t.Fatal(err)
		}
		if got := server.get(linked, "lens").Code; got != want.status {
			t.Errorf("document of a link = %d, want %d", got, want.status)
		}
		got := server.get(linked, address+"zarr.json")
		if state := got.Header().Get("X-Ultra-Lens"); got.Code != http.StatusNotFound || state != want.state {
			t.Errorf("object behind a link = %d %q, want 404 %q", got.Code, state, want.state)
		}
	}
}

func TestLensStorePacksSamplesForTheWay(t *testing.T) {
	server := newLensTestServer(t)
	const plane = 200 * 100
	samples := lensTestSamples(plane)
	noise := make([]byte, plane)
	random := rand.New(rand.NewPCG(1, 2))
	for i := range noise {
		noise[i] = byte(random.Uint32())
	}
	files := lensTestStore()
	files["0/c/0/0"] = string(samples)
	upload := func(name string, samples []byte) string {
		return server.upload(name, lensTestNifti{
			datatype: 2, dims: []int64{200, 100, 1}, samples: samples,
		}.write(t, 1))
	}
	scan, grain := upload("scan.nii", samples), upload("noise.nii", noise)
	bundle := server.uploadBundle("raw.ome.zarr", files)

	for _, test := range []struct {
		name, id, path string
		headers        []string
		want           []byte
		packed, varies bool
	}{
		{"a browser", scan, "0/c/0/0/0/0/0", []string{"Accept-Encoding: gzip, deflate, br, zstd"}, samples, true, true},
		{"weights", scan, "0/c/0/0/0/0/0", []string{"Accept-Encoding: br;q=1.0, GZIP; q=0.5"}, samples, true, true},
		{"no wish", scan, "0/c/0/0/0/0/0", nil, samples, false, true},
		{"another wish", scan, "0/c/0/0/0/0/0", []string{"Accept-Encoding: zstd, x-gzip"}, samples, false, true},
		{"a refusal", scan, "0/c/0/0/0/0/0", []string{"Accept-Encoding: gzip;q=0, *"}, samples, false, true},
		{"a range", scan, "0/c/0/0/0/0/0", []string{"Accept-Encoding: gzip", "Range: bytes=10-19"}, samples[10:20], false, true},
		{"noise", grain, "0/c/0/0/0/0/0", []string{"Accept-Encoding: gzip"}, noise, false, true},
		{"a stored chunk", bundle, "0/c/0/0", []string{"Accept-Encoding: gzip"}, samples, false, false},
	} {
		answer := server.get(test.id, server.document(test.id).Store+test.path, test.headers...)
		headers, body := answer.Header(), answer.Body.Bytes()
		if length := headers.Get("Content-Length"); length != strconv.Itoa(len(body)) {
			t.Errorf("%s: Content-Length = %s for %d bytes", test.name, length, len(body))
		}
		if packed := headers.Get("Content-Encoding") == "gzip"; packed != test.packed {
			t.Errorf("%s: Content-Encoding = %q", test.name, headers.Get("Content-Encoding"))
		} else if packed {
			if len(body) >= len(samples)/2 || answer.Code != http.StatusOK || headers.Get("Cache-Control") != lensImmutable {
				t.Errorf("%s: %d with %d of %d bytes, %v", test.name, answer.Code, len(body), len(samples), headers)
			}
			if tag := headers.Get("ETag"); tag != "" {
				t.Errorf("%s: ETag = %s, which stands for the plain samples", test.name, tag)
			}
			unpacked, err := gzip.NewReader(bytes.NewReader(body))
			if err != nil {
				t.Fatal(err)
			}
			if body, err = io.ReadAll(unpacked); err != nil {
				t.Errorf("%s: %v", test.name, err)
			}
		}
		if !bytes.Equal(body, test.want) {
			t.Errorf("%s: %d other bytes arrive", test.name, len(body))
		}
		// Otherwise a cache could hand the packed answer to a client that cannot read it.
		if varies := strings.Contains(strings.Join(headers.Values("Vary"), ","), "Accept-Encoding"); varies != test.varies {
			t.Errorf("%s: Vary = %q", test.name, headers.Values("Vary"))
		}
	}
}

func TestLensStoreAsksForPatienceIfTooMuchIsInMemory(t *testing.T) {
	server := newLensTestServer(t, func(deps *ServerDeps) {
		deps.lens.memory = newByteAdmissionBudget(7)
	})
	volume := server.upload("scan.nii", lensTestNifti{
		datatype: 2, dims: []int64{2, 2, 2}, samples: lensTestSamples(8),
	}.write(t, 1))
	answer := server.get(volume, server.document(volume).Store+"0/c/0/0/0/0/0")
	if answer.Code != http.StatusServiceUnavailable || answer.Header().Get("Retry-After") != "1" {
		t.Errorf("chunk = %d, Retry-After %q, want 503 and 1", answer.Code, answer.Header().Get("Retry-After"))
	}
}

func TestLensFailuresDoNotNameThePath(t *testing.T) {
	const path = "/srv/uploads/file_1__scan.nii"
	for name, failure := range map[string]error{
		"open":   &fs.PathError{Op: "open", Path: path, Err: syscall.EIO},
		"rename": &os.LinkError{Op: "rename", Old: path, New: path, Err: syscall.EIO},
	} {
		failure = fmt.Errorf("publish: %w", failure)
		answer := httptest.NewRecorder()
		writeLensFailure(answer, httptest.NewRequest(http.MethodGet, "/", nil), failure)
		if answer.Code != http.StatusInternalServerError || strings.Contains(answer.Body.String(), path) {
			t.Errorf("%s: answer = %d %s, want one without the path", name, answer.Code, answer.Body)
		}
		if logged := lensPlainError(failure); !errors.Is(logged, syscall.EIO) || strings.Contains(logged.Error(), path) {
			t.Errorf("%s: log = %v, want the reason without the path", name, logged)
		}
	}
}

// For the user a file is broken if the platform has lost a part of it. Somebody has to learn the truth.
func TestLensTellsTheLogWhatThePlatformLost(t *testing.T) {
	server := newLensTestServer(t)
	scan := lensTestNifti{datatype: 2, dims: []int64{2, 2, 2}, samples: lensTestSamples(8)}.write(t, 1)
	file, bundle := server.upload("scan.nii", scan), server.uploadBundle("scan.ome.zarr", lensTestStore())
	server.writeFile(server.stored(file), scan[:len(scan)-1])
	server.lose(bundle, "zarr.json")
	for id, want := range map[string]error{file: errLensChanged, bundle: errLensDamaged} {
		status := 0
		log := lensTestLog(func() { status = server.get(id, "lens").Code })
		if status != http.StatusUnprocessableEntity || !strings.Contains(log, id) || !strings.Contains(log, want.Error()) {
			t.Errorf("%d, and the log has %q, want %q for %s", status, log, want, id)
		}
	}
}

func TestLensServesOnlyThoseWhoMayReadTheFile(t *testing.T) {
	server := newLensTestServer(t)
	volume := server.upload("scan.nii", lensTestNifti{
		datatype: 2, dims: []int64{2, 2, 2}, samples: lensTestSamples(8),
	}.write(t, 1))
	bundle := server.uploadBundle("scan.ome.zarr", lensTestStore())
	asBob := func(method, path, body string) *httptest.ResponseRecorder {
		return server.send(httptest.NewRequest(method, path, strings.NewReader(body)), "bob", "org-b")
	}
	maySave := regexp.MustCompile(`,?"masks":\{"source_sha256":"[0-9a-f]+","may_save":true,"saved":\[\]\}`)
	for _, id := range []string{volume, bundle} {
		address := server.document(id).Store
		targets := []string{"lens", address + "zarr.json", address + "0/zarr.json"}
		refused := func(when string) {
			t.Helper()
			// Neither the file nor the state of an address may show that there is a file.
			unknown := strings.Repeat("0", len(id))
			for _, target := range append(targets, "lens?image=../x", address+"../x", "lens/store/0123456789abcdef/zarr.json") {
				got := asBob(http.MethodGet, "/v2/uploads/"+id+"/"+target, "")
				want := asBob(http.MethodGet, "/v2/uploads/"+unknown+"/"+target, "")
				if got.Code != http.StatusNotFound || got.Body.String() != want.Body.String() || got.Header().Get("X-Ultra-Lens") != "" {
					t.Errorf("%s %s = %d %s, want the answer for an unknown file: %s", when, target, got.Code, got.Body, want.Body)
				}
			}
		}
		refused("before the share")

		share := httptest.NewRequest(http.MethodPost, "/v2/resources/"+id+"/shares",
			strings.NewReader(`{"grantee_user_id":"bob","grantee_org_id":"org-b","role":"read"}`))
		share.Header.Set("Content-Type", "application/json")
		answer := server.send(share, lensTestUser, lensTestOrg)
		var shared struct {
			Grant domain.ResourceShareGrantRecord `json:"grant"`
		}
		if err := json.Unmarshal(answer.Body.Bytes(), &shared); err != nil || answer.Code != http.StatusCreated {
			t.Fatalf("share = %d %s", answer.Code, answer.Body)
		}
		for _, target := range targets {
			got := asBob(http.MethodGet, "/v2/uploads/"+id+"/"+target, "")
			// Only the owner learns that he may save something with the file.
			want := maySave.ReplaceAllString(server.get(id, target).Body.String(), "")
			if got.Code != http.StatusOK || got.Body.String() != want {
				t.Errorf("shared %s = %d %s, want what the owner gets", target, got.Code, got.Body)
			}
		}

		revoke := httptest.NewRequest(http.MethodDelete, "/v2/resources/"+id+"/shares/"+shared.Grant.GrantID, nil)
		if answer := server.send(revoke, lensTestUser, lensTestOrg); answer.Code != http.StatusOK {
			t.Fatalf("revoke = %d %s", answer.Code, answer.Body)
		}
		refused("after the share")
	}
}

func TestLensNeedsASession(t *testing.T) {
	server := newLensTestServer(t, func(deps *ServerDeps) {
		deps.WorkOS = testWorkOSAuth(t, WorkOSAuthConfig{BaseURL: "https://workos.example.test"})
		deps.WorkerToken = "worker-secret"
	})
	for _, target := range []string{"lens", "lens/store/0123456789abcdef/zarr.json"} {
		// Neither the headers of the development mode nor the token of a worker replace a
		// session.
		for _, header := range []string{"X-Ultra-Worker-Token: worker-secret", "X-Ultra-Worker-Token: wrong", "Accept: */*"} {
			if got := server.get("any-file", target, header).Code; got != http.StatusUnauthorized {
				t.Errorf("%s with %q and no session = %d, want 401", target, header, got)
			}
		}
	}
}
