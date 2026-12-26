package httpapi

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/hex"
	"io"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// lensTestStoreAsVersion2 has names that begin with a dot, and an empty chunk.
func lensTestStoreAsVersion2() map[string]string {
	return map[string]string{
		".zattrs":   `{"multiscales": [{"axes": ["y", "x"], "datasets": [{"path": "0"}], "version": "0.4"}]}`,
		".zgroup":   `{"zarr_format": 2}`,
		"0/.zarray": `{"chunks": [2, 2], "shape": [4, 4], "dtype": "|u1", "zarr_format": 2}`,
		"0/0/0":     "",
		"0/1/1":     "\x01\x02\x03\x04",
	}
}

func (server *lensTestServer) download(id string, headers ...string) *httptest.ResponseRecorder {
	server.t.Helper()
	request := httptest.NewRequest(http.MethodGet, "/v2/resources/"+id+"/download", nil)
	for i := 0; i < len(headers); i += 2 {
		request.Header.Set(headers[i], headers[i+1])
	}
	return server.send(request, lensTestUser, lensTestOrg)
}

// unzipped has the files of an archive by their names, in the order of the archive.
func unzipped(t *testing.T, archive []byte) (names []string, contents map[string]string) {
	t.Helper()
	read, err := zip.NewReader(bytes.NewReader(archive), int64(len(archive)))
	if err != nil {
		t.Fatal(err)
	}
	contents = map[string]string{}
	for _, entry := range read.File {
		file, err := entry.Open()
		if err != nil {
			t.Fatal(err)
		}
		content, err := io.ReadAll(file)
		if err != nil {
			t.Fatal(err)
		}
		names = append(names, entry.Name)
		contents[entry.Name] = string(content)
	}
	return names, contents
}

func TestAStoreIsDownloadedAsOneFile(t *testing.T) {
	server := newLensTestServer(t)
	files := lensTestStoreAsVersion2()
	id := server.uploadBundle("scan.ome.zarr", files)
	answer := server.download(id)
	header := answer.Header()
	if answer.Code != http.StatusOK || header.Get("Content-Type") != "application/zip" ||
		header.Get("Content-Disposition") != `attachment; filename=scan.zip` ||
		header.Get("X-Content-Type-Options") != "nosniff" ||
		header.Get("Content-Length") != strconv.Itoa(answer.Body.Len()) || header.Get("Accept-Ranges") != "bytes" {
		t.Errorf("download = %d %v", answer.Code, header)
	}
	names, contents := unzipped(t, answer.Body.Bytes())
	var want []string
	again := map[string]string{}
	for _, path := range slices.Sorted(maps.Keys(files)) {
		want = append(want, "scan.ome.zarr/"+path)
		again[path] = contents["scan.ome.zarr/"+path]
	}
	if !slices.Equal(names, want) {
		t.Errorf("the archive has %q, want %q", names, want)
	}
	// Whoever uploads the folder again has the same store.
	second := newLensTestServer(t)
	digest := func(server *lensTestServer, id string) string {
		return uploadedResourceRecordForTest(t, server.memory, id).SHA256
	}
	if got := digest(second, second.uploadBundle("scan.ome.zarr", again)); got != digest(server, id) {
		t.Error("the unpacked store is another one than the store that was uploaded")
	}
}

func TestADownloadThatBrokeOffGoesOnInTheMiddle(t *testing.T) {
	server := newLensTestServer(t)
	id := server.uploadBundle("scan.ome.zarr", lensTestStore())
	whole := server.download(id)
	tag := whole.Header().Get("ETag")
	all := whole.Body.Bytes()
	for _, hasForgotten := range []bool{false, true} {
		for _, first := range []int{1, 60, len(all) / 2, len(all) - 1} {
			if hasForgotten {
				// This is what a restart of the server leaves.
				server.archives.kept = nil
			}
			part := server.download(id, "Range", "bytes="+strconv.Itoa(first)+"-", "If-Range", tag)
			if part.Code != http.StatusPartialContent || !bytes.Equal(part.Body.Bytes(), all[first:]) ||
				part.Header().Get("ETag") != tag {
				t.Errorf("from byte %d on (forgotten: %t) = %d with %d bytes", first, hasForgotten, part.Code, part.Body.Len())
			}
		}
	}
	if other := server.download(id, "Range", "bytes=5-", "If-Range", `"another"`); other.Code != http.StatusOK ||
		!bytes.Equal(other.Body.Bytes(), all) {
		t.Errorf("a part of another file = %d with %d bytes, want the whole file", other.Code, other.Body.Len())
	}
	if beyond := server.download(id, "Range", "bytes=99999999-"); beyond.Code != http.StatusRequestedRangeNotSatisfiable {
		t.Errorf("beyond the end = %d, want 416", beyond.Code)
	}
}

func TestAStoreThatLostAFileIsNotSentAsAWholeOne(t *testing.T) {
	server := newLensTestServer(t)
	for title, damage := range map[string]func(id string){
		"gone":    func(id string) { server.lose(id, "0/c/1/1") },
		"shorter": func(id string) { server.writeFile(filepath.Join(server.stored(id), "0/c/1/1"), []byte("\x30")) },
		"a link": func(id string) {
			server.lose(id, "0/c/1/1")
			if err := os.Symlink("0", filepath.Join(server.stored(id), "0/c/1/1")); err != nil {
				t.Fatal(err)
			}
		},
	} {
		t.Run(title, func(t *testing.T) {
			id := server.uploadBundle(strings.ReplaceAll(title, " ", "-")+".ome.zarr", lensTestStore())
			damage(id)
			// Only a real connection shows what a browser gets.
			web := httptest.NewServer(server.handler)
			defer web.Close()
			request, err := http.NewRequest(http.MethodGet, web.URL+"/v2/resources/"+id+"/download", nil)
			if err != nil {
				t.Fatal(err)
			}
			request.Header.Set("X-Ultra-User-Id", lensTestUser)
			request.Header.Set("X-Ultra-Org-Id", lensTestOrg)
			log := lensTestLog(func() {
				answer, err := web.Client().Do(request)
				if err != nil {
					t.Error(err)
					return
				}
				defer answer.Body.Close()
				if _, err := io.ReadAll(answer.Body); err == nil {
					t.Error("the browser takes the file for a whole one")
				}
				web.Close()
			})
			if !strings.Contains(log, id) || strings.Contains(log, server.root) {
				t.Errorf("the log says %q", log)
			}
		})
	}
}

func TestAStoreWithoutItsListIsLookedThrough(t *testing.T) {
	server := newLensTestServer(t)
	files := lensTestStoreAsVersion2()
	id := server.uploadBundle("scan.ome.zarr", files)
	names, _ := unzipped(t, server.download(id).Body.Bytes())
	server.lose(id, ".ultra")
	if without, _ := unzipped(t, server.download(id).Body.Bytes()); !slices.Equal(without, names) {
		t.Errorf("without its list the archive has %q, want %q", without, names)
	}
}

func TestOnlyThoseWhoMayReadAStoreCanDownloadIt(t *testing.T) {
	server := newLensTestServer(t)
	id := server.uploadBundle("scan.ome.zarr", lensTestStore())
	asBob := func() *httptest.ResponseRecorder {
		return server.send(httptest.NewRequest(http.MethodGet, "/v2/resources/"+id+"/download", nil), "bob", "org-b")
	}
	if got := asBob(); got.Code != http.StatusNotFound {
		t.Errorf("before the share = %d, want 404", got.Code)
	}
	share := httptest.NewRequest(http.MethodPost, "/v2/resources/"+id+"/shares",
		strings.NewReader(`{"grantee_user_id":"bob","grantee_org_id":"org-b","role":"read"}`))
	share.Header.Set("Content-Type", "application/json")
	if answer := server.send(share, lensTestUser, lensTestOrg); answer.Code != http.StatusCreated {
		t.Fatalf("share = %d %s", answer.Code, answer.Body)
	}
	if got := asBob(); got.Code != http.StatusOK || !bytes.Equal(got.Body.Bytes(), server.download(id).Body.Bytes()) {
		t.Errorf("after the share = %d", got.Code)
	}
}

func TestADownloadedStoreHasTheNameThatItHasNow(t *testing.T) {
	for name, want := range map[string][2]string{
		"scan.ome.zarr":    {"scan.ome.zarr", "scan.zip"},
		"scan.zarr":        {"scan.zarr", "scan.zip"},
		"Scan.OME.ZARR":    {"Scan.OME.ZARR", "Scan.zip"},
		"my scan.ome.zarr": {"my_scan.ome.zarr", "my scan.zip"},
		"Hirn für Ana":     {"Hirn_f_r_Ana.zarr", "Hirn für Ana.zip"},
		"../../etc":        {".._.._etc.zarr", "../../etc.zip"},
		".zarr":            {".zarr", ".zarr.zip"},
		"  ":               {"file_1.zarr", "file_1.zip"},
	} {
		resource := domain.ResourceRecord{ResourceID: "file_1", OriginalName: name}
		if got := [2]string{bundleFolderName(resource), bundleArchiveName(resource)}; got != want {
			t.Errorf("%q becomes %q, want %q", name, got, want)
		}
	}
}

func TestTheServerRemembersTheLastArchives(t *testing.T) {
	server := newLensTestServer(t)
	id := server.uploadBundle("scan.ome.zarr", lensTestStore())
	resource, err := server.memory.GetResourceForUser(context.Background(), id, lensTestUser, lensTestOrg)
	if err != nil {
		t.Fatal(err)
	}
	directory, err := openBundleDirectory(server.root, server.stored(id))
	if err != nil {
		t.Fatal(err)
	}
	defer directory.Close()
	archives := &bundleArchives{}
	archiveOf := func(folder string) bundleArchive {
		archive, err := archives.of(directory, resource, folder)
		if err != nil {
			t.Fatal(err)
		}
		return archive
	}
	first := archiveOf("first")
	for index := range bundleArchivesKept {
		archiveOf("other" + strconv.Itoa(index))
		if again := archiveOf("first"); again.Archive != first.Archive {
			t.Fatalf("after %d others it was laid out again", index+1)
		}
	}
	for index := range bundleArchivesKept {
		archiveOf("another" + strconv.Itoa(index))
	}
	if again := archiveOf("first"); again.Archive == first.Archive || again.tag != first.tag ||
		len(archives.kept) != bundleArchivesKept {
		t.Errorf("%d archives are kept", len(archives.kept))
	}
	if tag, err := hex.DecodeString(strings.Trim(first.tag, `"`)); err != nil || len(tag) != 16 {
		t.Errorf("the tag is %s", first.tag)
	}
}
