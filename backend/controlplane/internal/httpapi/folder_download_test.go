package httpapi

import (
	"archive/zip"
	"bytes"
	"context"
	"crypto/rand"
	"errors"
	"io"
	"io/fs"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/fstest"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// losingStore is a store whose database is gone after some reads of a file.
type losingStore struct {
	*store.MemoryStore
	readsLeft int
}

func (s *losingStore) GetResourceForUser(ctx context.Context, resourceID, userID, orgID string) (domain.ResourceRecord, error) {
	if s.readsLeft == 0 {
		return domain.ResourceRecord{}, errors.New("the database is gone")
	}
	s.readsLeft--
	return s.MemoryStore.GetResourceForUser(ctx, resourceID, userID, orgID)
}

func TestTheClientNoticesThatAFolderDownloadBrokeOff(t *testing.T) {
	log := captureLog(t)
	root, files := t.TempDir(), &losingStore{MemoryStore: store.NewMemoryStore(), readsLeft: 3}
	folder, err := files.CreateResourceCollection(t.Context(), domain.CreateResourceCollectionInput{OwnerUserID: "ada", OwnerOrgID: "lab", Name: "Maps"})
	if err != nil {
		t.Fatal(err)
	}
	first := make([]byte, 100_000) // more than waits in the buffers of the connection
	_, _ = rand.Read(first)
	if err := os.WriteFile(filepath.Join(root, "first__first.txt"), first, 0o600); err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{"first", "lost"} {
		putFile(t, files.MemoryStore, id)
		if _, err := files.AddResourcesToCollection(t.Context(), domain.AddResourcesToCollectionInput{
			CollectionID: folder.CollectionID, OwnerUserID: "ada", OwnerOrgID: "lab", ResourceIDs: []string{id},
		}); err != nil {
			t.Fatal(err)
		}
	}
	server := httptest.NewServer(NewRouter(ServerDeps{Store: files, UploadRoot: root}))
	defer server.Close()
	download := func() ([]byte, error) {
		request, err := http.NewRequestWithContext(t.Context(), http.MethodGet, server.URL+"/v2/resource-collections/"+folder.CollectionID+"/download", nil)
		if err != nil {
			t.Fatal(err)
		}
		request.Header.Set("X-Ultra-User-Id", "ada")
		request.Header.Set("X-Ultra-Org-Id", "lab")
		answer, err := server.Client().Do(request)
		if err != nil {
			t.Fatal(err)
		}
		defer answer.Body.Close()
		return io.ReadAll(answer.Body)
	}

	complete, err := download()
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]string{"first.txt": string(first), "SKIPPED.txt": "These files could not be read and are missing here:\nlost.txt\n"}
	if got := zipContents(t, complete); !maps.Equal(got, want) || !strings.Contains(log.take(), "lost__lost.txt") {
		t.Fatalf("a folder with a lost file has %d entries and the note %q", len(got), got["SKIPPED.txt"])
	}

	part, err := download()
	if err == nil {
		t.Error("the client takes a part of the folder for all of it")
	}
	if _, err := zip.NewReader(bytes.NewReader(part), int64(len(part))); len(part) == 0 || err == nil {
		t.Errorf("the %d bytes that arrived make a complete archive", len(part))
	}
	if lines := log.take(); !strings.Contains(lines, "the database is gone") {
		t.Errorf("the log does not say why: %s", lines)
	}
}

func zipContents(t *testing.T, archive []byte) map[string]string {
	t.Helper()
	reader, err := zip.NewReader(bytes.NewReader(archive), int64(len(archive)))
	if err != nil {
		t.Fatal(err)
	}
	contents := map[string]string{}
	for _, entry := range reader.File {
		content, err := fs.ReadFile(reader, entry.Name)
		if err != nil {
			t.Fatal(err)
		}
		contents[entry.Name] = string(content)
	}
	return contents
}

// brokenDisk has a file that cannot be opened and one that cannot be read.
type brokenDisk struct {
	fs.FS
	closed, unreadable string
}

type unreadableFile struct{ fs.File }

func (unreadableFile) Read([]byte) (int, error) { return 0, errors.New("input/output error") }

func (disk brokenDisk) Open(name string) (fs.File, error) {
	if name == disk.closed {
		return nil, fs.ErrPermission
	}
	file, err := disk.FS.Open(name)
	if err == nil && name == disk.unreadable {
		return unreadableFile{file}, nil
	}
	return file, err
}

func TestAnArchiveOfAScanIsCompleteOrSaysWhatIsMissing(t *testing.T) {
	disk := brokenDisk{FS: fstest.MapFS{
		"id/scan/.zgroup": {Data: []byte("{}")}, "id/scan/0/0": {Data: []byte("0123")}, "id/scan/0/1": {Data: []byte("4567")},
	}, closed: "id/scan/0/1"}
	var written bytes.Buffer
	archive := folderArchive{zip: zip.NewWriter(&written), names: map[string]int{}}
	if err := errors.Join(archive.add("Scan.ome.zarr", disk, "id/scan"), archive.finish(t.Context())); err != nil {
		t.Fatal(err)
	}
	want := map[string]string{
		"Scan.ome.zarr/.zgroup": "{}", "Scan.ome.zarr/0/0": "0123",
		"SKIPPED.txt": "These files could not be read and are missing here:\nScan.ome.zarr/0/1\n",
	}
	if got := zipContents(t, written.Bytes()); !maps.Equal(got, want) {
		t.Errorf("archive = %v, want %v", got, want)
	}

	disk.closed, disk.unreadable = "", "id/scan/0/1"
	if err := archive.add("Scan.ome.zarr", disk, "id/scan"); err == nil {
		t.Error("a file that broke off is in the archive as if it were complete")
	}
}
