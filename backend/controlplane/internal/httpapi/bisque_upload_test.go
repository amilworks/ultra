package httpapi

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// bisqueAt is the connection to a BisQue server of a test.
func bisqueAt(server *httptest.Server) *BisqueService {
	return NewBisqueService(BisqueServiceConfig{
		RootURL: server.URL, AllowedRoots: []string{server.URL}, HTTPClient: server.Client(), DevUsername: "ada", DevPassword: "test",
	})
}

func TestBisqueGetsNothingIfOneFileOfARequestCannotBeSent(t *testing.T) {
	t.Parallel()
	for name, test := range map[string]struct {
		spoil  func(path string) error
		status int
		reason string
	}{
		"missing": {os.Remove, http.StatusNotFound, "not found"},
		"changed": {func(path string) error { return os.WriteFile(path, []byte("SECOND"), 0o644) }, http.StatusConflict, "its content is not the stored one"},
		"a folder": {func(path string) error {
			return errors.Join(os.Remove(path), os.Mkdir(path, 0o755))
		}, http.StatusBadRequest, "is a directory bundle (e.g. an OME-Zarr), not a single file"},
	} {
		for _, route := range []string{"/v2/bisque/upload", "/v2/bisque/push"} {
			t.Run(name+route, func(t *testing.T) {
				t.Parallel()
				server, bisque := newFakeBisqueUploadServer(t)
				mem, root := store.NewMemoryStore(), t.TempDir()
				router := NewRouter(ServerDeps{Store: mem, UploadRoot: root, Bisque: bisqueAt(server)})
				put := func(id, text string) string {
					path := filepath.Join(root, id+"__"+id+".png")
					digest := sha256.Sum256([]byte(text))
					if err := errors.Join(os.RemoveAll(path), os.WriteFile(path, []byte(text), 0o644)); err != nil {
						t.Fatal(err)
					}
					if _, err := mem.UpsertResource(t.Context(), domain.UpsertResourceInput{
						ResourceID: id, OriginalName: id + ".png", StoragePath: filepath.Base(path), SourceType: "upload", ResourceKind: "image",
						SizeBytes: int64(len(text)), SHA256: hex.EncodeToString(digest[:]),
						OwnerUserID: "ada", OwnerOrgID: "lab", Status: domain.ResourceStatusActive,
					}); err != nil {
						t.Fatal(err)
					}
					return path
				}
				put("file_1", "first")
				second := put("file_2", "second")
				folder, err := mem.CreateResourceCollection(t.Context(), domain.CreateResourceCollectionInput{OwnerUserID: "ada", OwnerOrgID: "lab", Name: "Scans"})
				if err != nil {
					t.Fatal(err)
				}
				if _, err := mem.AddResourcesToCollection(t.Context(), domain.AddResourcesToCollectionInput{
					CollectionID: folder.CollectionID, OwnerUserID: "ada", OwnerOrgID: "lab", ResourceIDs: []string{"file_2"},
				}); err != nil {
					t.Fatal(err)
				}
				body, datasets := `{"file_ids":["file_1","file_2"]}`, 0
				if route == "/v2/bisque/push" {
					body, datasets = `{"file_ids":["file_1"],"collection_ids":["`+folder.CollectionID+`"]}`, 1
				}

				if err := test.spoil(second); err != nil {
					t.Fatal(err)
				}
				answer := asAda(router, http.MethodPost, route, body)
				if answer.Code != test.status || !strings.Contains(answer.Body.String(), test.reason) || !strings.Contains(answer.Body.String(), "file_2.png") {
					t.Fatalf("answer = %d %s, want %d and %q", answer.Code, answer.Body.String(), test.status, test.reason)
				}
				if len(bisque.uploads) != 0 || len(bisque.datasetXML) != 0 {
					t.Fatalf("BisQue got %v and %d datasets, want nothing", bisque.uploads, len(bisque.datasetXML))
				}

				put("file_2", "second")
				if answer := asAda(router, http.MethodPost, route, body); answer.Code != http.StatusOK {
					t.Fatalf("answer after the repair = %d %s", answer.Code, answer.Body.String())
				}
				if !slices.Equal(bisque.uploads, []string{"file_1.png", "file_2.png"}) || len(bisque.datasetXML) != datasets {
					t.Fatalf("BisQue got %v and %d datasets, want every file once and %d", bisque.uploads, len(bisque.datasetXML), datasets)
				}
			})
		}
	}
}

func TestBisqueGetsNoFileThatChangesWhileItIsSent(t *testing.T) {
	t.Parallel()
	var complete atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		if _, err := io.Copy(io.Discard, r.Body); err == nil {
			complete.Add(1)
		}
	}))
	defer server.Close()
	path := filepath.Join(t.TempDir(), "scan.png")
	if err := os.WriteFile(path, []byte("as checked"), 0o644); err != nil {
		t.Fatal(err)
	}
	target, err := checkBisqueTarget("resource", "file_1", "scan.png", func() (*os.File, error) { return os.Open(path) }, "", 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, changed := range []string{"as changed", "shorter"} {
		if err := os.WriteFile(path, []byte(changed), 0o644); err != nil {
			t.Fatal(err)
		}
		_, err := bisqueAt(server).upload(t.Context(), []bisqueTarget{target}, BisqueCredentials{})
		if !errors.Is(err, store.ErrConflict) || err.Error() != `resource "scan.png" is not available for push: its content is not the stored one` {
			t.Fatalf("a file with the content %q = %v, want a conflict", changed, err)
		}
	}
	target.open = func() (*os.File, error) { return os.OpenFile(path, os.O_WRONLY, 0) }
	_, err = bisqueAt(server).upload(t.Context(), []bisqueTarget{target}, BisqueCredentials{})
	if !errors.As(err, new(bisqueTargetError)) || !errors.As(err, new(*fs.PathError)) {
		t.Fatalf("a file that cannot be read = %v, want what is wrong with the file", err)
	}
	server.Close()
	if count := complete.Load(); count != 0 {
		t.Fatalf("BisQue got %d complete requests", count)
	}
}

// It measures memory and therefore does not run next to other tests.
func TestAFileForBisqueIsReadWhileItIsSent(t *testing.T) {
	const size = 32 << 20
	var server *httptest.Server
	server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if read, err := io.Copy(io.Discard, r.Body); err != nil || read != r.ContentLength || read <= size {
			t.Errorf("BisQue got %d bytes (%v), announced were %d", read, err, r.ContentLength)
		}
		if r.URL.RawQuery == "" {
			http.Redirect(w, r, "/import/transfer?again", http.StatusTemporaryRedirect)
			return
		}
		_, _ = w.Write([]byte(`<resource type="uploaded"><image uri="` + server.URL + `/data_service/00-LARGE" name="scan.tif" resource_uniq="00-LARGE"/></resource>`))
	}))
	defer server.Close()
	path := filepath.Join(t.TempDir(), "scan.tif")
	if err := errors.Join(os.WriteFile(path, nil, 0o644), os.Truncate(path, size)); err != nil {
		t.Fatal(err)
	}

	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	target, err := checkBisqueTarget("resource", "file_1", "scan.tif", func() (*os.File, error) { return os.Open(path) }, "", size)
	if err != nil {
		t.Fatal(err)
	}
	uploads, err := bisqueAt(server).upload(t.Context(), []bisqueTarget{target}, BisqueCredentials{})
	if err != nil || len(uploads) != 1 || uploads[0].ResourceUniq != "00-LARGE" || uploads[0].FileID != "file_1" {
		t.Fatalf("uploads = %+v, %v", uploads, err)
	}
	runtime.ReadMemStats(&after)
	if used := after.TotalAlloc - before.TotalAlloc; used > size/2 {
		t.Fatalf("a file of %d bytes took %d bytes of memory", size, used)
	}
}
