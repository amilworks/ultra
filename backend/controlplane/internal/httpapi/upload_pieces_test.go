package httpapi

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func piecesOnDisk(t *testing.T, root string) []string {
	t.Helper()
	pieces, err := filepath.Glob(filepath.Join(root, ".upload_sessions", "*", "*", "*"))
	if err != nil {
		t.Fatal(err)
	}
	return pieces
}

func foldersOnDisk(t *testing.T, root string) []string {
	t.Helper()
	folders, err := filepath.Glob(filepath.Join(root, "bundles", "*"))
	if err != nil {
		t.Fatal(err)
	}
	return folders
}

func folderUploadBody(t *testing.T, key string, folder string, contents map[string]string) (string, map[string]uploadFileFixture) {
	t.Helper()
	request := createUploadSessionRequest{IdempotencyKey: key}
	fixtures := map[string]uploadFileFixture{}
	for name, payload := range contents {
		sum := sha256.Sum256([]byte(payload))
		token := strings.NewReplacer("/", "-", ".", "_").Replace(name)
		fixtures[name] = uploadFileFixture{token: token, payload: []byte(payload), sha: hex.EncodeToString(sum[:])}
		request.Files = append(request.Files, createUploadSessionFileRequest{
			FileToken: token, OriginalName: filepath.Base(name), RelativePath: folder + "/" + name, SizeBytes: int64(len(payload)),
		})
	}
	body, err := json.Marshal(request)
	if err != nil {
		t.Fatal(err)
	}
	return string(body), fixtures
}

func TestPiecesOfAnUploadAreRemovedOnceTheFileIsStored(t *testing.T) {
	t.Parallel()
	root, mem := t.TempDir(), store.NewMemoryStore()
	router := NewRouter(ServerDeps{Runs: runcontrol.NewService(mem, eventbus.NewMemoryBus()), Store: mem, UploadRoot: root})
	files, body, _ := largeFolderUploadFixture(t, 2, "remove-pieces")
	session := createUploadSessionForTest(t, router, string(body), "ada", "lab", http.StatusCreated).Session.SessionID
	for _, file := range files {
		uploadChunkForTest(t, router, session, file.token, 0, 0, file.payload, file.sha, "ada", "lab")
	}

	first := completeUploadSessionFileForTest(t, router, session, files[0].token, "ada", "lab", http.StatusOK)
	if pieces := piecesOnDisk(t, root); len(pieces) != 1 || !strings.Contains(pieces[0], files[1].token) {
		t.Fatalf("pieces after the first file = %v, want only those of the second", pieces)
	}
	if again := completeUploadSessionFileForTest(t, router, session, files[0].token, "ada", "lab", http.StatusOK); again.Resource.FileID != first.Resource.FileID {
		t.Fatalf("a repeated completion answered with %s, want %s", again.Resource.FileID, first.Resource.FileID)
	}

	completeUploadSessionFileForTest(t, router, session, files[1].token, "ada", "lab", http.StatusOK)
	if entries, err := os.ReadDir(filepath.Join(root, ".upload_sessions")); err != nil || len(entries) != 0 {
		t.Fatalf("folders of pieces after the last file = %v, %v, want none", entries, err)
	}
	if again := completeUploadSessionFileForTest(t, router, session, files[0].token, "ada", "lab", http.StatusOK); again.Resource.FileID != first.Resource.FileID {
		t.Fatalf("a repeated completion answered with %s, want %s", again.Resource.FileID, first.Resource.FileID)
	}
}

// An empty file adds no bytes, so an upload that has all of its bytes can still wait for one.
func TestAnEmptyFileCanBeTheLastOfAnUpload(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{Runs: runcontrol.NewService(mem, eventbus.NewMemoryBus()), Store: mem, UploadRoot: t.TempDir()})
	body, files := folderUploadBody(t, "empty-last", "run", map[string]string{"data.csv": "1,2,3", "empty.txt": ""})
	session := createUploadSessionForTest(t, router, body, "ada", "lab", http.StatusCreated).Session.SessionID
	data, empty := files["data.csv"], files["empty.txt"]
	uploadChunkForTest(t, router, session, data.token, 0, 0, data.payload, data.sha, "ada", "lab")
	for _, step := range []struct{ token, wantStatus string }{{data.token, "active"}, {empty.token, "completed"}} {
		if state := completeUploadSessionFileForTest(t, router, session, step.token, "ada", "lab", http.StatusOK).Session.Status; state != step.wantStatus {
			t.Fatalf("upload after %s = %q, want %q", step.token, state, step.wantStatus)
		}
	}
}

// The upload of a folder goes on after a reload of the page: files that are already in are completed again.
func TestCompletingAFileOfAFolderAgainAnswersTheSame(t *testing.T) {
	t.Parallel()
	root, mem := t.TempDir(), store.NewMemoryStore()
	router := NewRouter(ServerDeps{Runs: runcontrol.NewService(mem, eventbus.NewMemoryBus()), Store: mem, UploadRoot: root})
	body, files := folderUploadBody(t, "folder-again", "scan.ome.zarr", map[string]string{".zgroup": `{"zarr_format":2}`, "0/0": "0123"})
	session := createUploadSessionForTest(t, router, body, "ada", "lab", http.StatusCreated).Session.SessionID
	for _, file := range files {
		uploadChunkForTest(t, router, session, file.token, 0, 0, file.payload, file.sha, "ada", "lab")
		first := completeUploadSessionFileForTest(t, router, session, file.token, "ada", "lab", http.StatusOK)
		again := completeUploadSessionFileForTest(t, router, session, file.token, "ada", "lab", http.StatusOK)
		if first.Resource.OriginalName != "scan.ome.zarr" || again.Resource != first.Resource {
			t.Fatalf("repeated completion = %+v, want %+v", again.Resource, first.Resource)
		}
	}
	if pieces := piecesOnDisk(t, root); len(pieces) != 0 {
		t.Fatalf("pieces after the folder is in = %v, want none", pieces)
	}
	request := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions/"+session+"/finalize-bundle", nil)
	request.Header.Set("X-Ultra-User-Id", "ada")
	request.Header.Set("X-Ultra-Org-Id", "lab")
	answer := httptest.NewRecorder()
	router.ServeHTTP(answer, request)
	if answer.Code != http.StatusOK {
		t.Fatalf("finalize = %d %s", answer.Code, answer.Body.String())
	}
}

// A folder is written to its place while it arrives. Without its upload, nothing else would lead to it.
func TestTheFolderOfACancelledUploadIsRemoved(t *testing.T) {
	t.Parallel()
	root, mem := t.TempDir(), store.NewMemoryStore()
	router := NewRouter(ServerDeps{Runs: runcontrol.NewService(mem, eventbus.NewMemoryBus()), Store: mem, UploadRoot: root})
	upload := func(key string, last string) {
		t.Helper()
		body, files := folderUploadBody(t, key, "scan.ome.zarr", map[string]string{".zgroup": `{"zarr_format":2}`, "0/0": "0123"})
		session := createUploadSessionForTest(t, router, body, "ada", "lab", http.StatusCreated).Session.SessionID
		for name, file := range files {
			uploadChunkForTest(t, router, session, file.token, 0, 0, file.payload, file.sha, "ada", "lab")
			if last == "finalize-bundle" || name == ".zgroup" {
				completeUploadSessionFileForTest(t, router, session, file.token, "ada", "lab", http.StatusOK)
			}
		}
		if answer := asAda(router, http.MethodPost, "/v2/upload-sessions/"+session+"/"+last, ""); answer.Code != http.StatusOK {
			t.Fatalf("%s = %d %s", last, answer.Code, answer.Body)
		}
	}
	upload("finished", "finalize-bundle")
	finished := foldersOnDisk(t, root)
	upload("cancelled", "cancel")
	if before := foldersOnDisk(t, root); len(finished) != 1 || len(before) != 2 {
		t.Fatalf("folders = %v, then %v, want one more", finished, before)
	}
	if _, err := resources.New(root, mem, nil).Sweep(t.Context()); err != nil {
		t.Fatal(err)
	}
	if left := foldersOnDisk(t, root); !slices.Equal(left, finished) {
		t.Fatalf("folders after the sweep = %v, want %v", left, finished)
	}
}

func TestAnUploadThatExceedsTheQuotaIsRefusedAtItsStart(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{Runs: runcontrol.NewService(mem, eventbus.NewMemoryBus()), Store: mem, UploadRoot: t.TempDir()})
	for user, limits := range map[string]domain.JSONMap{
		"two-files": {"resource_quota_count": 2}, "ten-bytes": {"resource_quota_bytes": 10},
	} {
		if _, err := mem.CreateUser(context.Background(), domain.CreateUserInput{UserID: user, Email: user + "@example.org", Metadata: limits}); err != nil {
			t.Fatal(err)
		}
	}
	twoFiles := map[string]string{"a.txt": "12345", "b.txt": "12345"}
	threeFiles := map[string]string{"a.txt": "1", "b.txt": "2", "c.txt": "3"}
	for _, test := range []struct {
		name, user, folder string
		contents           map[string]string
		want               int
	}{
		{"as many files as allowed", "two-files", "run", twoFiles, http.StatusCreated},
		{"one file too many", "two-files", "run", threeFiles, http.StatusRequestEntityTooLarge},
		{"a folder that is one resource", "two-files", "scan.ome.zarr", threeFiles, http.StatusCreated},
		{"as many bytes as allowed", "ten-bytes", "run", twoFiles, http.StatusCreated},
		{"one byte too many", "ten-bytes", "run", map[string]string{"a.txt": "12345678901"}, http.StatusRequestEntityTooLarge},
	} {
		body, _ := folderUploadBody(t, test.name, test.folder, test.contents)
		request := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions", strings.NewReader(body))
		request.Header.Set("X-Ultra-User-Id", test.user)
		answer := httptest.NewRecorder()
		router.ServeHTTP(answer, request)
		if answer.Code != test.want {
			t.Fatalf("%s: %d %s, want %d", test.name, answer.Code, answer.Body.String(), test.want)
		}
		if refused := strings.Contains(answer.Body.String(), "resource_quota_exceeded"); refused != (test.want != http.StatusCreated) {
			t.Fatalf("%s: %s", test.name, answer.Body.String())
		}
	}
}

// refusingCatalog enters no file as long as it has an error.
type refusingCatalog struct {
	*store.MemoryStore
	err error
}

func (c *refusingCatalog) AdoptResource(ctx context.Context, input domain.AdoptResourceInput) (domain.AdoptResourceResult, error) {
	if c.err != nil {
		return domain.AdoptResourceResult{}, c.err
	}
	return c.MemoryStore.AdoptResource(ctx, input)
}

func TestAFileThatTheCatalogRefusedCanBeCompletedAgain(t *testing.T) {
	t.Parallel()
	root, catalog := t.TempDir(), &refusingCatalog{MemoryStore: store.NewMemoryStore()}
	router := NewRouter(ServerDeps{Runs: runcontrol.NewService(catalog, eventbus.NewMemoryBus()), Store: catalog, UploadRoot: root})
	files, body, _ := largeFolderUploadFixture(t, 1, "complete-again")
	session := createUploadSessionForTest(t, router, string(body), "ada", "lab", http.StatusCreated).Session.SessionID
	uploadChunkForTest(t, router, session, files[0].token, 0, 0, files[0].payload, files[0].sha, "ada", "lab")

	for _, test := range []struct {
		refusal error
		want    int
	}{
		{errors.New("the database is away"), http.StatusInternalServerError},
		{&domain.ResourceQuotaError{ScopeType: "user", ScopeID: "ada"}, http.StatusRequestEntityTooLarge},
	} {
		catalog.err = test.refusal
		if answer := completeUploadSessionFileRaw(t, router, session, files[0].token, "ada", "lab"); answer.Code != test.want {
			t.Fatalf("%v: %d %s, want %d", test.refusal, answer.Code, answer.Body.String(), test.want)
		}
		if left := filesInFolder(t, root); len(left) != 0 {
			t.Fatalf("%v: %v stays on disk", test.refusal, left)
		}
	}
	catalog.err = nil
	completed := completeUploadSessionFileForTest(t, router, session, files[0].token, "ada", "lab", http.StatusOK)
	if stored := filesInFolder(t, root); len(stored) != 1 || !strings.HasPrefix(stored[0], completed.Resource.FileID+"__") {
		t.Fatalf("on disk: %v, want the file %s", stored, completed.Resource.FileID)
	}
}

func TestAFolderThatTheCatalogRefusedCanBeFinalizedAgain(t *testing.T) {
	t.Parallel()
	catalog := &refusingCatalog{MemoryStore: store.NewMemoryStore()}
	router := NewRouter(ServerDeps{Runs: runcontrol.NewService(catalog, eventbus.NewMemoryBus()), Store: catalog, UploadRoot: t.TempDir()})
	body, files := folderUploadBody(t, "finalize-again", "scan.ome.zarr", map[string]string{".zgroup": `{"zarr_format":2}`, "0/0": "0123"})
	session := createUploadSessionForTest(t, router, body, "ada", "lab", http.StatusCreated).Session.SessionID
	for _, file := range files {
		uploadChunkForTest(t, router, session, file.token, 0, 0, file.payload, file.sha, "ada", "lab")
		completeUploadSessionFileForTest(t, router, session, file.token, "ada", "lab", http.StatusOK)
	}
	finalize := func(want int) []uploadedFileRecord {
		t.Helper()
		request := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions/"+session+"/finalize-bundle", nil)
		request.Header.Set("X-Ultra-User-Id", "ada")
		request.Header.Set("X-Ultra-Org-Id", "lab")
		answer := httptest.NewRecorder()
		router.ServeHTTP(answer, request)
		if answer.Code != want {
			t.Fatalf("finalize = %d %s, want %d", answer.Code, answer.Body.String(), want)
		}
		var folders struct {
			Bundles []uploadedFileRecord `json:"bundles"`
		}
		if err := json.Unmarshal(answer.Body.Bytes(), &folders); err != nil {
			t.Fatal(err)
		}
		return folders.Bundles
	}
	catalog.err = &domain.ResourceQuotaError{ScopeType: "user", ScopeID: "ada"}
	finalize(http.StatusRequestEntityTooLarge)
	catalog.err = store.ErrConflict
	finalize(http.StatusConflict)
	catalog.err = nil
	first, again := finalize(http.StatusOK), finalize(http.StatusOK)
	if len(first) != 1 || first[0].OriginalName != "scan.ome.zarr" || !slices.Equal(first, again) {
		t.Fatalf("folders = %+v, then %+v, want the same one", first, again)
	}
	events, err := catalog.ListUploadSessionEvents(context.Background(), session, 100)
	if err != nil {
		t.Fatal(err)
	}
	finalized := 0
	for _, event := range events {
		if event.EventType == "upload_session.bundle_finalized" {
			finalized++
		}
	}
	if finalized != 1 {
		t.Fatalf("%d events say that the folder is finalized, want 1", finalized)
	}
}
