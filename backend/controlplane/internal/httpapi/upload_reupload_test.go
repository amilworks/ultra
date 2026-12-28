package httpapi

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func uploadSessionInputForTest(user, org, key string) domain.CreateUploadSessionInput {
	return domain.CreateUploadSessionInput{
		OwnerUserID:    user,
		OwnerOrgID:     org,
		Status:         "active",
		TotalBytes:     10,
		IdempotencyKey: key,
	}
}

func reuploadTestRouter(t *testing.T) (*store.MemoryStore, http.Handler) {
	t.Helper()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: t.TempDir(),
	})
	return mem, router
}

// TestReuploadAfterDeleteStartsFreshSession is the reported bug: a scientist re-uploads a
// file they previously uploaded and then deleted (EnrNE_d2_r1.tif). The prior session is
// "completed" with the same content idempotency key; the fix must NOT replay that dead
// session (which 409'd "upload session is completed") but start a FRESH upload that
// succeeds and mints a new resource.
func TestReuploadAfterDeleteStartsFreshSession(t *testing.T) {
	t.Parallel()
	mem, router := reuploadTestRouter(t)
	const user, org = "u", "o"
	payload := []byte("orthomosaic bytes that get re-uploaded")
	sum := sha256.Sum256(payload)
	sha := hex.EncodeToString(sum[:])
	body := uploadSessionCreateBody("reupload-del", "f1", "EnrNE_d2_r1.tif", "image/tiff", payload, sha)

	created := createUploadSessionForTest(t, router, body, user, org, http.StatusCreated)
	uploadChunkForTest(t, router, created.Session.SessionID, "f1", 0, 0, payload, sha, user, org)
	done := completeUploadSessionFileForTest(t, router, created.Session.SessionID, "f1", user, org, http.StatusOK)
	resID := done.Resource.FileID
	if resID == "" {
		t.Fatal("first upload produced no resource")
	}

	// The scientist deletes the resource (soft-delete), then re-uploads the same file.
	if _, err := mem.SoftDeleteResourceForUser(context.Background(), resID, user, org, time.Now()); err != nil {
		t.Fatalf("soft delete: %v", err)
	}

	// Re-create must NOT 409 / replay the dead completed session — it must return a FRESH
	// active session (201), because the committed resource is gone.
	recreated := createUploadSessionForTest(t, router, body, user, org, http.StatusCreated)
	if recreated.Session.SessionID == created.Session.SessionID {
		t.Fatalf("re-upload replayed the dead session %s; want a fresh session", created.Session.SessionID)
	}
	if recreated.Session.Status != "active" {
		t.Fatalf("re-upload session status = %s, want active", recreated.Session.Status)
	}

	// The fresh upload completes with no 409 and mints a NEW resource.
	uploadChunkForTest(t, router, recreated.Session.SessionID, "f1", 0, 0, payload, sha, user, org)
	done2 := completeUploadSessionFileForTest(t, router, recreated.Session.SessionID, "f1", user, org, http.StatusOK)
	if done2.Resource.FileID == "" {
		t.Fatal("re-upload produced no resource")
	}
	if done2.Resource.FileID == resID {
		t.Fatalf("re-upload reused the deleted resource %s; want a new resource", resID)
	}
}

// TestReuploadOfActiveFileDedups: re-uploading a file whose resource is still ACTIVE
// replays the completed session (idempotent, no re-upload) and /complete returns the SAME
// resource via dedup — exactly one resource, no 409.
func TestReuploadOfActiveFileDedups(t *testing.T) {
	t.Parallel()
	mem, router := reuploadTestRouter(t)
	const user, org = "u", "o"
	payload := []byte("a file uploaded twice while still active")
	sum := sha256.Sum256(payload)
	sha := hex.EncodeToString(sum[:])
	body := uploadSessionCreateBody("reupload-active", "f1", "scan.tif", "image/tiff", payload, sha)

	created := createUploadSessionForTest(t, router, body, user, org, http.StatusCreated)
	uploadChunkForTest(t, router, created.Session.SessionID, "f1", 0, 0, payload, sha, user, org)
	done := completeUploadSessionFileForTest(t, router, created.Session.SessionID, "f1", user, org, http.StatusOK)
	resID := done.Resource.FileID

	// Resource is active -> re-create replays the SAME completed session (HTTP 200).
	recreated := createUploadSessionForTest(t, router, body, user, org, http.StatusOK)
	if recreated.Session.SessionID != created.Session.SessionID {
		t.Fatalf("re-upload of an active file should replay the completed session; got %s want %s", recreated.Session.SessionID, created.Session.SessionID)
	}
	if recreated.Session.Status != "completed" {
		t.Fatalf("replayed session status = %s, want completed", recreated.Session.Status)
	}

	// The frontend's completed-session fast path calls /complete, which now returns the
	// committed resource (200) instead of 409 (the SECONDARY reorder).
	redone := completeUploadSessionFileForTest(t, router, recreated.Session.SessionID, "f1", user, org, http.StatusOK)
	if redone.Resource.FileID != resID {
		t.Fatalf("re-complete returned resource %s, want the original %s (dedup)", redone.Resource.FileID, resID)
	}

	records, err := mem.ListResources(context.Background(), 100, 0)
	if err != nil {
		t.Fatalf("ListResources: %v", err)
	}
	if len(records) != 1 {
		t.Fatalf("re-upload of an active file created %d resources, want exactly 1", len(records))
	}
}

// TestClearUploadSessionIdempotencyKeyFreesTheSlot: after clearing, the key no longer
// resolves a session and a new session can take the key.
func TestClearUploadSessionIdempotencyKeyFreesTheSlot(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	ctx := context.Background()
	s1, err := mem.CreateUploadSession(ctx, uploadSessionInputForTest("u", "o", "shared-key"))
	if err != nil {
		t.Fatalf("create s1: %v", err)
	}
	if got, err := mem.GetUploadSessionByIdempotencyKeyForUser(ctx, "shared-key", "u", "o"); err != nil || got.SessionID != s1.SessionID {
		t.Fatalf("lookup before clear = %+v err=%v, want %s", got, err, s1.SessionID)
	}
	if err := mem.ClearUploadSessionIdempotencyKey(ctx, s1.SessionID); err != nil {
		t.Fatalf("clear: %v", err)
	}
	if _, err := mem.GetUploadSessionByIdempotencyKeyForUser(ctx, "shared-key", "u", "o"); err == nil {
		t.Fatal("lookup after clear should miss, but found a session")
	}
	// The freed key can now back a new session.
	s2, err := mem.CreateUploadSession(ctx, uploadSessionInputForTest("u", "o", "shared-key"))
	if err != nil {
		t.Fatalf("create s2 with freed key: %v", err)
	}
	if got, err := mem.GetUploadSessionByIdempotencyKeyForUser(ctx, "shared-key", "u", "o"); err != nil || got.SessionID != s2.SessionID {
		t.Fatalf("lookup after re-create = %+v err=%v, want %s", got, err, s2.SessionID)
	}
}

// The page gives the same files the same key, and an upload that is completed answers for them.
func TestADamagedFileCanBeUploadedAgain(t *testing.T) {
	t.Parallel()
	root, mem := t.TempDir(), store.NewMemoryStore()
	router := NewRouter(ServerDeps{Runs: runcontrol.NewService(mem, eventbus.NewMemoryBus()), Store: mem, UploadRoot: root})
	upload := func(key string, contents map[string]string, want int) (string, map[string]string) {
		t.Helper()
		body, files := folderUploadBody(t, key, "run", contents)
		session := createUploadSessionForTest(t, router, body, "ada", "lab", want).Session.SessionID
		became := map[string]string{}
		for name, file := range files {
			if want == http.StatusCreated {
				uploadChunkForTest(t, router, session, file.token, 0, 0, file.payload, file.sha, "ada", "lab")
			}
			became[name] = completeUploadSessionFileForTest(t, router, session, file.token, "ada", "lab", http.StatusOK).Resource.FileID
		}
		if pieces := piecesOnDisk(t, root); len(pieces) != 0 {
			t.Fatalf("pieces after the upload = %v", pieces)
		}
		return session, became
	}
	contents := map[string]string{"data.csv": "1,2,3"}
	first, resources := upload("again", contents, http.StatusCreated)
	stored := filepath.Join(root, resources["data.csv"]+"__data.csv")
	if again, _ := upload("again", contents, http.StatusOK); again != first {
		t.Fatalf("the same file opened the upload %s, want the one that is completed", again)
	}
	for name, damage := range map[string]func() error{
		"cut off": func() error { return os.Truncate(stored, 1) },
		"missing": func() error { return os.Remove(stored) },
	} {
		for key, contents := range map[string]map[string]string{
			"again":                contents,
			"with another " + name: {"data.csv": "1,2,3", "other.csv": name},
		} {
			if err := damage(); err != nil {
				t.Fatal(err)
			}
			if again, repaired := upload(key, contents, http.StatusCreated); again == first || repaired["data.csv"] != resources["data.csv"] {
				t.Fatalf("%s, %s: upload = %s, resources = %v, want a new upload and the resource %v", name, key, again, repaired, resources)
			}
			if content, err := os.ReadFile(stored); err != nil || string(content) != "1,2,3" {
				t.Fatalf("%s, %s: content = %q, %v", name, key, content, err)
			}
		}
	}
}

// An upload can be open since before its server was replaced, so a file that is stored can still have its pieces.
func TestPiecesOfADamagedFileStayWhenItIsCompletedAgain(t *testing.T) {
	t.Parallel()
	root, mem := t.TempDir(), store.NewMemoryStore()
	router := NewRouter(ServerDeps{Runs: runcontrol.NewService(mem, eventbus.NewMemoryBus()), Store: mem, UploadRoot: root})
	body, files := folderUploadBody(t, "open", "run", map[string]string{"a.csv": "1,2,3", "b.csv": "4"})
	session := createUploadSessionForTest(t, router, body, "ada", "lab", http.StatusCreated).Session.SessionID
	for _, file := range files {
		uploadChunkForTest(t, router, session, file.token, 0, 0, file.payload, file.sha, "ada", "lab")
	}
	pieces := piecesOnDisk(t, root)
	resource := completeUploadSessionFileForTest(t, router, session, files["a.csv"].token, "ada", "lab", http.StatusOK).Resource.FileID
	want := slices.DeleteFunc(pieces, func(piece string) bool { return !strings.Contains(piece, files["a.csv"].token) })
	if err := os.MkdirAll(filepath.Dir(want[0]), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(want[0], files["a.csv"].payload, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(filepath.Join(root, resource+"__a.csv"), 1); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"a.csv", "b.csv"} {
		completeUploadSessionFileForTest(t, router, session, files[name].token, "ada", "lab", http.StatusOK)
	}
	if left := piecesOnDisk(t, root); !slices.Equal(left, want) {
		t.Fatalf("pieces = %v, want %v", left, want)
	}
}

// The browser can be closed between the last file of a folder and the step that makes the folder a resource.
func TestAFolderThatIsAllThereIsNotSentAgain(t *testing.T) {
	t.Parallel()
	root, mem := t.TempDir(), store.NewMemoryStore()
	router := NewRouter(ServerDeps{Runs: runcontrol.NewService(mem, eventbus.NewMemoryBus()), Store: mem, UploadRoot: root})
	body, files := folderUploadBody(t, "folder", "scan.ome.zarr", map[string]string{".zgroup": `{"zarr_format":2}`, "0/0": "0123"})
	first := createUploadSessionForTest(t, router, body, "ada", "lab", http.StatusCreated).Session.SessionID
	for _, file := range files {
		uploadChunkForTest(t, router, first, file.token, 0, 0, file.payload, file.sha, "ada", "lab")
		completeUploadSessionFileForTest(t, router, first, file.token, "ada", "lab", http.StatusOK)
	}
	if again := createUploadSessionForTest(t, router, body, "ada", "lab", http.StatusOK).Session.SessionID; again != first {
		t.Fatalf("the same folder opened the upload %s, want the one that is completed", again)
	}
	request := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions/"+first+"/finalize-bundle", nil)
	request.Header.Set("X-Ultra-User-Id", "ada")
	request.Header.Set("X-Ultra-Org-Id", "lab")
	answer := httptest.NewRecorder()
	router.ServeHTTP(answer, request)
	if answer.Code != http.StatusOK {
		t.Fatalf("finalize = %d %s", answer.Code, answer.Body)
	}
	members, err := filepath.Glob(filepath.Join(root, "bundles", "*", "scan.ome.zarr", "0", "0"))
	if err != nil || len(members) != 1 || os.Remove(members[0]) != nil {
		t.Fatalf("files of the folder = %v, %v", members, err)
	}
	if again := createUploadSessionForTest(t, router, body, "ada", "lab", http.StatusCreated).Session.SessionID; again == first {
		t.Fatal("a folder with a missing file cannot be sent again")
	}
}
