package httpapi

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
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

// TestASessionWithoutItsFilesIsStartedAnew: an earlier version could stop between the two, and nobody can go
// on with what it left.
func TestASessionWithoutItsFilesIsStartedAnew(t *testing.T) {
	t.Parallel()
	memory := store.NewMemoryStore()
	router, _ := chunkTestRouter(t, memory)
	left, err := memory.CreateUploadSession(context.Background(), uploadSessionInputForTest(chunkTestUser, chunkTestOrg, "folder"))
	if err != nil {
		t.Fatal(err)
	}
	body := folderUploadBody(t, "folder", map[string]string{"signals.zarr/a/0": "0123", "signals.zarr/a/1": "4567"})
	started := createUploadSessionForTest(t, router, body, chunkTestUser, chunkTestOrg, http.StatusCreated)
	if started.Session.SessionID == left.SessionID || len(started.Files) != 2 {
		t.Fatalf("session %s with %d files, want a new one with both", started.Session.SessionID, len(started.Files))
	}
	if again := createUploadSessionForTest(t, router, body, chunkTestUser, chunkTestOrg, http.StatusOK); again.Session.SessionID != started.Session.SessionID {
		t.Fatalf("the folder sent again = session %s, want %s", again.Session.SessionID, started.Session.SessionID)
	}
}

// TestAnUnfinishedUploadStartsAnewOnceAFileOfItWasDeleted: what a session has completed is not sent in it
// again, so nobody could ever go on with this one.
func TestAnUnfinishedUploadStartsAnewOnceAFileOfItWasDeleted(t *testing.T) {
	t.Parallel()
	for name, test := range map[string]struct {
		folder map[string]string
		first  string
	}{
		"a file":  {folder: map[string]string{"run/a.tif": "aaaa", "run/b.tif": "bbbb"}, first: "run/a.tif"},
		"a store": {folder: map[string]string{"signals.zarr/a/0": "0123", "notes.txt": "text"}, first: "signals.zarr/a/0"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			router, root := chunkTestRouter(t, store.NewMemoryStore())
			left := startFolderUpload(t, router, "folder", test.folder)
			arrived := completeForChunkTest(t, router, left, memberToken(test.first)).Resource.FileID
			if name == "a store" {
				finalizeForTest(t, router, left)
			}
			deleteResourceForTest(t, router, arrived)

			again := startFolderUpload(t, router, "folder", test.folder)
			if again == left {
				t.Fatal("the upload goes on without the file, want a new session")
			}
			for path := range test.folder {
				completeForChunkTest(t, router, again, memberToken(path))
			}
			// Nobody can use what else was sent the first time.
			postToUploadSession(t, router, left, "resume", http.StatusConflict)
			assertNothingStagedSoon(t, root)
		})
	}
}

// TestAnUnfinishedUploadGoesOnAfterADatabaseError: what has arrived is not thrown away because the catalog
// could not be asked about it.
func TestAnUnfinishedUploadGoesOnAfterADatabaseError(t *testing.T) {
	t.Parallel()
	controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
	router, _ := chunkTestRouter(t, controlStore)
	folder := map[string]string{"run/a.tif": "aaaa", "run/b.tif": "bbbb"}
	sessionID := startFolderUpload(t, router, "folder", folder)
	completeForChunkTest(t, router, sessionID, "run_a.tif")

	body := folderUploadBody(t, "folder", folder)
	controlStore.failOnce("lookup")
	createUploadSessionForTest(t, router, body, chunkTestUser, chunkTestOrg, http.StatusInternalServerError)
	again := createUploadSessionForTest(t, router, body, chunkTestUser, chunkTestOrg, http.StatusOK)
	if again.Session.SessionID != sessionID || again.Session.Status != "active" {
		t.Fatalf("session %s is %s, want %s to go on", again.Session.SessionID, again.Session.Status, sessionID)
	}
}

// TestAStoreThatWasTakenForLooseFilesStartsAnew: earlier versions did so if its name has a space or another
// sign in it. No store can come of such a session, neither of a finished one nor of an interrupted one.
func TestAStoreThatWasTakenForLooseFilesStartsAnew(t *testing.T) {
	t.Parallel()
	folder := map[string]string{"my plate.ome.zarr/.zattrs": "{}", "my plate.ome.zarr/A/1/0/0": "[[0,1]]"}
	for name, arrived := range map[string][]string{
		"interrupted": {"my plate.ome.zarr/.zattrs"},
		"finished":    {"my plate.ome.zarr/.zattrs", "my plate.ome.zarr/A/1/0/0"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			memory := store.NewMemoryStore()
			router, _ := chunkTestRouter(t, memory)
			left := startFolderUpload(t, router, "folder", folder)
			// Without a word about a store, as an earlier version has left it.
			if _, err := memory.UpdateUploadSession(t.Context(), domain.UpdateUploadSessionInput{
				SessionID: left, OwnerUserID: chunkTestUser, OwnerOrgID: chunkTestOrg, FromStatus: "active",
				Metadata: domain.JSONMap{"file_count": len(folder)},
			}); err != nil {
				t.Fatal(err)
			}
			for _, path := range arrived {
				completeForChunkTest(t, router, left, memberToken(path))
			}

			again := startFolderUpload(t, router, "folder", folder)
			for path := range folder {
				completeForChunkTest(t, router, again, memberToken(path))
			}
			if made := finalizeForTest(t, router, again); made.OriginalName != "my_plate.ome.zarr" {
				t.Fatalf("the folder sent again became %q, want one store", made.OriginalName)
			}
		})
	}
}

// TestABundleGetsItsNameAsEveryOtherFileDoes: a name with a space or another sign does not turn thousands
// of members into thousands of resources.
func TestABundleGetsItsNameAsEveryOtherFileDoes(t *testing.T) {
	t.Parallel()
	memory := store.NewMemoryStore()
	router, _ := chunkTestRouter(t, memory)
	folder := map[string]string{"Plate 7 (é).ome.zarr/.zattrs": "{}", "Plate 7 (é).ome.zarr/B/3/0/.zattrs": "[]"}
	sessionID := startFolderUpload(t, router, "folder", folder)
	for path := range folder {
		completeForChunkTest(t, router, sessionID, memberToken(path))
	}
	finalizeForTest(t, router, sessionID)

	records, err := memory.ListResources(context.Background(), 100, 0)
	if err != nil || len(records) != 1 || records[0].OriginalName != "Plate_7____.ome.zarr" {
		t.Fatalf("the resources are %+v (err=%v), want one with the name of the folder", records, err)
	}
}

// TestABundleIsRefusedBeforeItIsSent: the path of a member is a key of the store, so it cannot be changed.
// One that cannot be kept, or that two files have, is refused before anything is sent, and not after
// everything has been.
func TestABundleIsRefusedBeforeItIsSent(t *testing.T) {
	t.Parallel()
	for name, paths := range map[string][]string{
		"a sign that no key may have":     {"a.ome.zarr/labels/my cells/0"},
		"two stores of one name in there": {"a.ome.zarr/labels/0", "a.ome.zarr/labels/1", "a.ome.zarr/labels/0"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			_, router := reuploadTestRouter(t)
			create := createUploadSessionRequest{}
			for index, path := range paths {
				create.Files = append(create.Files, createUploadSessionFileRequest{
					FileToken: strconv.Itoa(index), OriginalName: "0", RelativePath: path, SizeBytes: 1,
				})
			}
			body, err := json.Marshal(create)
			if err != nil {
				t.Fatal(err)
			}
			answer := httptest.NewRecorder()
			router.ServeHTTP(answer, httptest.NewRequest(http.MethodPost, "/v2/upload-sessions", bytes.NewReader(body)))
			refused := strings.TrimPrefix(paths[len(paths)-1], "a.ome.zarr/")
			if answer.Code != http.StatusBadRequest || !strings.Contains(answer.Body.String(), refused) {
				t.Fatalf("create = %d %s, want 400 and %q", answer.Code, answer.Body, refused)
			}
		})
	}
}

// TestAnUploadOfWhichOnlyTheEndIsMissingCanBeCanceled: every file has arrived, so the session is completed,
// but nothing has become of its bundle. Once it is a resource, there is nothing left to cancel.
func TestAnUploadOfWhichOnlyTheEndIsMissingCanBeCanceled(t *testing.T) {
	t.Parallel()
	for name, test := range map[string]struct {
		isFinalized bool
		status      int
		left        int
	}{
		"not finalized": {status: http.StatusOK},
		"finalized":     {isFinalized: true, status: http.StatusConflict, left: 1},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			router, root := chunkTestRouter(t, store.NewMemoryStore())
			sessionID := startFolderUpload(t, router, "folder", map[string]string{"signals.zarr/a/0": "0123"})
			if last := completeForChunkTest(t, router, sessionID, "signals.zarr_a_0"); last.Session.Status != "completed" {
				t.Fatalf("session after its last file = %s, want completed", last.Session.Status)
			}
			if test.isFinalized {
				finalizeForTest(t, router, sessionID)
			}
			postToUploadSession(t, router, sessionID, "cancel", test.status)
			if left, err := os.ReadDir(filepath.Join(root, bundlesDirName)); err != nil || len(left) != test.left {
				t.Fatalf("%d bundles are left (err=%v), want %d", len(left), err, test.left)
			}
		})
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
