package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// restartedRouter is a server that starts anew on the same store and upload root. Its first
// listing takes the files of the upload root into the catalog.
func restartedRouter(t *testing.T, controlStore runcontrol.Store, root string) http.Handler {
	t.Helper()
	uploadCatalogMigrations.Delete(root)
	return NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(controlStore, eventbus.NewMemoryBus()),
		Store:      controlStore,
		UploadRoot: root,
	})
}

// listedResources returns the ids of the resources that a user sees. Without a user it asks
// as somebody who is not signed in.
func listedResources(t *testing.T, router http.Handler, userID string, orgID string) []string {
	t.Helper()
	req := httptest.NewRequest(http.MethodGet, "/v2/resources?limit=100", nil)
	req.Header.Set("X-Ultra-User-Id", userID)
	req.Header.Set("X-Ultra-Org-Id", orgID)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	var listed resourcesResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &listed); err != nil || rec.Code != http.StatusOK {
		t.Fatalf("list of resources = %d body=%s err=%v, want 200", rec.Code, rec.Body.String(), err)
	}
	ids := []string{}
	for _, resource := range listed.Resources {
		ids = append(ids, resource.FileID)
	}
	slices.Sort(ids)
	return ids
}

func assertListedResources(t *testing.T, router http.Handler, when string, want ...string) {
	t.Helper()
	if got := listedResources(t, router, chunkTestUser, chunkTestOrg); !slices.Equal(got, want) {
		t.Fatalf("%s: listed resources = %q, want %q", when, got, want)
	}
}

// uploadRootFiles lists the files that lie directly in the upload root.
func uploadRootFiles(t *testing.T, root string) []string {
	t.Helper()
	entries, err := os.ReadDir(root)
	if err != nil {
		t.Fatal(err)
	}
	names := []string{}
	for _, entry := range entries {
		if !entry.IsDir() {
			names = append(names, entry.Name())
		}
	}
	return names
}

func assertStoredBytes(t *testing.T, path string, want []byte) {
	t.Helper()
	if got, err := os.ReadFile(path); err != nil || !bytes.Equal(got, want) {
		t.Fatalf("%s holds %q err=%v, want %q", filepath.Base(path), got, err, want)
	}
}

// uploadScan uploads payload as the file "scan" of a new session.
func uploadScan(t *testing.T, router http.Handler, key string, payload []byte) (string, uploadSessionFileCompleteResponse) {
	t.Helper()
	sessionID := startChunkTestUpload(t, router, key, payload)
	sendInTwoChunks(t, router, sessionID, payload)
	return sessionID, completeForChunkTest(t, router, sessionID, "scan")
}

func createFolderUpload(t *testing.T, router http.Handler, key string, folder map[string]string) string {
	t.Helper()
	return createUploadSessionForTest(t, router, folderUploadBody(t, key, folder), chunkTestUser, chunkTestOrg, http.StatusCreated).Session.SessionID
}

// folderUploadBody asks for a session for the files of a folder, given by their paths. The
// path of a file is its token as well, with a _ for each slash.
func folderUploadBody(t *testing.T, key string, folder map[string]string) string {
	t.Helper()
	create := createUploadSessionRequest{IdempotencyKey: key}
	for path, content := range folder {
		create.Files = append(create.Files, createUploadSessionFileRequest{
			FileToken: memberToken(path), OriginalName: filepath.Base(path), RelativePath: path, SizeBytes: int64(len(content)),
		})
	}
	body, err := json.Marshal(create)
	if err != nil {
		t.Fatal(err)
	}
	return string(body)
}

// startFolderUpload starts a session for a folder and sends the bytes of its files.
func startFolderUpload(t *testing.T, router http.Handler, key string, folder map[string]string) string {
	t.Helper()
	sessionID := createFolderUpload(t, router, key, folder)
	for path, content := range folder {
		if content == "" {
			continue
		}
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, chunkRequest(sessionID, memberToken(path), 0, 0, []byte(content)))
		if rec.Code != http.StatusOK {
			t.Fatalf("chunk of %s = %d body=%s, want 200", path, rec.Code, rec.Body.String())
		}
	}
	return sessionID
}

func memberToken(path string) string {
	return safePathToken(path)
}

func countUploadSessionEvents(t *testing.T, router http.Handler, sessionID string, eventType string) int {
	t.Helper()
	req := httptest.NewRequest(http.MethodGet, "/v2/upload-sessions/"+sessionID, nil)
	req.Header.Set("X-Ultra-User-Id", chunkTestUser)
	req.Header.Set("X-Ultra-Org-Id", chunkTestOrg)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	var state uploadSessionResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &state); err != nil || rec.Code != http.StatusOK {
		t.Fatalf("session = %d body=%s err=%v, want 200", rec.Code, rec.Body.String(), err)
	}
	count := 0
	for _, event := range state.Events {
		if event.EventType == eventType {
			count++
		}
	}
	return count
}

func finalizeForTest(t *testing.T, router http.Handler, sessionID string) uploadedFileRecord {
	t.Helper()
	var response struct {
		Bundles []uploadedFileRecord `json:"bundles"`
	}
	rec := postToUploadSession(t, router, sessionID, "finalize-bundle", http.StatusOK)
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil || len(response.Bundles) != 1 {
		t.Fatalf("finalized bundles = %s err=%v, want one", rec.Body.String(), err)
	}
	return response.Bundles[0]
}

func deleteResourceForTest(t *testing.T, router http.Handler, resourceID string) {
	t.Helper()
	req := httptest.NewRequest(http.MethodDelete, "/v2/resources/"+resourceID, nil)
	req.Header.Set("X-Ultra-User-Id", chunkTestUser)
	req.Header.Set("X-Ultra-Org-Id", chunkTestOrg)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("delete = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
}

// The first listing after a start takes every file of the upload root into the catalog. A
// file that is still being joined must not be among them: without a sign-in the completion
// would find it as content that is known already, and throw it away.
func TestListingDuringACompletionTakesNothingAway(t *testing.T) {
	t.Parallel()
	for _, user := range []struct{ name, id, org string }{
		{name: "not signed in"},
		{name: "signed in", id: chunkTestUser, org: chunkTestOrg},
	} {
		t.Run(user.name, func(t *testing.T) {
			t.Parallel()
			payload := []byte("joined while somebody looks")
			controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
			router, root := chunkTestRouter(t, controlStore)
			var during []string
			controlStore.onceBefore("known content", func(context.Context) error {
				during = listedResources(t, router, user.id, user.org)
				return nil
			})
			body := uploadSessionCreateBody("upload", "scan", "scan.tif", "image/tiff", payload, "")
			sessionID := createUploadSessionForTest(t, router, body, user.id, user.org, http.StatusCreated).Session.SessionID
			chunk := chunkRequest(sessionID, "scan", 0, 0, payload)
			chunk.Header.Set("X-Ultra-User-Id", user.id)
			chunk.Header.Set("X-Ultra-Org-Id", user.org)
			router.ServeHTTP(httptest.NewRecorder(), chunk)

			resourceID := completeUploadSessionFileForTest(t, router, sessionID, "scan", user.id, user.org, http.StatusOK).Resource.FileID
			assertStoredBytes(t, filepath.Join(root, resourceID+"__scan.tif"), payload)
			if len(during) != 0 {
				t.Fatalf("listed during the completion: %q, want nothing", during)
			}
			for _, when := range []http.Handler{router, restartedRouter(t, controlStore, root)} {
				if got := listedResources(t, when, user.id, user.org); !slices.Equal(got, []string{resourceID}) {
					t.Fatalf("listed resources = %q, want only %s", got, resourceID)
				}
			}
		})
	}
}

func TestJoinedFileLiesAmongTheChunksUntilItIsFinished(t *testing.T) {
	t.Parallel()
	controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
	router, root := chunkTestRouter(t, controlStore)
	var inRoot, staged []string
	controlStore.onceBefore("known content", func(context.Context) error {
		inRoot, staged = uploadRootFiles(t, root), stagedEntries(t, root)
		return nil
	})
	payload := []byte("an image that arrives in two chunks")
	sessionID := startChunkTestUpload(t, router, "upload", payload)
	sendInTwoChunks(t, router, sessionID, payload)
	// This is what a crash in the middle of an earlier completion leaves behind.
	writeTestFile(t, root, uploadSessionsDir, sessionID, "scan", "joined.tmp-"+domain.NewID("commit"))

	completeForChunkTest(t, router, sessionID, "scan")
	if len(inRoot) != 0 || len(staged) != 2+2+2 {
		t.Fatalf("while the file was joined: upload root = %q, staged = %q, want both joined files beside the two chunks", inRoot, staged)
	}
	assertStagedEntries(t, root, "the file is completed")
}

func TestCatalogMigrationLeavesUnfinishedFilesAlone(t *testing.T) {
	logs := captureLogs(t)
	router, root := chunkTestRouter(t, store.NewMemoryStore())
	unfinished := "file_unfinished__scan.tif.tmp-" + domain.NewID("commit")
	writeTestFile(t, root, unfinished)
	writeTestFile(t, root, "file_finished__scan.tif.tmp-commit_notes")

	if got := listedResources(t, router, "", ""); !slices.Equal(got, []string{"file_finished"}) {
		t.Fatalf("listed resources = %q, want only the finished file", got)
	}
	if _, err := os.Stat(filepath.Join(root, unfinished)); err != nil {
		t.Fatalf("the unfinished file is gone: %v", err)
	}
	if got := logs(); !strings.Contains(got, unfinished) {
		t.Fatalf("log = %q, want the name of the unfinished file", got)
	}
}

func TestCatalogMigrationGoesOnAfterAFileThatTheCatalogRefuses(t *testing.T) {
	logs := captureLogs(t)
	mem := store.NewMemoryStore()
	router, root := chunkTestRouter(t, mem)
	if _, err := mem.UpsertResource(context.Background(), domain.UpsertResourceInput{
		ResourceID: "file_a", OwnerUserID: "somebody else", Status: "active",
	}); err != nil {
		t.Fatal(err)
	}
	writeTestFile(t, root, "file_a__scan.tif")
	writeTestFile(t, root, "file_b__scan.tif")

	if got := listedResources(t, router, "", ""); !slices.Equal(got, []string{"file_b"}) {
		t.Fatalf("listed resources = %q, want the file after the refused one", got)
	}
	if got := logs(); !strings.Contains(got, "file_a") {
		t.Fatalf("log = %q, want the refused file", got)
	}
}

func TestCatalogMigrationIsTriedAgainAfterADatabaseError(t *testing.T) {
	t.Parallel()
	controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
	router, root := chunkTestRouter(t, controlStore)
	writeTestFile(t, root, "file_a__scan.tif")
	controlStore.failOnce("resource")

	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v2/resources?limit=100", nil))
	if rec.Code != http.StatusInternalServerError {
		t.Fatalf("list of resources = %d body=%s, want 500", rec.Code, rec.Body.String())
	}
	if got := listedResources(t, router, "", ""); !slices.Equal(got, []string{"file_a"}) {
		t.Fatalf("listed resources = %q, want the file", got)
	}
}

// The first listing after a start gives a file without an owner to the local user.
func TestFileIsNotStoredBeforeItsOwnerIsWrittenDown(t *testing.T) {
	t.Parallel()
	router, root := chunkTestRouter(t, store.NewMemoryStore())
	payload := []byte("bytes that belong to somebody")
	sessionID := startChunkTestUpload(t, router, "upload", payload)
	sendInTwoChunks(t, router, sessionID, payload)
	// A file in place of the folder for the owners.
	owners := writeTestFile(t, root, resourceMetaDir)
	unchanged := time.Date(2001, 1, 1, 0, 0, 0, 0, time.UTC)
	if err := os.Chtimes(root, unchanged, unchanged); err != nil {
		t.Fatal(err)
	}

	failed := completeUploadSessionFileRaw(t, router, sessionID, "scan", chunkTestUser, chunkTestOrg)
	if failed.Code != http.StatusInternalServerError {
		t.Fatalf("completion without a place for the owner = %d body=%s, want 500", failed.Code, failed.Body.String())
	}
	if info, err := os.Stat(root); err != nil || !info.ModTime().Equal(unchanged) {
		t.Fatalf("the upload root was changed at %v err=%v, want no file to come and go", info.ModTime(), err)
	}
	if err := os.Remove(owners); err != nil {
		t.Fatal(err)
	}
	completeForChunkTest(t, router, sessionID, "scan")
}

// A file is stored under the id of its resource and its name, and file systems take 255 bytes for both.
func TestAFileWithAVeryLongNameIsStored(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	router, root := chunkTestRouter(t, mem)
	name := "first-" + strings.Repeat("n", 236) + "-last.ome.tif"
	payload := []byte("bytes")
	body := uploadSessionCreateBody("upload", "scan", name, "image/tiff", payload, "")
	created := createUploadSessionForTest(t, router, body, chunkTestUser, chunkTestOrg, http.StatusCreated)
	// Earlier versions have kept the whole name, and such an upload goes on.
	earlier := uploadSessionFileInput(created.Files[0])
	earlier.OriginalName = name
	if _, err := mem.UpsertUploadSessionFile(context.Background(), earlier); err != nil {
		t.Fatal(err)
	}
	createUploadSessionForTest(t, router, body, chunkTestUser, chunkTestOrg, http.StatusOK)

	sendInTwoChunks(t, router, created.Session.SessionID, payload)
	stored := completeForChunkTest(t, router, created.Session.SessionID, "scan").Resource
	if !strings.HasPrefix(stored.OriginalName, "first-nnn") || !strings.HasSuffix(stored.OriginalName, "nnn-last.ome.tif") {
		t.Fatalf("name = %s, want its beginning and its end", stored.OriginalName)
	}
	assertStoredBytes(t, filepath.Join(root, stored.FileID+"__"+stored.OriginalName), payload)
	assertListedResources(t, router, "the file is stored", stored.FileID)
}

// Direct uploads, imports and promoted artifacts are copied into the upload root, where the
// first listing after a start can meet them.
func TestFileIsNotListedWhileItIsCopied(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	router, root := chunkTestRouter(t, mem)
	var during []string
	source := io.MultiReader(strings.NewReader("first half, "), readFunc(func(p []byte) (int, error) {
		during = listedResources(t, router, "", "")
		return copy(p, "second half"), io.EOF
	}))

	if _, err := storeUpload(root, "file_a", "scan.tif", source, uploadMetadataRecord{
		Principal: principalRecord{UserID: chunkTestUser, OrgID: chunkTestOrg},
	}); err != nil {
		t.Fatal(err)
	}
	if during == nil || len(during) != 0 {
		t.Fatalf("listed while the file was copied: %q, want an empty list", during)
	}
	assertStoredBytes(t, filepath.Join(root, "file_a__scan.tif"), []byte("first half, second half"))
	assertListedResources(t, restartedRouter(t, mem, root), "the copy is finished", "file_a")
}

type readFunc func([]byte) (int, error)

func (read readFunc) Read(p []byte) (int, error) {
	return read(p)
}

func TestFailedCopyLeavesNoFile(t *testing.T) {
	t.Parallel()
	for _, failure := range []struct {
		name   string
		source io.Reader
		blocks string
	}{
		{name: "the source breaks off", source: io.MultiReader(strings.NewReader("half"), readFunc(func([]byte) (int, error) {
			return 0, io.ErrUnexpectedEOF
		}))},
		// A file in place of the folder for the owners.
		{name: "the owner cannot be written down", source: strings.NewReader("bytes"), blocks: resourceMetaDir},
	} {
		t.Run(failure.name, func(t *testing.T) {
			t.Parallel()
			root := t.TempDir()
			want := []string{}
			if failure.blocks != "" {
				writeTestFile(t, root, failure.blocks)
				want = append(want, failure.blocks)
			}
			if _, err := storeUpload(root, "file_a", "scan.tif", failure.source, uploadMetadataRecord{}); err == nil {
				t.Fatal("the copy succeeded, want an error")
			}
			if got := uploadRootFiles(t, root); !slices.Equal(got, want) {
				t.Fatalf("files in the upload root = %q, want %q", got, want)
			}
		})
	}
}

// Every attempt at an upload stands for the same resource. Otherwise one that comes after a
// failure would store a file beside the one of the attempt before.
func TestNextAttemptReplacesTheFileOfTheOneBefore(t *testing.T) {
	t.Parallel()
	payload := []byte("stored by an attempt that failed later")
	for _, tc := range []struct {
		name string
		// between happens after the first attempt has stored and cataloged its file.
		between      func(t *testing.T, router http.Handler, path string, resourceID string)
		sameResource bool
	}{
		{"a damaged file is replaced", func(t *testing.T, _ http.Handler, path string, _ string) {
			if err := os.Truncate(path, 1); err != nil {
				t.Fatal(err)
			}
		}, true},
		{"a deleted resource stays deleted", func(t *testing.T, router http.Handler, _ string, resourceID string) {
			deleteResourceForTest(t, router, resourceID)
		}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
			router, root := chunkTestRouter(t, controlStore)
			sessionID := startChunkTestUpload(t, router, "upload", payload)
			sendInTwoChunks(t, router, sessionID, payload)
			controlStore.failOnce("file")
			if failed := completeUploadSessionFileRaw(t, router, sessionID, "scan", chunkTestUser, chunkTestOrg); failed.Code != http.StatusInternalServerError {
				t.Fatalf("first completion = %d body=%s, want 500", failed.Code, failed.Body.String())
			}
			stored := uploadRootFiles(t, root)
			if len(stored) != 1 {
				t.Fatalf("stored files = %q, want the one of the first attempt", stored)
			}
			firstID, _ := uploadNameParts(stored[0])
			tc.between(t, router, filepath.Join(root, stored[0]), firstID)

			resourceID := completeForChunkTest(t, router, sessionID, "scan").Resource.FileID
			if (resourceID == firstID) != tc.sameResource {
				t.Fatalf("second completion = resource %s, the first attempt had %s, want the same: %t", resourceID, firstID, tc.sameResource)
			}
			assertStoredBytes(t, filepath.Join(root, resourceID+"__scan.tif"), payload)
			assertListedResources(t, router, "after the second try", resourceID)
		})
	}
}

func TestNextAttemptNeedsNoRoomInTheQuotaForItsOwnFile(t *testing.T) {
	t.Parallel()
	controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
	if _, err := controlStore.CreateUser(context.Background(), domain.CreateUserInput{
		UserID: chunkTestUser, Email: "quota@example.org", Metadata: domain.JSONMap{"resource_quota_count": 1},
	}); err != nil {
		t.Fatal(err)
	}
	router, _ := chunkTestRouter(t, controlStore)
	payload := []byte("the only file that fits")
	sessionID := startChunkTestUpload(t, router, "upload", payload)
	sendInTwoChunks(t, router, sessionID, payload)
	controlStore.failOnce("file")
	if failed := completeUploadSessionFileRaw(t, router, sessionID, "scan", chunkTestUser, chunkTestOrg); failed.Code != http.StatusInternalServerError {
		t.Fatalf("first completion = %d body=%s, want 500", failed.Code, failed.Body.String())
	}
	completeForChunkTest(t, router, sessionID, "scan")

	another := []byte("another file")
	sessionID = startChunkTestUpload(t, router, "another upload", another)
	sendInTwoChunks(t, router, sessionID, another)
	if refused := completeUploadSessionFileRaw(t, router, sessionID, "scan", chunkTestUser, chunkTestOrg); refused.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("completion of another file = %d body=%s, want 413", refused.Code, refused.Body.String())
	}
}

// A session that belongs to no organization is open to its user in all of them, and a resource
// is not.
func TestNextAttemptFromAnotherOrganizationTakesNothingAway(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
	router, root := chunkTestRouter(t, controlStore)
	payload := []byte("completed twice by the same person")
	const sessionID = "session_without_an_organization"
	size := int64(len(payload))
	_, sessionErr := controlStore.CreateUploadSession(ctx, domain.CreateUploadSessionInput{
		SessionID: sessionID, OwnerUserID: chunkTestUser, Status: "active", TotalBytes: size,
	})
	_, fileErr := controlStore.UpsertUploadSessionFile(ctx, domain.UpsertUploadSessionFileInput{
		SessionID: sessionID, FileToken: "scan", OriginalName: "scan.tif", SizeBytes: size, Status: "pending",
	})
	if err := errors.Join(sessionErr, fileErr); err != nil {
		t.Fatal(err)
	}
	sendInTwoChunks(t, router, sessionID, payload)
	controlStore.failOnce("file")
	if failed := completeUploadSessionFileRaw(t, router, sessionID, "scan", chunkTestUser, chunkTestOrg); failed.Code != http.StatusInternalServerError {
		t.Fatalf("first completion = %d body=%s, want 500", failed.Code, failed.Body.String())
	}
	first := listedResources(t, router, chunkTestUser, chunkTestOrg)

	second := completeUploadSessionFileForTest(t, router, sessionID, "scan", chunkTestUser, "another-org", http.StatusOK).Resource.FileID
	for _, resourceID := range append(first, second) {
		assertStoredBytes(t, filepath.Join(root, resourceID+"__scan.tif"), payload)
	}
	assertListedResources(t, router, "in the first organization", first...)
}

func TestChunksThatDoNotMakeUpTheFileAreRefused(t *testing.T) {
	t.Parallel()
	payload := []byte("announced like this")
	otherSHA := strings.Repeat("0", 64)
	for _, tc := range []struct {
		name, declaredSHA string
		damage            func(chunk string) error
		wantStatus        int
	}{
		{"a chunk is cut off", "", func(chunk string) error { return os.Truncate(chunk, 1) }, http.StatusBadRequest},
		{"a chunk has other bytes", "", func(chunk string) error {
			return os.WriteFile(chunk, bytes.ToUpper(payload[len(payload)/2:]), 0o644)
		}, http.StatusBadRequest},
		{"the file has another checksum", otherSHA, func(string) error { return nil }, http.StatusBadRequest},
		{"a chunk is missing", "", os.Remove, http.StatusInternalServerError},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			router, root := chunkTestRouter(t, store.NewMemoryStore())
			body := uploadSessionCreateBody("upload", "scan", "scan.tif", "image/tiff", payload, tc.declaredSHA)
			sessionID := createUploadSessionForTest(t, router, body, chunkTestUser, chunkTestOrg, http.StatusCreated).Session.SessionID
			sendInTwoChunks(t, router, sessionID, payload)
			if err := tc.damage(uploadSessionChunkPath(root, sessionID, "scan", 1)); err != nil {
				t.Fatal(err)
			}
			chunks := stagedEntries(t, root)

			if refused := completeUploadSessionFileRaw(t, router, sessionID, "scan", chunkTestUser, chunkTestOrg); refused.Code != tc.wantStatus {
				t.Fatalf("completion = %d body=%s, want %d", refused.Code, refused.Body.String(), tc.wantStatus)
			}
			assertStagedEntries(t, root, "the completion was refused", chunks...)
			if stored := uploadRootFiles(t, root); len(stored) != 0 {
				t.Fatalf("stored files = %q, want none", stored)
			}
		})
	}
}

func TestKnownContentIsStoredAgainWhenItsFileIsDamaged(t *testing.T) {
	t.Parallel()
	payload := []byte("the same bytes once more")
	for damage, apply := range map[string]func(path string) error{
		"missing": os.Remove,
		"empty":   func(path string) error { return os.Truncate(path, 0) },
		"cut off": func(path string) error { return os.Truncate(path, int64(len(payload)-1)) },
		"changed": func(path string) error { return os.WriteFile(path, bytes.ToUpper(payload), 0o644) },
		"a link": func(path string) error {
			return errors.Join(os.Rename(path, path+".moved"), os.Symlink(path+".moved", path))
		},
	} {
		t.Run(damage, func(t *testing.T) {
			t.Parallel()
			router, root := chunkTestRouter(t, store.NewMemoryStore())
			_, first := uploadScan(t, router, "first", payload)
			if err := apply(filepath.Join(root, first.Resource.FileID+"__scan.tif")); err != nil {
				t.Fatal(err)
			}

			_, second := uploadScan(t, router, "second", payload)
			if second.Resource.FileID == first.Resource.FileID {
				t.Fatalf("the upload was taken for resource %s, whose file is %s", first.Resource.FileID, damage)
			}
			assertStoredBytes(t, filepath.Join(root, second.Resource.FileID+"__scan.tif"), payload)
			assertStagedEntries(t, root, "the second upload is completed")
			if _, third := uploadScan(t, router, "third", payload); third.Resource.FileID != second.Resource.FileID {
				t.Fatalf("third upload = resource %s, want the good one %s", third.Resource.FileID, second.Resource.FileID)
			}
		})
	}
}

// The browser gives the same file the same key, and a finished session answers for it.
func TestDamagedFileCanBeUploadedAgain(t *testing.T) {
	t.Parallel()
	payload := []byte("sent again because the stored file is broken")
	for damage, apply := range map[string]func(path string) error{
		"missing": os.Remove,
		"cut off": func(path string) error { return os.Truncate(path, 1) },
	} {
		t.Run(damage, func(t *testing.T) {
			t.Parallel()
			router, root := chunkTestRouter(t, store.NewMemoryStore())
			_, first := uploadScan(t, router, "the same file", payload)
			if err := apply(filepath.Join(root, first.Resource.FileID+"__scan.tif")); err != nil {
				t.Fatal(err)
			}

			_, second := uploadScan(t, router, "the same file", payload)
			assertStoredBytes(t, filepath.Join(root, second.Resource.FileID+"__scan.tif"), payload)
		})
	}
}

// The context of a request ends when its client leaves, and with it every call to the database.
func TestCompletionIsFinishedWhenTheClientLeaves(t *testing.T) {
	t.Parallel()
	for _, step := range []string{"chunks", "known content", "resource", "file", "session"} {
		t.Run("before "+step, func(t *testing.T) {
			t.Parallel()
			controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
			router, root := chunkTestRouter(t, controlStore)
			payload := []byte("sent by somebody who closes the window")
			sessionID := startChunkTestUpload(t, router, "upload", payload)
			sendInTwoChunks(t, router, sessionID, payload)

			ctx, leave := context.WithCancel(context.Background())
			defer leave()
			controlStore.onEvery(func(ctx context.Context, next string) error {
				if next == step {
					leave()
				}
				return ctx.Err()
			})
			complete := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions/"+sessionID+"/files/scan/complete", nil).WithContext(ctx)
			complete.Header.Set("X-Ultra-User-Id", chunkTestUser)
			complete.Header.Set("X-Ultra-Org-Id", chunkTestOrg)
			router.ServeHTTP(httptest.NewRecorder(), complete)

			file, err := controlStore.GetUploadSessionFile(context.Background(), sessionID, "scan")
			if err != nil || file.Status != "completed" {
				t.Fatalf("file record = %+v err=%v, want it completed", file, err)
			}
			assertStoredBytes(t, filepath.Join(root, file.ResourceID+"__scan.tif"), payload)
			assertStagedEntries(t, root, "nobody has waited for the answer")
			assertListedResources(t, restartedRouter(t, controlStore, root), "after the next start", file.ResourceID)
		})
	}
}

func TestFailedCatalogWriteLeavesNoSecondCopy(t *testing.T) {
	t.Parallel()
	for _, outcome := range []struct {
		name        string
		failLookups bool
	}{
		{name: "the entry was not written"},
		{name: "nobody can tell whether the entry was written", failLookups: true},
	} {
		t.Run(outcome.name, func(t *testing.T) {
			t.Parallel()
			controlStore := &unknownOutcomeUploadStore{MemoryStore: store.NewMemoryStore()}
			router, root := chunkTestRouter(t, controlStore)
			payload := []byte("bytes that must not be stored twice")
			sessionID := startChunkTestUpload(t, router, "upload", payload)
			sendInTwoChunks(t, router, sessionID, payload)

			controlStore.setFailures(true, outcome.failLookups)
			failed := completeUploadSessionFileRaw(t, router, sessionID, "scan", chunkTestUser, chunkTestOrg)
			if failed.Code != http.StatusInternalServerError {
				t.Fatalf("first completion = %d body=%s, want 500", failed.Code, failed.Body.String())
			}
			assertKeptForLater(t, root, outcome.failLookups)

			controlStore.setFailures(false, false)
			resourceID := completeForChunkTest(t, router, sessionID, "scan").Resource.FileID
			if stored := uploadRootFiles(t, root); !slices.Equal(stored, []string{resourceID + "__scan.tif"}) {
				t.Fatalf("stored files = %q, want only resource %s", stored, resourceID)
			}
			if open, err := os.ReadDir(filepath.Join(root, resourceCatalogReconciliationDir)); len(open) != 0 {
				t.Fatalf("still to be settled after the retry: %v err=%v, want nothing", open, err)
			}
			assertListedResources(t, restartedRouter(t, controlStore, root), "after the next start", resourceID)
		})
	}
}

// Imported files and promoted artifacts are copied into the upload root as well.
func TestFailedCatalogWriteLeavesNoUnlistedCopy(t *testing.T) {
	t.Parallel()
	for _, source := range []struct {
		name    string
		request func(t *testing.T, deps *ServerDeps) *http.Request
	}{
		{"an import", importRequest},
		{"a promoted artifact", promotionRequest},
	} {
		for _, outcome := range []struct {
			name        string
			failLookups bool
		}{
			{name: "the entry was not written"},
			{name: "nobody can tell whether the entry was written", failLookups: true},
		} {
			t.Run(source.name+", "+outcome.name, func(t *testing.T) {
				t.Parallel()
				root := t.TempDir()
				controlStore := &unknownOutcomeUploadStore{MemoryStore: store.NewMemoryStore()}
				deps := ServerDeps{
					Version: "test-version", Runs: runcontrol.NewService(controlStore, eventbus.NewMemoryBus()),
					Store: controlStore, UploadRoot: root,
				}
				req := source.request(t, &deps)

				controlStore.setFailures(true, outcome.failLookups)
				rec := httptest.NewRecorder()
				NewRouter(deps).ServeHTTP(rec, req)
				if rec.Code != http.StatusInternalServerError {
					t.Fatalf("answer = %d body=%s, want 500", rec.Code, rec.Body.String())
				}
				assertKeptForLater(t, root, outcome.failLookups)
			})
		}
	}
}

// assertKeptForLater checks what a failed catalog write leaves: the stored file and a note for
// the background worker while the entry may exist, and nothing if it does not.
func assertKeptForLater(t *testing.T, root string, want bool) {
	t.Helper()
	_, err := os.Stat(filepath.Join(root, resourceCatalogReconciliationDir))
	noted := err == nil
	if stored := uploadRootFiles(t, root); (len(stored) != 0) != want || noted != want {
		t.Fatalf("stored after the failure: %q, noted for later: %t, want both to be %t", stored, noted, want)
	}
}

// importRequest asks for an image of a BisQue server that runs until the test ends.
func importRequest(t *testing.T, deps *ServerDeps) *http.Request {
	t.Helper()
	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/data_service/image/abc" {
			w.Header().Set("Content-Type", "application/xml")
			_, _ = w.Write([]byte(`<image uri="` + bisque.URL + `/data_service/image/abc" name="scan.tif" resource_uniq="abc" />`))
			return
		}
		_, _ = w.Write([]byte("bytes of an image"))
	}))
	t.Cleanup(bisque.Close)
	deps.Bisque = NewBisqueService(BisqueServiceConfig{
		RootURL: bisque.URL, DevUsername: "ada", DevPassword: "test", AllowedRoots: []string{bisque.URL},
		HTTPClient: bisque.Client(), UploadRoot: deps.UploadRoot, MaxImportSize: 1 << 20,
	})
	req := httptest.NewRequest(http.MethodPost, "/v2/uploads/from-bisque", strings.NewReader(`{"resources":["`+bisque.URL+`/data_service/image/abc"]}`))
	req.Header.Set("Content-Type", "application/json")
	return req
}

// promotionRequest asks to keep an artifact of a run as a resource.
func promotionRequest(t *testing.T, deps *ServerDeps) *http.Request {
	t.Helper()
	ctx := context.Background()
	deps.ArtifactRoot = t.TempDir()
	thread, err := deps.Runs.CreateThread(ctx, runcontrol.CreateThreadRequest{UserID: chunkTestUser, Title: "promotion"})
	if err != nil {
		t.Fatal(err)
	}
	run, err := deps.Runs.CreateRun(ctx, runcontrol.CreateRunRequest{ThreadID: thread.ThreadID, UserID: chunkTestUser, Goal: "promotion"})
	if err != nil {
		t.Fatal(err)
	}
	writeTestFile(t, deps.ArtifactRoot, run.RunID, "outputs", "table.csv")
	artifact, err := deps.Store.CreateArtifact(ctx, domain.CreateArtifactInput{
		RunID: run.RunID, ThreadID: thread.ThreadID, Kind: "table", Path: "outputs/table.csv", MimeType: "text/csv",
	})
	if err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, "/v2/artifacts/"+artifact.ArtifactID+"/promote-resource", nil)
	req.Header.Set("X-Ultra-User-Id", chunkTestUser)
	return req
}

// The second of two completions waits for the first one, and must not do its work again.
func TestCompletionThatWasOvertakenOnlyAnswers(t *testing.T) {
	t.Parallel()
	controlStore := &overtakenLookupStore{
		MemoryStore: store.NewMemoryStore(), hold: 1, held: make(chan struct{}), release: make(chan struct{}),
	}
	release := sync.OnceFunc(func() { close(controlStore.release) })
	defer release()
	router, _ := chunkTestRouter(t, controlStore)
	// An empty file has no chunks that the second one could miss.
	sessionID := startChunkTestUpload(t, router, "upload", nil)

	complete := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions/"+sessionID+"/files/scan/complete", nil)
	complete.Header.Set("X-Ultra-User-Id", chunkTestUser)
	complete.Header.Set("X-Ultra-Org-Id", chunkTestOrg)
	slow := serveInBackground(router, complete)
	receiveWithin(t, 10*time.Second, controlStore.held, "the slow completion")
	first := completeForChunkTest(t, router, sessionID, "scan")

	release()
	rec := receiveWithin(t, 10*time.Second, slow, "the slow completion")
	var second uploadSessionFileCompleteResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &second); err != nil || rec.Code != http.StatusOK || second.Resource.FileID != first.Resource.FileID {
		t.Fatalf("slow completion = %d body=%s err=%v, want the answer of the first one", rec.Code, rec.Body.String(), err)
	}
	if count := countUploadSessionEvents(t, router, sessionID, "upload_session.file_completed"); count != 1 {
		t.Fatalf("%d events tell that the file is completed, want one", count)
	}
}

// The locks of an upload hold in one process only, so another server can end an upload while
// this one is at work.
func TestTwoServersThatCompleteTheSameFileMakeOneResource(t *testing.T) {
	t.Parallel()
	for _, step := range []string{"chunks", "known content", "resource", "file"} {
		t.Run("the other is ready before "+step, func(t *testing.T) {
			t.Parallel()
			controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
			router, root := chunkTestRouter(t, controlStore)
			payload := []byte("completed by two servers")
			sessionID := startChunkTestUpload(t, router, "upload", payload)
			sendInTwoChunks(t, router, sessionID, payload)
			var resourceID string
			controlStore.onceBefore(step, func(context.Context) (err error) {
				resourceID, err = completeOnAnotherServer(controlStore.MemoryStore, root, sessionID, payload)
				return err
			})

			if completed := completeForChunkTest(t, router, sessionID, "scan"); completed.Resource.FileID != resourceID {
				t.Fatalf("completion = %+v, want the resource %s of the other server", completed.Resource, resourceID)
			}
			if stored := uploadRootFiles(t, root); !slices.Equal(stored, []string{resourceID + "__scan.tif"}) {
				t.Fatalf("stored files = %q, want only the one of resource %s", stored, resourceID)
			}
			assertStagedEntries(t, root, "both servers are ready")
			assertListedResources(t, router, "both servers are ready", resourceID)
		})
	}
}

// completeOnAnotherServer completes the file "scan" as a server does that does not know of
// this one.
func completeOnAnotherServer(mem *store.MemoryStore, root string, sessionID string, payload []byte) (string, error) {
	ctx := context.Background()
	resourceID, _, err := ServerDeps{Store: mem}.uploadResourceID(ctx, root, sessionID, "scan", requestPrincipal{UserID: chunkTestUser, OrgID: chunkTestOrg})
	if err != nil {
		return "", err
	}
	file, err := mem.GetUploadSessionFile(ctx, sessionID, "scan")
	if err != nil {
		return "", err
	}
	name := resourceID + "__scan.tif"
	storeErr := os.WriteFile(filepath.Join(root, name), payload, 0o644)
	_, resourceErr := mem.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID: resourceID, OriginalName: "scan.tif", SizeBytes: int64(len(payload)), Status: "active",
		StoragePath: name, OwnerUserID: chunkTestUser, OwnerOrgID: chunkTestOrg,
	})
	file.Status, file.ResourceID = "completed", resourceID
	_, fileErr := mem.UpsertUploadSessionFile(ctx, uploadSessionFileInput(file))
	return resourceID, errors.Join(storeErr, resourceErr, fileErr, os.RemoveAll(uploadSessionStagingRoot(root, sessionID)))
}

func TestFirstChunkCannotTakeBackAFileThatAnotherServerHasCompleted(t *testing.T) {
	t.Parallel()
	controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
	router, root := chunkTestRouter(t, controlStore)
	payload := []byte("one chunk, sent twice")
	sessionID := startChunkTestUpload(t, router, "upload", payload)
	var resourceID string
	controlStore.onceBefore("uploading", func(context.Context) (err error) {
		resourceID, err = completeOnAnotherServer(controlStore.MemoryStore, root, sessionID, payload)
		return err
	})

	late := httptest.NewRecorder()
	router.ServeHTTP(late, chunkRequest(sessionID, "scan", 0, 0, payload))
	if late.Code != http.StatusConflict {
		t.Fatalf("late chunk = %d body=%s, want 409", late.Code, late.Body.String())
	}
	assertStillCompleted(t, controlStore.MemoryStore, sessionID, resourceID)
	if again := completeForChunkTest(t, router, sessionID, "scan"); again.Resource.FileID != resourceID {
		t.Fatalf("completion after the late chunk = %+v, want resource %s", again.Resource, resourceID)
	}
}

func TestCanceledFolderUploadLeavesNoMembers(t *testing.T) {
	t.Parallel()
	router, root := chunkTestRouter(t, store.NewMemoryStore())
	sessionID := startFolderUpload(t, router, "folder", map[string]string{"signals.zarr/a/0": "0123", "signals.zarr/a/1": "4567"})
	bundleID := completeForChunkTest(t, router, sessionID, "signals.zarr_a_0").Resource.FileID
	neighbour := writeTestFile(t, root, bundlesDirName, "file_neighbour", "other.zarr", "0")

	postToUploadSession(t, router, sessionID, "cancel", http.StatusOK)
	if _, err := os.Stat(filepath.Join(root, bundlesDirName, bundleID)); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("members of the canceled upload: err=%v, want them gone", err)
	}
	if _, err := os.Stat(neighbour); err != nil {
		t.Fatalf("a member of another bundle is gone: %v", err)
	}
	assertNothingStagedSoon(t, root)
	if again := completeUploadSessionFileRaw(t, router, sessionID, "signals.zarr_a_0", chunkTestUser, chunkTestOrg); again.Code != http.StatusNotFound {
		t.Fatalf("repeated completion after the cancel = %d body=%s, want 404", again.Code, again.Body.String())
	}
}

func TestCancelIsFinishedWhenTheClientLeaves(t *testing.T) {
	t.Parallel()
	controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
	router, root := chunkTestRouter(t, controlStore)
	sessionID := startFolderUpload(t, router, "folder", map[string]string{"signals.zarr/a/0": "0123", "notes.txt": "not completed yet"})
	completeForChunkTest(t, router, sessionID, "signals.zarr_a_0")

	ctx, leave := context.WithCancel(context.Background())
	defer leave()
	controlStore.onEvery(func(ctx context.Context, _ string) error {
		leave()
		return ctx.Err()
	})
	router.ServeHTTP(httptest.NewRecorder(), uploadSessionRequest(sessionID, "cancel").WithContext(ctx))

	if left, err := os.ReadDir(filepath.Join(root, bundlesDirName)); err != nil || len(left) != 0 {
		t.Fatalf("bundles after the cancel: %v err=%v, want none", left, err)
	}
	assertNothingStagedSoon(t, root)
}

func TestCanceledUploadKeepsABundleThatTheCatalogKnows(t *testing.T) {
	t.Parallel()
	for _, state := range []string{"active", "deleted"} {
		t.Run(state, func(t *testing.T) {
			t.Parallel()
			router, root := chunkTestRouter(t, store.NewMemoryStore())
			sessionID := startFolderUpload(t, router, "folder", map[string]string{"signals.zarr/a/0": "0123", "notes.txt": "not sent yet"})
			completeForChunkTest(t, router, sessionID, "signals.zarr_a_0")
			bundleID := finalizeForTest(t, router, sessionID).FileID
			if state == "deleted" {
				deleteResourceForTest(t, router, bundleID)
			}

			postToUploadSession(t, router, sessionID, "cancel", http.StatusOK)
			assertStoredBytes(t, filepath.Join(root, bundlesDirName, bundleID, "signals.zarr", "a", "0"), []byte("0123"))
		})
	}
}

func TestMemberThatIsOvertakenByTheCancelIsRefused(t *testing.T) {
	t.Parallel()
	// An empty file needs no chunks, so it can be joined although the cancel has removed them.
	folder := map[string]string{"signals.zarr/a/0": "0123", "signals.zarr/empty": ""}
	for member := range folder {
		t.Run(member, func(t *testing.T) {
			t.Parallel()
			controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
			router, root := chunkTestRouter(t, controlStore)
			sessionID := startFolderUpload(t, router, "folder", folder)
			controlStore.onceBefore("chunks", func(context.Context) error {
				postToUploadSession(t, router, sessionID, "cancel", http.StatusOK)
				return nil
			})

			late := completeUploadSessionFileRaw(t, router, sessionID, memberToken(member), chunkTestUser, chunkTestOrg)
			if late.Code != http.StatusConflict {
				t.Fatalf("member after the cancel = %d body=%s, want 409", late.Code, late.Body.String())
			}
			if _, err := os.Stat(filepath.Join(root, bundlesDirName)); !errors.Is(err, fs.ErrNotExist) {
				t.Fatalf("bundles after the cancel: err=%v, want none", err)
			}
		})
	}
}

// The page sends a chunk again after a failure of the server, but not after a refusal.
func TestAChunkThatIsOvertakenByACancelIsRefused(t *testing.T) {
	t.Parallel()
	router, root := chunkTestRouter(t, store.NewMemoryStore())
	payload := []byte("a chunk on a slow line")
	sessionID := startChunkTestUpload(t, router, "upload", payload)
	req := chunkRequest(sessionID, "scan", 0, 0, payload)
	req.Body = io.NopCloser(io.MultiReader(readFunc(func([]byte) (int, error) {
		postToUploadSession(t, router, sessionID, "cancel", http.StatusOK)
		assertNothingStagedSoon(t, root)
		return 0, io.EOF
	}), req.Body))

	late := httptest.NewRecorder()
	router.ServeHTTP(late, req)
	assertRefusedAs(t, late, "upload session is canceled")
	assertStagedEntries(t, root, "the late chunk is refused")
}

func TestCanceledSessionStaysCanceledWhenAFileIsStillCompleted(t *testing.T) {
	t.Parallel()
	controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
	router, root := chunkTestRouter(t, controlStore)
	payload := []byte("stored while the upload is canceled")
	sessionID := startChunkTestUpload(t, router, "upload", payload)
	sendInTwoChunks(t, router, sessionID, payload)
	controlStore.onceBefore("resource", func(context.Context) error {
		postToUploadSession(t, router, sessionID, "cancel", http.StatusOK)
		return nil
	})

	if completed := completeForChunkTest(t, router, sessionID, "scan"); completed.Session.Status != "canceled" {
		t.Fatalf("session after the cancel = %s, want canceled", completed.Session.Status)
	}
	assertNothingStagedSoon(t, root)
}

// Two requests can reach the same upload at once, and the slower one has not seen how the other ended it.
func TestPauseResumeAndCancelLeaveAnEndThatTheyHaveNotSeen(t *testing.T) {
	t.Parallel()
	for _, test := range []struct{ action, writes, end string }{
		{action: "pause", writes: "paused", end: "completed"},
		{action: "resume", writes: "active", end: "canceled"},
		{action: "cancel", writes: "canceled", end: "completed"},
	} {
		t.Run(test.action, func(t *testing.T) {
			t.Parallel()
			controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
			router, _ := chunkTestRouter(t, controlStore)
			payload := []byte("ended while another request is at work")
			sessionID := startChunkTestUpload(t, router, "upload", payload)
			sendInTwoChunks(t, router, sessionID, payload)
			controlStore.onceBefore(test.writes, func(context.Context) error {
				if test.end == "canceled" {
					postToUploadSession(t, router, sessionID, "cancel", http.StatusOK)
				} else {
					completeForChunkTest(t, router, sessionID, "scan")
				}
				return nil
			})

			refused := postToUploadSession(t, router, sessionID, test.action, http.StatusConflict).Body.String()
			if want := `{"error":"upload session is ` + test.end + `"}`; strings.TrimSpace(refused) != want {
				t.Fatalf("%s = %s, want %s", test.action, refused, want)
			}
			session, err := controlStore.GetUploadSessionForUser(context.Background(), sessionID, chunkTestUser, chunkTestOrg)
			if err != nil || session.Status != test.end {
				t.Fatalf("session after the late %s = %s err=%v, want %s", test.action, session.Status, err, test.end)
			}
		})
	}
}

// PostgreSQL adds every file to the counters of its session. A pause that writes them as it has read them
// takes one away again, and the session never ends.
func TestAPauseBesideACompletionLosesNoBytes(t *testing.T) {
	t.Parallel()
	controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
	router, _ := chunkTestRouter(t, controlStore)
	sessionID := startFolderUpload(t, router, "folder", map[string]string{"run/a.csv": "0123", "run/b.csv": "4567"})
	controlStore.onceBefore("paused", func(context.Context) error {
		completeForChunkTest(t, router, sessionID, "run_a.csv")
		return nil
	})

	postToUploadSession(t, router, sessionID, "pause", http.StatusOK)
	session, err := controlStore.GetUploadSessionForUser(context.Background(), sessionID, chunkTestUser, chunkTestOrg)
	if err != nil || session.Status != "paused" || session.BytesCommitted != 4 || session.BytesReceived != 8 {
		t.Fatalf("session after the pause = %+v err=%v, want 8 bytes received and 4 of them committed", session, err)
	}
}

func TestCancelWaitsForAMemberThatIsBeingMoved(t *testing.T) {
	t.Parallel()
	// The third lookup is the last look at the upload before the member is moved.
	controlStore := &overtakenLookupStore{
		MemoryStore: store.NewMemoryStore(), hold: 3, held: make(chan struct{}), release: make(chan struct{}),
	}
	release := sync.OnceFunc(func() { close(controlStore.release) })
	defer release()
	router, root := chunkTestRouter(t, controlStore)
	sessionID := startFolderUpload(t, router, "folder", map[string]string{"signals.zarr/empty": "", "notes.txt": "not sent yet"})
	controlStore.calls.Store(0)

	completion := serveInBackground(router, uploadSessionRequest(sessionID, "files/signals.zarr_empty/complete"))
	receiveWithin(t, 10*time.Second, controlStore.held, "the completion")
	canceled := serveInBackground(router, uploadSessionRequest(sessionID, "cancel"))
	select {
	case rec := <-canceled:
		t.Fatalf("the cancel answered %d while a member was being moved", rec.Code)
	case <-time.After(200 * time.Millisecond):
	}

	release()
	receiveWithin(t, 10*time.Second, completion, "the completion")
	if rec := receiveWithin(t, 10*time.Second, canceled, "the cancel"); rec.Code != http.StatusOK {
		t.Fatalf("cancel = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	if left, err := os.ReadDir(filepath.Join(root, bundlesDirName)); err != nil || len(left) != 0 {
		t.Fatalf("bundles after the cancel: %v err=%v, want none", left, err)
	}
}

// startStore uploads all files of a small store, of which only the last step is missing then.
func startStore(t *testing.T, router http.Handler) (sessionID string, bundleID string) {
	t.Helper()
	sessionID = startFolderUpload(t, router, "folder", map[string]string{"signals.zarr/a/0": "0123"})
	return sessionID, completeForChunkTest(t, router, sessionID, "signals.zarr_a_0").Resource.FileID
}

func assertRefusedAs(t *testing.T, rec *httptest.ResponseRecorder, reason string) {
	t.Helper()
	if want := `{"error":"` + reason + `"}`; rec.Code != http.StatusConflict || strings.TrimSpace(rec.Body.String()) != want {
		t.Fatalf("answer = %d %s, want 409 %s", rec.Code, rec.Body.String(), want)
	}
}

func TestAStoreIsFinishedAlsoIfTheClientLeaves(t *testing.T) {
	t.Parallel()
	controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
	router, _ := chunkTestRouter(t, controlStore)
	sessionID, bundleID := startStore(t, router)
	ctx, leave := context.WithCancel(context.Background())
	defer leave()
	controlStore.onEvery(func(ctx context.Context, _ string) error {
		leave()
		return ctx.Err()
	})

	router.ServeHTTP(httptest.NewRecorder(), uploadSessionRequest(sessionID, "finalize-bundle").WithContext(ctx))
	controlStore.onEvery(nil)
	assertListedResources(t, router, "the client has left", bundleID)
}

func TestACancelIsRefusedOnceTheStoreBecomesAResource(t *testing.T) {
	t.Parallel()
	controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
	router, root := chunkTestRouter(t, controlStore)
	sessionID, bundleID := startStore(t, router)
	var canceled <-chan *httptest.ResponseRecorder
	controlStore.onceBefore("resource", func(context.Context) error {
		canceled = serveInBackground(router, uploadSessionRequest(sessionID, "cancel"))
		select {
		case rec := <-canceled:
			t.Errorf("the cancel answered %d while the resource was being made", rec.Code)
		case <-time.After(200 * time.Millisecond):
		}
		return nil
	})

	finalizeForTest(t, router, sessionID)
	assertRefusedAs(t, receiveWithin(t, 10*time.Second, canceled, "the cancel"), "upload session is completed")
	assertListedResources(t, router, "after the late cancel", bundleID)
	assertStoredBytes(t, filepath.Join(root, bundlesDirName, bundleID, "signals.zarr", "a", "0"), []byte("0123"))
}

// Nothing is asked again about a member that has arrived, so the last step is what comes next.
func TestTheLastStepEndsASessionThatTheLastFileCouldNotEnd(t *testing.T) {
	t.Parallel()
	controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
	router, _ := chunkTestRouter(t, controlStore)
	sessionID := startFolderUpload(t, router, "folder", map[string]string{"signals.zarr/a/0": "0123"})
	controlStore.failOnce("session")
	postToUploadSession(t, router, sessionID, "files/signals.zarr_a_0/complete", http.StatusInternalServerError)

	bundle := finalizeForTest(t, router, sessionID)
	assertRefusedAs(t, postToUploadSession(t, router, sessionID, "cancel", http.StatusConflict), "upload session is completed")
	assertListedResources(t, router, "after the cancel", bundle.FileID)
}

func TestACanceledStoreDoesNotBecomeAResource(t *testing.T) {
	t.Parallel()
	controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
	router, root := chunkTestRouter(t, controlStore)
	sessionID, _ := startStore(t, router)
	var canceled <-chan *httptest.ResponseRecorder
	// This lookup is made when the files have been looked through, and the resource comes next.
	controlStore.onceBefore("lookup", func(ctx context.Context) error {
		canceled = serveInBackground(router, uploadSessionRequest(sessionID, "cancel"))
		eventually(t, "the session is canceled", func() bool {
			session, err := controlStore.GetUploadSessionForUser(ctx, sessionID, chunkTestUser, chunkTestOrg)
			return err == nil && session.Status == "canceled"
		})
		return nil
	})

	late := postToUploadSession(t, router, sessionID, "finalize-bundle", http.StatusConflict)
	assertRefusedAs(t, late, "upload session is canceled")
	if rec := receiveWithin(t, 10*time.Second, canceled, "the cancel"); rec.Code != http.StatusOK {
		t.Fatalf("cancel = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	assertListedResources(t, router, "after the cancel")
	if left, err := os.ReadDir(filepath.Join(root, bundlesDirName)); err != nil || len(left) != 0 {
		t.Fatalf("bundles after the cancel: %v err=%v, want none", left, err)
	}
	again := postToUploadSession(t, router, sessionID, "finalize-bundle", http.StatusConflict)
	assertRefusedAs(t, again, "upload session is canceled")
}

// The mutexes of a server do not hold for another one that shares the upload root.
func TestACancelAndTheLastStepExcludeEachOtherAcrossServers(t *testing.T) {
	t.Parallel()
	for _, test := range []struct{ action, step string }{
		{action: "cancel", step: "canceled"},
		{action: "finalize-bundle", step: "resource"},
	} {
		t.Run(test.action, func(t *testing.T) {
			t.Parallel()
			controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
			router, root := chunkTestRouter(t, controlStore)
			sessionID, _ := startStore(t, router)
			controlStore.onceBefore(test.step, func(ctx context.Context) error {
				short, stop := context.WithTimeout(ctx, 50*time.Millisecond)
				defer stop()
				unlock, err := lockUploadOutcome(short, root, sessionID)
				if err == nil {
					unlock()
				}
				if !errors.Is(err, context.DeadlineExceeded) {
					t.Errorf("another server asks for the lock: err=%v, want it to wait", err)
				}
				return nil
			})

			postToUploadSession(t, router, sessionID, test.action, http.StatusOK)
			if left, err := os.ReadDir(filepath.Join(root, resourceLockDir)); err != nil || len(left) != 0 {
				t.Fatalf("locks after the answer: %v err=%v, want none", left, err)
			}
		})
	}
}

// On a full disk the lock can fail, and nothing helps there as a cancel does.
func TestAnUploadCanBeCanceledWithoutTheLock(t *testing.T) {
	t.Parallel()
	router, root := chunkTestRouter(t, store.NewMemoryStore())
	sessionID, _ := startStore(t, router)
	writeTestFile(t, root, resourceLockDir)

	postToUploadSession(t, router, sessionID, "finalize-bundle", http.StatusInternalServerError)
	postToUploadSession(t, router, sessionID, "cancel", http.StatusOK)
	assertListedResources(t, router, "after the cancel")
	assertNothingStagedSoon(t, root)
}

func TestTheAnswerAboutAStoreWithoutItsFilesNamesNoFolderOfTheServer(t *testing.T) {
	t.Parallel()
	router, root := chunkTestRouter(t, store.NewMemoryStore())
	sessionID, bundleID := startStore(t, router)
	if err := os.RemoveAll(filepath.Join(root, bundlesDirName, bundleID)); err != nil {
		t.Fatal(err)
	}

	refused := postToUploadSession(t, router, sessionID, "finalize-bundle", http.StatusConflict).Body.String()
	if strings.Contains(refused, bundleID) || !strings.Contains(refused, "signals.zarr") {
		t.Fatalf("answer = %s, want it to name the store and not where it lies", refused)
	}
}

func TestMembersThatACancelCannotDeleteAreLeftToTheSweep(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root can remove everything")
	}
	logs := captureLogs(t)
	mem := store.NewMemoryStore()
	router, root := chunkTestRouter(t, mem)
	sessionID := startFolderUpload(t, router, "folder", map[string]string{"signals.zarr/a/0": "0123", "notes.txt": "not sent yet"})
	bundleID := completeForChunkTest(t, router, sessionID, "signals.zarr_a_0").Resource.FileID
	if err := os.Chmod(filepath.Join(root, bundlesDirName, bundleID, "signals.zarr", "a"), 0o555); err != nil {
		t.Fatal(err)
	}
	readOnly := filepath.Join(uploadSessionStagingRoot(root, sessionID), "canceled-"+bundleID, "signals.zarr", "a")
	t.Cleanup(func() { _ = os.Chmod(readOnly, 0o755) })

	postToUploadSession(t, router, sessionID, "cancel", http.StatusOK)
	if left, err := os.ReadDir(filepath.Join(root, bundlesDirName)); err != nil || len(left) != 0 {
		t.Fatalf("bundles after the answer: %v err=%v, want none", left, err)
	}
	if again := completeUploadSessionFileRaw(t, router, sessionID, "signals.zarr_a_0", chunkTestUser, chunkTestOrg); again.Code != http.StatusNotFound {
		t.Fatalf("repeated completion after the cancel = %d body=%s, want 404", again.Code, again.Body.String())
	}
	eventually(t, "a warning names the session", func() bool {
		got := logs()
		return strings.Contains(got, "upload chunks were not removed") && strings.Contains(got, sessionID)
	})

	if err := os.Chmod(readOnly, 0o755); err != nil {
		t.Fatal(err)
	}
	sweeper := &uploadChunkSweeper{store: mem, root: root, batch: 10}
	if result, err := sweeper.sweep(context.Background()); err != nil || result.removed != 1 {
		t.Fatalf("sweep = %+v err=%v, want one folder removed", result, err)
	}
	assertStagedEntries(t, root, "the sweep has run")
}

func TestTheSweepFinishesACancelThatStoppedHalfway(t *testing.T) {
	t.Parallel()
	for name, folder := range map[string]map[string]string{
		"while files are still to come": {"signals.zarr/a/0": "0123", "notes.txt": "not sent yet"},
		// All chunks are gone by then, and the folder that they were in.
		"after the last file": {"signals.zarr/a/0": "0123"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
			router, root := chunkTestRouter(t, controlStore)
			sessionID := startFolderUpload(t, router, "folder", folder)
			completeForChunkTest(t, router, sessionID, "signals.zarr_a_0")
			var isCanceled atomic.Bool
			controlStore.onEvery(func(_ context.Context, step string) error {
				if isCanceled.Load() {
					return errors.New("the database is away")
				}
				isCanceled.Store(step == "canceled")
				return nil
			})
			postToUploadSession(t, router, sessionID, "cancel", http.StatusOK)

			sweeper := &uploadChunkSweeper{store: controlStore, root: root, batch: 10}
			if result, err := sweeper.sweep(context.Background()); err == nil || result.removed != 0 {
				t.Fatalf("sweep = %+v err=%v, want nothing removed and the error", result, err)
			}
			controlStore.onEvery(nil)
			if result, err := sweeper.sweep(context.Background()); err != nil || result.removed != 1 {
				t.Fatalf("sweep = %+v err=%v, want one folder removed", result, err)
			}
			if left, err := os.ReadDir(filepath.Join(root, bundlesDirName)); err != nil || len(left) != 0 {
				t.Fatalf("bundles after the sweep: %v err=%v, want none", left, err)
			}
			assertStagedEntries(t, root, "the sweep has run")
		})
	}
}

func TestInterruptedFolderUploadGoesOn(t *testing.T) {
	t.Parallel()
	router, _ := chunkTestRouter(t, store.NewMemoryStore())
	sessionID := startFolderUpload(t, router, "folder", map[string]string{"signals.zarr/a/0": "0123", "signals.zarr/a/1": "4567"})
	first := completeForChunkTest(t, router, sessionID, "signals.zarr_a_0")

	again := completeForChunkTest(t, router, sessionID, "signals.zarr_a_0")
	if again.Resource != first.Resource || again.File.Status != "completed" {
		t.Fatalf("repeated completion = %+v, want the first answer %+v", again.Resource, first.Resource)
	}
	completeForChunkTest(t, router, sessionID, "signals.zarr_a_1")
	bundle := finalizeForTest(t, router, sessionID)
	if bundle.FileID != first.Resource.FileID {
		t.Fatalf("finalized bundle = %s, want %s", bundle.FileID, first.Resource.FileID)
	}
	if known := completeForChunkTest(t, router, sessionID, "signals.zarr_a_0"); known.Resource.SHA256 != bundle.SHA256 {
		t.Fatalf("completion after the finalization = %+v, want the bundle %+v", known.Resource, bundle)
	}
	deleteResourceForTest(t, router, bundle.FileID)
	if deleted := completeUploadSessionFileRaw(t, router, sessionID, "signals.zarr_a_0", chunkTestUser, chunkTestOrg); deleted.Code != http.StatusNotFound {
		t.Fatalf("completion after the bundle was deleted = %d body=%s, want 404", deleted.Code, deleted.Body.String())
	}
}

func TestSessionEndsWithItsLastFileAlsoIfThatIsEmpty(t *testing.T) {
	t.Parallel()
	router, root := chunkTestRouter(t, store.NewMemoryStore())
	sessionID := startFolderUpload(t, router, "folder", map[string]string{"signals.zarr/a/0": "0123", "signals.zarr/empty": ""})

	if first := completeForChunkTest(t, router, sessionID, "signals.zarr_a_0"); first.Session.Status != "active" {
		t.Fatalf("session before the last file = %s, want active", first.Session.Status)
	}
	if last := completeForChunkTest(t, router, sessionID, "signals.zarr_empty"); last.Session.Status != "completed" {
		t.Fatalf("session after the last file = %s, want completed", last.Session.Status)
	}
	assertStagedEntries(t, root, "the session is completed")
	finalizeForTest(t, router, sessionID)
}

// The same folder is sent once more when the browser was closed between the last file and the
// finalization.
func TestFinishedFolderUploadIsSentAgainOnlyIfItIsDamaged(t *testing.T) {
	t.Parallel()
	folder := map[string]string{"signals.zarr/a/0": "0123", "signals.zarr/a/1": "4567"}
	for _, state := range []struct {
		name               string
		finalized, damaged bool
	}{
		{name: "not finalized"},
		{name: "not finalized, a member is damaged", damaged: true},
		{name: "finalized", finalized: true},
		{name: "finalized, a member is damaged", finalized: true, damaged: true},
	} {
		t.Run(state.name, func(t *testing.T) {
			t.Parallel()
			router, root := chunkTestRouter(t, store.NewMemoryStore())
			sessionID := startFolderUpload(t, router, "folder", folder)
			bundleID := ""
			for path := range folder {
				bundleID = completeForChunkTest(t, router, sessionID, memberToken(path)).Resource.FileID
			}
			if state.finalized {
				finalizeForTest(t, router, sessionID)
			}
			if state.damaged {
				if err := os.Truncate(filepath.Join(root, bundlesDirName, bundleID, "signals.zarr", "a", "1"), 1); err != nil {
					t.Fatal(err)
				}
				again := createUploadSessionForTest(t, router, folderUploadBody(t, "folder", folder), chunkTestUser, chunkTestOrg, http.StatusCreated)
				if again.Session.SessionID == sessionID {
					t.Fatal("the damaged upload was taken up again, want a new session")
				}
				return
			}

			again := createUploadSessionForTest(t, router, folderUploadBody(t, "folder", folder), chunkTestUser, chunkTestOrg, http.StatusOK)
			if again.Session.SessionID != sessionID {
				t.Fatalf("session = %s, want the finished one %s", again.Session.SessionID, sessionID)
			}
			if bundle := finalizeForTest(t, router, sessionID); bundle.FileID != bundleID {
				t.Fatalf("finalized bundle = %s, want %s", bundle.FileID, bundleID)
			}
		})
	}
}
