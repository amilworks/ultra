package httpapi

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log"
	"log/slog"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strconv"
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

const chunkTestUser, chunkTestOrg = "chunk-user", "chunk-org"

func chunkTestRouter(t *testing.T, controlStore runcontrol.Store) (http.Handler, string) {
	t.Helper()
	root := t.TempDir()
	return NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(controlStore, eventbus.NewMemoryBus()),
		Store:      controlStore,
		UploadRoot: root,
	}), root
}

func startChunkTestUpload(t *testing.T, router http.Handler, key string, payload []byte) string {
	t.Helper()
	body := uploadSessionCreateBody(key, "scan", "scan.tif", "image/tiff", payload, "")
	return createUploadSessionForTest(t, router, body, chunkTestUser, chunkTestOrg, http.StatusCreated).Session.SessionID
}

func chunkRequest(sessionID string, fileToken string, index int, offset int, payload []byte) *http.Request {
	digest := sha256.Sum256(payload)
	req := httptest.NewRequest(http.MethodPut,
		fmt.Sprintf("/v2/upload-sessions/%s/files/%s/chunks/%d", sessionID, fileToken, index), bytes.NewReader(payload))
	req.Header.Set("X-Ultra-User-Id", chunkTestUser)
	req.Header.Set("X-Ultra-Org-Id", chunkTestOrg)
	req.Header.Set("X-Upload-Offset", strconv.Itoa(offset))
	req.Header.Set("X-Upload-Chunk-Sha256", hex.EncodeToString(digest[:]))
	return req
}

// sendInTwoChunks uploads payload as the file "scan".
func sendInTwoChunks(t *testing.T, router http.Handler, sessionID string, payload []byte) {
	t.Helper()
	sendFileInTwoChunks(t, router, sessionID, "scan", payload)
}

func sendFileInTwoChunks(t *testing.T, router http.Handler, sessionID string, fileToken string, payload []byte) {
	t.Helper()
	half := len(payload) / 2
	for index, chunk := range [][]byte{payload[:half], payload[half:]} {
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, chunkRequest(sessionID, fileToken, index, index*half, chunk))
		if rec.Code != http.StatusOK {
			t.Fatalf("chunk %d status = %d body=%s, want 200", index, rec.Code, rec.Body.String())
		}
	}
}

func uploadSessionRequest(sessionID string, action string) *http.Request {
	req := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions/"+sessionID+"/"+action, nil)
	req.Header.Set("X-Ultra-User-Id", chunkTestUser)
	req.Header.Set("X-Ultra-Org-Id", chunkTestOrg)
	return req
}

func postToUploadSession(t *testing.T, router http.Handler, sessionID string, action string, wantStatus int) *httptest.ResponseRecorder {
	t.Helper()
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, uploadSessionRequest(sessionID, action))
	if rec.Code != wantStatus {
		t.Fatalf("%s status = %d body=%s, want %d", action, rec.Code, rec.Body.String(), wantStatus)
	}
	return rec
}

func completeForChunkTest(t *testing.T, router http.Handler, sessionID string, fileToken string) uploadSessionFileCompleteResponse {
	t.Helper()
	return completeUploadSessionFileForTest(t, router, sessionID, fileToken, chunkTestUser, chunkTestOrg, http.StatusOK)
}

// serveInBackground answers a request that is expected to be held up.
func serveInBackground(router http.Handler, req *http.Request) <-chan *httptest.ResponseRecorder {
	done := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		done <- rec
	}()
	return done
}

func receiveWithin[T any](t *testing.T, limit time.Duration, from <-chan T, what string) T {
	t.Helper()
	select {
	case value := <-from:
		return value
	case <-time.After(limit):
		t.Fatalf("%s took longer than %s", what, limit)
		panic("unreachable")
	}
}

// stagedEntries lists what lies below .upload_sessions. Folders end with a slash.
func stagedEntries(t *testing.T, root string) []string {
	t.Helper()
	entries := []string{}
	base := filepath.Join(root, uploadSessionsDir)
	err := filepath.WalkDir(base, func(path string, entry fs.DirEntry, err error) error {
		if err != nil || path == base {
			return err
		}
		name, err := filepath.Rel(base, path)
		if entry.IsDir() {
			name += "/"
		}
		entries = append(entries, name)
		return err
	})
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("list %s: %v", base, err)
	}
	return entries
}

func assertStagedEntries(t *testing.T, root string, when string, want ...string) {
	t.Helper()
	if got := stagedEntries(t, root); !slices.Equal(got, want) {
		t.Fatalf("%s: staged entries = %q, want %q", when, got, want)
	}
}

// eventually waits for what a request does behind its answer.
func eventually(t *testing.T, what string, isDone func() bool) {
	t.Helper()
	for end := time.Now().Add(10 * time.Second); !isDone(); time.Sleep(time.Millisecond) {
		if time.Now().After(end) {
			t.Fatalf("not within 10 s: %s", what)
		}
	}
}

func assertNothingStagedSoon(t *testing.T, root string) {
	t.Helper()
	eventually(t, "nothing is left of the canceled upload", func() bool { return len(stagedEntries(t, root)) == 0 })
}

func writeTestFile(t *testing.T, parts ...string) string {
	t.Helper()
	path := filepath.Join(parts...)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("bytes"), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

// captureLogs collects what is logged until the test ends. The logger is shared by the
// whole process, so a test that uses it must not run in parallel.
func captureLogs(t *testing.T) func() string {
	t.Helper()
	collected := &lockedBuffer{}
	logger, output, flags := slog.Default(), log.Writer(), log.Flags()
	slog.SetDefault(slog.New(slog.NewTextHandler(collected, nil)))
	t.Cleanup(func() {
		slog.SetDefault(logger)
		log.SetOutput(output)
		log.SetFlags(flags)
	})
	return collected.String
}

type lockedBuffer struct {
	mu     sync.Mutex
	buffer bytes.Buffer
}

func (b *lockedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buffer.Write(p)
}

func (b *lockedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buffer.String()
}

func TestCompletedUploadLeavesNoChunks(t *testing.T) {
	t.Parallel()
	router, root := chunkTestRouter(t, store.NewMemoryStore())
	payload := []byte("an image that arrives in two chunks")

	resourceID := ""
	for _, upload := range []string{"new content", "content that the catalog knows"} {
		sessionID := startChunkTestUpload(t, router, upload, payload)
		sendInTwoChunks(t, router, sessionID, payload)
		first := completeForChunkTest(t, router, sessionID, "scan")
		assertStagedEntries(t, root, upload)

		if resourceID == "" {
			resourceID = first.Resource.FileID
		}
		again := completeForChunkTest(t, router, sessionID, "scan")
		if first.Resource.FileID != resourceID || again.Resource.FileID != resourceID ||
			again.Resource.SHA256 != first.Resource.SHA256 || again.File.Status != "completed" {
			t.Fatalf("%s: first answer = %+v, second = %+v, want resource %s twice", upload, first.Resource, again.Resource, resourceID)
		}

		late := httptest.NewRecorder()
		router.ServeHTTP(late, chunkRequest(sessionID, "scan", 0, 0, payload[:len(payload)/2]))
		if late.Code != http.StatusConflict {
			t.Fatalf("%s: chunk after the completion = %d body=%s, want 409", upload, late.Code, late.Body.String())
		}
		assertStagedEntries(t, root, upload+", after a repeated chunk")
	}
	stored, err := os.ReadFile(filepath.Join(root, resourceID+"__scan.tif"))
	if err != nil || !bytes.Equal(stored, payload) {
		t.Fatalf("stored file = %q err=%v, want the uploaded bytes", stored, err)
	}
}

func TestCompletedFileRemovesNoChunksOfUnfinishedFiles(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	router, root := chunkTestRouter(t, mem)
	files, body, _ := largeFolderUploadFixture(t, 2, "two-files")
	sessionID := createUploadSessionForTest(t, router, string(body), chunkTestUser, chunkTestOrg, http.StatusCreated).Session.SessionID
	for _, file := range files {
		uploadChunkForTest(t, router, sessionID, file.token, 0, 0, file.payload, file.sha, chunkTestUser, chunkTestOrg)
	}
	finished, unfinished := files[0].token, files[1].token
	unfinishedChunks := []string{
		sessionID + "/",
		sessionID + "/" + unfinished + "/",
		sessionID + "/" + unfinished + "/chunk-00000000.part",
	}

	first := completeForChunkTest(t, router, sessionID, finished)
	assertStagedEntries(t, root, "one of two files is completed", unfinishedChunks...)

	postToUploadSession(t, router, sessionID, "pause", http.StatusOK)
	sweeper := &uploadChunkSweeper{store: mem, root: root, batch: 10}
	if _, err := sweeper.sweep(context.Background()); err != nil {
		t.Fatalf("sweep: %v", err)
	}
	again := completeForChunkTest(t, router, sessionID, finished)
	if again.Resource.FileID != first.Resource.FileID {
		t.Fatalf("repeated completion = %s, want %s", again.Resource.FileID, first.Resource.FileID)
	}
	assertStagedEntries(t, root, "the session is paused", unfinishedChunks...)

	postToUploadSession(t, router, sessionID, "resume", http.StatusOK)
	if last := completeForChunkTest(t, router, sessionID, unfinished); last.Session.Status != "completed" {
		t.Fatalf("session after the last file = %s, want completed", last.Session.Status)
	}
	assertStagedEntries(t, root, "the session is completed")
}

func TestBundleIsFinalizedWithoutTheChunksOfItsMembers(t *testing.T) {
	t.Parallel()
	router, root := chunkTestRouter(t, store.NewMemoryStore())
	members := map[string][]byte{"attributes": []byte(`{"zarr_format":2}`), "values": []byte("01234567")}
	create := createUploadSessionRequest{IdempotencyKey: "bundle", Files: []createUploadSessionFileRequest{
		{FileToken: "attributes", OriginalName: ".zgroup", RelativePath: "signals.zarr/.zgroup", SizeBytes: int64(len(members["attributes"]))},
		{FileToken: "values", OriginalName: "0", RelativePath: "signals.zarr/a/0", SizeBytes: int64(len(members["values"]))},
	}}
	body, err := json.Marshal(create)
	if err != nil {
		t.Fatal(err)
	}
	sessionID := createUploadSessionForTest(t, router, string(body), chunkTestUser, chunkTestOrg, http.StatusCreated).Session.SessionID
	for _, member := range create.Files {
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, chunkRequest(sessionID, member.FileToken, 0, 0, members[member.FileToken]))
		if rec.Code != http.StatusOK {
			t.Fatalf("chunk of %s = %d body=%s, want 200", member.FileToken, rec.Code, rec.Body.String())
		}
		completeForChunkTest(t, router, sessionID, member.FileToken)
		for _, entry := range stagedEntries(t, root) {
			if entry != sessionID+"/" {
				t.Fatalf("after %s: %q is still staged", member.FileToken, entry)
			}
		}
	}
	assertStagedEntries(t, root, "all members are completed")

	var bundles [2]struct {
		Bundles []uploadedFileRecord `json:"bundles"`
	}
	for attempt := range bundles {
		rec := postToUploadSession(t, router, sessionID, "finalize-bundle", http.StatusOK)
		if err := json.Unmarshal(rec.Body.Bytes(), &bundles[attempt]); err != nil {
			t.Fatal(err)
		}
	}
	first, second := bundles[0].Bundles, bundles[1].Bundles
	if len(first) != 1 || len(second) != 1 || first[0].FileID != second[0].FileID || first[0].SHA256 != second[0].SHA256 {
		t.Fatalf("finalized twice: %+v and %+v, want the same bundle", first, second)
	}
	if again := completeForChunkTest(t, router, sessionID, "values"); again.Resource.FileID != first[0].FileID {
		t.Fatalf("repeated completion of a member = %s, want bundle %s", again.Resource.FileID, first[0].FileID)
	}
}

// The chunks of such a file would lie among the folders of the other files of its session,
// and completing it would remove all of them.
func TestUploadSessionRefusesAFileTokenThatNamesNoFolder(t *testing.T) {
	t.Parallel()
	router, _ := chunkTestRouter(t, store.NewMemoryStore())
	for _, token := range []string{"", " ", ".", ".."} {
		body := uploadSessionCreateBody("upload", token, "scan.tif", "image/tiff", []byte("bytes"), "")
		createUploadSessionForTest(t, router, body, chunkTestUser, chunkTestOrg, http.StatusBadRequest)
	}
}

// stepStore can do something ahead of the steps of an upload. A step that gets an error from
// it is not done.
type stepStore struct {
	*store.MemoryStore
	mu   sync.Mutex
	hook func(ctx context.Context, step string) error
}

func (s *stepStore) before(ctx context.Context, step string) error {
	s.mu.Lock()
	hook := s.hook
	s.mu.Unlock()
	if hook == nil {
		return nil
	}
	return hook(ctx, step)
}

func (s *stepStore) onEvery(hook func(ctx context.Context, step string) error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.hook = hook
}

// onceBefore does something ahead of the next time that a step comes.
func (s *stepStore) onceBefore(step string, do func(ctx context.Context) error) {
	var done atomic.Bool
	s.onEvery(func(ctx context.Context, name string) error {
		if name != step || !done.CompareAndSwap(false, true) {
			return nil
		}
		return do(ctx)
	})
}

func (s *stepStore) failOnce(step string) {
	s.onceBefore(step, func(context.Context) error { return errors.New("the database is away") })
}

func (s *stepStore) ListUploadChunks(ctx context.Context, sessionID string, fileToken string) ([]domain.UploadChunkRecord, error) {
	if err := s.before(ctx, "chunks"); err != nil {
		return nil, err
	}
	return s.MemoryStore.ListUploadChunks(ctx, sessionID, fileToken)
}

func (s *stepStore) FindActiveResourceByShaForUser(ctx context.Context, userID string, orgID string, sha string, size int64) (domain.ResourceRecord, error) {
	if err := s.before(ctx, "known content"); err != nil {
		return domain.ResourceRecord{}, err
	}
	return s.MemoryStore.FindActiveResourceByShaForUser(ctx, userID, orgID, sha, size)
}

func (s *stepStore) UpsertResource(ctx context.Context, input domain.UpsertResourceInput) (domain.ResourceRecord, error) {
	if err := s.before(ctx, "resource"); err != nil {
		return domain.ResourceRecord{}, err
	}
	return s.MemoryStore.UpsertResource(ctx, input)
}

func (s *stepStore) UpsertUploadSessionFile(ctx context.Context, input domain.UpsertUploadSessionFileInput) (domain.UploadSessionFileRecord, error) {
	step := "file"
	if input.Status != "completed" {
		step = input.Status
	}
	if err := s.before(ctx, step); err != nil {
		return domain.UploadSessionFileRecord{}, err
	}
	return s.MemoryStore.UpsertUploadSessionFile(ctx, input)
}

func (s *stepStore) UpdateUploadSession(ctx context.Context, input domain.UpdateUploadSessionInput) (domain.UploadSessionRecord, error) {
	step := "session"
	if input.Status != "completed" {
		step = input.Status
	}
	if err := s.before(ctx, step); err != nil {
		return domain.UploadSessionRecord{}, err
	}
	return s.MemoryStore.UpdateUploadSession(ctx, input)
}

func (s *stepStore) GetResourceForUser(ctx context.Context, resourceID string, userID string, orgID string) (domain.ResourceRecord, error) {
	if err := s.before(ctx, "lookup"); err != nil {
		return domain.ResourceRecord{}, err
	}
	return s.MemoryStore.GetResourceForUser(ctx, resourceID, userID, orgID)
}

func (s *stepStore) GetResourceLifecycleStatus(ctx context.Context, resourceID string) (string, bool, error) {
	if err := s.before(ctx, "status"); err != nil {
		return "", false, err
	}
	return s.MemoryStore.GetResourceLifecycleStatus(ctx, resourceID)
}

func TestFailedCompletionKeepsTheChunksForTheNextTry(t *testing.T) {
	t.Parallel()
	payload := []byte("bytes that must survive a failure")
	const member = "signals.zarr/a/0"
	for _, upload := range []struct {
		name, token string
		steps       []string
		start       func(t *testing.T, router http.Handler) string
	}{
		{"a new file", "scan", []string{"resource", "file", "session"}, func(t *testing.T, router http.Handler) string {
			return startChunkTestUpload(t, router, "upload", payload)
		}},
		{"content that the catalog knows", "scan", []string{"file", "session"}, func(t *testing.T, router http.Handler) string {
			uploadScan(t, router, "earlier upload", payload)
			return startChunkTestUpload(t, router, "upload", payload)
		}},
		{"a member of a bundle", memberToken(member), []string{"file", "session"}, func(t *testing.T, router http.Handler) string {
			return createFolderUpload(t, router, "upload", map[string]string{member: string(payload)})
		}},
	} {
		for _, step := range upload.steps {
			t.Run(upload.name+", "+step+" not recorded", func(t *testing.T) {
				t.Parallel()
				controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
				router, root := chunkTestRouter(t, controlStore)
				sessionID := upload.start(t, router)
				sendFileInTwoChunks(t, router, sessionID, upload.token, payload)
				chunks := stagedEntries(t, root)

				controlStore.failOnce(step)
				failed := completeUploadSessionFileRaw(t, router, sessionID, upload.token, chunkTestUser, chunkTestOrg)
				if failed.Code != http.StatusInternalServerError {
					t.Fatalf("first completion = %d body=%s, want 500", failed.Code, failed.Body.String())
				}
				assertStagedEntries(t, root, "the completion failed", chunks...)

				completed := completeForChunkTest(t, router, sessionID, upload.token)
				if completed.Session.Status != "completed" {
					t.Fatalf("session after the second try = %s, want completed", completed.Session.Status)
				}
				assertStagedEntries(t, root, "the second try has worked")
				completeForChunkTest(t, router, sessionID, upload.token)
				stored := filepath.Join(root, completed.Resource.FileID+"__scan.tif")
				if upload.token != "scan" {
					stored = filepath.Join(root, bundlesDirName, completed.Resource.FileID, member)
				}
				assertStoredBytes(t, stored, payload)
				if ended := countUploadSessionEvents(t, router, sessionID, "upload_session.completed"); ended != 1 {
					t.Fatalf("%d events tell the end of the session, want one", ended)
				}
			})
		}
	}
}

// overtakenLookupStore holds back one answer about a file until release is closed.
type overtakenLookupStore struct {
	*store.MemoryStore
	calls         atomic.Int32
	hold          int32 // which one
	held, release chan struct{}
}

func (s *overtakenLookupStore) GetUploadSessionFile(ctx context.Context, sessionID string, fileToken string) (domain.UploadSessionFileRecord, error) {
	file, err := s.MemoryStore.GetUploadSessionFile(ctx, sessionID, fileToken)
	if s.calls.Add(1) == s.hold {
		close(s.held)
		<-s.release
	}
	return file, err
}

func TestChunkThatIsOvertakenByTheCompletionIsRefused(t *testing.T) {
	t.Parallel()
	for _, folder := range []string{"gone", "with another chunk"} {
		t.Run("folder "+folder, func(t *testing.T) {
			t.Parallel()
			controlStore := &overtakenLookupStore{
				MemoryStore: store.NewMemoryStore(), hold: 1, held: make(chan struct{}), release: make(chan struct{}),
			}
			release := sync.OnceFunc(func() { close(controlStore.release) })
			defer release()
			router, root := chunkTestRouter(t, controlStore)
			payload := []byte("sent twice")
			sessionID := startChunkTestUpload(t, router, "upload", payload)

			// The first request has read that the file is not completed, and then falls behind.
			slow := serveInBackground(router, chunkRequest(sessionID, "scan", 0, 0, payload))
			receiveWithin(t, 10*time.Second, controlStore.held, "the slow chunk")
			repeated := httptest.NewRecorder()
			router.ServeHTTP(repeated, chunkRequest(sessionID, "scan", 0, 0, payload))
			if repeated.Code != http.StatusOK {
				t.Fatalf("repeated chunk = %d body=%s, want 200", repeated.Code, repeated.Body.String())
			}
			completed := completeForChunkTest(t, router, sessionID, "scan")
			assertStagedEntries(t, root, "the file is completed")
			// The slow request takes nothing with it that is not its own.
			left := []string{sessionID + "/"}
			if folder != "gone" {
				writeTestFile(t, root, uploadSessionsDir, sessionID, "scan", "chunk-00000001.part")
				left = stagedEntries(t, root)
			}

			release()
			if rec := receiveWithin(t, 10*time.Second, slow, "the slow chunk"); rec.Code != http.StatusConflict {
				t.Fatalf("slow chunk = %d body=%s, want 409", rec.Code, rec.Body.String())
			}
			assertStillCompleted(t, controlStore.MemoryStore, sessionID, completed.Resource.FileID)
			assertStagedEntries(t, root, "the slow chunk is refused", left...)
			sweeper := &uploadChunkSweeper{store: controlStore, root: root, batch: 10}
			if _, err := sweeper.sweep(context.Background()); err != nil {
				t.Fatalf("sweep: %v", err)
			}
			assertStagedEntries(t, root, "the sweep has run")
		})
	}
}

func assertStillCompleted(t *testing.T, mem *store.MemoryStore, sessionID string, resourceID string) {
	t.Helper()
	file, err := mem.GetUploadSessionFile(context.Background(), sessionID, "scan")
	if err != nil || file.Status != "completed" || file.ResourceID != resourceID {
		t.Fatalf("file record = %+v err=%v, want completed with resource %s", file, err, resourceID)
	}
}

// failingLookupStore fails the second lookup of a file.
type failingLookupStore struct {
	*store.MemoryStore
	calls atomic.Int32
}

func (s *failingLookupStore) GetUploadSessionFile(ctx context.Context, sessionID string, fileToken string) (domain.UploadSessionFileRecord, error) {
	if s.calls.Add(1) == 2 {
		return domain.UploadSessionFileRecord{}, errors.New("the database is away")
	}
	return s.MemoryStore.GetUploadSessionFile(ctx, sessionID, fileToken)
}

func TestChunkThatCannotBeRecordedLeavesNoBytes(t *testing.T) {
	t.Parallel()
	router, root := chunkTestRouter(t, &failingLookupStore{MemoryStore: store.NewMemoryStore()})
	payload := []byte("sent again after a failure")
	sessionID := startChunkTestUpload(t, router, "upload", payload)
	folder := []string{sessionID + "/", sessionID + "/scan/"}

	for _, attempt := range []struct {
		wantStatus int
		wantStaged []string
	}{
		{http.StatusInternalServerError, folder},
		{http.StatusOK, append(folder, sessionID+"/scan/chunk-00000000.part")},
	} {
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, chunkRequest(sessionID, "scan", 0, 0, payload))
		if rec.Code != attempt.wantStatus {
			t.Fatalf("chunk = %d body=%s, want %d", rec.Code, rec.Body.String(), attempt.wantStatus)
		}
		assertStagedEntries(t, root, fmt.Sprintf("the chunk answered %d", rec.Code), attempt.wantStaged...)
	}
}

// heldChunkStore holds back the record of the first chunk until release is closed.
type heldChunkStore struct {
	*store.MemoryStore
	calls         atomic.Int32
	held, release chan struct{}
}

func (s *heldChunkStore) UpsertUploadChunk(ctx context.Context, input domain.UpsertUploadChunkInput) (domain.UploadChunkRecord, error) {
	if s.calls.Add(1) == 1 {
		close(s.held)
		<-s.release
	}
	return s.MemoryStore.UpsertUploadChunk(ctx, input)
}

func TestCompletionWaitsForAChunkThatIsBeingRecorded(t *testing.T) {
	t.Parallel()
	controlStore := &heldChunkStore{
		MemoryStore: store.NewMemoryStore(), held: make(chan struct{}), release: make(chan struct{}),
	}
	release := sync.OnceFunc(func() { close(controlStore.release) })
	defer release()
	router, root := chunkTestRouter(t, controlStore)
	payload := []byte("sent twice")
	sessionID := startChunkTestUpload(t, router, "upload", payload)

	slow := serveInBackground(router, chunkRequest(sessionID, "scan", 0, 0, payload))
	receiveWithin(t, 10*time.Second, controlStore.held, "the slow chunk")
	// Another chunk of the same file does not wait for the slow one.
	repeated := serveInBackground(router, chunkRequest(sessionID, "scan", 0, 0, payload))
	if rec := receiveWithin(t, 10*time.Second, repeated, "the repeated chunk"); rec.Code != http.StatusOK {
		t.Fatalf("repeated chunk = %d body=%s, want 200", rec.Code, rec.Body.String())
	}

	complete := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions/"+sessionID+"/files/scan/complete", nil)
	complete.Header.Set("X-Ultra-User-Id", chunkTestUser)
	complete.Header.Set("X-Ultra-Org-Id", chunkTestOrg)
	completion := serveInBackground(router, complete)
	select {
	case rec := <-completion:
		t.Fatalf("the completion answered %d while a chunk was being recorded", rec.Code)
	case <-time.After(200 * time.Millisecond):
	}

	release()
	if rec := receiveWithin(t, 10*time.Second, slow, "the slow chunk"); rec.Code != http.StatusOK {
		t.Fatalf("slow chunk = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	rec := receiveWithin(t, 10*time.Second, completion, "the completion")
	var completed uploadSessionFileCompleteResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &completed); err != nil || rec.Code != http.StatusOK {
		t.Fatalf("completion = %d body=%s err=%v, want 200", rec.Code, rec.Body.String(), err)
	}
	assertStillCompleted(t, controlStore.MemoryStore, sessionID, completed.Resource.FileID)
	assertStagedEntries(t, root, "the file is completed")
}

func TestChunksThatCannotBeRemovedAreLoggedAndSweptLater(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root can remove everything")
	}
	for _, action := range []string{"files/scan/complete", "cancel"} {
		t.Run(filepath.Base(action), func(t *testing.T) {
			logs := captureLogs(t)
			mem := store.NewMemoryStore()
			router, root := chunkTestRouter(t, mem)
			payload := []byte("beside a folder that is read-only")
			sessionID := startChunkTestUpload(t, router, "upload", payload)
			sendInTwoChunks(t, router, sessionID, payload)
			folder := filepath.Dir(writeTestFile(t, uploadSessionFileStagingDir(root, sessionID, "scan"), "read-only", "file"))
			if err := os.Chmod(folder, 0o555); err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = os.Chmod(folder, 0o755) })

			postToUploadSession(t, router, sessionID, action, http.StatusOK)
			eventually(t, "a warning names the session", func() bool {
				got := logs()
				return strings.Contains(got, "upload chunks were not removed") && strings.Contains(got, sessionID)
			})

			if err := os.Chmod(folder, 0o755); err != nil {
				t.Fatal(err)
			}
			sweeper := &uploadChunkSweeper{store: mem, root: root, batch: 10}
			if result, err := sweeper.sweep(context.Background()); err != nil || result.removed != 1 {
				t.Fatalf("sweep = %+v err=%v, want one folder removed", result, err)
			}
			assertStagedEntries(t, root, "the sweep has run")
		})
	}
}

// sessionStatuses answers the sweep in place of a store. It knows how sessions stand and
// nothing of their files.
type sessionStatuses func([]string) (map[string]string, error)

func (f sessionStatuses) UploadSessionsByID(_ context.Context, sessionIDs []string) (map[string]domain.UploadSessionRecord, error) {
	statuses, err := f(sessionIDs)
	sessions := make(map[string]domain.UploadSessionRecord, len(statuses))
	for sessionID, status := range statuses {
		sessions[sessionID] = domain.UploadSessionRecord{SessionID: sessionID, Status: status}
	}
	return sessions, err
}

func (sessionStatuses) ListUploadSessionFiles(context.Context, string) ([]domain.UploadSessionFileRecord, error) {
	return nil, nil
}

func (sessionStatuses) GetResourceForUser(context.Context, string, string, string) (domain.ResourceRecord, error) {
	return domain.ResourceRecord{}, store.ErrNotFound
}

func (sessionStatuses) GetResourceLifecycleStatus(context.Context, string) (string, bool, error) {
	return "", false, nil
}

func everySessionCompleted(sessionIDs []string) (map[string]string, error) {
	statuses := make(map[string]string, len(sessionIDs))
	for _, sessionID := range sessionIDs {
		statuses[sessionID] = "completed"
	}
	return statuses, nil
}

func TestUploadChunkSweepRemovesOnlyEndedSessions(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	root := t.TempDir()
	for _, status := range []string{"active", "canceled", "completed", "failed", "paused"} {
		if _, err := mem.CreateUploadSession(ctx, domain.CreateUploadSessionInput{
			SessionID: status, OwnerUserID: "owner of " + status, Status: status,
		}); err != nil {
			t.Fatal(err)
		}
		writeTestFile(t, root, uploadSessionsDir, status, "scan", "chunk-00000000.part")
	}
	writeTestFile(t, root, uploadSessionsDir, "unknown", "scan", "chunk-00000000.part")
	resource := writeTestFile(t, root, "completed", "scan.tif")

	sweeper := &uploadChunkSweeper{store: mem, root: root, batch: 10}
	result, err := sweeper.sweep(ctx)
	if err != nil || result.removed != 2 || !slices.Equal(result.unknown, []string{"unknown"}) {
		t.Fatalf("sweep = %+v err=%v, want two folders removed and one unknown", result, err)
	}
	want := []string{}
	for _, status := range []string{"active", "failed", "paused", "unknown"} {
		want = append(want, status+"/", status+"/scan/", status+"/scan/chunk-00000000.part")
	}
	assertStagedEntries(t, root, "the sweep has run", want...)
	if _, err := os.Stat(resource); err != nil {
		t.Fatalf("a file beside %s is gone: %v", uploadSessionsDir, err)
	}
}

// The disk can hold a completed upload whose finished file was lost, for example with the power.
// Its chunks can be all that is left of it.
func TestChunksOfADamagedFileStay(t *testing.T) {
	t.Parallel()
	payload := []byte("all bytes of the file")
	scan := func(t *testing.T, router http.Handler, name string) (string, string) {
		body := uploadSessionCreateBody(name, "scan", name, "image/tiff", payload, "")
		sessionID := createUploadSessionForTest(t, router, body, chunkTestUser, chunkTestOrg, http.StatusCreated).Session.SessionID
		sendInTwoChunks(t, router, sessionID, payload)
		return sessionID, completeForChunkTest(t, router, sessionID, "scan").Resource.FileID
	}
	member := func(t *testing.T, router http.Handler) (string, string) {
		sessionID := startFolderUpload(t, router, "folder", map[string]string{"signals.zarr/0": string(payload)})
		return sessionID, completeForChunkTest(t, router, sessionID, "signals.zarr_0").Resource.FileID
	}
	for _, upload := range []struct {
		name, token string
		// answer is what a repeated completion gets. A resource of the catalog answers also
		// when its file is damaged.
		answer int
		finish func(t *testing.T, router http.Handler) (sessionID string, path string)
	}{
		{"a file", "scan", http.StatusOK, func(t *testing.T, router http.Handler) (string, string) {
			sessionID, resourceID := scan(t, router, "scan.tif")
			return sessionID, resourceID + "__scan.tif"
		}},
		{"content that was known under another name", "scan", http.StatusOK, func(t *testing.T, router http.Handler) (string, string) {
			_, resourceID := scan(t, router, "first.tif")
			sessionID, _ := scan(t, router, "second.tif")
			return sessionID, resourceID + "__first.tif"
		}},
		{"a member", "signals.zarr_0", http.StatusNotFound, func(t *testing.T, router http.Handler) (string, string) {
			sessionID, bundleID := member(t, router)
			return sessionID, filepath.Join(bundlesDirName, bundleID, "signals.zarr", "0")
		}},
		{"a member of a finalized bundle", "signals.zarr_0", http.StatusOK, func(t *testing.T, router http.Handler) (string, string) {
			sessionID, bundleID := member(t, router)
			finalizeForTest(t, router, sessionID)
			return sessionID, filepath.Join(bundlesDirName, bundleID, "signals.zarr", "0")
		}},
	} {
		for damage, apply := range map[string]func(path string) error{
			"missing": os.Remove,
			"cut off": func(path string) error { return os.Truncate(path, int64(len(payload)-1)) },
		} {
			t.Run(upload.name+" is "+damage, func(t *testing.T) {
				t.Parallel()
				mem := store.NewMemoryStore()
				router, root := chunkTestRouter(t, mem)
				sessionID, path := upload.finish(t, router)
				assertStagedEntries(t, root, "the file is completed")
				path = filepath.Join(root, path)
				leaveChunk := func() []string {
					writeTestFile(t, root, uploadSessionsDir, sessionID, upload.token, "chunk-00000000.part")
					return stagedEntries(t, root)
				}
				chunks := leaveChunk()
				if err := apply(path); err != nil {
					t.Fatal(err)
				}

				sweeper := &uploadChunkSweeper{store: mem, root: root, batch: 10}
				for _, wantReported := range [][]string{{sessionID + "/" + upload.token}, nil} {
					result, err := sweeper.sweep(context.Background())
					if err != nil || result.removed != 0 || !slices.Equal(result.damaged, wantReported) {
						t.Fatalf("sweep = %+v err=%v, want nothing removed and %q reported", result, err, wantReported)
					}
				}
				if again := completeUploadSessionFileRaw(t, router, sessionID, upload.token, chunkTestUser, chunkTestOrg); again.Code != upload.answer {
					t.Fatalf("repeated completion = %d body=%s, want %d", again.Code, again.Body.String(), upload.answer)
				}
				assertStagedEntries(t, root, "the finished file is "+damage, chunks...)

				if err := os.WriteFile(path, payload, 0o644); err != nil {
					t.Fatal(err)
				}
				completeForChunkTest(t, router, sessionID, upload.token)
				assertStagedEntries(t, root, "the finished file is back, and completed again")
				leaveChunk()
				if result, err := sweeper.sweep(context.Background()); err != nil || result.removed != 1 {
					t.Fatalf("sweep = %+v err=%v, want one folder removed", result, err)
				}
				assertStagedEntries(t, root, "the finished file is back, and the sweep has run")
			})
		}
	}
}

func TestDamagedFileKeepsNoChunksOfOtherFiles(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	router, root := chunkTestRouter(t, mem)
	folder := map[string]string{"signals.zarr/0": "0123", "signals.zarr/1": "4567"}
	sessionID := startFolderUpload(t, router, "folder", folder)
	bundleID := ""
	for path := range folder {
		bundleID = completeForChunkTest(t, router, sessionID, memberToken(path)).Resource.FileID
		writeTestFile(t, root, uploadSessionsDir, sessionID, memberToken(path), "chunk-00000000.part")
	}
	if err := os.Remove(filepath.Join(root, bundlesDirName, bundleID, "signals.zarr", "1")); err != nil {
		t.Fatal(err)
	}
	damaged := []string{sessionID + "/", sessionID + "/signals.zarr_1/", sessionID + "/signals.zarr_1/chunk-00000000.part"}

	completeForChunkTest(t, router, sessionID, "signals.zarr_0")
	assertStagedEntries(t, root, "the whole file was completed again", damaged...)
	writeTestFile(t, root, uploadSessionsDir, sessionID, "signals.zarr_0", "chunk-00000000.part")
	sweeper := &uploadChunkSweeper{store: mem, root: root, batch: 10}
	if result, err := sweeper.sweep(context.Background()); err != nil || result.removed != 0 || len(result.damaged) != 1 {
		t.Fatalf("sweep = %+v err=%v, want one damaged file", result, err)
	}
	assertStagedEntries(t, root, "the sweep has run", damaged...)
}

func TestChunksStayWhileTheCatalogCannotTellWhereTheFileIs(t *testing.T) {
	logs := captureLogs(t)
	controlStore := &stepStore{MemoryStore: store.NewMemoryStore()}
	router, root := chunkTestRouter(t, controlStore)
	payload := []byte("content that was known under another name")
	first := createUploadSessionForTest(t, router, uploadSessionCreateBody("first", "scan", "first.tif", "image/tiff", payload, ""),
		chunkTestUser, chunkTestOrg, http.StatusCreated).Session.SessionID
	sendInTwoChunks(t, router, first, payload)
	completeForChunkTest(t, router, first, "scan")
	sessionID := startChunkTestUpload(t, router, "second", payload)
	sendInTwoChunks(t, router, sessionID, payload)
	chunks := stagedEntries(t, root)

	controlStore.onEvery(func(_ context.Context, step string) error {
		if step == "lookup" {
			return errors.New("the database is away")
		}
		return nil
	})
	completeForChunkTest(t, router, sessionID, "scan")
	if got := logs(); !strings.Contains(got, "upload chunks were not removed") || !strings.Contains(got, sessionID) {
		t.Fatalf("log = %q, want a warning that names the session", got)
	}
	sweeper := &uploadChunkSweeper{store: controlStore, root: root, batch: 10}
	if result, err := sweeper.sweep(context.Background()); err == nil || result.removed != 0 {
		t.Fatalf("sweep = %+v err=%v, want nothing removed and the error", result, err)
	}
	assertStagedEntries(t, root, "the catalog cannot answer", chunks...)

	controlStore.onEvery(nil)
	if result, err := sweeper.sweep(context.Background()); err != nil || result.removed != 1 {
		t.Fatalf("sweep = %+v err=%v, want one folder removed", result, err)
	}
}

func TestChunksOfARemovedResourceGo(t *testing.T) {
	t.Parallel()
	for _, state := range []string{"deleted", "purged"} {
		t.Run(state, func(t *testing.T) {
			t.Parallel()
			ctx := context.Background()
			mem := store.NewMemoryStore()
			router, root := chunkTestRouter(t, mem)
			sessionID, completed := uploadScan(t, router, "upload", []byte("nobody wants this any more"))
			writeTestFile(t, root, uploadSessionsDir, sessionID, "scan", "chunk-00000000.part")
			deleteResourceForTest(t, router, completed.Resource.FileID)
			if state == "deleted" {
				if err := os.Remove(filepath.Join(root, completed.Resource.FileID+"__scan.tif")); err != nil {
					t.Fatal(err)
				}
			} else {
				// This removes the file and leaves a tombstone. The entry of a purged resource is gone.
				if err := rollbackUncatalogedUpload(ctx, root, completed.Resource); err != nil {
					t.Fatal(err)
				}
				mem = store.NewMemoryStore()
				if _, err := mem.CreateUploadSession(ctx, domain.CreateUploadSessionInput{
					SessionID: sessionID, OwnerUserID: chunkTestUser, OwnerOrgID: chunkTestOrg, Status: "completed",
				}); err != nil {
					t.Fatal(err)
				}
				if _, err := mem.UpsertUploadSessionFile(ctx, uploadSessionFileInput(completed.File)); err != nil {
					t.Fatal(err)
				}
			}

			sweeper := &uploadChunkSweeper{store: mem, root: root, batch: 10}
			if result, err := sweeper.sweep(ctx); err != nil || result.removed != 1 || result.damaged != nil {
				t.Fatalf("sweep = %+v err=%v, want one folder removed", result, err)
			}
			assertStagedEntries(t, root, "the sweep has run")
		})
	}
}

// Finalizing a bundle writes a manifest over the uploaded one, with other bytes.
func TestManifestThatTheServerHasReplacedIsNotDamaged(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	router, root := chunkTestRouter(t, mem)
	manifest := "signals.zarr/" + treeManifestPath
	folder := map[string]string{"signals.zarr/0": "0123", manifest: "{}"}
	sessionID := startFolderUpload(t, router, "folder", folder)
	for path := range folder {
		completeForChunkTest(t, router, sessionID, memberToken(path))
	}
	finalizeForTest(t, router, sessionID)

	writeTestFile(t, root, uploadSessionsDir, sessionID, memberToken(manifest), "chunk-00000000.part")
	sweeper := &uploadChunkSweeper{store: mem, root: root, batch: 10}
	if result, err := sweeper.sweep(context.Background()); err != nil || result.removed != 1 {
		t.Fatalf("sweep = %+v err=%v, want one folder removed", result, err)
	}
}

// The store can hold sessions that ended when all bytes were in, with an empty file still to come.
func TestUploadChunkSweepOfACompletedSessionWithUnfinishedFiles(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	root := t.TempDir()
	for sessionID, size := range map[string]int64{"empty_file": 0, "file_with_bytes": 5} {
		if _, err := mem.CreateUploadSession(ctx, domain.CreateUploadSessionInput{SessionID: sessionID, OwnerUserID: "u", Status: "completed"}); err != nil {
			t.Fatal(err)
		}
		if _, err := mem.UpsertUploadSessionFile(ctx, domain.UpsertUploadSessionFileInput{
			SessionID: sessionID, FileToken: "scan", OriginalName: "scan.tif", SizeBytes: size, Status: "pending",
		}); err != nil {
			t.Fatal(err)
		}
		writeTestFile(t, root, uploadSessionsDir, sessionID, "scan", "chunk-00000000.part")
	}

	sweeper := &uploadChunkSweeper{store: mem, root: root, batch: 10}
	if result, err := sweeper.sweep(ctx); err != nil || result.removed != 1 || !slices.Equal(result.damaged, []string{"file_with_bytes/scan"}) {
		t.Fatalf("sweep = %+v err=%v, want only the folder of the empty file removed", result, err)
	}
	assertStagedEntries(t, root, "the sweep has run",
		"file_with_bytes/", "file_with_bytes/scan/", "file_with_bytes/scan/chunk-00000000.part")
}

func TestUploadChunkSweepTouchesNothingThatIsNotAFolderOfASession(t *testing.T) {
	t.Parallel()
	root, outside := t.TempDir(), t.TempDir()
	staged := filepath.Join(root, uploadSessionsDir)
	kept := []string{writeTestFile(t, outside, "folder", "original.tif"), writeTestFile(t, staged, "a_file")}
	for _, name := range []string{"a name with spaces", "..dots", "broken\xffname"} {
		path := filepath.Join(staged, name, "chunk-00000000.part")
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			continue // some file systems refuse such a name
		}
		kept = append(kept, writeTestFile(t, path))
	}
	writeTestFile(t, staged, "session", "scan", "chunk-00000000.part")
	for _, link := range []string{"link_to_a_folder", "session/link_in_a_session"} {
		if err := os.Symlink(filepath.Join(outside, "folder"), filepath.Join(staged, link)); err != nil {
			t.Fatal(err)
		}
	}
	kept = append(kept, filepath.Join(staged, "link_to_a_folder"))

	// Even a store that calls everything completed gets nothing else removed.
	sweeper := &uploadChunkSweeper{store: sessionStatuses(everySessionCompleted), root: root, batch: 10}
	result, err := sweeper.sweep(context.Background())
	if err != nil || result.removed != 1 {
		t.Fatalf("sweep = %+v err=%v, want only the session removed", result, err)
	}
	if _, err := os.Lstat(filepath.Join(staged, "session")); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("folder of the session: err=%v, want it gone", err)
	}
	for _, path := range kept {
		if _, err := os.Lstat(path); err != nil {
			t.Errorf("%q is gone: %v", path, err)
		}
	}
}

func TestUploadChunkSweepDoesNotFollowALinkInPlaceOfItsFolder(t *testing.T) {
	t.Parallel()
	for _, target := range []string{"another folder of the upload root", "a folder elsewhere"} {
		t.Run(target, func(t *testing.T) {
			t.Parallel()
			root := t.TempDir()
			linked := "bundles"
			original := writeTestFile(t, root, linked, "session", "original.tif")
			if target == "a folder elsewhere" {
				linked = t.TempDir()
				original = writeTestFile(t, linked, "session", "original.tif")
			}
			if err := os.Symlink(linked, filepath.Join(root, uploadSessionsDir)); err != nil {
				t.Fatal(err)
			}
			sweeper := &uploadChunkSweeper{store: sessionStatuses(everySessionCompleted), root: root, batch: 10}
			result, err := sweeper.sweep(context.Background())
			if err != nil || result.removed != 0 || !slices.Equal(result.unknown, []string{uploadSessionsDir}) {
				t.Fatalf("sweep = %+v err=%v, want the link reported and nothing removed", result, err)
			}
			if _, err := os.Stat(original); err != nil {
				t.Fatalf("a file behind the link is gone: %v", err)
			}
		})
	}
}

func TestUploadChunkSweepNeedsNoUploads(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	missing := filepath.Join(root, "missing")
	for _, path := range []string{root, missing} {
		sweeper := &uploadChunkSweeper{store: sessionStatuses(everySessionCompleted), root: path, batch: 10}
		if result, err := sweeper.sweep(context.Background()); err != nil || result.removed != 0 || result.unknown != nil {
			t.Fatalf("sweep = %+v err=%v, want nothing to do", result, err)
		}
	}
	if entries, err := os.ReadDir(root); err != nil || len(entries) != 0 {
		t.Fatalf("the sweep made %v err=%v, want nothing", entries, err)
	}
}

// A request removes the folder of its session while the sweep asks for that session.
func TestUploadChunkSweepDoesNotMindAFolderThatGoesAway(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	folder := filepath.Dir(writeTestFile(t, root, uploadSessionsDir, "a", "chunk-00000000.part"))
	sweeper := &uploadChunkSweeper{root: root, batch: 10, store: sessionStatuses(func(sessionIDs []string) (map[string]string, error) {
		if err := os.RemoveAll(folder); err != nil {
			return nil, err
		}
		return everySessionCompleted(sessionIDs)
	})}
	if _, err := sweeper.sweep(context.Background()); err != nil {
		t.Fatalf("sweep: %v, want no error", err)
	}
}

func TestUploadChunkSweepKeepsWhatTheStoreDoesNotAnswerFor(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	for _, name := range []string{"a", "b", "c", "d", "e"} {
		writeTestFile(t, root, uploadSessionsDir, name, "chunk-00000000.part")
	}
	var asked []int
	sweeper := &uploadChunkSweeper{root: root, batch: 2, store: sessionStatuses(func(sessionIDs []string) (map[string]string, error) {
		asked = append(asked, len(sessionIDs))
		if len(asked) == 2 {
			return nil, errors.New("the database is away")
		}
		return everySessionCompleted(sessionIDs)
	})}

	if result, err := sweeper.sweep(context.Background()); err == nil || result.removed != 2 {
		t.Fatalf("sweep = %+v err=%v, want two folders removed and the error", result, err)
	}
	assertStagedEntries(t, root, "the store failed",
		"c/", "c/chunk-00000000.part", "d/", "d/chunk-00000000.part", "e/", "e/chunk-00000000.part")
	if result, err := sweeper.sweep(context.Background()); err != nil || result.removed != 3 {
		t.Fatalf("next sweep = %+v err=%v, want the other three removed", result, err)
	}
	assertStagedEntries(t, root, "the store is back")
	if want := []int{2, 2, 2, 1}; !slices.Equal(asked, want) {
		t.Fatalf("looked up %v sessions at a time, want %v", asked, want)
	}
}

func TestUploadChunkSweepGoesOnAfterAFolderThatCannotBeRemoved(t *testing.T) {
	t.Parallel()
	if os.Geteuid() == 0 {
		t.Skip("root can remove everything")
	}
	root := t.TempDir()
	for _, name := range []string{"a", "b", "c"} {
		writeTestFile(t, root, uploadSessionsDir, name, "chunk-00000000.part")
	}
	readOnly := filepath.Join(root, uploadSessionsDir, "a")
	if err := os.Chmod(readOnly, 0o555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(readOnly, 0o755) })

	sweeper := &uploadChunkSweeper{store: sessionStatuses(everySessionCompleted), root: root, batch: 10}
	result, err := sweeper.sweep(context.Background())
	if err == nil || result.removed != 2 {
		t.Fatalf("sweep = %+v err=%v, want two folders removed and the error", result, err)
	}
	assertStagedEntries(t, root, "one folder is read-only", "a/", "a/chunk-00000000.part")
}

// failingFilesStore cannot tell the files of one session.
type failingFilesStore struct {
	sessionStatuses
	fails string
}

func (s failingFilesStore) ListUploadSessionFiles(ctx context.Context, sessionID string) ([]domain.UploadSessionFileRecord, error) {
	if sessionID == s.fails {
		return nil, errors.New("a broken record")
	}
	return s.sessionStatuses.ListUploadSessionFiles(ctx, sessionID)
}

func TestUploadChunkSweepGoesOnAfterASessionThatCannotBeRead(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	for _, name := range []string{"a", "b", "c"} {
		writeTestFile(t, root, uploadSessionsDir, name, "chunk-00000000.part")
	}
	sweeper := &uploadChunkSweeper{store: failingFilesStore{everySessionCompleted, "a"}, root: root, batch: 10}
	if result, err := sweeper.sweep(context.Background()); err == nil || result.removed != 2 {
		t.Fatalf("sweep = %+v err=%v, want two folders removed and the error", result, err)
	}
	assertStagedEntries(t, root, "one session cannot be read", "a/", "a/chunk-00000000.part")
}

func TestUploadChunkSweepReportsAFolderAgainAfterItWasGone(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	sweeper := &uploadChunkSweeper{store: store.NewMemoryStore(), root: root, batch: 10}
	for _, pass := range []struct {
		folder bool
		want   []string
	}{{true, []string{"unknown"}}, {true, nil}, {false, nil}, {true, []string{"unknown"}}} {
		folder := filepath.Join(root, uploadSessionsDir, "unknown")
		if err := os.RemoveAll(folder); err != nil {
			t.Fatal(err)
		}
		if pass.folder {
			writeTestFile(t, folder, "chunk-00000000.part")
		}
		if result, err := sweeper.sweep(context.Background()); err != nil || !slices.Equal(result.unknown, pass.want) {
			t.Fatalf("sweep = %+v err=%v, want %q reported", result, err, pass.want)
		}
	}
}

func TestUploadChunkSweepStopsWithTheServer(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	writeTestFile(t, root, uploadSessionsDir, "a", "chunk-00000000.part")
	ctx, cancel := context.WithCancel(context.Background())
	sweeper := &uploadChunkSweeper{root: root, batch: 10, store: sessionStatuses(func(sessionIDs []string) (map[string]string, error) {
		cancel()
		return everySessionCompleted(sessionIDs)
	})}
	if result, err := sweeper.sweep(ctx); !errors.Is(err, context.Canceled) || result.removed != 0 {
		t.Fatalf("sweep = %+v err=%v, want nothing removed after the end", result, err)
	}
	assertStagedEntries(t, root, "the server has stopped", "a/", "a/chunk-00000000.part")
}

func TestUploadChunkGCRepeatsTheSweepAndReportsUnknownFoldersOnce(t *testing.T) {
	logs := captureLogs(t)
	root := t.TempDir()
	unknown := make([]string, loggedUploadNames+2)
	for index := range unknown {
		unknown[index] = writeTestFile(t, root, uploadSessionsDir, fmt.Sprintf("other_server_%02d", index), "chunk-00000000.part")
	}
	ending := writeTestFile(t, root, uploadSessionsDir, "session_that_ends_later", "chunk-00000000.part")
	var passes atomic.Int32
	statuses := sessionStatuses(func([]string) (map[string]string, error) {
		if passes.Add(1) < 3 {
			return map[string]string{"session_that_ends_later": "active"}, nil
		}
		return map[string]string{"session_that_ends_later": "completed"}, nil
	})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	stopped := make(chan struct{})
	go func() {
		defer close(stopped)
		RunUploadChunkGC(ctx, statuses, root, time.Millisecond, 100)
	}()
	for deadline := time.Now().Add(10 * time.Second); passes.Load() < 5; time.Sleep(time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatalf("%d sweeps in 10 seconds, want more", passes.Load())
		}
	}
	cancel()
	receiveWithin(t, 10*time.Second, stopped, "stopping the sweep")

	if _, err := os.Stat(ending); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("chunks of the session that ended: err=%v, want them gone", err)
	}
	for _, chunk := range unknown {
		if _, err := os.Stat(chunk); err != nil {
			t.Fatalf("a chunk of an unknown session is gone: %v", err)
		}
	}
	got := logs()
	if strings.Count(got, "left alone") != 1 || strings.Count(got, "other_server_") != loggedUploadNames ||
		!strings.Contains(got, fmt.Sprintf("entries=%d", len(unknown))) {
		t.Fatalf("log = %s\nwant one line with the number of unknown folders and the first %d names", got, loggedUploadNames)
	}
}

func TestUploadChunkGCLogsWhatItRemovedAndWhatFailed(t *testing.T) {
	logs := captureLogs(t)
	root := t.TempDir()
	writeTestFile(t, root, uploadSessionsDir, "active", "chunk-00000000.part")
	writeTestFile(t, root, uploadSessionsDir, "completed", "chunk-00000000.part")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	passes := 0
	statuses := sessionStatuses(func([]string) (map[string]string, error) {
		switch passes++; passes {
		case 1:
			return nil, errors.New("the database is away")
		case 2:
			return map[string]string{"active": "active", "completed": "completed"}, nil
		default:
			// The end of the server is no failure of the sweep.
			cancel()
			return nil, ctx.Err()
		}
	})
	RunUploadChunkGC(ctx, statuses, root, time.Millisecond, 100)

	got := logs()
	for line, want := range map[string]int{
		"upload chunk gc run failed": 1, "the database is away": 1, "removed_sessions=1": 1, "removed_sessions": 1,
	} {
		if count := strings.Count(got, line); count != want {
			t.Errorf("%q is logged %d times, want %d", line, count, want)
		}
	}
	if t.Failed() {
		t.Logf("log = %s", got)
	}
}

func TestUploadChunkGCNamesDamagedFilesOnce(t *testing.T) {
	logs := captureLogs(t)
	mem := store.NewMemoryStore()
	router, root := chunkTestRouter(t, mem)
	sessionID, completed := uploadScan(t, router, "upload", []byte("bytes that get lost"))
	writeTestFile(t, root, uploadSessionsDir, sessionID, "scan", "chunk-00000000.part")
	if err := os.Remove(filepath.Join(root, completed.Resource.FileID+"__scan.tif")); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	RunUploadChunkGC(ctx, endingStore{MemoryStore: mem, calls: new(atomic.Int32), passes: 3, end: cancel}, root, time.Millisecond, 100)
	if got := logs(); strings.Count(got, sessionID+"/scan") != 1 || !strings.Contains(got, "missing or have another size") {
		t.Fatalf("log = %s\nwant the damaged file named once", got)
	}
}

// endingStore ends the server when the sweep has asked for sessions a number of times.
type endingStore struct {
	*store.MemoryStore
	calls  *atomic.Int32
	passes int32
	end    func()
}

func (s endingStore) UploadSessionsByID(ctx context.Context, sessionIDs []string) (map[string]domain.UploadSessionRecord, error) {
	if s.calls.Add(1) > s.passes {
		s.end()
	}
	return s.MemoryStore.UploadSessionsByID(ctx, sessionIDs)
}

func TestDirectUploadLeavesNoTemporaryFiles(t *testing.T) {
	for _, tc := range []struct {
		name       string
		query      string
		breaksOff  bool
		wantStatus int
	}{
		{name: "accepted", wantStatus: http.StatusOK},
		{name: "refused although the form was read", query: "?broken=%zz", wantStatus: http.StatusBadRequest},
		{name: "refused because the form breaks off", breaksOff: true, wantStatus: http.StatusBadRequest},
	} {
		t.Run(tc.name, func(t *testing.T) {
			temporary := t.TempDir()
			t.Setenv("TMPDIR", temporary)
			router, _ := chunkTestRouter(t, store.NewMemoryStore())
			server := httptest.NewServer(router)
			defer server.Close()

			// One byte more than the form keeps in memory.
			reader, writer := io.Pipe()
			form := multipart.NewWriter(writer)
			go func() {
				part, err := form.CreateFormFile("files", "large.bin")
				if err == nil {
					_, err = part.Write(make([]byte, 64<<20+1))
				}
				if err == nil && !tc.breaksOff {
					err = form.Close()
				}
				_ = writer.CloseWithError(err)
			}()
			res, err := http.Post(server.URL+"/v2/uploads"+tc.query, form.FormDataContentType(), reader)
			if err != nil {
				t.Fatal(err)
			}
			body, _ := io.ReadAll(res.Body)
			_ = res.Body.Close()
			if res.StatusCode != tc.wantStatus || !json.Valid(body) {
				t.Fatalf("answer = %d %s, want %d and one JSON document", res.StatusCode, body, tc.wantStatus)
			}
			server.Close()
			left, err := os.ReadDir(temporary)
			if err != nil || len(left) != 0 {
				t.Fatalf("temporary files left behind: %v err=%v", left, err)
			}
		})
	}
}
