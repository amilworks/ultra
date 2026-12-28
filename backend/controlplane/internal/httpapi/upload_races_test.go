package httpapi

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// overtakenStore lets another request overtake one that is about to use the store. It does so once for each step.
type overtakenStore struct {
	*store.MemoryStore
	before map[string]func()
}

func (s *overtakenStore) step(name string) {
	overtake := s.before[name]
	delete(s.before, name)
	if overtake != nil {
		overtake()
	}
}

func (s *overtakenStore) UpsertUploadChunk(ctx context.Context, input domain.UpsertUploadChunkInput) (domain.UploadChunkRecord, error) {
	s.step("the chunk is recorded")
	return s.MemoryStore.UpsertUploadChunk(ctx, input)
}

func (s *overtakenStore) ListUploadChunks(ctx context.Context, sessionID string, fileToken string) ([]domain.UploadChunkRecord, error) {
	s.step("the chunks are put together")
	return s.MemoryStore.ListUploadChunks(ctx, sessionID, fileToken)
}

func (s *overtakenStore) GetUploadSessionTotals(ctx context.Context, sessionID string) (domain.UploadSessionTotals, error) {
	s.step("the upload ends")
	return s.MemoryStore.GetUploadSessionTotals(ctx, sessionID)
}

type overtakenUpload struct {
	t      *testing.T
	store  *overtakenStore
	router http.Handler
	root   string
	id     string
	files  map[string]uploadFileFixture
}

func newOvertakenUpload(t *testing.T, contents map[string]string) *overtakenUpload {
	t.Helper()
	upload := &overtakenUpload{t: t, root: t.TempDir(), store: &overtakenStore{MemoryStore: store.NewMemoryStore(), before: map[string]func(){}}}
	upload.router = NewRouter(ServerDeps{
		Runs: runcontrol.NewService(upload.store, eventbus.NewMemoryBus()), Store: upload.store, UploadRoot: upload.root,
	})
	var body string
	body, upload.files = folderUploadBody(t, "overtaken", "run", contents)
	upload.id = createUploadSessionForTest(t, upload.router, body, "ada", "lab", http.StatusCreated).Session.SessionID
	return upload
}

func (u *overtakenUpload) send(name string) *httptest.ResponseRecorder {
	file := u.files[name]
	request := httptest.NewRequest(http.MethodPut, "/v2/upload-sessions/"+u.id+"/files/"+file.token+"/chunks/0", strings.NewReader(string(file.payload)))
	for header, value := range map[string]string{
		"X-Ultra-User-Id": "ada", "X-Ultra-Org-Id": "lab", "X-Upload-Offset": "0", "X-Upload-Chunk-Sha256": file.sha,
	} {
		request.Header.Set(header, value)
	}
	answer := httptest.NewRecorder()
	u.router.ServeHTTP(answer, request)
	return answer
}

func (u *overtakenUpload) complete(name string) *httptest.ResponseRecorder {
	return completeUploadSessionFileRaw(u.t, u.router, u.id, u.files[name].token, "ada", "lab")
}

func (u *overtakenUpload) want(answer *httptest.ResponseRecorder, status int, text string) {
	u.t.Helper()
	if answer.Code != status || !strings.Contains(answer.Body.String(), text) {
		u.t.Fatalf("answer = %d %s, want %d with %q", answer.Code, answer.Body, status, text)
	}
}

// state returns the status of the upload and of one of its files, and how often the history says that the upload ended.
func (u *overtakenUpload) state(name string) (session string, file string, ended int) {
	u.t.Helper()
	current, sessionErr := u.store.GetUploadSessionForUser(context.Background(), u.id, "ada", "lab")
	record, fileErr := u.store.GetUploadSessionFile(context.Background(), u.id, u.files[name].token)
	events, eventErr := u.store.ListUploadSessionEvents(context.Background(), u.id, 100)
	if err := errors.Join(sessionErr, fileErr, eventErr); err != nil {
		u.t.Fatal(err)
	}
	for _, event := range events {
		if event.EventType == "upload_session.completed" {
			ended++
		}
	}
	return current.Status, record.Status, ended
}

func TestALateChunkDoesNotTakeBackACompletedFile(t *testing.T) {
	t.Parallel()
	upload := newOvertakenUpload(t, map[string]string{"data.csv": "1,2,3"})
	upload.store.before["the chunk is recorded"] = func() { // the browser sends the chunk again, and that is faster
		upload.want(upload.send("data.csv"), http.StatusOK, "")
		upload.want(upload.complete("data.csv"), http.StatusOK, "")
	}
	upload.want(upload.send("data.csv"), http.StatusConflict, "already completed")
	if session, file, _ := upload.state("data.csv"); session != "completed" || file != "completed" {
		t.Fatalf("upload = %s, file = %s, want both completed", session, file)
	}
}

func TestACompletionThatIsOvertaken(t *testing.T) {
	t.Parallel()
	t.Run("by a cancel", func(t *testing.T) {
		upload := newOvertakenUpload(t, map[string]string{"data.csv": "1,2,3"})
		upload.want(upload.send("data.csv"), http.StatusOK, "")
		upload.store.before["the chunks are put together"] = func() {
			upload.want(asAda(upload.router, http.MethodPost, "/v2/upload-sessions/"+upload.id+"/cancel", ""), http.StatusOK, `"canceled"`)
		}
		upload.want(upload.complete("data.csv"), http.StatusConflict, "upload session is canceled")
	})
	t.Run("by another server", func(t *testing.T) {
		upload := newOvertakenUpload(t, map[string]string{"data.csv": "1,2,3"})
		upload.want(upload.send("data.csv"), http.StatusOK, "")
		upload.store.before["the chunks are put together"] = func() {
			files := resources.New(upload.root, upload.store.MemoryStore, nil)
			resource, err := files.Ingest(context.Background(), resources.Upload{
				Owner: resources.Owner{UserID: "ada", OrgID: "lab"}, Name: "data.csv", Event: "resource.uploaded",
			}, strings.NewReader("1,2,3"))
			if err == nil {
				_, err = upload.store.UpsertUploadSessionFile(context.Background(), domain.UpsertUploadSessionFileInput{
					SessionID: upload.id, FileToken: upload.files["data.csv"].token, ResourceID: resource.ResourceID, SizeBytes: 5, Status: "completed",
				})
			}
			if err != nil {
				t.Fatal(err)
			}
			files.RemoveFilePieces(context.Background(), upload.id, upload.files["data.csv"].token)
		}
		upload.want(upload.complete("data.csv"), http.StatusOK, `"original_name":"data.csv"`)
		if stored := filesInFolder(t, upload.root); len(stored) != 1 {
			t.Fatalf("on disk: %v, want one file", stored)
		}
	})
}

func TestAnUploadEndsOnce(t *testing.T) {
	t.Parallel()
	for _, test := range []struct {
		name      string
		contents  map[string]string
		overtake  func(*overtakenUpload)
		want      string
		wantEnded int
	}{
		{"two files at the same moment", map[string]string{"data.csv": "1,2,3", "empty.txt": ""}, func(u *overtakenUpload) {
			u.want(u.complete("empty.txt"), http.StatusOK, "")
		}, "completed", 1},
		{"a cancel and the last file", map[string]string{"data.csv": "1,2,3"}, func(u *overtakenUpload) {
			u.want(asAda(u.router, http.MethodPost, "/v2/upload-sessions/"+u.id+"/cancel", ""), http.StatusOK, "")
		}, "canceled", 0},
	} {
		upload := newOvertakenUpload(t, test.contents)
		upload.want(upload.send("data.csv"), http.StatusOK, "")
		upload.store.before["the upload ends"] = func() { test.overtake(upload) }
		upload.want(upload.complete("data.csv"), http.StatusOK, "")
		if session, file, ended := upload.state("data.csv"); session != test.want || file != "completed" || ended != test.wantEnded {
			t.Fatalf("%s: upload = %s, file = %s, %d times ended, want %s and %d", test.name, session, file, ended, test.want, test.wantEnded)
		}
	}
}
