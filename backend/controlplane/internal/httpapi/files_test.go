package httpapi

import (
	"bytes"
	"encoding/json"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"net/textproto"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestAFileKeepsWhatItsSenderSays(t *testing.T) {
	t.Parallel()
	const bisque = "https://bisque.example.org"
	mem := store.NewMemoryStore()
	cipher, err := NewBisqueCredentialCipher(bytes.Repeat([]byte{8}, 32), "test")
	if err != nil {
		t.Fatal(err)
	}
	accounts := NewPersistentBisqueCredentialStore(mem, cipher, bisque)
	session, err := accounts.PutLinked(t.Context(), BisqueCredentialLinkInput{
		Credentials: BisqueCredentials{Username: "ada", Password: "test"}, UserID: "ada", OrgID: "lab", RootURL: bisque,
	})
	if err != nil {
		t.Fatal(err)
	}
	thread, err := mem.CreateThread(t.Context(), domain.CreateThreadInput{UserID: "ada", Title: "counts"})
	if err != nil {
		t.Fatal(err)
	}
	run, err := mem.CreateRun(t.Context(), domain.CreateRunInput{
		ThreadID: thread.ThreadID, UserID: "ada", Goal: "count",
		Metadata: testRunAuthorityMetadata("ada", "lab", bisque, session, domain.RemoteMutationIntentBisqueUpload),
	})
	if err != nil {
		t.Fatal(err)
	}
	lease := startTestWorkerRunLease(t, mem, run.RunID, "worker-a")
	router := NewRouter(ServerDeps{
		Store: mem, UploadRoot: t.TempDir(), WorkerToken: "worker-secret", BisqueCredentials: accounts,
		Bisque: NewBisqueService(BisqueServiceConfig{RootURL: bisque, AllowedRoots: []string{bisque}}),
	})

	for _, worker := range []bool{false, true} {
		var body bytes.Buffer
		form := multipart.NewWriter(&body)
		part, err := form.CreatePart(textproto.MIMEHeader{
			"Content-Disposition": {`form-data; name="files"; filename="cell counts"`}, "Content-Type": {"text/csv"},
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := part.Write([]byte("cell,count\n")); err != nil {
			t.Fatal(err)
		}
		if err := form.Close(); err != nil {
			t.Fatal(err)
		}
		request := httptest.NewRequest(http.MethodPost, "/v2/uploads", &body)
		request.Header.Set("Content-Type", form.FormDataContentType())
		if worker {
			setTestWorkerRunHeaders(request, run.RunID, "worker-a", lease.LeaseToken, session)
		} else {
			request.Header.Set("X-Ultra-User-Id", "ada")
			request.Header.Set("X-Ultra-Org-Id", "lab")
		}
		answer := httptest.NewRecorder()
		router.ServeHTTP(answer, request)
		var files uploadFilesResponse
		if err := json.Unmarshal(answer.Body.Bytes(), &files); err != nil || answer.Code != http.StatusOK || files.FileCount != 1 {
			t.Fatalf("upload = %d %s, %v", answer.Code, answer.Body.String(), err)
		}
		stored, err := mem.GetResourceForOwner(t.Context(), files.Uploaded[0].FileID, "ada", "lab")
		if err != nil {
			t.Fatal(err)
		}
		if stored.OriginalName != "cell_counts" || stored.ContentType != "text/csv" || stored.SourceType != "upload" {
			t.Fatalf("stored = %+v", stored)
		}
		if worker != workerRunAllowsBisqueResourceRecord(run, resourceRecordFromCatalogState(stored, true)) {
			t.Fatalf("sent by the worker: %v, metadata %v", worker, stored.Metadata)
		}
	}
}
