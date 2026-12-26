package httpapi

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"net/textproto"
	"path"
	"path/filepath"
	"strings"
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

func TestABisqueImportThatIsRefusedLeavesNothing(t *testing.T) {
	t.Parallel()
	const small, large = 100, 2000
	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		id := path.Base(r.URL.Path)
		size := map[string]int{"small": small, "large": large}[id]
		if strings.HasPrefix(r.URL.Path, "/blob_service/") {
			_, _ = w.Write(bytes.Repeat([]byte("x"), size))
			return
		}
		fmt.Fprintf(w, `<image uri="%s/data_service/%s" name="%s.txt" resource_uniq="%s"/>`, bisque.URL, id, id, id)
	}))
	defer bisque.Close()
	root, catalog := t.TempDir(), &refusingCatalog{MemoryStore: store.NewMemoryStore()}
	if _, err := catalog.CreateUser(t.Context(), domain.CreateUserInput{
		UserID: "ada", Email: "ada@example.org", Metadata: domain.JSONMap{"resource_quota_bytes": small + small/2},
	}); err != nil {
		t.Fatal(err)
	}
	router := NewRouter(ServerDeps{Store: catalog, UploadRoot: root, Bisque: NewBisqueService(BisqueServiceConfig{
		RootURL: bisque.URL, AllowedRoots: []string{bisque.URL}, HTTPClient: bisque.Client(), MaxImportSize: large / 2,
	})})

	kept := 0
	for _, test := range []struct {
		name, id string
		refusal  error
		status   int
		answer   string
	}{
		{"the catalog fails", "small", errors.New("the database is away"), http.StatusInternalServerError, "internal error"},
		{"longer than an import may be", "large", nil, http.StatusBadRequest, "BisQue response exceeded import size limit"},
		{"there is room", "small", nil, http.StatusOK, `"status":"imported"`},
		{"no room is left", "small", nil, http.StatusRequestEntityTooLarge, "resource_quota_exceeded"},
	} {
		catalog.err = test.refusal
		request := httptest.NewRequest(http.MethodPost, "/v2/uploads/from-bisque", strings.NewReader(`{"resources":["`+bisque.URL+"/data_service/"+test.id+`"]}`))
		request.Header.Set("X-Ultra-User-Id", "ada")
		request.Header.Set("X-Ultra-Org-Id", "lab")
		answer := httptest.NewRecorder()
		router.ServeHTTP(answer, request)
		if answer.Code != test.status || !strings.Contains(answer.Body.String(), test.answer) {
			t.Fatalf("%s: %d %s", test.name, answer.Code, answer.Body.String())
		}
		if test.status == http.StatusOK {
			kept++
		}
		if files := filesInFolder(t, root); len(files) != kept {
			t.Fatalf("%s: on disk %v, want %d", test.name, files, kept)
		}
		if staged := filesInFolder(t, filepath.Join(root, ".incoming")); len(staged) != 0 {
			t.Fatalf("%s: %v stays", test.name, staged)
		}
		page, err := catalog.ListResourcesForUser(t.Context(), domain.ResourceListInput{UserID: "ada", OrgID: "lab", Limit: 10})
		if err != nil || page.TotalCount != kept {
			t.Fatalf("%s: %d files in the catalog, %v, want %d", test.name, page.TotalCount, err, kept)
		}
	}
}
