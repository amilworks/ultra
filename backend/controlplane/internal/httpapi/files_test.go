package httpapi

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"net/textproto"
	"os"
	"path"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// asAda sends a request of the person that the tests here are about.
func asAda(router http.Handler, method, path, body string) *httptest.ResponseRecorder {
	request := httptest.NewRequest(method, path, strings.NewReader(body))
	request.Header.Set("X-Ultra-User-Id", "ada")
	request.Header.Set("X-Ultra-Org-Id", "lab")
	answer := httptest.NewRecorder()
	router.ServeHTTP(answer, request)
	return answer
}

func TestASearchHasAtMostEightConditionsOfAKind(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{Store: mem, UploadRoot: t.TempDir()})
	folder, err := mem.CreateResourceCollection(t.Context(), domain.CreateResourceCollectionInput{OwnerUserID: "ada", OwnerOrgID: "lab", Name: "Maps"})
	if err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{"/v2/resources", "/v2/resource-collections/" + folder.CollectionID + "/resources"} {
		for condition, refusal := range map[string]string{
			"&metadata_filter=age:gt:%d": "a search can have at most 8 metadata filters",
			"&descriptor=word-%d":        "a search can have at most 8 descriptors",
			"&descriptors=word-%d":       "a search can have at most 8 descriptors",
		} {
			query := path + "?limit=1"
			for number := range 8 {
				query += fmt.Sprintf(condition, number)
			}
			if answer := asAda(router, http.MethodGet, query, ""); answer.Code != http.StatusOK {
				t.Fatalf("%s = %d %s", query, answer.Code, answer.Body)
			}
			query += fmt.Sprintf(condition, 8)
			if answer := asAda(router, http.MethodGet, query, ""); answer.Code != http.StatusBadRequest || !strings.Contains(answer.Body.String(), refusal) {
				t.Fatalf("%s = %d %s, want 400 with %q", query, answer.Code, answer.Body, refusal)
			}
		}
	}
}

// softDelete puts a file into the trash.
func softDelete(t *testing.T, mem *store.MemoryStore, resourceID, userID, orgID string, at time.Time) {
	t.Helper()
	if _, err := mem.SoftDeleteResourceForUser(t.Context(), domain.ResourceLifecycleMutationInput{
		ResourceID: resourceID, OwnerUserID: userID, OwnerOrgID: orgID, TS: at,
	}); err != nil {
		t.Fatal(err)
	}
}

// putFile enters a file of ada in the catalog. There is nothing on the disk.
func putFile(t *testing.T, mem *store.MemoryStore, id string) {
	t.Helper()
	if _, err := mem.UpsertResource(t.Context(), domain.UpsertResourceInput{
		ResourceID: id, OriginalName: id + ".txt", SizeBytes: 1, SHA256: "sha-" + id, SourceType: "upload", ResourceKind: "file",
		OwnerUserID: "ada", OwnerOrgID: "lab", Status: domain.ResourceStatusActive,
	}); err != nil {
		t.Fatal(err)
	}
}

// catalogOf returns a store with the files of an upload folder. They belong to the user of a server without accounts.
func catalogOf(t *testing.T, root string) *store.MemoryStore {
	t.Helper()
	mem := store.NewMemoryStore()
	files, err := listUploadResourceEntriesWithDeps(ServerDeps{}, root)
	if err != nil {
		t.Fatal(err)
	}
	for _, file := range files {
		if _, err := mem.UpsertResource(t.Context(), domain.UpsertResourceInput{
			ResourceID: file.FileID, OriginalName: file.OriginalName, ContentType: file.ContentType, ResourceKind: file.ResourceKind,
			SizeBytes: file.SizeBytes, SHA256: file.SHA256, StoragePath: filepath.Base(file.Path), SourceType: "upload",
			OwnerUserID: "local-user", Status: domain.ResourceStatusActive,
		}); err != nil {
			t.Fatal(err)
		}
	}
	return mem
}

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

// A request never reads the upload folder. What the catalog lacks there is entered when an operator asks for it.
func TestOnlyTheScanEntersFilesOfTheUploadFolder(t *testing.T) {
	t.Parallel()
	deps := ServerDeps{Store: store.NewMemoryStore(), UploadRoot: t.TempDir()}
	router := NewRouter(deps)
	if err := errors.Join(
		os.WriteFile(filepath.Join(deps.UploadRoot, "old__cells.png"), testPNGBytes(t, 3, 2), 0o600),
		os.Mkdir(filepath.Join(deps.UploadRoot, ".meta"), 0o700),
		os.WriteFile(filepath.Join(deps.UploadRoot, ".meta", "old.json"), []byte(`{"principal":{"user_id":"ada","org_id":"lab"}}`), 0o600),
	); err != nil {
		t.Fatal(err)
	}
	list := func() resourcesResponse {
		t.Helper()
		answer := asAda(router, http.MethodGet, "/v2/resources", "")
		var listed resourcesResponse
		if err := json.Unmarshal(answer.Body.Bytes(), &listed); err != nil || answer.Code != http.StatusOK {
			t.Fatalf("list = %d %s", answer.Code, answer.Body)
		}
		return listed
	}
	if listed := list(); len(listed.Resources) != 0 {
		t.Fatalf("a request entered %+v", listed.Resources)
	}
	if answer := asAda(router, http.MethodGet, "/v2/resources/old/download", ""); answer.Code != http.StatusNotFound {
		t.Fatalf("download = %d, want 404", answer.Code)
	}
	files, err := NewResources(deps)
	if err != nil {
		t.Fatal(err)
	}
	if counts, err := files.Scan(t.Context()); err != nil || counts != (resources.ScanCounts{Entered: 1}) {
		t.Fatalf("scan = %+v, %v", counts, err)
	}
	listed := list()
	if len(listed.Resources) != 1 || listed.Resources[0].ResourceKind != "image" || listed.Resources[0].ContentType != "image/png" {
		t.Fatalf("after the scan: %+v, want the image", listed.Resources)
	}
	if answer := asAda(router, http.MethodGet, "/v2/resources/old/download", ""); answer.Code != http.StatusOK || answer.Body.Len() != len(testPNGBytes(t, 3, 2)) {
		t.Fatalf("download after the scan = %d", answer.Code)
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
		answer := asAda(router, http.MethodPost, "/v2/uploads/from-bisque", `{"resources":["`+bisque.URL+"/data_service/"+test.id+`"]}`)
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

func TestARestoredFileHasToFit(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	if _, err := mem.CreateUser(t.Context(), domain.CreateUserInput{
		UserID: "ada", Email: "ada@example.org", Metadata: domain.JSONMap{"resource_quota_count": 1},
	}); err != nil {
		t.Fatal(err)
	}
	router := NewRouter(ServerDeps{Store: mem, UploadRoot: t.TempDir()})
	putFile(t, mem, "file_old")
	putFile(t, mem, "file_new")
	expect := func(status int, method, path, body string) {
		t.Helper()
		answer := asAda(router, method, path, body)
		refused := strings.Contains(answer.Body.String(), "resource_quota_exceeded")
		if answer.Code != status || refused != (status == http.StatusRequestEntityTooLarge) {
			t.Fatalf("%s %s = %d %s, want %d", method, path, answer.Code, answer.Body.String(), status)
		}
	}
	expect(http.StatusOK, http.MethodDelete, "/v2/resources/file_old", "")
	expect(http.StatusRequestEntityTooLarge, http.MethodPost, "/v2/resources/file_old/restore", "")
	expect(http.StatusRequestEntityTooLarge, http.MethodPost, "/v2/resources/restore/bulk", `{"resource_ids":["file_old"]}`)
	expect(http.StatusOK, http.MethodDelete, "/v2/resources/file_new", "")
	expect(http.StatusOK, http.MethodPost, "/v2/resources/file_old/restore", "")
	expect(http.StatusRequestEntityTooLarge, http.MethodPost, "/v2/resources/restore/bulk", `{"resource_ids":["file_old","file_new"]}`)
}

func TestAFileThatHasTheStatusKeepsIt(t *testing.T) {
	t.Parallel()
	for _, many := range []bool{false, true} {
		mem := store.NewMemoryStore()
		router := NewRouter(ServerDeps{Store: mem, UploadRoot: t.TempDir()})
		putFile(t, mem, "file_a")
		for step, change := range []string{"restore", "delete", "delete", "restore", "restore"} {
			var answer *httptest.ResponseRecorder
			switch {
			case many:
				answer = asAda(router, http.MethodPost, "/v2/resources/"+change+"/bulk", `{"resource_ids":["file_a"]}`)
			case change == "delete":
				answer = asAda(router, http.MethodDelete, "/v2/resources/file_a", "")
			default:
				answer = asAda(router, http.MethodPost, "/v2/resources/file_a/restore", "")
			}
			if answer.Code != http.StatusOK || !strings.Contains(answer.Body.String(), `"file_id":"file_a"`) {
				t.Fatalf("many = %v, step %d, %s = %d %s", many, step, change, answer.Code, answer.Body.String())
			}
		}
		events, err := mem.ListResourceEvents(t.Context(), "file_a", 10)
		if err != nil || len(events) != 2 || events[0].EventType != "resource.restored" || events[1].EventType != "resource.deleted" {
			t.Fatalf("many = %v: events = %+v, %v, want one for each change", many, events, err)
		}
	}
}

func TestDeletingManyFilesStopsBeforeTheFirst(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{Store: mem, UploadRoot: t.TempDir()})
	putFile(t, mem, "file_a")
	for id, input := range map[string]domain.UpsertResourceInput{
		"file_foreign":  {OwnerUserID: "eve", OwnerOrgID: "lab"},
		"file_removing": {OwnerUserID: "ada", OwnerOrgID: "lab", Status: domain.ResourceStatusPurging},
	} {
		input.ResourceID = id
		if _, err := mem.UpsertResource(t.Context(), input); err != nil {
			t.Fatal(err)
		}
		answer := asAda(router, http.MethodPost, "/v2/resources/delete/bulk", `{"resource_ids":["file_a","`+id+`"]}`)
		file, err := mem.GetResourceForOwner(t.Context(), "file_a", "ada", "lab")
		if answer.Code != http.StatusNotFound || err != nil || file.Status != domain.ResourceStatusActive {
			t.Fatalf("with %s = %d %s, the other file = %+v, %v, want 404 and no change", id, answer.Code, answer.Body.String(), file, err)
		}
	}
}

func TestFilesAndFoldersAreSharedByTheSameRules(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{Store: mem, UploadRoot: t.TempDir()})
	putFile(t, mem, "file_a")
	putFile(t, mem, "file_b")
	folder, err := mem.CreateResourceCollection(t.Context(), domain.CreateResourceCollectionInput{OwnerUserID: "ada", OwnerOrgID: "lab", Name: "Maps"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := mem.AddResourcesToCollection(t.Context(), domain.AddResourcesToCollectionInput{
		CollectionID: folder.CollectionID, OwnerUserID: "ada", OwnerOrgID: "lab", ResourceIDs: []string{"file_a"},
	}); err != nil {
		t.Fatal(err)
	}
	for path, files := range map[string]string{
		"/v2/resources/file_a/shares":                                 "",
		"/v2/resources/shares/bulk":                                   `"resource_ids":["file_a","file_b"],`,
		"/v2/resource-collections/" + folder.CollectionID + "/shares": "",
	} {
		for _, test := range []struct {
			grant  string
			status int
			text   string
		}{
			{`"grantee_user_id":"bob","role":"write"`, http.StatusBadRequest, `unsupported resource share role \"write\"`},
			{`"grantee_user_id":" "`, http.StatusBadRequest, "grantee_user_id or grantee_org_id is required"},
			{`"grantee_org_id":"lab"`, http.StatusCreated, `"grantee_org_id":"lab"`},
			{`"public":true`, http.StatusCreated, `"grantee_user_id":"` + domain.PublicResourceGranteeUserID + `"`},
		} {
			answer := asAda(router, http.MethodPost, path, "{"+files+test.grant+"}")
			if answer.Code != test.status || !strings.Contains(answer.Body.String(), test.text) {
				t.Errorf("%s with %s = %d %s, want %d %s", path, test.grant, answer.Code, answer.Body.String(), test.status, test.text)
			}
		}
	}

	softDelete(t, mem, "file_a", "ada", "lab", time.Now())
	answer := asAda(router, http.MethodPost, "/v2/resources/shares/bulk", `{"resource_ids":["file_b","file_a"],"grantee_user_id":"eve"}`)
	grants, err := mem.ListResourceShareGrantsForResource(t.Context(), domain.ListResourceShareGrantsInput{ResourceID: "file_b", OwnerUserID: "ada", OwnerOrgID: "lab"})
	if answer.Code != http.StatusNotFound || err != nil || len(grants) != 2 {
		t.Fatalf("with a deleted file = %d %s, grants of the other = %+v, %v, want 404 and no new grant", answer.Code, answer.Body.String(), grants, err)
	}
}

func TestAFolderIsTakenCompletelyOrNotAtAll(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{Store: mem, UploadRoot: t.TempDir(), Bisque: NewBisqueService(BisqueServiceConfig{
		RootURL: "http://127.0.0.1:1", DevUsername: "ada", DevPassword: "test",
	})})
	folder, err := mem.CreateResourceCollection(t.Context(), domain.CreateResourceCollectionInput{OwnerUserID: "ada", OwnerOrgID: "lab", Name: "Maps"})
	if err != nil {
		t.Fatal(err)
	}
	ids := make([]string, resources.MaxFiles+1)
	for index := range ids {
		ids[index] = fmt.Sprintf("file_%d", index)
		putFile(t, mem, ids[index])
	}
	add := func(ids []string) {
		if _, err := mem.AddResourcesToCollection(t.Context(), domain.AddResourcesToCollectionInput{
			CollectionID: folder.CollectionID, OwnerUserID: "ada", OwnerOrgID: "lab", ResourceIDs: ids,
		}); err != nil {
			t.Fatal(err)
		}
	}
	download := "/v2/resource-collections/" + folder.CollectionID + "/download"
	add(ids[:resources.MaxFiles])
	if answer := asAda(router, http.MethodGet, download, ""); answer.Code != http.StatusOK {
		t.Fatalf("a folder of the largest size = %d %s", answer.Code, answer.Body.String())
	}
	add(ids[resources.MaxFiles:])
	for _, answer := range []*httptest.ResponseRecorder{
		asAda(router, http.MethodGet, download, ""),
		asAda(router, http.MethodPost, "/v2/bisque/push", `{"collection_ids":["`+folder.CollectionID+`"]}`),
	} {
		if answer.Code != http.StatusBadRequest || !strings.Contains(answer.Body.String(), "too many resources for one request: 10001, the limit is 10000") {
			t.Fatalf("a larger folder = %d %.300s, want a refusal", answer.Code, answer.Body.String())
		}
	}
}

// The agent finds files by their size and tells people about it.
func TestAnImageHasASizeInTheCatalogOnlyWhenItIsKnown(t *testing.T) {
	mem := store.NewMemoryStore()
	runs := runcontrol.NewService(mem, eventbus.NewMemoryBus())
	router := NewRouter(ServerDeps{
		Version: "test-version", Runs: runs, Store: mem, UploadRoot: t.TempDir(), WorkerToken: "worker-secret",
	})
	const userID, orgID = "field-researcher", "smithsonian"
	thread, err := runs.CreateThread(t.Context(), runcontrol.CreateThreadRequest{UserID: userID})
	if err != nil {
		t.Fatal(err)
	}
	run, err := runs.CreateRun(t.Context(), runcontrol.CreateRunRequest{
		ThreadID: thread.ThreadID, UserID: userID, Goal: "find images", Metadata: domain.JSONMap{"org_id": orgID},
	})
	if err != nil {
		t.Fatal(err)
	}
	search := func(query string) map[string]string {
		t.Helper()
		request := httptest.NewRequest(http.MethodPost, "/v2/runs/"+run.RunID+"/resource-search",
			strings.NewReader(fmt.Sprintf(`{"query":%q}`, query)))
		request.Header.Set("Content-Type", "application/json")
		request.Header.Set("X-Ultra-Worker-Token", "worker-secret")
		answer := httptest.NewRecorder()
		router.ServeHTTP(answer, request)
		var found struct {
			Resources []struct {
				Name     string `json:"original_name"`
				Metadata struct {
					Header map[string]any `json:"image_header"`
				} `json:"metadata"`
			} `json:"resources"`
		}
		if err := json.Unmarshal(answer.Body.Bytes(), &found); err != nil || answer.Code != http.StatusOK {
			t.Fatalf("search for %q: status = %d, body = %s", query, answer.Code, answer.Body)
		}
		sizes := map[string]string{}
		for _, file := range found.Resources {
			sizes[file.Name] = "unknown"
			if header := file.Metadata.Header; header != nil {
				sizes[file.Name] = fmt.Sprint(header["width"], " x ", header["height"], " x ", header["depth"], " ", header["array_dtype"])
			}
		}
		return sizes
	}

	noRows := testJPEGBytes(t, 40, 30)
	binary.BigEndian.PutUint16(noRows[bytes.Index(noRows, []byte{0xff, 0xc0})+5:], 0)
	for name, content := range map[string][]byte{
		"photo.png": testPNGBytes(t, 6, 4), "dot.png": testPNGBytes(t, 1, 1), "float.ome.tif": testFloatOmeTIFFBytes(t, 7, 5, 3),
		"big.tif": []byte("II+\x00\x08\x00\x00\x00"), "drawing.svg": []byte("<svg/>"), "broken.png": []byte("content"), "norows.jpg": noRows,
	} {
		uploadNamedFileForProxyTest(t, router, name, content)
	}
	want := map[string]string{
		"photo.png": "6 x 4 x 1 uint8", "dot.png": "1 x 1 x 1 uint8", "float.ome.tif": "7 x 5 x 3 float32",
		"big.tif": "unknown", "drawing.svg": "unknown", "broken.png": "unknown", "norows.jpg": "unknown",
	}
	if got := search(""); !maps.Equal(got, want) {
		t.Errorf("files = %v, want %v", got, want)
	}
	if got, want := search("width < 7"), map[string]string{"photo.png": want["photo.png"], "dot.png": want["dot.png"]}; !maps.Equal(got, want) {
		t.Errorf("small images = %v, want %v", got, want)
	}

	seedRunStagingResource(t, mem, domain.ResourceRecord{
		ResourceID: "file-older-row", OwnerUserID: userID, OwnerOrgID: orgID, OriginalName: "older.heic",
		Metadata: domain.JSONMap{"image_header": domain.JSONMap{
			"width": 1.0, "height": 1.0, "depth": 1.0, "warnings": []any{"image dimensions could not be decoded"},
		}},
	})
	if got, want := search("older"), map[string]string{"older.heic": "unknown"}; !maps.Equal(got, want) {
		t.Errorf("a row with a warning = %v, want %v", got, want)
	}

	folder := domain.UpsertResourceInput{OriginalName: "cells.ome.zarr", Metadata: domain.JSONMap{}}
	fileFormats{}.Describe(t.TempDir(), &folder)
	if folder.ResourceKind != "image" || len(folder.Metadata) > 0 {
		t.Errorf("a store = %s with %v", folder.ResourceKind, folder.Metadata)
	}
}
