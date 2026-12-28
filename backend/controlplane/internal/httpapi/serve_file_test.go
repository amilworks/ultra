package httpapi

import (
	"mime"
	"net/http"
	"os"
	"path/filepath"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestAStoredFileIsNoPartOfThisApplication(t *testing.T) {
	t.Parallel()
	uploads, artifacts := t.TempDir(), t.TempDir()
	db := store.NewMemoryStore()
	runs := runcontrol.NewService(db, eventbus.NewMemoryBus())
	router := NewRouter(ServerDeps{Runs: runs, Store: db, UploadRoot: uploads, ArtifactRoot: artifacts})
	thread, err := runs.CreateThread(t.Context(), runcontrol.CreateThreadRequest{UserID: "ada"})
	if err != nil {
		t.Fatal(err)
	}
	run, err := runs.CreateRun(t.Context(), runcontrol.CreateRunRequest{ThreadID: thread.ThreadID, UserID: "ada", Goal: "plot"})
	if err != nil {
		t.Fatal(err)
	}
	put := func(path string) {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte("<html><script>1</script></html>"), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	for name, c := range map[string]struct{ recorded, served string }{
		"page.html":     {"text/html", "text/html"},
		"page":          {"", "application/octet-stream"},
		"figure.svg":    {"image/svg+xml", "image/svg+xml"},
		"figure 2.svg":  {"", "image/svg+xml"},
		"boxes.xml":     {"text/xml", "text/xml"},
		"photo.png":     {"image/png", "image/png"},
		"paper.pdf":     {"application/pdf", "application/pdf"},
		"paper no2.pdf": {"application/octet-stream", "application/pdf"},
	} {
		id := "file_" + resources.SafePathToken(name)
		path := filepath.Join(uploads, resources.SafePathToken(name))
		put(path)
		put(filepath.Join(artifacts, run.RunID, name))
		if _, err := db.UpsertResource(t.Context(), domain.UpsertResourceInput{
			ResourceID: id, OriginalName: name, ContentType: c.recorded, StoragePath: path, SourceType: "upload", ResourceKind: "file",
			OwnerUserID: "ada", OwnerOrgID: "lab", Status: domain.ResourceStatusActive,
		}); err != nil {
			t.Fatal(err)
		}
		artifact, err := db.CreateArtifact(t.Context(), domain.CreateArtifactInput{RunID: run.RunID, ThreadID: run.ThreadID, Path: name, MimeType: c.recorded})
		if err != nil {
			t.Fatal(err)
		}
		for route, asks := range map[string]string{
			"preview": "/v2/uploads/" + id + "/preview", "download": "/v2/resources/" + id + "/download",
			"artifact": "/v2/artifacts/" + artifact.ArtifactID + "/download",
		} {
			answer := asAda(router, http.MethodGet, asks, "")
			policy := "sandbox"
			if c.served == "application/pdf" {
				policy = "" // the browser has a viewer that does not work in a sandbox
			}
			served, _, _ := mime.ParseMediaType(answer.Header().Get("Content-Type"))
			if answer.Code != http.StatusOK || served != c.served || answer.Header().Get("X-Content-Type-Options") != "nosniff" ||
				answer.Header().Get("Content-Security-Policy") != policy {
				t.Errorf("%s of %s = %d %v, want type %q and policy %q", route, name, answer.Code, answer.Header(), c.served, policy)
			}
			if _, attachment := answer.Header()["Content-Disposition"]; attachment != (route == "download") {
				t.Errorf("%s of %s = %v", route, name, answer.Header())
			}
		}
	}
}

func TestAFolderIsNotSentAsAFile(t *testing.T) {
	t.Parallel()
	uploads := t.TempDir()
	db := store.NewMemoryStore()
	router := NewRouter(ServerDeps{Store: db, UploadRoot: uploads})
	folder := filepath.Join(uploads, "scan")
	writeFiles(t, filepath.Join(folder, "index.html"))
	for id, path := range map[string]string{"file_folder": folder, "file_gone": filepath.Join(uploads, "gone")} {
		if _, err := db.UpsertResource(t.Context(), domain.UpsertResourceInput{
			ResourceID: id, OriginalName: "scan", StoragePath: path, SourceType: "upload", ResourceKind: "file",
			OwnerUserID: "ada", OwnerOrgID: "lab", Status: domain.ResourceStatusActive,
		}); err != nil {
			t.Fatal(err)
		}
		for _, asks := range []string{"/v2/uploads/" + id + "/preview", "/v2/resources/" + id + "/download"} {
			answer := asAda(router, http.MethodGet, asks, "")
			if answer.Code != http.StatusNotFound {
				t.Errorf("%s = %d %s", asks, answer.Code, answer.Body)
			}
		}
	}
}
