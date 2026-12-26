package httpapi

import (
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/getkin/kin-openapi/openapi3"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// The person and the tools read what is wrong with BisQue; the addresses stay in the log.
func TestAFailureOfBisqueIsAnsweredWithItsReason(t *testing.T) {
	logged := captureLog(t)
	mem, root := store.NewMemoryStore(), t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "scan.png"), []byte("scan"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := mem.UpsertResource(t.Context(), domain.UpsertResourceInput{
		ResourceID: "scan", OriginalName: "scan.png", StoragePath: "scan.png", SourceType: "upload",
		OwnerUserID: "ada", OwnerOrgID: "lab", Status: domain.ResourceStatusActive,
	}); err != nil {
		t.Fatal(err)
	}
	const image = `{"resources":["/data_service/00-image"]}`
	bodies := map[string]string{
		"/v2/auth/login":                 `{"username":"ada","password":"test"}`,
		"/v2/uploads/from-bisque":        image,
		"/v2/bisque/download":            image,
		"/v2/bisque/search":              `{}`,
		"/v2/bisque/module-run":          `{"mex_uniq":"00-mex"}`,
		"/v2/bisque/dataset-members":     `{"dataset_uniq":"00-set"}`,
		"/v2/bisque/dataset-annotations": `{"dataset_uniq":"00-set"}`,
		"/v2/bisque/image-annotations":   `{"image_uniq":"00-image"}`,
		"/v2/bisque/upload":              `{"file_ids":["scan"]}`,
		"/v2/bisque/push":                `{"file_ids":["scan"]}`,
		"/v2/bisque/datasets":            `{"name":"Scans","resource_uris":["/data_service/00-image"]}`,
	}
	routerFor := func(bisque *httptest.Server, timeout time.Duration) http.Handler {
		return NewRouter(ServerDeps{Store: mem, UploadRoot: root, BisqueCredentials: NewBisqueCredentialStore(), Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL: bisque.URL, HTTPClient: &http.Client{Timeout: timeout}, DevUsername: "ada", DevPassword: "test",
		})})
	}
	for name, test := range map[string]struct {
		bisque  http.HandlerFunc // nothing when it is stopped
		timeout time.Duration
		answer  string
		logged  string
	}{
		"stopped": {answer: `{"error":"BisQue is not reachable"}`, logged: "connection refused"},
		"slow": {func(_ http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			<-r.Context().Done()
		}, 50 * time.Millisecond, `{"error":"BisQue timed out"}`, "Client.Timeout exceeded"},
		"breaking off": {func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			w.Header().Set("Content-Length", "100")
			_, _ = io.WriteString(w, "<resource")
		}, 0, `{"error":"BisQue stopped answering"}`, "unexpected EOF"},
		"refusing": {http.NotFound, 0, `{"error":"BisQue upstream returned 404 Not Found","upstream_status":404}`, "404 Not Found"},
	} {
		bisque := httptest.NewServer(test.bisque)
		if test.bisque == nil {
			bisque.Close()
		}
		router := routerFor(bisque, test.timeout)
		for route, body := range bodies {
			logged.take()
			answer := asAda(router, http.MethodPost, route, body)
			if answer.Code != http.StatusBadGateway || strings.TrimSpace(answer.Body.String()) != test.answer {
				t.Errorf("%s with BisQue %s = %d %s, want 502 %s", route, name, answer.Code, answer.Body, test.answer)
			}
			if lines := logged.take(); !strings.Contains(lines, test.logged) {
				t.Errorf("%s with BisQue %s: the log says %s, want %q in it", route, name, lines, test.logged)
			}
		}
		bisque.Close()
	}

	signIn := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		_, _ = io.WriteString(w, "<html>Sign in</html>")
	}))
	defer signIn.Close()
	for route, asked := range map[string]string{"/v2/bisque/download": "metadata", "/v2/bisque/upload": "upload", "/v2/bisque/datasets": "dataset"} {
		answer := asAda(routerFor(signIn, 0), http.MethodPost, route, bodies[route])
		want := `{"error":"BisQue ` + asked + ` response did not include a resource"}`
		if answer.Code != http.StatusBadGateway || strings.TrimSpace(answer.Body.String()) != want {
			t.Errorf("%s with a page for the answer = %d %s, want 502 %s", route, answer.Code, answer.Body, want)
		}
	}

	document, err := openapi3.NewLoader().LoadFromFile("../../api/openapi.yaml")
	if err != nil {
		t.Fatal(err)
	}
	for route := range bodies {
		if document.Paths.Value(route).Post.Responses.Value("502") == nil {
			t.Errorf("api/openapi.yaml: %s does not say that BisQue can fail", route)
		}
	}
}

// The file is as good as not there when BisQue breaks off in the middle of it.
func TestAnImportThatBisqueBreaksOffLeavesNothing(t *testing.T) {
	t.Parallel()
	bisque := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/data_service/") {
			_, _ = io.WriteString(w, `<image uri="/data_service/00-image" name="scan.png" resource_uniq="00-image"/>`)
			return
		}
		w.Header().Set("Content-Length", "100")
		_, _ = io.WriteString(w, "half of it")
	}))
	defer bisque.Close()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{Store: mem, UploadRoot: t.TempDir(), Bisque: bisqueAt(bisque)})
	answer := asAda(router, http.MethodPost, "/v2/uploads/from-bisque", `{"resources":["/data_service/00-image"]}`)
	if answer.Code != http.StatusBadGateway || strings.TrimSpace(answer.Body.String()) != `{"error":"BisQue stopped answering"}` {
		t.Errorf("answer = %d %s", answer.Code, answer.Body)
	}
	if kept, err := mem.ListResources(t.Context(), "", 10); err != nil || len(kept) != 0 {
		t.Errorf("kept %+v, %v, want nothing", kept, err)
	}
}
