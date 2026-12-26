package httpapi

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/getkin/kin-openapi/openapi3"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// The person and the tools read what is wrong with BisQue; the addresses stay in the log.
func TestAFailureOfBisqueIsAnsweredWithItsReason(t *testing.T) {
	logged := captureLog(t)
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
	routerFor := func(t *testing.T, bisque *BisqueService) http.Handler {
		mem, root := libraryWithScan(t, []byte("scan"))
		return NewRouter(ServerDeps{Store: mem, UploadRoot: root, BisqueCredentials: NewBisqueCredentialStore(), Bisque: bisque})
	}
	check := func(t *testing.T, name string, bisque *BisqueService, want, cause string) {
		router := routerFor(t, bisque)
		for route, body := range bodies {
			logged.take()
			answer := asAda(router, http.MethodPost, route, body)
			if answer.Code != http.StatusBadGateway || strings.TrimSpace(answer.Body.String()) != want {
				t.Errorf("%s with BisQue %s = %d %s, want 502 %s", route, name, answer.Code, answer.Body, want)
			}
			if lines := logged.take(); !strings.Contains(lines, cause) {
				t.Errorf("%s with BisQue %s: the log says %s, want %q in it", route, name, lines, cause)
			}
		}
	}
	showing := func(content string) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			_, _ = io.WriteString(w, content)
		}
	}
	signIn := showing("<html><body>Sign in</body></html>")
	for name, test := range map[string]struct {
		bisque http.HandlerFunc // nothing when it is stopped
		answer string
		logged string
	}{
		"stopped": {answer: `{"error":"BisQue is not reachable"}`, logged: "connection refused"},
		"breaking off": {func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			w.Header().Set("Content-Length", "100")
			_, _ = io.WriteString(w, "<resource")
		}, `{"error":"BisQue stopped answering"}`, "unexpected EOF"},
		"refusing": {http.NotFound, `{"error":"BisQue upstream returned 404 Not Found","upstream_status":404}`, "404 Not Found"},
		"without a sign-in": {func(w http.ResponseWriter, r *http.Request) {
			if !strings.Contains(r.Header.Get("Accept"), "text/xml") {
				signIn(w, r) // BisQue takes it for a browser
				return
			}
			w.WriteHeader(http.StatusUnauthorized)
		}, `{"error":"BisQue upstream returned 401 Unauthorized","upstream_status":401}`, "401 Unauthorized"},
		"showing a page":        {signIn, `{"error":"BisQue did not answer with XML"}`, "it is a web page"},
		"showing a broken page": {showing("<html><br>Sign in</html>"), `{"error":"BisQue did not answer with XML"}`, "XML syntax error"},
	} {
		bisque := httptest.NewServer(test.bisque)
		if test.bisque == nil {
			bisque.Close()
		}
		check(t, name, bisqueAt(bisque), test.answer, test.logged)
		bisque.Close()
	}
	inBubble(t, func(t *testing.T) {
		silent := bisqueInMemory(t, "HTTP/1.1", func(_ http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			<-r.Context().Done()
			panic(http.ErrAbortHandler) // without an answer
		})
		check(t, "silent", silent, `{"error":"BisQue timed out"}`, "i/o timeout")
	})

	empty := httptest.NewServer(showing("<resource/>"))
	defer empty.Close()
	for route, asked := range map[string]string{"/v2/bisque/download": "metadata", "/v2/bisque/upload": "upload", "/v2/bisque/datasets": "dataset"} {
		answer := asAda(routerFor(t, bisqueAt(empty)), http.MethodPost, route, bodies[route])
		want := `{"error":"BisQue ` + asked + ` response did not include a resource"}`
		if answer.Code != http.StatusBadGateway || strings.TrimSpace(answer.Body.String()) != want {
			t.Errorf("%s with an empty answer = %d %s, want 502 %s", route, answer.Code, answer.Body, want)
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
