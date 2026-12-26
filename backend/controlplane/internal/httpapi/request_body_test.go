package httpapi

import (
	"bytes"
	"context"
	"go/ast"
	"go/parser"
	"go/token"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestJSONRoutesAnswer413AboveTheLimit(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	mem := store.NewMemoryStore()
	service := runcontrol.NewService(mem, eventbus.NewMemoryBus())
	router := NewRouter(ServerDeps{Runs: service, Store: mem, UploadRoot: t.TempDir()})
	thread, err := service.CreateThread(ctx, runcontrol.CreateThreadRequest{UserID: "ada", Title: "Large bodies"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, runcontrol.CreateRunRequest{ThreadID: thread.ThreadID, UserID: "ada", Goal: "Large bodies"})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}

	body := append([]byte(`{"padding":"`), bytes.Repeat([]byte("a"), int(maxJSONBodyBytes))...)
	body = append(body, `"}`...)
	for _, route := range []struct{ method, path string }{
		{http.MethodPost, "/v2/auth/request-account"},
		{http.MethodPost, "/v2/auth/login"},
		{http.MethodPatch, "/v2/me"},
		{http.MethodPost, "/v2/runs/" + run.RunID + "/episodic-search"},
		{http.MethodPost, "/v2/runs/" + run.RunID + "/resource-search"},
		{http.MethodPost, "/v2/runs/" + run.RunID + "/resource-resolve"},
		{http.MethodPost, "/v2/runs/" + run.RunID + "/cancel"},
		{http.MethodPost, "/v2/resources/file_1/shares"},
		{http.MethodPost, "/v2/admin/orgs"},
		{http.MethodPost, "/v2/admin/users"},
		{http.MethodPatch, "/v2/admin/users/ada/status"},
	} {
		req := httptest.NewRequest(route.method, route.path, bytes.NewReader(body))
		req.Header.Set("X-Ultra-User-Id", "ada")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != http.StatusRequestEntityTooLarge {
			t.Errorf("%s %s = %d %.200s, want 413", route.method, route.path, rec.Code, rec.Body.String())
		}
	}
}

func TestDecodeOptionalJSONAcceptsNoBody(t *testing.T) {
	t.Parallel()
	for _, test := range []struct {
		body string
		ok   bool
		want string
	}{
		{body: "", ok: true, want: "before"},
		{body: `{"reason":"after"}`, ok: true, want: "after"},
		{body: `{"reason":`, ok: false},
		{body: `{"reason":"after"} {}`, ok: false},
	} {
		payload := struct {
			Reason string `json:"reason"`
		}{Reason: "before"}
		rec := httptest.NewRecorder()
		ok := decodeOptionalJSON(rec, httptest.NewRequest(http.MethodPost, "/", strings.NewReader(test.body)), &payload)
		if ok != test.ok || (ok && payload.Reason != test.want) || (!ok && rec.Code != http.StatusBadRequest) {
			t.Errorf("body %q: ok = %v, reason = %q, status = %d", test.body, ok, payload.Reason, rec.Code)
		}
	}
}

// Every other function gets the body of a request from decodeJSON, with its limit.
var readsRequestBody = map[string]string{
	"decodeJSON":                     "the limit for JSON",
	"decodeStrictVideoExportRequest": "a lower limit",
	"handleUploadFiles":              "the limit for files in one request",
	"handleUploadSessionChunk":       "the announced size of the file",
	"RoundTrip":                      "it sends the request, to BisQue",
}

func TestHandlersReadTheBodyThroughDecodeJSON(t *testing.T) {
	t.Parallel()
	files, err := filepath.Glob("*.go")
	if err != nil || len(files) == 0 {
		t.Fatalf("source files = %v, %v", files, err)
	}
	set := token.NewFileSet()
	used := map[string]bool{}
	for _, path := range files {
		if strings.HasSuffix(path, "_test.go") {
			continue
		}
		file, err := parser.ParseFile(set, path, nil, parser.SkipObjectResolution)
		if err != nil {
			t.Fatal(err)
		}
		for _, declaration := range file.Decls {
			function, ok := declaration.(*ast.FuncDecl)
			if !ok || function.Body == nil {
				continue
			}
			requests := map[string]bool{}
			ast.Inspect(function, func(node ast.Node) bool {
				if field, ok := node.(*ast.Field); ok && isRequestPointer(field.Type) {
					for _, name := range field.Names {
						requests[name.Name] = true
					}
				}
				selector, ok := node.(*ast.SelectorExpr)
				if !ok || selector.Sel.Name != "Body" {
					return true
				}
				if owner, ok := selector.X.(*ast.Ident); !ok || !requests[owner.Name] {
					return true
				}
				used[function.Name.Name] = true
				if readsRequestBody[function.Name.Name] == "" {
					t.Errorf("%s: %s reads the request body itself; use decodeJSON", set.Position(selector.Pos()), function.Name.Name)
				}
				return true
			})
		}
	}
	for name := range readsRequestBody {
		if !used[name] {
			t.Errorf("%s no longer reads a request body; remove it from the list", name)
		}
	}
}

func isRequestPointer(expression ast.Expr) bool {
	pointer, ok := expression.(*ast.StarExpr)
	if !ok {
		return false
	}
	selector, ok := pointer.X.(*ast.SelectorExpr)
	return ok && selector.Sel.Name == "Request"
}
