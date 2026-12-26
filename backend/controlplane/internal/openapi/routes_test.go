package openapi_test

import (
	"net/http"
	"regexp"
	"slices"
	"testing"

	"github.com/go-chi/chi/v5"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/httpapi"
)

// pathParameter matches a variable part of a path. The router writes the rest of a path as *.
var pathParameter = regexp.MustCompile(`\{[^}]*\}|\*`)

func TestDocumentIsValid(t *testing.T) {
	t.Parallel()
	if err := apiDocument(t).Validate(t.Context()); err != nil {
		t.Fatalf("api/openapi.yaml: %v", err)
	}
}

// A route and its entry in the document come and go together.
func TestDocumentNamesExactlyTheServedRoutes(t *testing.T) {
	t.Parallel()

	documented := map[string]string{}
	for path, item := range apiDocument(t).Paths.Map() {
		for method := range item.Operations() {
			documented[method+" "+pathParameter.ReplaceAllString(path, "{}")] = method + " " + path
		}
	}
	router, ok := httpapi.NewRouter(httpapi.ServerDeps{}).(chi.Routes)
	if !ok {
		t.Fatal("the router does not list its routes")
	}
	served := map[string]string{}
	if err := chi.Walk(router, func(method, path string, _ http.Handler, _ ...func(http.Handler) http.Handler) error {
		served[method+" "+pathParameter.ReplaceAllString(path, "{}")] = method + " " + path
		return nil
	}); err != nil {
		t.Fatalf("walk routes: %v", err)
	}

	for _, route := range missingFrom(documented, served) {
		t.Errorf("%s is served, but api/openapi.yaml does not name it", route)
	}
	for _, route := range missingFrom(served, documented) {
		t.Errorf("%s is in api/openapi.yaml, but nothing serves it", route)
	}
}

// missingFrom returns the routes of want that have lacks.
func missingFrom(have, want map[string]string) []string {
	var missing []string
	for key, route := range want {
		if _, ok := have[key]; !ok {
			missing = append(missing, route)
		}
	}
	slices.Sort(missing)
	return missing
}
