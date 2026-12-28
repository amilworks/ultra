package openapi_test

import (
	"sync"
	"testing"

	"github.com/getkin/kin-openapi/openapi3"
)

var loadDocument = sync.OnceValues(func() (*openapi3.T, error) {
	return openapi3.NewLoader().LoadFromFile("../../api/openapi.yaml")
})

// apiDocument returns the parsed api/openapi.yaml. The tests share it and only read it.
func apiDocument(t *testing.T) *openapi3.T {
	t.Helper()
	document, err := loadDocument()
	if err != nil {
		t.Fatalf("load openapi.yaml: %v", err)
	}
	return document
}
