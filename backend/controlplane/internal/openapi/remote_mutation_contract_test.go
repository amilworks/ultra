package openapi_test

import (
	"os"
	"strings"
	"testing"
)

func TestRunCreateRemoteMutationEnumsAreBounded(t *testing.T) {
	t.Parallel()
	document, err := os.ReadFile("../../api/openapi.yaml")
	if err != nil {
		t.Fatalf("read OpenAPI document: %v", err)
	}
	for _, required := range []string{
		"remote_mutation_intents:",
		"enum: [bisque.upload, bisque.create_dataset]",
	} {
		if !strings.Contains(string(document), required) {
			t.Errorf("OpenAPI remote mutation contract missing %q", required)
		}
	}
}
