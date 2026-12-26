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
		"Protected evaluation profiles forbid it",
	} {
		if !strings.Contains(string(document), required) {
			t.Errorf("OpenAPI remote mutation contract missing %q", required)
		}
	}
}

// TestRunCreateExposesNoEvaluationProfileWireSurface guards the materials
// removal: the create-run contract must not reintroduce a profile property.
func TestRunCreateExposesNoEvaluationProfileWireSurface(t *testing.T) {
	t.Parallel()
	document, err := os.ReadFile("../../api/openapi.yaml")
	if err != nil {
		t.Fatalf("read OpenAPI document: %v", err)
	}
	if strings.Contains(string(document), "evaluation_profile:") {
		t.Error("OpenAPI document still declares an evaluation_profile property")
	}
	schema, ok := apiDocument(t).Components.Schemas["V2RunCreateRequest"]
	if !ok {
		t.Fatal("V2RunCreateRequest schema is missing")
	}
	if _, exists := schema.Value.Properties["evaluation_profile"]; exists {
		t.Error("V2RunCreateRequest still declares evaluation_profile")
	}
}
