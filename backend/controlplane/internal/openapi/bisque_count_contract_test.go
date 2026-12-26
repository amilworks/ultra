package openapi_test

import (
	"os"
	"strings"
	"testing"
)

func TestBisqueCountOpenAPIPathsMatchImplementedAuthorityContracts(t *testing.T) {
	t.Parallel()
	data, err := os.ReadFile("../../api/openapi.yaml")
	if err != nil {
		t.Fatalf("read OpenAPI document: %v", err)
	}
	document := string(data)
	for _, contract := range []struct {
		path      string
		operation string
		request   string
		response  string
	}{
		{
			path:      "/v2/bisque/dataset-members",
			operation: "getBisqueDatasetMembers",
			request:   "V2BisqueDatasetMembersRequest",
			response:  "V2BisqueDatasetMembersResponse",
		},
		{
			path:      "/v2/bisque/image-annotations",
			operation: "getBisqueImageAnnotations",
			request:   "V2BisqueImageAnnotationsRequest",
			response:  "V2BisqueImageAnnotationsResponse",
		},
		{
			path:      "/v2/bisque/dataset-annotations",
			operation: "getBisqueDatasetAnnotations",
			request:   "V2BisqueDatasetAnnotationsRequest",
			response:  "V2BisqueDatasetAnnotationsResponse",
		},
	} {
		section := openAPIPathSection(t, document, contract.path)
		for _, required := range []string{
			"operationId: " + contract.operation,
			"- UltraWorkOSSession: []",
			"- UltraWorkerToken: []",
			"#/components/parameters/ConditionalUltraWorkerRunID",
			"#/components/parameters/ConditionalUltraWorkerID",
			"#/components/parameters/ConditionalUltraRunLeaseToken",
			"#/components/parameters/OptionalUltraBisqueSessionID",
			"#/components/schemas/" + contract.request,
			"#/components/schemas/" + contract.response,
			"\"200\":",
			"\"400\":",
			"\"401\":",
			"\"403\":",
			"\"413\":",
			"\"500\":",
			"\"501\":",
			"\"502\":",
		} {
			if !strings.Contains(section, required) {
				t.Errorf("%s contract missing %q", contract.path, required)
			}
		}
	}

	for _, required := range []string{
		"UltraWorkOSSession:",
		"name: ultra_workos_session",
		"V2BisqueDatasetMembersRequest:",
		"V2BisqueDatasetMembersResponse:",
		"V2BisqueImageAnnotationsRequest:",
		"V2BisqueImageAnnotationsResponse:",
		"V2BisqueDatasetAnnotationsRequest:",
		"V2BisqueDatasetAnnotationsResponse:",
		"V2BisqueAnnotatedImage:",
		"V2BisqueNotConfiguredResponse:",
		"Number of primitive graphical shape elements",
		"fixed 8,000-image safety bound",
		"concurrency bounded",
	} {
		if !strings.Contains(document, required) {
			t.Errorf("OpenAPI BisQue count contract missing %q", required)
		}
	}
}

func openAPIPathSection(t *testing.T, document string, path string) string {
	t.Helper()
	marker := "  " + path + ":\n"
	start := strings.Index(document, marker)
	if start < 0 {
		t.Fatalf("OpenAPI document missing %s", path)
	}
	tail := document[start:]
	if next := strings.Index(tail[len(marker):], "\n  /v"); next >= 0 {
		return tail[:len(marker)+next]
	}
	return tail
}
