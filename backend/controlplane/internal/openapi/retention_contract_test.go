package openapi_test

import (
	"os"
	"strings"
	"testing"
)

func TestAdminRetentionBacklogContract(t *testing.T) {
	t.Parallel()

	document, err := os.ReadFile("../../api/openapi.yaml")
	if err != nil {
		t.Fatalf("read openapi.yaml: %v", err)
	}
	section := string(document)
	for _, marker := range []string{
		"V2AdminRetentionBacklog:",
		"retention_backlog:",
		"expired_resources:",
		"reclaimable_bytes:",
		"blocked_resources:",
		"blocked_bytes:",
		"purging_resources:",
		"purging_bytes:",
	} {
		if !strings.Contains(section, marker) {
			t.Fatalf("admin retention backlog contract missing %q", marker)
		}
	}
}
