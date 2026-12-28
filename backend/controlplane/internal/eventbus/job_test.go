package eventbus

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func TestJobJSONCarriesRemoteMutationIntents(t *testing.T) {
	t.Parallel()
	job := Job{
		RunID:                 "run-upload",
		ThreadID:              "thread-upload",
		UserID:                "researcher",
		Goal:                  "upload the finished analysis",
		RemoteMutationIntents: []domain.RemoteMutationIntent{domain.RemoteMutationIntentBisqueUpload},
	}
	payload, err := json.Marshal(job)
	if err != nil {
		t.Fatalf("marshal job: %v", err)
	}
	if expected := "\"remote_mutation_intents\":[\"bisque.upload\"]"; !strings.Contains(string(payload), expected) {
		t.Fatalf("job JSON missing %s: %s", expected, payload)
	}
	var decoded Job
	if err := json.Unmarshal(payload, &decoded); err != nil {
		t.Fatalf("unmarshal job: %v", err)
	}
	if len(decoded.RemoteMutationIntents) != 1 ||
		decoded.RemoteMutationIntents[0] != domain.RemoteMutationIntentBisqueUpload {
		t.Fatalf("decoded job intents = %#v", decoded.RemoteMutationIntents)
	}
}
