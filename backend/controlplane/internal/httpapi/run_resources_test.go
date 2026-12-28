package httpapi

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// A worker tells the person that a missing file does not exist or is not theirs. That must not happen because the
// database was away for a moment.
func TestALookupThatFailsDoesNotCallAFileMissing(t *testing.T) {
	files := &losingStore{MemoryStore: store.NewMemoryStore(), readsLeft: 1}
	putFile(t, files.MemoryStore, "first")
	service := runcontrol.NewService(files, eventbus.NewMemoryBus())
	thread, err := service.CreateThread(t.Context(), runcontrol.CreateThreadRequest{UserID: "ada"})
	if err != nil {
		t.Fatal(err)
	}
	run, err := service.CreateRun(t.Context(), runcontrol.CreateRunRequest{
		ThreadID: thread.ThreadID, UserID: "ada", Goal: "look", Metadata: domain.JSONMap{"org_id": "lab"},
	})
	if err != nil {
		t.Fatal(err)
	}
	request := httptest.NewRequest(http.MethodPost, "/v2/runs/"+run.RunID+"/resource-resolve", strings.NewReader(`{"resource_ids":["first","second"]}`))
	request.Header.Set("X-Ultra-User-Id", "ada")
	answer := httptest.NewRecorder()
	NewRouter(ServerDeps{Store: files, Runs: service}).ServeHTTP(answer, request)
	if answer.Code != http.StatusInternalServerError {
		t.Fatalf("answer = %d %s, want 500", answer.Code, answer.Body)
	}
}
