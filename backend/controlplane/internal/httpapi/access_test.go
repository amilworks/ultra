package httpapi

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"testing"

	"github.com/getkin/kin-openapi/openapi3"
	"github.com/go-chi/chi/v5"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// whoMayCall lists every route under the callers it is for. A new route belongs here and in
// one group of NewRouter.
var whoMayCall = map[access][]string{
	0: { // everybody, signed in or not
		"GET /v1/health",
		"GET /v2/health",
		"GET /v2/config/public",
		"GET /v2/auth/session",
		"POST /v2/auth/request-account",
		"POST /v2/auth/login",
		"POST /v2/auth/logout",
		"GET /v2/auth/workos/callback",
	},
	user: {
		"GET /v2/me",
		"PATCH /v2/me",
		"GET /v2/me/token-usage",
		"GET /v2/threads",
		"POST /v2/threads",
		"GET /v2/threads/{thread_id}",
		"PUT /v2/threads/{thread_id}",
		"DELETE /v2/threads/{thread_id}",
		"GET /v2/threads/{thread_id}/messages",
		"POST /v2/threads/{thread_id}/runs",
		"POST /v2/upload-sessions",
		"GET /v2/upload-sessions/{session_id}",
		"PUT /v2/upload-sessions/{session_id}/files/{file_token}/chunks/{chunk_index}",
		"POST /v2/upload-sessions/{session_id}/files/{file_token}/complete",
		"POST /v2/upload-sessions/{session_id}/finalize-bundle",
		"POST /v2/upload-sessions/{session_id}/pause",
		"POST /v2/upload-sessions/{session_id}/resume",
		"POST /v2/upload-sessions/{session_id}/cancel",
		"GET /v2/uploads/{file_id}/viewer",
		"GET /v2/uploads/{file_id}/preview",
		"GET /v2/uploads/{file_id}/display",
		"GET /v2/uploads/{file_id}/slice",
		"GET /v2/uploads/{file_id}/scalar-volume",
		"GET /v2/uploads/{file_id}/cifti/carpet",
		"GET /v2/uploads/{file_id}/cifti/connectivity",
		"GET /v2/uploads/{file_id}/scene3d/manifest",
		"GET /v2/uploads/{file_id}/scene3d/chunk/{index}",
		"GET /v2/uploads/{file_id}/scene3d/image/{index}",
		"GET /v2/uploads/{file_id}/scene3d/lod/{artifact}",
		"GET /v2/uploads/{file_id}/tiles/{axis}/{level}/{tile_x}/{tile_y}",
		"GET /v2/uploads/{file_id}/atlas",
		"GET /v2/uploads/{file_id}/histogram",
		"POST /v2/uploads/{file_id}/video-exports",
		"GET /v2/uploads/{file_id}/video-exports/{render_id}",
		"GET /v2/uploads/{file_id}/video-exports/{render_id}/download",
		"GET /v2/uploads/{file_id}/hdf5/dataset",
		"GET /v2/uploads/{file_id}/hdf5/preview/slice",
		"GET /v2/uploads/{file_id}/hdf5/preview/atlas",
		"GET /v2/uploads/{file_id}/hdf5/preview/scalar-volume",
		"GET /v2/uploads/{file_id}/hdf5/preview/histogram",
		"GET /v2/uploads/{file_id}/hdf5/preview/table",
		"GET /v2/uploads/{file_id}/hdf5/materials/dashboard",
		"POST /v2/uploads/from-bisque",
		"POST /v2/bisque/push",
		"POST /v2/bisque/unlink",
		"GET /v2/notes",
		"POST /v2/notes",
		"GET /v2/notes/{note_id}",
		"PATCH /v2/notes/{note_id}",
		"DELETE /v2/notes/{note_id}",
		"POST /v2/notes/{note_id}/append",
		"GET /v2/note-append-proposals/{proposal_id}",
		"POST /v2/note-append-proposals/{proposal_id}/commit",
		"POST /v2/note-append-operations/{operation_id}/undo",
		"POST /v2/note-direct-append-operations/{operation_id}/undo",
		"GET /v2/resources",
		"POST /v2/resources/delete/bulk",
		"POST /v2/resources/restore/bulk",
		"POST /v2/resources/shares/bulk",
		"GET /v2/resources/{file_id}/download",
		"GET /v2/resources/{file_id}/text-head",
		"GET /v2/resources/{file_id}/csv/rows",
		"GET /v2/resources/{file_id}",
		"PATCH /v2/resources/{file_id}",
		"DELETE /v2/resources/{file_id}",
		"POST /v2/resources/{file_id}/restore",
		"GET /v2/resources/{file_id}/thumbnail",
		"GET /v2/resources/{file_id}/shares",
		"POST /v2/resources/{file_id}/shares",
		"DELETE /v2/resources/{file_id}/shares/{grant_id}",
		"GET /v2/share-targets",
		"POST /v2/resource-collections",
		"GET /v2/resource-collections",
		"PATCH /v2/resource-collections/{collection_id}",
		"DELETE /v2/resource-collections/{collection_id}",
		"POST /v2/resource-collections/{collection_id}/restore",
		"POST /v2/resource-collections/{collection_id}/shares",
		"GET /v2/resource-collections/{collection_id}/shares",
		"DELETE /v2/resource-collections/{collection_id}/shares/{grant_id}",
		"POST /v2/resource-collections/{collection_id}/resources",
		"GET /v2/resource-collections/{collection_id}/resources",
		"GET /v2/resource-collections/{collection_id}/download",
		"DELETE /v2/resource-collections/{collection_id}/resources/{file_id}",
		"POST /v2/runs/{run_id}/cancel",
		"POST /v2/runs/{run_id}/steer",
		"GET /v2/runs/{run_id}/artifacts",
		"GET /v2/runs/{run_id}/artifacts/download",
		"GET /v2/runs/{run_id}/artifacts/caption",
		"GET /v2/artifacts/{artifact_id}",
		"GET /v2/artifacts/{artifact_id}/download",
		"GET /v2/training/models",
		"POST /v2/training/models/{model_key}/review/suggest",
		"GET /v2/training/models/{model_key}/review/frames",
		"POST /v2/training/models/{model_key}/review/frames",
		"PATCH /v2/training/models/{model_key}/review/frames/{frame_id}",
		"GET /v2/training/models/{model_key}/review/frames/{frame_id}/image",
		"GET /v2/training/models/{model_key}/review/frames/{frame_id}/labels",
		"GET /v2/training/models/{model_key}/status",
		"POST /v2/training/models/{model_key}/sync",
		"POST /v2/training/models/{model_key}/gold-sets",
		"POST /v2/training/models/{model_key}/gold-sets/{gold_set_id}/freeze",
		"POST /v2/training/models/{model_key}/benchmark/run",
		"POST /v2/training/models/{model_key}/retrain-request",
		"POST /v2/training/model-versions/{version_id}/reject",
		"GET /v2/training/models/{model_key}/retrain-requests",
		"GET /v2/training/models/{model_key}/canary-observations",
		"GET /v2/training/jobs/{job_id}",
		"GET /v2/training/domains",
		"GET /v2/training/domains/{domain_id}/lineages",
		"GET /v2/training/lineages/{lineage_id}/versions",
	},
	user | worker: {
		"POST /v2/uploads",
		"POST /v2/bisque/search",
		"POST /v2/bisque/dataset-members",
		"POST /v2/bisque/image-annotations",
		"POST /v2/bisque/dataset-annotations",
		"POST /v2/bisque/module-run",
		"POST /v2/bisque/download",
		"POST /v2/bisque/upload",
		"POST /v2/bisque/datasets",
		"GET /v2/runs/{run_id}",
		"GET /v2/runs/{run_id}/steer",
		"GET /v2/runs/{run_id}/events",
	},
	worker: {
		"GET /v2/internal/uploads/{file_id}/render-frame",
		"GET /v2/runs/{run_id}/job",
		"GET /v2/runs/{run_id}/user-profile",
		"POST /v2/runs/{run_id}/episodic-search",
		"POST /v2/runs/{run_id}/resource-search",
		"POST /v2/runs/{run_id}/resource-resolve",
		"POST /v2/runs/{run_id}/note-search",
		"POST /v2/runs/{run_id}/note-read",
		"POST /v2/runs/{run_id}/note-append-proposals",
		"POST /v2/runs/{run_id}/lease",
		"PATCH /v2/runs/{run_id}/lease",
		"DELETE /v2/runs/{run_id}/lease",
		"POST /v2/runs/{run_id}/steer/barrier",
		"DELETE /v2/runs/{run_id}/steer/barrier",
		"POST /v2/runs/{run_id}/steer/{steer_id}/ack",
		"POST /v2/workers/heartbeat",
		"POST /v2/training/jobs/{job_id}/lease",
		"PATCH /v2/training/jobs/{job_id}/lease",
		"DELETE /v2/training/jobs/{job_id}/lease",
		"POST /v2/training/jobs/{job_id}/events",
		"PATCH /v2/training/jobs/{job_id}/status",
		"POST /v2/training/jobs/{job_id}/benchmark-result",
		"POST /v2/training/jobs/{job_id}/gold-result",
		"POST /v2/training/jobs/{job_id}/status-result",
		"GET /v2/training/models/{model_key}/resolve",
		"POST /v2/training/models/{model_key}/canary-observations",
	},
	admin: {
		"GET /v2/admin/overview",
		"GET /v2/admin/metrics",
		"POST /v2/admin/resources/reconcile",
		"GET /v2/admin/orgs",
		"POST /v2/admin/orgs",
		"GET /v2/admin/users",
		"POST /v2/admin/users",
		"PATCH /v2/admin/users/{user_id}/status",
		"DELETE /v2/admin/users/{user_id}",
		"GET /v2/admin/runs",
		"GET /v2/admin/issues",
		"POST /v2/admin/runs/{run_id}/cancel",
		"POST /v2/admin/runs/{run_id}/requeue",
		"DELETE /v2/admin/conversations/{conversation_id}",
		"POST /v2/training/model-versions/{version_id}/promote",
		"POST /v2/training/model-versions/{version_id}/rollback",
	},
	admin | worker: {
		"POST /v2/training/models/{model_key}/versions",
	},
}

// TestEveryRouteSaysWhoMayCallIt asks at the door of every route as each kind of caller, with
// both kinds of sign-in, and looks at who the handler then gets to see.
func TestEveryRouteSaysWhoMayCallIt(t *testing.T) {
	t.Parallel()
	listed := map[string]access{}
	for who, routes := range whoMayCall {
		for _, route := range routes {
			if _, twice := listed[route]; twice {
				t.Errorf("%s is listed twice", route)
			}
			listed[route] = who
		}
	}

	mem := store.NewMemoryStore()
	account := map[string]map[string]string{}
	for _, role := range []string{"researcher", "admin"} {
		email := role + "@example.org"
		if _, err := mem.CreateUser(t.Context(), domain.CreateUserInput{
			UserID: "workos:user_" + role, Email: email, Role: role, Status: "active", OrgID: "lab",
		}); err != nil {
			t.Fatal(err)
		}
		account[role] = map[string]string{
			// Without WorkOS the headers count, with it the cookie.
			"X-Ultra-User-Id": "workos:user_" + role, "X-Ultra-Role": role,
			"Cookie": testWorkOSSessionCookie(t, "user_"+role, email, "lab", role).String(),
		}
	}
	callers := []struct {
		name   string
		header map[string]string
		seen   caller
	}{
		{"a stranger", nil, caller{requestPrincipal: requestPrincipal{UserID: "local-user"}}},
		{"a user", account["researcher"], caller{requestPrincipal: requestPrincipal{UserID: "workos:user_researcher"}}},
		{"an admin", account["admin"], caller{requestPrincipal: requestPrincipal{UserID: "workos:user_admin"}}},
		{"a worker", map[string]string{"X-Ultra-Worker-Token": "w", "X-Ultra-User-Id": "ada"}, caller{requestPrincipal: requestPrincipal{UserID: "ada"}, worker: true}},
	}

	const in = http.StatusOK
	const no = http.StatusUnauthorized
	const notAdmin = http.StatusForbidden
	for _, server := range []struct {
		name        string
		workOS      bool
		workerToken string
		answers     map[access][4]int // to the callers above
	}{
		{"WorkOS", true, "w", map[access][4]int{
			user:           {no, in, in, no},
			user | worker:  {no, in, in, in},
			worker:         {no, no, no, in},
			admin:          {no, notAdmin, in, no},
			admin | worker: {no, notAdmin, in, in},
		}},
		{"local sign-in", false, "w", map[access][4]int{
			user:           {in, in, in, no},
			user | worker:  {in, in, in, in},
			worker:         {no, no, no, in},
			admin:          {in, in, in, no},
			admin | worker: {in, in, in, in},
		}},
		{"WorkOS without a worker token", true, "", map[access][4]int{
			user:           {no, in, in, no},
			user | worker:  {no, in, in, no},
			worker:         {no, in, in, no},
			admin:          {no, notAdmin, in, no},
			admin | worker: {no, notAdmin, in, no},
		}},
		{"local sign-in without a worker token", false, "", map[access][4]int{
			user:           {in, in, in, no},
			user | worker:  {in, in, in, no},
			worker:         {in, in, in, no},
			admin:          {in, in, in, no},
			admin | worker: {in, in, in, no},
		}},
	} {
		t.Run(server.name, func(t *testing.T) {
			t.Parallel()
			deps := ServerDeps{Store: mem, WorkerToken: server.workerToken}
			if server.workOS {
				deps.WorkOS = testWorkOSAuth(t, WorkOSAuthConfig{})
			}
			unseen := map[string]bool{}
			for route := range listed {
				unseen[route] = true
			}
			err := chi.Walk(NewRouter(deps).(chi.Routes), func(method, route string, _ http.Handler, middlewares ...func(http.Handler) http.Handler) error {
				name := method + " " + route
				who, ok := listed[name]
				if !ok {
					t.Errorf("%s is not in whoMayCall", name)
					return nil
				}
				delete(unseen, name)
				ask := func(header map[string]string, wrongToken bool) (int, caller) {
					var seen caller
					door := chi.Chain(middlewares...).HandlerFunc(func(_ http.ResponseWriter, r *http.Request) { seen = callerFromRequest(r) })
					req := httptest.NewRequest(method, regexp.MustCompile(`\{[^}]*\}`).ReplaceAllString(route, "x"), nil)
					for key, value := range header {
						req.Header.Set(key, value)
					}
					if wrongToken {
						req.Header.Set("X-Ultra-Worker-Token", "wrong")
					}
					rec := httptest.NewRecorder()
					door.ServeHTTP(rec, req)
					return rec.Code, seen
				}
				for i, as := range callers {
					want, wantSeen := in, caller{}
					if who != 0 {
						want = server.answers[who][i]
					}
					if who != 0 && want == in {
						wantSeen = as.seen
					}
					got, seen := ask(as.header, false)
					if got != want || seen.UserID != wantSeen.UserID || seen.worker != wantSeen.worker {
						t.Errorf("%s as %s = %d and the handler sees %+v, want %d and %+v", name, as.name, got, seen, want, wantSeen)
					}
					// A wrong token is refused, whoever else the request says it is from.
					if got, _ := ask(as.header, true); who != 0 && got != no {
						t.Errorf("%s as %s with a wrong worker token = %d, want %d", name, as.name, got, no)
					}
				}
				return nil
			})
			if err != nil {
				t.Fatal(err)
			}
			for route := range unseen {
				t.Errorf("%s is in whoMayCall but not in the router", route)
			}
		})
	}
}

func TestTheDocumentNamesTheCallersOfEveryRoute(t *testing.T) {
	t.Parallel()
	document, err := openapi3.NewLoader().LoadFromFile("../../api/openapi.yaml")
	if err != nil {
		t.Fatal(err)
	}
	for who, routes := range whoMayCall {
		want := who
		if who&admin != 0 {
			want = who&^admin | user // the document does not know roles
		}
		for _, route := range routes {
			method, path, _ := strings.Cut(route, " ")
			security := document.Security
			if own := document.Paths.Find(path).GetOperation(method).Security; own != nil {
				security = *own
			}
			var named access
			for _, credential := range security {
				if _, ok := credential["UltraWorkOSSession"]; ok {
					named |= user
				}
				if _, ok := credential["UltraWorkerToken"]; ok {
					named |= worker
				}
			}
			if named != want {
				t.Errorf("api/openapi.yaml: the security of %s is %v, want what NewRouter allows", route, security)
			}
		}
	}
}

func TestTheBodyOfARequestDoesNotSayWhoAsks(t *testing.T) {
	t.Parallel()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{Runs: runcontrol.NewService(mem, eventbus.NewMemoryBus()), Store: mem})
	req := httptest.NewRequest(http.MethodPost, "/v2/threads", strings.NewReader(`{"user_id":"ada","title":"t"}`))
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	var thread domain.ThreadRecord
	if err := json.Unmarshal(rec.Body.Bytes(), &thread); err != nil {
		t.Fatalf("decode thread: %v body=%s", err, rec.Body)
	}
	if thread.UserID != "local-user" {
		t.Fatalf("thread of %q, want the local user's", thread.UserID)
	}
}
