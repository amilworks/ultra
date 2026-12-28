package httpapi

import (
	"errors"
	"fmt"
	"net/http"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/go-chi/chi/v5"
)

type createRunRequest struct {
	Goal                  string                 `json:"goal"`
	RemoteMutationIntents []string               `json:"remote_mutation_intents"`
	Messages              []domain.ThreadMessage `json:"messages"`
	FileIDs               []string               `json:"file_ids"`
	ResourceURIs          []string               `json:"resource_uris"`
	DatasetURIs           []string               `json:"dataset_uris"`
	SelectedToolNames     []string               `json:"selected_tool_names"`
	KnowledgeContext      map[string]any         `json:"knowledge_context"`
	WorkflowHint          map[string]any         `json:"workflow_hint"`
	SelectionContext      map[string]any         `json:"selection_context"`
	ReasoningMode         string                 `json:"reasoning_mode"`
	Budgets               map[string]any         `json:"budgets"`
	Benchmark             map[string]any         `json:"benchmark"`
	ResourceDescriptors   []domain.JSONMap       `json:"resource_descriptors"`
	IdempotencyKey        string                 `json:"idempotency_key"`
	Metadata              map[string]any         `json:"metadata"`
}

type cancelRunRequest struct {
	Reason   string         `json:"reason"`
	Metadata map[string]any `json:"metadata"`
}

func (deps ServerDeps) handleCreateRun(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	var req createRunRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	principal := principalFromRequest(r)
	remoteMutationIntents, valid := domain.ParseRemoteMutationIntents(req.RemoteMutationIntents)
	if !valid {
		writeError(w, http.StatusBadRequest, errors.New("remote_mutation_intents contains an unsupported operation"))
		return
	}
	threadID := chi.URLParam(r, "thread_id")
	if _, err := deps.Store.GetThreadForUser(r.Context(), threadID, principal.UserID); err != nil {
		writeStoreError(w, err)
		return
	}
	idempotencyKey := idempotencyKeyFromRequest(r, req.IdempotencyKey)
	rawSelectionContext := domain.JSONMap(req.SelectionContext)
	requestedNoteScope, noteAccessPresent, noteAccessValid := domain.ParseNoteAccessScope(rawSelectionContext)
	if !noteAccessValid {
		writeError(w, http.StatusBadRequest, errors.New("selection_context.note_access is invalid"))
		return
	}
	selectionContext := rawSelectionContext
	idempotentNoteReplay := false
	if noteAccessPresent && idempotencyKey != "" {
		existing, found, err := deps.Runs.FindRunByIdempotencyKey(
			r.Context(), threadID, principal.UserID, idempotencyKey,
		)
		if err != nil {
			writeStoreError(w, err)
			return
		}
		if found {
			storedScope, stored := domain.NoteAccessScopeFromRun(existing)
			if !stored || !domain.NoteAccessRequestMatchesStoredScope(requestedNoteScope, storedScope) {
				writeStoreError(w, store.ErrConflict)
				return
			}
			// The first create sealed owner-authorized Note revisions into the
			// run. Reuse that canonical capability before any mutable Note lookup
			// so a retry remains valid after an edit or hard delete.
			selectionContext = domain.CanonicalNoteAccessSelection(rawSelectionContext, storedScope)
			idempotentNoteReplay = true
		}
	}
	if noteAccessPresent {
		if fields := incompatibleNoteAccessSelections(req); len(fields) > 0 {
			writeError(w, http.StatusBadRequest, fmt.Errorf(
				"selection_context.note_access cannot be combined with %s",
				strings.Join(fields, ", "),
			))
			return
		}
		if !idempotentNoteReplay && !deps.noteModelFeatures.readEnabled {
			writeError(w, http.StatusServiceUnavailable, errors.New("model Notes access is disabled"))
			return
		}
		if !idempotentNoteReplay {
			authorized, _, err := deps.authorizeRunNoteSelection(
				r.Context(), principal.UserID, rawSelectionContext,
			)
			if err != nil {
				if errors.Is(err, store.ErrNotFound) || errors.Is(err, store.ErrNoteRevisionConflict) {
					writeNoteStoreError(w, err)
				} else {
					writeError(w, http.StatusBadRequest, err)
				}
				return
			}
			selectionContext = authorized
		}
	}
	req.SelectionContext = map[string]any(selectionContext)
	req.FileIDs = uniqueTrimmedStringValues(req.FileIDs)
	var selectedResources []domain.ResourceRecord
	if len(req.FileIDs) > 0 {
		authorized, resources, err := authorizeRunFileIDs(r.Context(), deps.Store, principal, req.FileIDs)
		if err != nil {
			writeStoreError(w, err)
			return
		}
		req.FileIDs = authorized
		selectedResources = resources
	}
	req.ResourceDescriptors = withAuthorizedSelectedResourceDescriptors(
		req.ResourceDescriptors, selectedResources,
	)
	bisqueSessionID, bisqueAccountBinding, bound := deps.bisqueRunBindingFromRequest(r, principal)
	if !bound {
		// No durable BisQue account is linked, so a remote mutation cannot be
		// authorized for this run. Start the run WITHOUT the mutation capability
		// instead of failing the whole chat turn at creation — a mutating BisQue
		// tool call then returns a clean, actionable "link an account" error at
		// tool time, exactly as it did before run-create gained this gate.
		remoteMutationIntents = nil
	}
	run, err := deps.Runs.CreateRun(r.Context(), runcontrol.CreateRunRequest{
		ThreadID:                   threadID,
		UserID:                     principal.UserID,
		Goal:                       req.Goal,
		RemoteMutationIntents:      remoteMutationIntents,
		Messages:                   req.Messages,
		FileIDs:                    req.FileIDs,
		ResourceURIs:               req.ResourceURIs,
		DatasetURIs:                req.DatasetURIs,
		SelectedToolNames:          req.SelectedToolNames,
		KnowledgeContext:           domain.JSONMap(req.KnowledgeContext),
		WorkflowHint:               domain.JSONMap(req.WorkflowHint),
		SelectionContext:           domain.JSONMap(req.SelectionContext),
		ReasoningMode:              req.ReasoningMode,
		Budgets:                    domain.JSONMap(req.Budgets),
		Benchmark:                  domain.JSONMap(req.Benchmark),
		ResourceDescriptors:        req.ResourceDescriptors,
		BisqueAccountBinding:       bisqueAccountBinding,
		BisqueSessionID:            bisqueSessionID,
		ModelNotesProposalsEnabled: noteAccessPresent && deps.noteModelFeatures.proposalsAvailable(),
		IdempotencyKey:             idempotencyKey,
		Metadata:                   metadataWithPrincipal(domain.JSONMap(req.Metadata), principal),
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, run)
}

func incompatibleNoteAccessSelections(req createRunRequest) []string {
	fields := make([]string, 0, 7)
	if len(req.FileIDs) > 0 {
		fields = append(fields, "file_ids")
	}
	if len(req.ResourceURIs) > 0 || len(req.ResourceDescriptors) > 0 {
		fields = append(fields, "resource selections")
	}
	if len(req.DatasetURIs) > 0 {
		fields = append(fields, "dataset_uris")
	}
	if len(req.KnowledgeContext) > 0 {
		fields = append(fields, "knowledge_context")
	}
	if len(req.WorkflowHint) > 0 {
		fields = append(fields, "workflow_hint")
	}
	if len(req.SelectedToolNames) > 0 {
		fields = append(fields, "selected_tool_names")
	}
	return fields
}

func idempotencyKeyFromRequest(r *http.Request, bodyValue string) string {
	if token := strings.TrimSpace(r.Header.Get("Idempotency-Key")); token != "" {
		return token
	}
	return strings.TrimSpace(bodyValue)
}

func (deps ServerDeps) handleGetRun(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	run, ok := deps.runForWorkerOrUser(w, r, chi.URLParam(r, "run_id"))
	if !ok {
		return
	}
	writeJSON(w, http.StatusOK, run)
}

func (deps ServerDeps) handleCancelRun(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	var req cancelRunRequest
	if !decodeOptionalJSON(w, r, &req) {
		return
	}
	runID := chi.URLParam(r, "run_id")
	principal := principalFromRequest(r)
	if _, err := deps.Store.GetRunForUser(r.Context(), runID, principal.UserID); err != nil {
		writeStoreError(w, err)
		return
	}
	run, err := deps.Runs.CancelRun(r.Context(), runcontrol.CancelRunRequest{
		RunID:    runID,
		Reason:   req.Reason,
		Metadata: domain.JSONMap(req.Metadata),
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, run)
}
