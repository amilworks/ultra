package httpapi

import (
	"context"
	"net/http"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/go-chi/chi/v5"
)

type createThreadRequest struct {
	Title           string                 `json:"title"`
	Metadata        map[string]any         `json:"metadata"`
	InitialMessages []domain.ThreadMessage `json:"initial_messages"`
}

type upsertThreadRequest struct {
	Title    string         `json:"title"`
	Metadata map[string]any `json:"metadata"`
}

type listThreadsResponse struct {
	Count      int                   `json:"count"`
	TotalCount int                   `json:"total_count"`
	Limit      int                   `json:"limit"`
	Offset     int                   `json:"offset"`
	HasMore    bool                  `json:"has_more"`
	Threads    []domain.ThreadRecord `json:"threads"`
}

type threadMessagesResponse struct {
	ThreadID string                 `json:"thread_id"`
	Count    int                    `json:"count"`
	Messages []domain.ThreadMessage `json:"messages"`
	// Pagination (present only when ?limit/?before is used): NextCursor is the oldest message id in
	// this page — pass it back as ?before to load the previous (older) page. HasMore is false on the
	// first/oldest page. Absent when the endpoint returns the full thread (no pagination params).
	NextCursor string `json:"next_cursor,omitempty"`
	HasMore    bool   `json:"has_more,omitempty"`
}

func (deps ServerDeps) handleListThreads(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	principal := principalFromRequest(r)
	limit := clampLimit(parseLimit(r, 100), 500)
	offset := parseOffset(r)
	status := strings.TrimSpace(r.URL.Query().Get("status"))
	if status == "" {
		status = string(domain.ThreadStatusActive)
	}
	page, err := deps.Store.ListThreadsForUser(r.Context(), principal.UserID, limit, offset, status)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	writeJSON(w, http.StatusOK, listThreadsResponse{
		Count:      len(page.Threads),
		TotalCount: page.TotalCount,
		Limit:      page.Limit,
		Offset:     page.Offset,
		HasMore:    page.Offset+len(page.Threads) < page.TotalCount,
		Threads:    page.Threads,
	})
}

func (deps ServerDeps) handleCreateThread(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	var req createThreadRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	principal := principalFromRequest(r)
	thread, err := deps.Runs.CreateThread(r.Context(), runcontrol.CreateThreadRequest{
		UserID:          principal.UserID,
		Title:           req.Title,
		Metadata:        metadataWithPrincipal(domain.JSONMap(req.Metadata), principal),
		InitialMessages: req.InitialMessages,
	})
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	writeJSON(w, http.StatusOK, thread)
}

func (deps ServerDeps) handleGetThread(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	principal := principalFromRequest(r)
	thread, err := deps.Store.GetThreadForUser(r.Context(), chi.URLParam(r, "thread_id"), principal.UserID)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, thread)
}

func (deps ServerDeps) handleUpsertThread(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	var req upsertThreadRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	principal := principalFromRequest(r)
	thread, err := deps.Store.UpdateThreadForUser(r.Context(), domain.UpdateThreadInput{
		ThreadID: chi.URLParam(r, "thread_id"),
		UserID:   principal.UserID,
		Title:    req.Title,
		Metadata: metadataWithPrincipal(domain.JSONMap(req.Metadata), principal),
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, thread)
}

func (deps ServerDeps) handleDeleteThread(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	principal := principalFromRequest(r)
	if err := deps.eraseThread(r.Context(), chi.URLParam(r, "thread_id"), principal.UserID); err != nil {
		writeStoreError(w, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// eraseThread removes a conversation of this owner for good: its rows, everything
// derived from them, and the files of its runs.
//
// True erasure, not concealment. This used to soft delete, which removed no
// rows and left the whole transcript readable in metadata.frontend_state
// while the dialog told the user it had been removed from storage.
func (deps ServerDeps) eraseThread(ctx context.Context, threadID string, ownerID string) error {
	erased, err := deps.Store.HardDeleteThreadForUser(ctx, threadID, ownerID)
	if err != nil {
		return err
	}
	deps.removeRunFiles(ctx, erased)
	return nil
}

func (deps ServerDeps) handleListThreadMessages(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	threadID := chi.URLParam(r, "thread_id")
	principal := principalFromRequest(r)
	limit := parseLimitParam(r, "limit", 0)
	before := strings.TrimSpace(r.URL.Query().Get("before"))
	// Back-compat: with no pagination params, return the full thread (current behavior). With ?limit
	// (and optional ?before) the client gets a "load earlier" page + a cursor for infinite scroll-up.
	if limit <= 0 && before == "" {
		messages, err := deps.Store.ListThreadMessagesForUser(r.Context(), threadID, principal.UserID)
		if err != nil {
			writeStoreError(w, err)
			return
		}
		writeJSON(w, http.StatusOK, threadMessagesResponse{ThreadID: threadID, Count: len(messages), Messages: messages})
		return
	}
	page, hasMore, err := deps.Store.ListThreadMessagePageForUser(r.Context(), threadID, principal.UserID, before, limit)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	resp := threadMessagesResponse{ThreadID: threadID, Count: len(page), Messages: page, HasMore: hasMore}
	if hasMore && len(page) > 0 {
		resp.NextCursor = page[0].MessageID // oldest in this page → pass as ?before for the next-older page
	}
	writeJSON(w, http.StatusOK, resp)
}
