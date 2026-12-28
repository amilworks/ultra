package httpapi

import (
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/go-chi/chi/v5"
)

const runEventMaxPageLimit = 1000

const runEventStreamHeartbeatEvery = 15 * time.Second

const runEventStreamCatchupEvery = time.Second

type runEventsResponse struct {
	RunID  string                  `json:"run_id"`
	Count  int                     `json:"count"`
	Events []domain.RunEventRecord `json:"events"`
	// NextCursor/HasMore implement keyset pagination: when a full page is returned, NextCursor is
	// an opaque token the client passes back via ?cursor= to fetch the next page. Omitted on the
	// last page so callers can drain a large trace deterministically without hand-tracking sequence.
	NextCursor string `json:"next_cursor,omitempty"`
	HasMore    bool   `json:"has_more,omitempty"`
}

func (deps ServerDeps) handleListRunEvents(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	runID := chi.URLParam(r, "run_id")
	limit := clampLimit(parseLimit(r, 500), runEventMaxPageLimit)
	afterSequence, hasAfterSequence := parseAfterSequence(r)
	// An opaque ?cursor= (keyset convention) takes precedence over the legacy after_sequence param;
	// a malformed cursor is ignored so a stale token degrades to "from the start" rather than 400.
	if cursor := strings.TrimSpace(r.URL.Query().Get("cursor")); cursor != "" {
		if seq, ok := decodeSeqCursor(cursor); ok {
			afterSequence, hasAfterSequence = seq, true
		}
	}
	if r.URL.Query().Get("stream") == "true" {
		if _, ok := deps.runForWorkerOrUser(w, r, runID); !ok {
			return
		}
		deps.streamRunEvents(w, r, runID, afterSequence, hasAfterSequence, limit)
		return
	}
	by := callerFromRequest(r)
	var events []domain.RunEventRecord
	var err error
	switch {
	case by.worker && hasAfterSequence:
		events, err = deps.Store.ListRunEventsAfter(r.Context(), runID, afterSequence, limit)
	case by.worker:
		events, err = deps.Store.ListRunEvents(r.Context(), runID, limit)
	case hasAfterSequence:
		events, err = deps.Store.ListRunEventsAfterForUser(r.Context(), runID, by.UserID, afterSequence, limit)
	default:
		events, err = deps.Store.ListRunEventsForUser(r.Context(), runID, by.UserID, limit)
	}
	if err != nil {
		writeStoreError(w, err)
		return
	}
	resp := runEventsResponse{RunID: runID, Count: len(events), Events: events}
	// Cursor pagination applies only to FORWARD drain (after_sequence / cursor present), where the
	// page is an ascending slice keyed on sequence — a full page means more may follow, so hand back
	// an opaque cursor at the last (max) sequence. The no-cursor call returns the newest tail (a
	// convenience snapshot, not a drain), so it carries no forward cursor. A forward drain begins at
	// ?after_sequence=0. (events[last].Sequence is the max in a forward page.)
	if hasAfterSequence && limit > 0 && len(events) == limit {
		resp.NextCursor = encodeSeqCursor(events[len(events)-1].Sequence)
		resp.HasMore = true
	}
	writeJSON(w, http.StatusOK, resp)
}

func (deps ServerDeps) streamRunEvents(w http.ResponseWriter, r *http.Request, runID string, afterSequence int64, hasAfterSequence bool, limit int) {
	if deps.Bus == nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "run event stream is not configured"})
		return
	}

	events, unsubscribe := deps.Bus.SubscribeRunEvents(r.Context(), runID)
	defer unsubscribe()

	replay := []domain.RunEventRecord{}
	if hasAfterSequence {
		cursor := afterSequence
		for {
			page, err := deps.Store.ListRunEventsAfter(r.Context(), runID, cursor, limit)
			if err != nil {
				writeStoreError(w, err)
				return
			}
			nextCursor := cursor
			for _, event := range page {
				replay = append(replay, event)
				if event.Sequence > nextCursor {
					nextCursor = event.Sequence
				}
			}
			if len(page) < limit || nextCursor <= cursor {
				break
			}
			cursor = nextCursor
		}
	} else {
		var err error
		replay, err = deps.Store.ListRunEvents(r.Context(), runID, limit)
		if err != nil {
			writeStoreError(w, err)
			return
		}
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")

	sent := map[string]struct{}{}
	cursor := afterSequence
	deliver := func(event domain.RunEventRecord) bool {
		if event.RunID != runID {
			return true
		}
		key := runEventDeliveryKey(event)
		if _, ok := sent[key]; ok {
			if event.Sequence > cursor {
				cursor = event.Sequence
			}
			return true
		}
		if err := writeSSE(w, "run_event", event); err != nil {
			return false
		}
		sent[key] = struct{}{}
		if event.Sequence > cursor {
			cursor = event.Sequence
		}
		return true
	}
	catchUpFromStore := func() bool {
		for {
			pageStartCursor := cursor
			page, err := deps.Store.ListRunEventsAfter(r.Context(), runID, pageStartCursor, limit)
			if err != nil {
				_ = writeSSE(w, "error", map[string]string{"error": err.Error()})
				return false
			}
			nextCursor := pageStartCursor
			for _, event := range page {
				if !deliver(event) {
					return false
				}
				if event.Sequence > nextCursor {
					nextCursor = event.Sequence
				}
			}
			if len(page) < limit || nextCursor <= pageStartCursor {
				return true
			}
			cursor = nextCursor
		}
	}
	for _, event := range replay {
		if !deliver(event) {
			return
		}
	}

	heartbeat := time.NewTicker(runEventStreamHeartbeatEvery)
	defer heartbeat.Stop()
	catchup := time.NewTicker(runEventStreamCatchupEvery)
	defer catchup.Stop()
	for {
		select {
		case <-r.Context().Done():
			return
		case <-deps.StreamsEnd:
			return
		case event, ok := <-events:
			if !ok {
				return
			}
			if event.RunID != runID || event.Sequence <= cursor {
				continue
			}
			// Treat local fanout as a wake-up signal and deliver from the
			// store instead of writing the bus event directly. Another
			// replica may have ingested earlier sequences that never reached
			// this replica's bus; writing the bus event first would emit
			// deltas out of order and scramble streamed text. The store read
			// returns everything at or below this event's sequence in order.
			if !catchUpFromStore() {
				return
			}
		case <-catchup.C:
			if !catchUpFromStore() {
				return
			}
		case <-heartbeat.C:
			if err := writeSSE(w, "heartbeat", map[string]string{"status": "ok"}); err != nil {
				return
			}
		}
	}
}

func runEventDeliveryKey(event domain.RunEventRecord) string {
	if event.EventID != "" {
		return "event_id:" + event.EventID
	}
	if event.Sequence > 0 {
		return fmt.Sprintf("sequence:%s:%d", event.RunID, event.Sequence)
	}
	return fmt.Sprintf("fallback:%s:%s:%s:%s", event.RunID, event.EventKind, event.Message, event.TS.Format(time.RFC3339Nano))
}
