package httpapi

import (
	"errors"
	"net/http"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/go-chi/chi/v5"
)

type steerRunRequest struct {
	SteerID string   `json:"steer_id"`
	Text    string   `json:"text"`
	FileIDs []string `json:"file_ids"`
}

type ackRunSteerRequest struct {
	WorkerID string `json:"worker_id"`
}

// handleSteerRun accepts a mid-run steering message from the run's owner.
// 409 with code "steering_closed" means the run is Notes-scoped, terminal, or
// finalizing — the client falls back to Phase 0 queueing.
func (deps ServerDeps) handleSteerRun(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	var req steerRunRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	runID := chi.URLParam(r, "run_id")
	principal := principalFromRequest(r)
	if _, err := deps.Store.GetRunForUser(r.Context(), runID, principal.UserID); err != nil {
		writeStoreError(w, err)
		return
	}
	record, err := deps.Runs.SteerRun(r.Context(), runcontrol.SteerRunRequest{
		RunID:   runID,
		UserID:  principal.UserID,
		SteerID: req.SteerID,
		Text:    req.Text,
		FileIDs: req.FileIDs,
	})
	if err != nil {
		if errors.Is(err, runcontrol.ErrInvalidSteer) {
			writeError(w, http.StatusBadRequest, err)
			return
		}
		if errors.Is(err, store.ErrSteeringClosed) {
			writeJSON(w, http.StatusConflict, map[string]string{
				"error": err.Error(),
				"code":  "steering_closed",
			})
			return
		}
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, record)
}

func (deps ServerDeps) handleListRunSteerMessages(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	runID := chi.URLParam(r, "run_id")
	if _, ok := deps.runForWorkerOrUser(w, r, runID); !ok {
		return
	}
	records, err := deps.Runs.ListRunSteerMessages(r.Context(), runID)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	if records == nil {
		records = []domain.RunSteerMessageRecord{}
	}
	writeJSON(w, http.StatusOK, map[string]any{"steer_messages": records})
}

// handleCloseRunSteerBarrier atomically stops steer acceptance for a finalizing
// run and returns the still-pending steers the worker must apply before its
// terminal event.
func (deps ServerDeps) handleCloseRunSteerBarrier(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	runID := chi.URLParam(r, "run_id")
	if _, ok := deps.runForWorkerOrUser(w, r, runID); !ok {
		return
	}
	pending, err := deps.Runs.CloseRunSteerBarrier(r.Context(), runID)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	if pending == nil {
		pending = []domain.RunSteerMessageRecord{}
	}
	writeJSON(w, http.StatusOK, map[string]any{"pending": pending})
}

// handleReopenRunSteerBarrier lets a fresh attempt (JetStream redelivery
// without a control-plane requeue) re-arm steer acceptance that the crashed
// attempt's finalization barrier closed.
func (deps ServerDeps) handleReopenRunSteerBarrier(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	runID := chi.URLParam(r, "run_id")
	if _, ok := deps.runForWorkerOrUser(w, r, runID); !ok {
		return
	}
	if err := deps.Runs.ReopenRunSteerBarrier(r.Context(), runID); err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "open"})
}

func (deps ServerDeps) handleAckRunSteerMessage(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	runID := chi.URLParam(r, "run_id")
	if _, ok := deps.runForWorkerOrUser(w, r, runID); !ok {
		return
	}
	var req ackRunSteerRequest
	if !decodeOptionalJSON(w, r, &req) {
		return
	}
	record, err := deps.Runs.AckRunSteerMessage(r.Context(), runcontrol.AckRunSteerRequest{
		RunID:    runID,
		SteerID:  chi.URLParam(r, "steer_id"),
		WorkerID: req.WorkerID,
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, record)
}
