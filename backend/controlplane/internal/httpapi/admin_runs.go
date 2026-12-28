package httpapi

import (
	"cmp"
	"fmt"
	"log/slog"
	"net/http"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/go-chi/chi/v5"
)

const adminStaleRunThreshold = 5 * time.Minute

type adminRunRecord struct {
	RunID                      string   `json:"run_id"`
	UserID                     string   `json:"user_id,omitempty"`
	ConversationID             string   `json:"conversation_id,omitempty"`
	Goal                       string   `json:"goal"`
	Status                     string   `json:"status"`
	CreatedAt                  string   `json:"created_at"`
	UpdatedAt                  string   `json:"updated_at"`
	Error                      string   `json:"error,omitempty"`
	DurationSeconds            *float64 `json:"duration_seconds,omitempty"`
	ToolNames                  []string `json:"tool_names"`
	LastEventKind              *string  `json:"last_event_kind,omitempty"`
	LastEventAt                *string  `json:"last_event_at,omitempty"`
	LastEventSequence          *int64   `json:"last_event_sequence,omitempty"`
	LastActivityAgeSeconds     *float64 `json:"last_activity_age_seconds,omitempty"`
	EventCount                 int      `json:"event_count"`
	MessageDeltaCount          int      `json:"message_delta_count"`
	ToolCallCount              int      `json:"tool_call_count"`
	ArtifactCount              int      `json:"artifact_count"`
	HeartbeatCount             int      `json:"heartbeat_count"`
	LastToolName               *string  `json:"last_tool_name,omitempty"`
	LastToolAt                 *string  `json:"last_tool_at,omitempty"`
	FirstDeltaLatency          *float64 `json:"first_delta_latency_seconds,omitempty"`
	FirstToolLatency           *float64 `json:"first_tool_latency_seconds,omitempty"`
	FirstArtifactLatency       *float64 `json:"first_artifact_latency_seconds,omitempty"`
	LeaseWorkerID              *string  `json:"lease_worker_id,omitempty"`
	LeaseExpiresAt             *string  `json:"lease_expires_at,omitempty"`
	LeaseActive                bool     `json:"lease_active"`
	LeaseExpired               bool     `json:"lease_expired"`
	LeaseSecondsRemaining      *float64 `json:"lease_seconds_remaining,omitempty"`
	LeaseLastRenewedAt         *string  `json:"lease_last_renewed_at,omitempty"`
	LeaseLastRenewedAgeSeconds *float64 `json:"lease_last_renewed_age_seconds,omitempty"`
	Stale                      bool     `json:"stale"`
	StaleReason                *string  `json:"stale_reason,omitempty"`
}

type adminRunListResponse struct {
	Count int              `json:"count"`
	Runs  []adminRunRecord `json:"runs"`
}

type adminIssueListResponse struct {
	Count  int                `json:"count"`
	Issues []adminIssueRecord `json:"issues"`
}

type adminRunActionResponse struct {
	RunID          string `json:"run_id"`
	PreviousStatus string `json:"previous_status"`
	Status         string `json:"status"`
	Updated        bool   `json:"updated"`
}

type adminConversationActionResponse struct {
	ConversationID string `json:"conversation_id"`
	UserID         string `json:"user_id"`
	Deleted        bool   `json:"deleted"`
}

func (deps ServerDeps) handleAdminRuns(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	params := r.URL.Query()
	runs, err := deps.Store.ListRuns(r.Context(), domain.RunListInput{
		UserID: strings.TrimSpace(params.Get("user_id")),
		Status: strings.TrimSpace(params.Get("status")),
		Query:  strings.TrimSpace(params.Get("q")),
		Limit:  clampLimit(parseLimit(r, 200), 1000),
		Offset: parseOffset(r),
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	runIDs := make([]string, 0, len(runs))
	for _, run := range runs {
		runIDs = append(runIDs, run.RunID)
	}
	activity, err := deps.Store.AdminRunActivity(r.Context(), runIDs)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	now := domain.Now()
	records := make([]adminRunRecord, 0, len(runs))
	for _, run := range runs {
		records = append(records, adminRunFromRun(run, diagnoseAdminRun(run, activity[run.RunID], now)))
	}
	writeJSON(w, http.StatusOK, adminRunListResponse{Count: len(records), Runs: records})
}

func (deps ServerDeps) handleAdminIssues(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	data, err := deps.loadAdminSnapshot(r.Context())
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, adminIssueListResponse{Count: data.IssueCount, Issues: take(data.Issues, clampLimit(parseLimit(r, 25), maxAdminIssues))})
}

func (deps ServerDeps) handleAdminCancelRun(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	runID := chi.URLParam(r, "run_id")
	before, err := deps.Store.GetRun(r.Context(), runID)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	after, err := deps.Runs.CancelRun(r.Context(), runcontrol.CancelRunRequest{RunID: runID, Reason: "admin cancel"})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, adminRunActionResponse{
		RunID:          runID,
		PreviousStatus: string(before.Status),
		Status:         string(after.Status),
		Updated:        before.Status != after.Status,
	})
}

func (deps ServerDeps) handleAdminRequeueRun(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	var req cancelRunRequest
	if !decodeOptionalJSON(w, r, &req) {
		return
	}
	runID := chi.URLParam(r, "run_id")
	before, err := deps.Store.GetRun(r.Context(), runID)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	reason := strings.TrimSpace(req.Reason)
	if reason == "" {
		reason = "admin requeue"
	}
	after, err := deps.Runs.RequeueRun(r.Context(), runcontrol.RequeueRunRequest{
		RunID:    runID,
		Reason:   reason,
		Metadata: domain.JSONMap(req.Metadata),
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, adminRunActionResponse{
		RunID:          runID,
		PreviousStatus: string(before.Status),
		Status:         string(after.Status),
		Updated:        true,
	})
}

// handleAdminDeleteConversation erases a chat as its owner could. An action on a run
// leaves a run event behind, an erasure leaves nothing: the log keeps who did it.
func (deps ServerDeps) handleAdminDeleteConversation(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	thread, err := deps.Store.GetThread(r.Context(), chi.URLParam(r, "conversation_id"))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	ownerID := cmp.Or(strings.TrimSpace(r.URL.Query().Get("user_id")), thread.UserID)
	if err := deps.eraseThread(r.Context(), thread.ThreadID, ownerID); err != nil {
		writeStoreError(w, err)
		return
	}
	slog.InfoContext(r.Context(), "conversation deleted by an admin",
		"conversation_id", thread.ThreadID, "user_id", ownerID,
		"admin_user_id", principalFromRequest(r).UserID)
	writeJSON(w, http.StatusOK, adminConversationActionResponse{
		ConversationID: thread.ThreadID,
		UserID:         ownerID,
		Deleted:        true,
	})
}

type adminRunDiagnostic struct {
	domain.AdminRunActivity
	LastActivityAt             time.Time
	LastActivityAgeSeconds     float64
	LeaseActive                bool
	LeaseExpired               bool
	LeaseSecondsRemaining      *float64
	LeaseLastRenewedAgeSeconds *float64
	Stale                      bool
	StaleReason                string
}

// diagnoseAdminRun says how a run is doing. It measures the lease with the clock of the store,
// which wrote it.
func diagnoseAdminRun(run domain.RunRecord, activity domain.AdminRunActivity, now time.Time) adminRunDiagnostic {
	diagnostic := adminRunDiagnostic{AdminRunActivity: activity, LastActivityAt: run.UpdatedAt}
	if activity.LastEventAt != nil {
		diagnostic.LastActivityAt = *activity.LastEventAt
	}
	age := max(0, now.Sub(diagnostic.LastActivityAt))
	diagnostic.LastActivityAgeSeconds = age.Seconds()
	if lease := activity.Lease; lease != nil {
		remaining := max(0, lease.LeaseExpiresAt.Sub(lease.ReadAt).Seconds())
		renewed := max(0, lease.ReadAt.Sub(lease.UpdatedAt).Seconds())
		diagnostic.LeaseActive, diagnostic.LeaseExpired = lease.Live(), !lease.Live()
		diagnostic.LeaseSecondsRemaining, diagnostic.LeaseLastRenewedAgeSeconds = &remaining, &renewed
	}
	switch {
	case run.Status.Finished():
	case diagnostic.LeaseExpired:
		diagnostic.StaleReason = fmt.Sprintf("Run lease expired %s ago for worker %s.",
			formatAdminDuration(activity.Lease.ReadAt.Sub(activity.Lease.LeaseExpiresAt)), activity.Lease.WorkerID)
	case age >= adminStaleRunThreshold && activity.LastEventAt != nil:
		diagnostic.StaleReason = fmt.Sprintf("No worker event for %s; latest event was %s.", formatAdminDuration(age), activity.LastEventKind)
	case age >= adminStaleRunThreshold:
		diagnostic.StaleReason = fmt.Sprintf("No worker event for %s.", formatAdminDuration(age))
	}
	diagnostic.Stale = diagnostic.StaleReason != ""
	return diagnostic
}

func leaseTimeFields(lease *domain.RunLeaseRecord) (workerID *string, expiresAt *string, lastRenewedAt *string) {
	if lease == nil {
		return nil, nil, nil
	}
	workerID = stringPtr(lease.WorkerID)
	if !lease.LeaseExpiresAt.IsZero() {
		formatted := lease.LeaseExpiresAt.UTC().Format(time.RFC3339Nano)
		expiresAt = &formatted
	}
	if !lease.UpdatedAt.IsZero() {
		formatted := lease.UpdatedAt.UTC().Format(time.RFC3339Nano)
		lastRenewedAt = &formatted
	}
	return workerID, expiresAt, lastRenewedAt
}

func formatAdminDuration(duration time.Duration) string {
	if duration < time.Minute {
		return fmt.Sprintf("%.0fs", duration.Seconds())
	}
	if duration < time.Hour {
		return fmt.Sprintf("%.1fm", duration.Minutes())
	}
	return fmt.Sprintf("%.1fh", duration.Hours())
}

func runLatencySeconds(run domain.RunRecord, event *time.Time) *float64 {
	if event == nil {
		return nil
	}
	latency := max(0, event.Sub(run.CreatedAt).Seconds())
	return &latency
}

func adminRunFromRun(run domain.RunRecord, diagnostic adminRunDiagnostic) adminRunRecord {
	leaseWorkerID, leaseExpiresAt, leaseLastRenewedAt := leaseTimeFields(diagnostic.Lease)
	return adminRunRecord{
		RunID:                      run.RunID,
		UserID:                     run.UserID,
		ConversationID:             run.ThreadID,
		Goal:                       run.Goal,
		Status:                     string(run.Status),
		CreatedAt:                  run.CreatedAt.UTC().Format(time.RFC3339Nano),
		UpdatedAt:                  run.UpdatedAt.UTC().Format(time.RFC3339Nano),
		Error:                      run.Error,
		DurationSeconds:            runDurationSeconds(run),
		ToolNames:                  metadataStringSlice(run.Metadata["selected_tool_names"]),
		LastEventKind:              stringPtr(diagnostic.LastEventKind),
		LastEventAt:                stringPtr(timePtrString(diagnostic.LastEventAt)),
		LastEventSequence:          diagnostic.LastEventSequence,
		LastActivityAgeSeconds:     &diagnostic.LastActivityAgeSeconds,
		EventCount:                 diagnostic.EventCount,
		MessageDeltaCount:          diagnostic.MessageDeltaCount,
		ToolCallCount:              diagnostic.ToolCallCount,
		ArtifactCount:              diagnostic.ArtifactCount,
		HeartbeatCount:             diagnostic.HeartbeatCount,
		LastToolName:               stringPtr(diagnostic.LastToolName),
		LastToolAt:                 stringPtr(timePtrString(diagnostic.LastToolAt)),
		FirstDeltaLatency:          runLatencySeconds(run, diagnostic.FirstDeltaAt),
		FirstToolLatency:           runLatencySeconds(run, diagnostic.FirstToolAt),
		FirstArtifactLatency:       runLatencySeconds(run, diagnostic.FirstArtifactAt),
		LeaseWorkerID:              leaseWorkerID,
		LeaseExpiresAt:             leaseExpiresAt,
		LeaseActive:                diagnostic.LeaseActive,
		LeaseExpired:               diagnostic.LeaseExpired,
		LeaseSecondsRemaining:      diagnostic.LeaseSecondsRemaining,
		LeaseLastRenewedAt:         leaseLastRenewedAt,
		LeaseLastRenewedAgeSeconds: diagnostic.LeaseLastRenewedAgeSeconds,
		Stale:                      diagnostic.Stale,
		StaleReason:                stringPtr(diagnostic.StaleReason),
	}
}

func runDurationSeconds(run domain.RunRecord) *float64 {
	if run.StartedAt == nil || run.CompletedAt == nil {
		return nil
	}
	seconds := run.CompletedAt.Sub(*run.StartedAt).Seconds()
	return &seconds
}
