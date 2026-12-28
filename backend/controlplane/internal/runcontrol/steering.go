package runcontrol

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"regexp"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// ErrInvalidSteer marks a steering request rejected before any state change
// (empty or oversized text). Handlers map it to 400.
var ErrInvalidSteer = errors.New("invalid steering message")

type SteerRunRequest struct {
	RunID   string
	UserID  string
	SteerID string
	Text    string
	// FileIDs attach uploads to the steer. They must travel this trusted
	// channel — workers only grant filesystem authority to control-plane-
	// stamped ids, never to ids that merely appear in message text.
	FileIDs []string
}

const (
	maxSteerTextLength = 32_000
	maxSteerFileIDs    = 16
)

// steerIDPattern bounds the CLIENT-supplied idempotency id: it becomes a URL
// path segment on worker-token-authenticated requests and a primary key, so
// it must never carry slashes, dots, or anything URL-hostile.
var steerIDPattern = regexp.MustCompile(`^[A-Za-z0-9_-]{1,64}$`)

// steerFileIDPattern matches the shape run creation accepts for upload ids
// (opaque capability ids minted by the upload endpoints). Anything else is
// rejected before it can reach a worker's filesystem lookup.
var steerFileIDPattern = regexp.MustCompile(`^[A-Za-z0-9._-]{1,128}$`)

func normalizedSteerFileIDs(fileIDs []string) ([]string, error) {
	if len(fileIDs) == 0 {
		return nil, nil
	}
	seen := make(map[string]struct{}, len(fileIDs))
	normalized := make([]string, 0, len(fileIDs))
	for _, raw := range fileIDs {
		fileID := strings.TrimSpace(raw)
		if fileID == "" {
			continue
		}
		if !steerFileIDPattern.MatchString(fileID) {
			return nil, fmt.Errorf("%w: file_ids entries must match %s", ErrInvalidSteer, steerFileIDPattern)
		}
		if _, dup := seen[fileID]; dup {
			continue
		}
		seen[fileID] = struct{}{}
		normalized = append(normalized, fileID)
	}
	if len(normalized) > maxSteerFileIDs {
		return nil, fmt.Errorf("%w: at most %d files may be attached to a steer", ErrInvalidSteer, maxSteerFileIDs)
	}
	if len(normalized) == 0 {
		return nil, nil
	}
	return normalized, nil
}

// SteerRun accepts a mid-run steering message (Phase 1). The store call is
// the atomic gate: it locks the run row, verifies the run is live and the
// finalization barrier open, and commits the steer row together with its
// transcript message. Acceptance is announced with a deterministic
// steer.received event so HTTP retries and multi-tab clients converge.
func (s *Service) SteerRun(ctx context.Context, req SteerRunRequest) (domain.RunSteerMessageRecord, error) {
	text := strings.TrimSpace(req.Text)
	if text == "" {
		return domain.RunSteerMessageRecord{}, fmt.Errorf("%w: steer text is required", ErrInvalidSteer)
	}
	if len(text) > maxSteerTextLength {
		return domain.RunSteerMessageRecord{}, fmt.Errorf("%w: steer text exceeds %d characters", ErrInvalidSteer, maxSteerTextLength)
	}
	steerID := strings.TrimSpace(req.SteerID)
	if steerID == "" {
		steerID = domain.NewID("steer")
	} else if !steerIDPattern.MatchString(steerID) {
		return domain.RunSteerMessageRecord{}, fmt.Errorf("%w: steer_id must match %s", ErrInvalidSteer, steerIDPattern)
	}
	fileIDs, err := normalizedSteerFileIDs(req.FileIDs)
	if err != nil {
		return domain.RunSteerMessageRecord{}, err
	}
	run, err := s.store.GetRun(ctx, req.RunID)
	if err != nil {
		return domain.RunSteerMessageRecord{}, err
	}
	// Notes runs carry an immutable, server-authored access scope. Live steering
	// would let a later user message withdraw or change append consent without
	// changing that sealed authority, so the browser must queue a follow-up turn
	// instead. Key presence is intentionally fail-closed for malformed legacy
	// metadata, matching the rest of the Notes privacy boundary.
	if domain.RunHasNoteAccessSelection(run) {
		return domain.RunSteerMessageRecord{}, store.ErrSteeringClosed
	}
	record, err := s.store.CreateRunSteerMessage(ctx, domain.CreateRunSteerMessageInput{
		SteerID:   steerID,
		RunID:     run.RunID,
		ThreadID:  run.ThreadID,
		UserID:    req.UserID,
		MessageID: domain.NewID("msg"),
		Content:   text,
		FileIDs:   fileIDs,
	})
	if err != nil {
		return domain.RunSteerMessageRecord{}, err
	}
	s.appendSteerLifecycleEvent(ctx, run.RunID, run.ThreadID, record, domain.EventSteerReceived, "Steering message received.")
	return record, nil
}

func (s *Service) ListRunSteerMessages(ctx context.Context, runID string) ([]domain.RunSteerMessageRecord, error) {
	records, err := s.store.ListRunSteerMessages(ctx, runID)
	if err != nil {
		return nil, err
	}
	// Read-repair: the terminal sweep is otherwise one-shot — if its store
	// call failed during terminal processing, accepted steers would sit
	// pending forever with no event. Any read of a terminal run's steers
	// re-runs the idempotent sweep.
	hasPending := false
	for _, record := range records {
		if record.Status == domain.RunSteerStatusPending {
			hasPending = true
			break
		}
	}
	if hasPending {
		if run, err := s.store.GetRun(ctx, runID); err == nil && run.Status.Finished() {
			s.sweepMissedSteerMessages(ctx, runID, run.Status)
			return s.store.ListRunSteerMessages(ctx, runID)
		}
	}
	return records, nil
}

type AckRunSteerRequest struct {
	RunID    string
	SteerID  string
	WorkerID string
}

// AckRunSteerMessage records that the worker injected the steer into the
// running agent loop. Idempotent: only the first ack flips pending → applied
// and emits steer.applied; retries (including after lost HTTP responses)
// return the stored record unchanged.
func (s *Service) AckRunSteerMessage(ctx context.Context, req AckRunSteerRequest) (domain.RunSteerMessageRecord, error) {
	record, changed, err := s.store.MarkRunSteerMessageApplied(ctx, req.RunID, req.SteerID, domain.Now())
	if err != nil {
		return domain.RunSteerMessageRecord{}, err
	}
	if changed {
		s.appendSteerLifecycleEvent(ctx, req.RunID, record.ThreadID, record, domain.EventSteerApplied, "Steering message applied to the running agent.")
	}
	return record, nil
}

// CloseRunSteerBarrier is the worker's finalization gate: after it returns,
// new steers are rejected (clients fall back to Phase 0 queueing) and every
// steer accepted before it is either already applied or in the returned
// pending list — the worker applies those in one final continuation, so an
// accepted steer can never silently miss the run.
func (s *Service) CloseRunSteerBarrier(ctx context.Context, runID string) ([]domain.RunSteerMessageRecord, error) {
	return s.store.CloseRunSteerBarrier(ctx, runID, domain.Now())
}

// ReopenRunSteerBarrier re-arms steer acceptance for a fresh attempt. The
// worker calls it at run start: a pure JetStream redelivery (crash during the
// finalization window, no RequeueRun involved) would otherwise inherit a
// closed barrier and 409 every steer for the whole retried attempt.
func (s *Service) ReopenRunSteerBarrier(ctx context.Context, runID string) error {
	run, err := s.store.GetRun(ctx, runID)
	if err != nil {
		return err
	}
	if run.Status.Finished() {
		return store.ErrConflict
	}
	return s.store.OpenRunSteerBarrier(ctx, runID)
}

// sweepMissedSteerMessages marks leftover pending steers at run-terminal
// time. For succeeded runs the barrier protocol makes leftovers impossible,
// so finding one is an invariant violation worth shouting about; failed and
// canceled runs legitimately strand steers (the transcript still carries
// them into the next turn). Never fails terminal processing.
func (s *Service) sweepMissedSteerMessages(ctx context.Context, runID string, endedAs domain.RunStatus) {
	missed, err := s.store.MarkPendingRunSteerMessagesMissed(ctx, runID, domain.Now())
	if err != nil {
		slog.Error("steer terminal sweep failed", "run_id", runID, "error", err)
		return
	}
	for _, record := range missed {
		if endedAs == domain.RunStatusSucceeded {
			slog.Error(
				"steer barrier invariant violated: pending steer at successful completion",
				"run_id", runID,
				"steer_id", record.SteerID,
			)
		}
		s.appendSteerLifecycleEvent(ctx, runID, record.ThreadID, record, domain.EventSteerMissed, "Run ended before this steering message was read.")
	}
}

// appendSteerLifecycleEvent stores a steer event and fans it out to stream
// watchers. Best-effort by design: the durable steer/messages rows are the
// source of truth; a lost event only degrades live UI feedback.
func (s *Service) appendSteerLifecycleEvent(
	ctx context.Context,
	runID string,
	threadID string,
	record domain.RunSteerMessageRecord,
	eventKind string,
	message string,
) {
	eventID := fmt.Sprintf("evt_%s_steer_%s_%s", runID, record.SteerID, strings.TrimPrefix(eventKind, "steer."))
	event, err := s.appendControlEvent(ctx, domain.AppendRunEventInput{
		EventID:   eventID,
		RunID:     runID,
		ThreadID:  threadID,
		EventKind: eventKind,
		EventType: "run",
		Level:     "info",
		Message:   message,
		Payload: domain.JSONMap{
			"steer_id":   record.SteerID,
			"message_id": record.MessageID,
			"status":     record.Status,
			"text":       record.Content,
		},
	})
	if err != nil {
		slog.Error("steer lifecycle event append failed", "run_id", runID, "event_id", eventID, "error", err)
		return
	}
	_ = s.bus.PublishRunEvent(ctx, event)
}
