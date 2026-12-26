package runcontrol

import (
	"context"
	"errors"
	"fmt"
	"hash/fnv"
	"log/slog"
	"strings"
	"sync"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

var ErrRunEventPredecessorPending = errors.New("run event predecessor pending")

// ErrRunEventFanoutUnavailable wraps a failure to publish an already-stored
// event to the local fanout bus. The event is durably in the store, so the
// retry is cheap (dedup replays it) and the failure is transient by nature.
var ErrRunEventFanoutUnavailable = errors.New("run event fanout unavailable")

// heartbeatStatusWriteInterval bounds how often a run.heartbeat event is
// allowed to write run status to the store. Heartbeats only reassert
// "running"; worker liveness is tracked by leases, so coalescing these
// writes loses nothing except sub-15s freshness of runs.updated_at.
const heartbeatStatusWriteInterval = 15 * time.Second

const emptyFinalResponseFailureMessage = "Deep Agents worker completed without a user-visible response."

// IngestRunEvent stores an event of a run once and applies its effects. The append
// is one statement: it deduplicates by event ID (returning the stored record so a
// mutated redelivery can never win), enforces "run exists and is live" (dropping
// late events), and assigns the sequence. Duplicates replay side effects and
// fanout, because a crash between append and side effects redelivers the message.
func (s *Service) IngestRunEvent(ctx context.Context, input domain.AppendRunEventInput) (domain.RunEventRecord, error) {
	input, err := s.normalizeEmptyVisibleRunCompletion(ctx, input)
	if err != nil {
		return domain.RunEventRecord{}, err
	}
	if err := s.ensureRunEventSourcePredecessor(ctx, input); err != nil {
		return domain.RunEventRecord{}, err
	}
	if input.EventID != "" {
		lock := s.eventIDLock(input.EventID)
		lock.Lock()
		defer lock.Unlock()
	}
	event, outcome, err := s.store.AppendRunEventIfRunActive(ctx, input)
	if err != nil {
		event, outcome, err = s.resolveIngestConflict(ctx, input, err)
		if err != nil {
			return domain.RunEventRecord{}, err
		}
	}
	switch outcome {
	case store.RunEventAppendOutcomeAppended:
		if err := s.applyRunEventSideEffects(ctx, input); err != nil {
			return domain.RunEventRecord{}, err
		}
	case store.RunEventAppendOutcomeDuplicate:
		if err := s.applyRunEventSideEffects(ctx, appendInputFromEventRecord(event)); err != nil {
			return domain.RunEventRecord{}, err
		}
	default:
		return droppedRunEvent(input), nil
	}
	if err := s.bus.PublishRunEvent(ctx, event); err != nil {
		return domain.RunEventRecord{}, fmt.Errorf("%w: %v", ErrRunEventFanoutUnavailable, err)
	}
	return event, nil
}

// normalizeEmptyVisibleRunCompletion turns an invalid worker success into a
// durable failure before append. The same event ID and source sequence are
// retained, so duplicate delivery replays the stored failure and cannot mutate
// terminal state. Explicit internal/hidden runs retain their existing contract.
func (s *Service) normalizeEmptyVisibleRunCompletion(ctx context.Context, input domain.AppendRunEventInput) (domain.AppendRunEventInput, error) {
	if input.EventKind != domain.EventRunCompleted || completedRunResponseText(input) != "" {
		return input, nil
	}
	run, err := s.store.GetRun(ctx, input.RunID)
	if err != nil {
		if errors.Is(err, store.ErrNotFound) {
			return input, nil
		}
		return domain.AppendRunEventInput{}, err
	}
	if run.WorkflowKind != "deep_agents" || isInternalRunRecord(run) {
		return input, nil
	}
	payload := cloneMap(input.Payload)
	delete(payload, "response_text")
	payload["error"] = emptyFinalResponseFailureMessage
	payload["error_type"] = "AgentEmptyResponseError"
	input.EventKind = domain.EventRunFailed
	input.EventType = "run"
	input.Level = "error"
	input.Message = emptyFinalResponseFailureMessage
	input.Payload = payload
	return input, nil
}

func (s *Service) ensureRunEventSourcePredecessor(ctx context.Context, input domain.AppendRunEventInput) error {
	// The ingest worker sets the bypass after a bounded wait proves the
	// predecessor is a permanent producer-side gap: storing this event with a
	// gap beats losing it (readers order by sequence_number).
	if domain.RunEventGateBypassed(ctx) {
		return nil
	}
	if input.SourceSequence <= 1 || strings.TrimSpace(input.RunID) == "" {
		return nil
	}
	if input.EventID != "" {
		if _, found, err := s.store.GetRunEvent(ctx, input.EventID); err != nil {
			return err
		} else if found {
			return nil
		}
	}
	_, found, err := s.store.GetRunEventBySourceSequence(ctx, input.RunID, input.SourceSequence-1)
	if err != nil {
		return err
	}
	if found {
		return nil
	}
	// The predecessor is absent. Only make the caller wait (retry) for it while
	// the run is still live: a terminal or missing run will never receive the
	// predecessor, so returning ErrRunEventPredecessorPending would wedge the
	// strict partition forever. Fall through so the normal ingest path drops
	// this late event instead. GetRun runs only on this rare miss, not the
	// happy path.
	run, err := s.store.GetRun(ctx, input.RunID)
	if err != nil {
		if errors.Is(err, store.ErrNotFound) {
			return nil
		}
		return err
	}
	if run.Status.Finished() {
		return nil
	}
	return ErrRunEventPredecessorPending
}

// resolveIngestConflict turns a conflicting append into a definite outcome so
// the caller never has to retry a conflict forever (which, on a MaxAckPending=1
// partition, would wedge every run on that partition).
//   - event_id primary-key conflict (cross-replica race): the event now exists;
//     replay it as a duplicate so its side effects and fanout still run.
//   - source_sequence unique conflict: a DIFFERENT event already claimed this
//     (run_id, source_sequence) slot (e.g. an uncoordinated producer counter).
//     This event cannot be stored, so drop it (ack) rather than stall. The
//     producer-side coordination fix prevents the collision at the source; this
//     is the defensive backstop.
//   - anything else: propagate so the caller retries (now bounded).
func (s *Service) resolveIngestConflict(ctx context.Context, input domain.AppendRunEventInput, cause error) (domain.RunEventRecord, store.RunEventAppendOutcome, error) {
	if !errors.Is(cause, store.ErrConflict) {
		return domain.RunEventRecord{}, store.RunEventAppendOutcomeDropped, cause
	}
	if input.EventID != "" {
		existing, found, err := s.store.GetRunEvent(ctx, input.EventID)
		if err != nil {
			return domain.RunEventRecord{}, store.RunEventAppendOutcomeDropped, err
		}
		if found {
			return existing, store.RunEventAppendOutcomeDuplicate, nil
		}
	}
	if input.SourceSequence > 0 {
		existing, found, err := s.store.GetRunEventBySourceSequence(ctx, input.RunID, input.SourceSequence)
		if err != nil {
			return domain.RunEventRecord{}, store.RunEventAppendOutcomeDropped, err
		}
		if found {
			slog.Warn("dropping run event whose source_sequence is already claimed by a different event",
				"run_id", input.RunID,
				"event_id", input.EventID,
				"source_sequence", input.SourceSequence,
				"stored_event_id", existing.EventID)
			return domain.RunEventRecord{}, store.RunEventAppendOutcomeDropped, nil
		}
	}
	return domain.RunEventRecord{}, store.RunEventAppendOutcomeDropped, cause
}

func (s *Service) applyRunEventSideEffects(ctx context.Context, input domain.AppendRunEventInput) error {
	switch input.EventKind {
	case domain.EventRunStarted:
		if _, err := s.store.UpdateRunStatus(ctx, input.RunID, domain.RunStatusRunning, "", ""); err != nil {
			return err
		}
	case domain.EventRunHeartbeat:
		if !s.shouldWriteHeartbeatStatus(input.RunID) {
			return nil
		}
		if _, err := s.store.UpdateRunStatus(ctx, input.RunID, domain.RunStatusRunning, "", ""); err != nil {
			return err
		}
	case domain.EventRunTokenUsage:
		run, err := s.store.GetRun(ctx, input.RunID)
		if err != nil {
			if errors.Is(err, store.ErrNotFound) {
				return nil
			}
			return err
		}
		if err := s.recordRunTokenUsageDelta(ctx, run, input, false); err != nil {
			return err
		}
	case domain.EventRunCompleted:
		responseText := completedRunResponseText(input)
		completedRun, err := s.store.CompleteRun(ctx, domain.CompleteRunInput{
			RunID:        input.RunID,
			ResponseText: responseText,
		})
		if err != nil {
			return err
		}
		if err := s.ensureTerminalRunTokenUsageFinalized(ctx, completedRun, input); err != nil {
			return err
		}
		conversationTitle := stringFromPayload(input.Payload, "conversation_title")
		if conversationTitle != "" && input.ThreadID != "" {
			if _, err := s.store.ApplyGeneratedThreadTitle(ctx, domain.ApplyGeneratedThreadTitleInput{
				ThreadID:   input.ThreadID,
				RunID:      input.RunID,
				Title:      conversationTitle,
				Generation: jsonMapFromPayload(input.Payload, "title_generation"),
			}); err != nil {
				return err
			}
		}
	case domain.EventRunFailed:
		errorText := stringFromPayload(input.Payload, "error")
		if errorText == "" {
			errorText = input.Message
		}
		if _, err := s.store.UpdateRunStatus(ctx, input.RunID, domain.RunStatusFailed, "", errorText); err != nil {
			return err
		}
	case domain.EventRunCanceled:
		reason := stringFromPayload(input.Payload, "reason")
		if reason == "" {
			reason = input.Message
		}
		if _, err := s.store.UpdateRunStatus(ctx, input.RunID, domain.RunStatusCanceled, "", reason); err != nil {
			return err
		}
	case domain.EventArtifactCreated:
		if _, err := s.store.CreateArtifact(ctx, artifactInputFromEvent(input)); err != nil {
			return err
		}
	}
	if status, ended := domain.StatusAfter(input.EventKind); ended {
		s.sweepMissedSteerMessages(ctx, input.RunID, status)
	}
	return nil
}

// shouldWriteHeartbeatStatus rate-limits heartbeat-driven status writes per
// run. The first heartbeat for a run always writes (it may transition the
// run to running); later ones write at most once per interval.
func (s *Service) shouldWriteHeartbeatStatus(runID string) bool {
	now := domain.Now()
	s.heartbeatMu.Lock()
	defer s.heartbeatMu.Unlock()
	if last, ok := s.heartbeatStatusWrites[runID]; ok && now.Sub(last) < heartbeatStatusWriteInterval {
		return false
	}
	if len(s.heartbeatStatusWrites) > 4096 {
		cutoff := now.Add(-4 * heartbeatStatusWriteInterval)
		for staleRunID, last := range s.heartbeatStatusWrites {
			if last.Before(cutoff) {
				delete(s.heartbeatStatusWrites, staleRunID)
			}
		}
	}
	s.heartbeatStatusWrites[runID] = now
	return true
}

func (s *Service) recordRunTokenUsageDelta(ctx context.Context, run domain.RunRecord, input domain.AppendRunEventInput, nested bool) error {
	userID := strings.TrimSpace(run.UserID)
	if userID == "" {
		return nil
	}
	usage := input.Payload
	if nested {
		usage = jsonMapFromPayload(input.Payload, "usage")
	}
	if len(usage) == 0 {
		return nil
	}
	usageEventID := stringFromPayload(usage, "usage_event_id")
	if usageEventID == "" {
		usageEventID = stringFromPayload(input.Payload, "usage_event_id")
	}
	if usageEventID == "" {
		usageEventID = input.EventID
	}
	if usageEventID == "" {
		usageEventID = input.RunID + ":terminal_usage"
	}
	inputTokens := int64FromPayload(usage, "input_tokens")
	outputTokens := int64FromPayload(usage, "output_tokens")
	totalTokens := int64FromPayload(usage, "total_tokens")
	if totalTokens <= 0 {
		totalTokens = inputTokens + outputTokens
	}
	if totalTokens <= 0 && inputTokens <= 0 && outputTokens <= 0 {
		return nil
	}
	day := input.TS
	if day.IsZero() {
		day = domain.Now()
	}
	if nested && run.CompletedAt != nil && !run.CompletedAt.IsZero() {
		day = *run.CompletedAt
	}
	_, _, err := s.store.RecordRunTokenUsage(ctx, domain.RecordRunTokenUsageInput{
		RunID:        run.RunID,
		UsageEventID: usageEventID,
		UserID:       userID,
		Model:        stringFromPayload(usage, "model"),
		Day:          day,
		InputTokens:  inputTokens,
		OutputTokens: outputTokens,
		TotalTokens:  totalTokens,
		OccurredAt:   domain.Now(),
	})
	return err
}

func (s *Service) ensureTerminalRunTokenUsageFinalized(ctx context.Context, run domain.RunRecord, input domain.AppendRunEventInput) error {
	completedAt := domain.Now()
	if run.CompletedAt != nil && !run.CompletedAt.IsZero() {
		completedAt = *run.CompletedAt
	}
	summary, _, err := s.store.FinalizeRunTokenUsage(ctx, domain.FinalizeRunTokenUsageInput{
		RunID:       input.RunID,
		CompletedAt: completedAt,
	})
	if err != nil {
		return err
	}
	if summary.TotalTokens > 0 || summary.InputTokens > 0 || summary.OutputTokens > 0 {
		return nil
	}
	if err := s.recordRunTokenUsageDelta(ctx, run, input, true); err != nil {
		return err
	}
	_, _, err = s.store.FinalizeRunTokenUsage(ctx, domain.FinalizeRunTokenUsageInput{
		RunID:       input.RunID,
		CompletedAt: completedAt,
	})
	return err
}

func (s *Service) reconcileStoredTerminalEvent(ctx context.Context, run domain.RunRecord) (domain.RunRecord, error) {
	if run.Status.Finished() {
		return run, nil
	}
	events, err := s.store.ListRunEvents(ctx, run.RunID, 1000)
	if err != nil {
		return domain.RunRecord{}, err
	}
	for _, event := range events {
		if _, ended := domain.StatusAfter(event.EventKind); !ended {
			continue
		}
		if err := s.applyRunEventSideEffects(ctx, appendInputFromEventRecord(event)); err != nil {
			return domain.RunRecord{}, err
		}
		return s.store.GetRun(ctx, run.RunID)
	}
	return run, nil
}

func appendInputFromEventRecord(event domain.RunEventRecord) domain.AppendRunEventInput {
	return domain.AppendRunEventInput{
		EventID:        event.EventID,
		SourceSequence: event.SourceSequence,
		RunID:          event.RunID,
		ThreadID:       event.ThreadID,
		EventKind:      event.EventKind,
		EventType:      event.EventType,
		NodeName:       event.NodeName,
		TaskID:         event.TaskID,
		CheckpointID:   event.CheckpointID,
		ScopeID:        event.ScopeID,
		AgentRole:      event.AgentRole,
		Level:          event.Level,
		TS:             event.TS,
		Message:        event.Message,
		Payload:        cloneMap(event.Payload),
	}
}

func droppedRunEvent(input domain.AppendRunEventInput) domain.RunEventRecord {
	ts := input.TS
	if ts.IsZero() {
		ts = domain.Now()
	}
	eventID := input.EventID
	if eventID == "" {
		eventID = domain.NewID("event")
	}
	return domain.RunEventRecord{
		EventID:        eventID,
		SourceSequence: input.SourceSequence,
		RunID:          input.RunID,
		ThreadID:       input.ThreadID,
		EventKind:      input.EventKind,
		EventType:      input.EventType,
		NodeName:       input.NodeName,
		TaskID:         input.TaskID,
		CheckpointID:   input.CheckpointID,
		ScopeID:        input.ScopeID,
		AgentRole:      input.AgentRole,
		Level:          input.Level,
		TS:             ts,
		Message:        input.Message,
		Payload:        cloneMap(input.Payload),
	}
}

func artifactInputFromEvent(input domain.AppendRunEventInput) domain.CreateArtifactInput {
	return domain.CreateArtifactInput{
		ArtifactID:    artifactIDFromEvent(input),
		RunID:         input.RunID,
		ThreadID:      input.ThreadID,
		Kind:          fallbackString(stringFromPayload(input.Payload, "kind"), "artifact"),
		Path:          fallbackString(stringFromPayload(input.Payload, "relative_path"), fallbackString(stringFromPayload(input.Payload, "path"), stringFromPayload(input.Payload, "source_path"))),
		SourcePath:    stringFromPayload(input.Payload, "source_path"),
		PreviewPath:   stringFromPayload(input.Payload, "preview_path"),
		Title:         fallbackString(stringFromPayload(input.Payload, "title"), input.Message),
		ResultGroupID: stringFromPayload(input.Payload, "result_group_id"),
		MimeType:      stringFromPayload(input.Payload, "mime_type"),
		SizeBytes:     int64FromPayload(input.Payload, "size_bytes"),
		SHA256:        stringFromPayload(input.Payload, "sha256"),
		StorageURI:    stringFromPayload(input.Payload, "storage_uri"),
		ToolName:      stringFromPayload(input.Payload, "tool_name"),
		Category:      stringFromPayload(input.Payload, "category"),
		Metadata:      cloneMap(input.Payload),
	}
}

func artifactIDFromEvent(input domain.AppendRunEventInput) string {
	if artifactID := stringFromPayload(input.Payload, "artifact_id"); artifactID != "" {
		return artifactID
	}
	if eventID := strings.TrimSpace(input.EventID); eventID != "" {
		return "artifact_" + eventID
	}
	return ""
}

func (s *Service) eventIDLock(eventID string) *sync.Mutex {
	hash := fnv.New32a()
	_, _ = hash.Write([]byte(eventID))
	return &s.eventIDLocks[int(hash.Sum32())%len(s.eventIDLocks)]
}

func anyString(value any) string {
	if value == nil {
		return ""
	}
	if text, ok := value.(string); ok {
		return text
	}
	return fmt.Sprint(value)
}

func stringFromPayload(payload domain.JSONMap, key string) string {
	return strings.TrimSpace(anyString(payload[key]))
}

func completedRunResponseText(input domain.AppendRunEventInput) string {
	if responseText := stringFromPayload(input.Payload, "response_text"); responseText != "" {
		return responseText
	}
	return strings.TrimSpace(input.Message)
}

func jsonMapFromPayload(payload domain.JSONMap, key string) domain.JSONMap {
	switch value := payload[key].(type) {
	case domain.JSONMap:
		return value
	case map[string]any:
		return domain.JSONMap(value)
	default:
		return domain.JSONMap{}
	}
}

func int64FromPayload(payload domain.JSONMap, key string) int64 {
	switch value := payload[key].(type) {
	case int:
		return int64(value)
	case int64:
		return value
	case float64:
		return int64(value)
	case string:
		var parsed int64
		if _, err := fmt.Sscan(strings.TrimSpace(value), &parsed); err == nil {
			return parsed
		}
	}
	return 0
}
