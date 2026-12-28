package runcontrol

import (
	"context"
	"errors"
	"log/slog"
	"maps"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
)

// jobForRun builds the job message of a run from the stored run, the first time as
// well as for every repetition. additions belong to this one message; they never
// replace what the run stores.
func jobForRun(run domain.RunRecord, messages []domain.ThreadMessage, dispatchID string, additions domain.JSONMap) eventbus.Job {
	metadata := cloneMap(additions)
	maps.Copy(metadata, run.Metadata)
	return eventbus.Job{
		RunID:                 run.RunID,
		DispatchID:            dispatchID,
		ThreadID:              run.ThreadID,
		UserID:                run.UserID,
		Goal:                  run.Goal,
		WorkflowKind:          run.WorkflowKind,
		RemoteMutationIntents: storedRemoteMutationIntents(run),
		Messages:              copyMessages(messages),
		FileIDs:               metadataStringSlice(run.Metadata["file_ids"]),
		ResourceURIs:          metadataStringSlice(run.Metadata["resource_uris"]),
		DatasetURIs:           metadataStringSlice(run.Metadata["dataset_uris"]),
		SelectedToolNames:     metadataStringSlice(run.Metadata["selected_tool_names"]),
		KnowledgeContext:      metadataJSONMap(run.Metadata["knowledge_context"]),
		WorkflowHint:          metadataJSONMap(run.Metadata["workflow_hint"]),
		SelectionContext:      metadataJSONMap(run.Metadata["selection_context"]),
		ReasoningMode:         strings.TrimSpace(anyString(run.Metadata["reasoning_mode"])),
		Budgets:               metadataJSONMap(run.Metadata["budgets"]),
		Benchmark:             metadataJSONMap(run.Metadata["benchmark"]),
		ResourceDescriptors:   metadataJSONMaps(run.Metadata["resource_descriptors"]),
		EarlierFiles:          metadataJSONMaps(run.Metadata["earlier_files"]),
		Metadata:              metadata,
	}
}

func (s *Service) appendAcceptedRunEvent(ctx context.Context, run domain.RunRecord, recoveredDispatch bool) (domain.RunEventRecord, error) {
	payload := domain.JSONMap{"status": string(run.Status), "workflow_kind": run.WorkflowKind}
	if recoveredDispatch {
		payload["recovered_dispatch"] = true
	}
	return s.appendControlEvent(ctx, domain.AppendRunEventInput{
		EventID: acceptedRunEventID(run.RunID),
		// The first event of every run: the worker's own count goes on from it.
		SourceSequence: 1,
		RunID:          run.RunID,
		ThreadID:       run.ThreadID,
		EventKind:      domain.EventRunAccepted,
		Message:        "Run accepted.",
		Payload:        payload,
	})
}

func runJobDispatched(run domain.RunRecord) bool {
	if run.Metadata == nil {
		return false
	}
	switch value := run.Metadata["job_dispatched_at"].(type) {
	case string:
		return strings.TrimSpace(value) != ""
	case time.Time:
		return !value.IsZero()
	case bool:
		return value
	default:
		return value != nil
	}
}

// markRunJobDispatched stores that the queue has the run. The run goes on without the mark:
// at worst it is sent again, and then still only one worker gets its lease.
func (s *Service) markRunJobDispatched(ctx context.Context, run domain.RunRecord) domain.RunRecord {
	marked, err := s.store.MarkRunDispatched(ctx, run.RunID, domain.Now())
	if err != nil {
		slog.WarnContext(ctx, "run sent, but not marked as sent, it may be sent again", "run_id", run.RunID, "error", err)
		return run
	}
	return marked
}

// runJobDispatchedAt extracts the last time a job for this run was handed to
// the queue, falling back to the run's UpdatedAt when the metadata is absent.
func runJobDispatchedAt(run domain.RunRecord) time.Time {
	if run.Metadata != nil {
		if raw, ok := run.Metadata["job_dispatched_at"]; ok {
			if text, ok := raw.(string); ok {
				if parsed, err := time.Parse(time.RFC3339Nano, strings.TrimSpace(text)); err == nil {
					return parsed
				}
			}
		}
	}
	return run.UpdatedAt
}

// publishRunJob sends the job of a run to the workers. A chat that is too long for one
// message stays here, and the worker that takes the run asks for it (RunJob). The messages of
// an internal run have to travel, because the thread does not hold them.
func (s *Service) publishRunJob(ctx context.Context, run domain.RunRecord, job eventbus.Job) error {
	err := s.bus.PublishJob(ctx, job)
	if errors.Is(err, eventbus.ErrMessageTooLarge) && !isInternalRunRecord(run) {
		slog.Info("run job sent without its messages", "run_id", job.RunID, "messages", len(job.Messages), "reason", err)
		job.Messages, job.MessagesOmitted = nil, true
		err = s.bus.PublishJob(ctx, job)
	}
	if errors.Is(err, eventbus.ErrMessageTooLarge) {
		slog.Warn("run job refused", "run_id", job.RunID, "error", err)
		return ErrJobTooLarge
	}
	return err
}

func storedRemoteMutationIntents(run domain.RunRecord) []domain.RemoteMutationIntent {
	intents, valid := domain.RemoteMutationIntentsFromMetadata(run.Metadata)
	if !valid {
		return nil
	}
	return intents
}

func storedRemoteMutationIntentsMatch(run domain.RunRecord, requested []domain.RemoteMutationIntent) bool {
	stored, valid := domain.RemoteMutationIntentsFromMetadata(run.Metadata)
	if !valid || len(stored) != len(requested) {
		return false
	}
	for index := range stored {
		if stored[index] != requested[index] {
			return false
		}
	}
	return true
}
