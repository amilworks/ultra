package runcontrol

import (
	"context"
	"errors"
	"fmt"
	"hash/fnv"
	"log/slog"
	"maps"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

type Store interface {
	CreateThread(context.Context, domain.CreateThreadInput) (domain.ThreadRecord, error)
	UpdateThreadForUser(context.Context, domain.UpdateThreadInput) (domain.ThreadRecord, error)
	// Says whose files are left on disk, for the caller to delete.
	HardDeleteThreadForUser(context.Context, string, string) (domain.ErasedThread, error)
	ApplyGeneratedThreadTitle(context.Context, domain.ApplyGeneratedThreadTitleInput) (domain.ThreadRecord, error)
	GetThread(context.Context, string) (domain.ThreadRecord, error)
	GetThreadForUser(context.Context, string, string) (domain.ThreadRecord, error)
	ListThreadsForUser(context.Context, string, int, int, string) (domain.ThreadListPage, error)
	ListThreadMessages(context.Context, string) ([]domain.ThreadMessage, error)
	ListThreadMessagesForUser(context.Context, string, string) ([]domain.ThreadMessage, error)
	ListThreadMessagePageForUser(context.Context, string, string, string, int) ([]domain.ThreadMessage, bool, error)
	CreateRun(context.Context, domain.CreateRunInput) (domain.RunRecord, error)
	FindRunByIdempotencyKey(context.Context, string, string, string) (domain.RunRecord, bool, error)
	GetRun(context.Context, string) (domain.RunRecord, error)
	GetRunForUser(context.Context, string, string) (domain.RunRecord, error)
	ListRuns(context.Context, domain.RunListInput) ([]domain.RunRecord, error)
	UpdateRunStatus(context.Context, string, domain.RunStatus, string, string) (domain.RunRecord, error)
	CompleteRun(context.Context, domain.CompleteRunInput) (domain.RunRecord, error)
	RecordRunTokenUsage(context.Context, domain.RecordRunTokenUsageInput) (domain.RunTokenUsageRecord, bool, error)
	FinalizeRunTokenUsage(context.Context, domain.FinalizeRunTokenUsageInput) (domain.RunTokenUsageSummary, bool, error)
	CreateRunSteerMessage(context.Context, domain.CreateRunSteerMessageInput) (domain.RunSteerMessageRecord, error)
	ListRunSteerMessages(context.Context, string) ([]domain.RunSteerMessageRecord, error)
	MarkRunSteerMessageApplied(context.Context, string, string, time.Time) (domain.RunSteerMessageRecord, bool, error)
	CloseRunSteerBarrier(context.Context, string, time.Time) ([]domain.RunSteerMessageRecord, error)
	OpenRunSteerBarrier(context.Context, string) error
	MarkPendingRunSteerMessagesMissed(context.Context, string, time.Time) ([]domain.RunSteerMessageRecord, error)
	GetRunLease(context.Context, string) (domain.RunLeaseRecord, bool, error)
	AcquireRunLease(context.Context, domain.AcquireRunLeaseInput) (domain.RunLeaseRecord, error)
	RenewRunLease(context.Context, domain.RenewRunLeaseInput) (domain.RunLeaseRecord, error)
	ReleaseRunLease(context.Context, domain.ReleaseRunLeaseInput) error
	ClearRunLease(context.Context, string) (domain.RunLeaseRecord, bool, error)
	GetWorkerHeartbeat(context.Context, string) (domain.WorkerHeartbeatRecord, bool, error)
	MarkRunDispatched(context.Context, string, time.Time) (domain.RunRecord, error)
	AppendRunEvent(context.Context, domain.AppendRunEventInput) (domain.RunEventRecord, error)
	AppendRunEventIfRunActive(context.Context, domain.AppendRunEventInput) (domain.RunEventRecord, store.RunEventAppendOutcome, error)
	GetRunEvent(context.Context, string) (domain.RunEventRecord, bool, error)
	GetRunEventBySourceSequence(context.Context, string, int64) (domain.RunEventRecord, bool, error)
	ListRunEvents(context.Context, string, int) ([]domain.RunEventRecord, error)
	ListRunEventsForUser(context.Context, string, string, int) ([]domain.RunEventRecord, error)
	ListRunEventsAfter(context.Context, string, int64, int) ([]domain.RunEventRecord, error)
	ListRunEventsAfterForUser(context.Context, string, string, int64, int) ([]domain.RunEventRecord, error)
	CreateArtifact(context.Context, domain.CreateArtifactInput) (domain.ArtifactRecord, error)
	ListRunArtifactsForUser(context.Context, string, string, int) ([]domain.ArtifactRecord, error)
	GetArtifactForUser(context.Context, string, string) (domain.ArtifactRecord, error)
}

// ErrJobTooLarge reports a run whose job does not fit into the queue even without the
// messages of the chat. Its text is meant for the person.
var ErrJobTooLarge = errors.New("this request is too large to send to the agent; attach a long text as a file, or start a new chat")

type Service struct {
	store            Store
	bus              eventbus.Bus
	now              func() time.Time
	runtimeFacts     RuntimeFactsConfig
	idempotencyLocks [64]sync.Mutex
	eventIDLocks     [128]sync.Mutex

	heartbeatMu           sync.Mutex
	heartbeatStatusWrites map[string]time.Time
}

type ServiceOptions struct {
	Now          func() time.Time
	RuntimeFacts RuntimeFactsConfig
}

type CreateThreadRequest struct {
	UserID          string
	Title           string
	Metadata        domain.JSONMap
	InitialMessages []domain.ThreadMessage
}

type CreateRunRequest struct {
	ThreadID              string
	UserID                string
	Goal                  string
	RemoteMutationIntents []domain.RemoteMutationIntent
	Messages              []domain.ThreadMessage
	FileIDs               []string
	ResourceURIs          []string
	DatasetURIs           []string
	SelectedToolNames     []string
	KnowledgeContext      domain.JSONMap
	WorkflowHint          domain.JSONMap
	SelectionContext      domain.JSONMap
	ReasoningMode         string
	Budgets               domain.JSONMap
	Benchmark             domain.JSONMap
	ResourceDescriptors   []domain.JSONMap
	// BisqueAccountBinding names the BisQue account the owner had linked and is
	// stored with the run. BisqueSessionID opens that account for the worker; it
	// goes into the first job only and is never stored.
	BisqueAccountBinding domain.JSONMap
	BisqueSessionID      string
	// ModelNotesProposalsEnabled is a server-resolved rollout capability. It is
	// stamped into reserved metadata only for a valid Notes-scoped run.
	ModelNotesProposalsEnabled bool
	IdempotencyKey             string
	// Metadata is free-form: what it says under a reserved key is ignored.
	Metadata domain.JSONMap
}

type CancelRunRequest struct {
	RunID    string
	Reason   string
	Metadata domain.JSONMap
}

func NewService(store Store, bus eventbus.Bus) *Service {
	return NewServiceWithOptions(store, bus, ServiceOptions{})
}

func NewServiceWithOptions(store Store, bus eventbus.Bus, opts ServiceOptions) *Service {
	now := opts.Now
	if now == nil {
		now = domain.Now
	}
	return &Service{
		store:                 store,
		bus:                   bus,
		now:                   now,
		runtimeFacts:          normalizeRuntimeFactsConfig(opts.RuntimeFacts),
		heartbeatStatusWrites: map[string]time.Time{},
	}
}

func (s *Service) CreateThread(ctx context.Context, req CreateThreadRequest) (domain.ThreadRecord, error) {
	return s.store.CreateThread(ctx, domain.CreateThreadInput{
		UserID:          req.UserID,
		Title:           req.Title,
		Metadata:        req.Metadata,
		InitialMessages: req.InitialMessages,
	})
}

// FindRunByIdempotencyKey is the intentionally narrow lookup used by the HTTP
// create path before it validates mutable external context. It does not create,
// reconcile, or redispatch the run; CreateRun remains the sole state-changing
// idempotency authority.
func (s *Service) FindRunByIdempotencyKey(
	ctx context.Context,
	threadID string,
	userID string,
	idempotencyKey string,
) (domain.RunRecord, bool, error) {
	idempotencyKey = strings.TrimSpace(idempotencyKey)
	if idempotencyKey == "" {
		return domain.RunRecord{}, false, nil
	}
	return s.store.FindRunByIdempotencyKey(ctx, threadID, userID, idempotencyKey)
}

func (s *Service) CreateRun(ctx context.Context, req CreateRunRequest) (domain.RunRecord, error) {
	remoteMutationIntents, valid := domain.ParseRemoteMutationIntents(
		domain.RemoteMutationIntentStrings(req.RemoteMutationIntents),
	)
	if !valid {
		return domain.RunRecord{}, ErrInvalidRemoteMutationIntent
	}
	req.RemoteMutationIntents = remoteMutationIntents
	// Artifact descriptors are capabilities over the shared artifact store. No
	// caller (including an internal caller that bypasses HTTP) may mint one in a
	// CreateRunRequest. Server-resolved prior artifacts are merged only after the
	// thread and owning user have been established below. A missing type is also
	// rejected because older runtimes interpreted it as an implicit artifact.
	req.ResourceDescriptors = withoutCallerArtifactDescriptors(req.ResourceDescriptors)
	metadata := buildRunMetadata(req)
	idempotencyKey := normalizedIdempotencyKey(req, metadata)
	if idempotencyKey != "" {
		lock := s.idempotencyLock(req.ThreadID, req.UserID, idempotencyKey)
		lock.Lock()
		defer lock.Unlock()
		existing, found, err := s.store.FindRunByIdempotencyKey(ctx, req.ThreadID, req.UserID, idempotencyKey)
		if err != nil {
			return domain.RunRecord{}, err
		}
		if found {
			if !storedRemoteMutationIntentsMatch(existing, req.RemoteMutationIntents) {
				return domain.RunRecord{}, store.ErrConflict
			}
			if !storedNoteAccessMatches(existing, req.SelectionContext) {
				return domain.RunRecord{}, store.ErrConflict
			}
			reconciled, err := s.reconcileStoredTerminalEvent(ctx, existing)
			if err != nil {
				return domain.RunRecord{}, err
			}
			if reconciled.Status == domain.RunStatusQueued {
				return s.recoverQueuedRunDispatch(ctx, reconciled)
			}
			return reconciled, nil
		}
		metadata["idempotency_key"] = idempotencyKey
	}
	s.stampRuntimeFacts(metadata)
	workflowKind := workflowKindForRun(req, metadata)
	thread, err := s.store.GetThread(ctx, req.ThreadID)
	if err != nil {
		return domain.RunRecord{}, err
	}
	stored, err := s.store.ListThreadMessages(ctx, req.ThreadID)
	if err != nil {
		return domain.RunRecord{}, err
	}
	stored = slices.DeleteFunc(stored, func(message domain.ThreadMessage) bool { return !message.RemovedAt.IsZero() })
	chat := compareChat(stored, req.Messages)
	priorResourceDescriptors, err := s.priorArtifactResourceDescriptors(ctx, req.UserID, chat.kept)
	if err != nil {
		return domain.RunRecord{}, err
	}
	resourceDescriptors := mergeResourceDescriptors(req.ResourceDescriptors, priorResourceDescriptors)
	if len(resourceDescriptors) > 0 {
		metadata["resource_descriptors"] = copyJSONMaps(resourceDescriptors)
	}
	earlierFiles, err := s.earlierFiles(ctx, req.UserID, chat.kept)
	if err != nil {
		return domain.RunRecord{}, err
	}
	if len(earlierFiles) > 0 {
		metadata["earlier_files"] = earlierFiles
	}
	internalRun := isInternalToolRunRequest(req)
	if internalRun {
		metadata["internal"] = true
		metadata["visible_in_thread"] = false
	}
	messagesToAppend, removedMessageIDs := assignPriorAssistantRunIDs(copyMessages(chat.added), thread.LatestRunID), chat.removed
	if internalRun {
		messagesToAppend, removedMessageIDs = nil, nil
	}
	run, err := s.store.CreateRun(ctx, domain.CreateRunInput{
		ThreadID:          req.ThreadID,
		UserID:            req.UserID,
		Goal:              req.Goal,
		WorkflowKind:      workflowKind,
		Mode:              "durable",
		Messages:          messagesToAppend,
		RemovedMessageIDs: removedMessageIDs,
		Metadata:          metadata,
		Internal:          internalRun,
	})
	if err != nil {
		if idempotencyKey != "" && errors.Is(err, store.ErrConflict) {
			return s.recoverConflictingIdempotentRun(ctx, req, idempotencyKey)
		}
		return domain.RunRecord{}, err
	}
	event, err := s.appendAcceptedRunEvent(ctx, run, false)
	if err != nil {
		return domain.RunRecord{}, err
	}
	additions := domain.JSONMap{}
	if req.BisqueSessionID != "" {
		additions["bisque_session_id"] = req.BisqueSessionID
	}
	return s.sendNewRun(ctx, run, jobForRun(run, req.Messages, "", additions), event)
}

// RunJob is the job of a run with the messages of the chat, for the worker that got it
// without them.
func (s *Service) RunJob(ctx context.Context, run domain.RunRecord) (eventbus.Job, error) {
	messages, err := s.conversation(ctx, run)
	return jobForRun(run, messages, "", nil), err
}

func (s *Service) recoverConflictingIdempotentRun(ctx context.Context, req CreateRunRequest, idempotencyKey string) (domain.RunRecord, error) {
	existing, found, err := s.store.FindRunByIdempotencyKey(ctx, req.ThreadID, req.UserID, idempotencyKey)
	if err != nil {
		return domain.RunRecord{}, err
	}
	if !found {
		return domain.RunRecord{}, store.ErrConflict
	}
	if !storedRemoteMutationIntentsMatch(existing, req.RemoteMutationIntents) {
		return domain.RunRecord{}, store.ErrConflict
	}
	if !storedNoteAccessMatches(existing, req.SelectionContext) {
		return domain.RunRecord{}, store.ErrConflict
	}
	reconciled, err := s.reconcileStoredTerminalEvent(ctx, existing)
	if err != nil {
		return domain.RunRecord{}, err
	}
	if reconciled.Status == domain.RunStatusQueued {
		return s.recoverQueuedRunDispatch(ctx, reconciled)
	}
	return reconciled, nil
}

// sendNewRun sends the first message of a run. While the queue cannot be reached
// the run stays queued, and RecoverExpiredRunLeases sends it later. The message
// may also have arrived without an answer; then a worker already starts the run.
func (s *Service) sendNewRun(ctx context.Context, run domain.RunRecord, job eventbus.Job, accepted domain.RunEventRecord) (domain.RunRecord, error) {
	err := s.publishRunJob(ctx, run, job)
	if errors.Is(err, ErrJobTooLarge) {
		return s.failTooLargeRun(ctx, run)
	}
	if err != nil {
		slog.WarnContext(ctx, "run not sent, it stays queued", "run_id", run.RunID, "error", err)
		return run, nil
	}
	run = s.markRunJobDispatched(ctx, run)
	_ = s.bus.PublishRunEvent(ctx, accepted)
	return run, nil
}

// appendControlEvent stores an event of the control plane itself. The id names
// the run and what happened to it, so whoever reports the same thing second,
// also on another server, gets the event that is stored.
func (s *Service) appendControlEvent(ctx context.Context, input domain.AppendRunEventInput) (domain.RunEventRecord, error) {
	event, err := s.store.AppendRunEvent(ctx, input)
	if !errors.Is(err, store.ErrConflict) {
		return event, err
	}
	stored, found, lookupErr := s.store.GetRunEvent(ctx, input.EventID)
	if lookupErr != nil {
		return domain.RunEventRecord{}, lookupErr
	}
	if !found {
		return domain.RunEventRecord{}, err
	}
	return stored, nil
}

func acceptedRunEventID(runID string) string {
	return "evt_" + strings.TrimSpace(runID) + "_accepted"
}

func (s *Service) CancelRun(ctx context.Context, req CancelRunRequest) (domain.RunRecord, error) {
	existing, err := s.store.GetRun(ctx, req.RunID)
	if err != nil {
		return domain.RunRecord{}, err
	}
	if existing.Status.Finished() {
		return existing, nil
	}

	event, err := s.appendControlEvent(ctx, domain.AppendRunEventInput{
		EventID:   canceledRunEventID(existing.RunID),
		RunID:     existing.RunID,
		ThreadID:  existing.ThreadID,
		EventKind: domain.EventRunCanceled,
		EventType: "run",
		Level:     "info",
		Message:   "Run canceled.",
		Payload:   domain.JSONMap{"reason": req.Reason},
	})
	if err != nil {
		return domain.RunRecord{}, err
	}
	if err := s.applyRunEventSideEffects(ctx, appendInputFromEventRecord(event)); err != nil {
		return domain.RunRecord{}, err
	}
	run, err := s.store.GetRun(ctx, req.RunID)
	if err != nil {
		return domain.RunRecord{}, err
	}
	_ = s.bus.PublishRunEvent(ctx, event)
	_ = s.bus.PublishCancel(ctx, eventbus.CancelSignal{
		RunID:    existing.RunID,
		ThreadID: existing.ThreadID,
		UserID:   existing.UserID,
		Reason:   req.Reason,
		Metadata: cloneMap(req.Metadata),
	})
	return run, nil
}

func (s *Service) staleRunLeaseOwnerHeartbeat(
	ctx context.Context,
	lease domain.RunLeaseRecord,
	staleAfter time.Duration,
) (domain.WorkerHeartbeatRecord, bool, error) {
	if staleAfter <= 0 {
		staleAfter = defaultWorkerHeartbeatStaleAfter
	}
	if lease.ReadAt.Sub(lease.UpdatedAt) < staleAfter {
		return domain.WorkerHeartbeatRecord{}, false, nil
	}
	heartbeat, found, err := s.store.GetWorkerHeartbeat(ctx, lease.WorkerID)
	if err != nil {
		return domain.WorkerHeartbeatRecord{}, false, err
	}
	if !found {
		return domain.WorkerHeartbeatRecord{}, true, nil
	}
	if lease.ReadAt.Sub(heartbeat.LastHeartbeatAt) < staleAfter {
		return heartbeat, false, nil
	}
	return heartbeat, true, nil
}

// failTooLargeRun ends a run that no queue takes, now or later.
func (s *Service) failTooLargeRun(ctx context.Context, run domain.RunRecord) (domain.RunRecord, error) {
	event, err := s.appendControlEvent(ctx, domain.AppendRunEventInput{
		EventID:   failedDispatchRunEventID(run.RunID),
		RunID:     run.RunID,
		ThreadID:  run.ThreadID,
		EventKind: domain.EventRunFailed,
		EventType: "run",
		Level:     "error",
		Message:   "Run failed before worker dispatch.",
		Payload: domain.JSONMap{
			"error": ErrJobTooLarge.Error(),
			"stage": "job_enqueue",
		},
	})
	if err != nil {
		return run, fmt.Errorf("%w; additionally failed to store failure event: %v", ErrJobTooLarge, err)
	}
	if err := s.applyRunEventSideEffects(ctx, appendInputFromEventRecord(event)); err != nil {
		return run, fmt.Errorf("%w; additionally failed to mark run failed: %v", ErrJobTooLarge, err)
	}
	failedRun, err := s.store.GetRun(ctx, run.RunID)
	if err != nil {
		return run, fmt.Errorf("%w; additionally failed to load failed run: %v", ErrJobTooLarge, err)
	}
	if publishErr := s.bus.PublishRunEvent(ctx, event); publishErr != nil {
		return failedRun, fmt.Errorf("%w; additionally failed to fan out failure event: %v", ErrJobTooLarge, publishErr)
	}
	return failedRun, ErrJobTooLarge
}

func normalizedIdempotencyKey(req CreateRunRequest, metadata domain.JSONMap) string {
	if token := strings.TrimSpace(req.IdempotencyKey); token != "" {
		return token
	}
	return strings.TrimSpace(anyString(metadata["idempotency_key"]))
}

func (s *Service) idempotencyLock(threadID string, userID string, idempotencyKey string) *sync.Mutex {
	hash := fnv.New32a()
	_, _ = hash.Write([]byte(threadID))
	_, _ = hash.Write([]byte{0})
	_, _ = hash.Write([]byte(userID))
	_, _ = hash.Write([]byte{0})
	_, _ = hash.Write([]byte(idempotencyKey))
	return &s.idempotencyLocks[int(hash.Sum32())%len(s.idempotencyLocks)]
}

func canceledRunEventID(runID string) string {
	return "evt_" + runID + "_canceled"
}

func failedDispatchRunEventID(runID string) string {
	return "evt_" + runID + "_dispatch_failed"
}

func (s *Service) priorArtifactResourceDescriptors(
	ctx context.Context,
	userID string,
	existingMessages []domain.ThreadMessage,
) ([]domain.JSONMap, error) {
	runIDs := priorRunIDsFromMessages(existingMessages)
	descriptors := make([]domain.JSONMap, 0)
	seen := map[string]bool{}
	for _, runID := range runIDs {
		artifacts, err := s.store.ListRunArtifactsForUser(ctx, runID, userID, 100)
		if errors.Is(err, store.ErrNotFound) {
			// A transcript can contain caller-authored run ids. Treat an unreadable
			// id exactly like an absent prior run instead of leaking its artifacts or
			// failing the new run based on whether the guessed id exists.
			continue
		}
		if err != nil {
			return nil, err
		}
		for _, artifact := range artifacts {
			descriptor := artifactResourceDescriptor(artifact)
			key := resourceDescriptorKey(descriptor)
			if key == "" || seen[key] {
				continue
			}
			seen[key] = true
			descriptors = append(descriptors, descriptor)
		}
	}
	return descriptors, nil
}

// maxEarlierFiles keeps the job of a chat with very many files small enough for the queue.
const maxEarlierFiles = 100

// earlierFiles tells the name and the kind of the files on the messages that are still in
// the chat, the newest first. A follow-up is often about them, and the worker chooses the
// tools and helpers of a run by its files.
func (s *Service) earlierFiles(ctx context.Context, userID string, messages []domain.ThreadMessage) ([]domain.JSONMap, error) {
	files := []domain.JSONMap{}
	for _, runID := range priorRunIDsFromMessages(messages) {
		run, err := s.store.GetRunForUser(ctx, runID, userID)
		if errors.Is(err, store.ErrNotFound) {
			continue // A message can name any run.
		}
		if err != nil {
			return nil, err
		}
		for _, descriptor := range metadataJSONMaps(run.Metadata["resource_descriptors"]) {
			if descriptor["type"] != "selected_resource" {
				continue
			}
			file := domain.JSONMap{
				"original_name": anyString(descriptor["original_name"]),
				"resource_kind": anyString(descriptor["resource_kind"]),
			}
			if slices.ContainsFunc(files, func(known domain.JSONMap) bool { return maps.Equal(known, file) }) {
				continue
			}
			if files = append(files, file); len(files) == maxEarlierFiles {
				return files, nil
			}
		}
	}
	return files, nil
}

func withoutCallerArtifactDescriptors(descriptors []domain.JSONMap) []domain.JSONMap {
	filtered := make([]domain.JSONMap, 0, len(descriptors))
	for _, descriptor := range descriptors {
		descriptorType := strings.TrimSpace(anyString(descriptor["type"]))
		if descriptorType == "" || descriptorType == "artifact" {
			continue
		}
		filtered = append(filtered, cloneMap(descriptor))
	}
	return filtered
}

func artifactResourceDescriptor(artifact domain.ArtifactRecord) domain.JSONMap {
	descriptor := domain.JSONMap{
		"type":        "artifact",
		"artifact_id": artifact.ArtifactID,
		"run_id":      artifact.RunID,
		"thread_id":   artifact.ThreadID,
		"kind":        artifact.Kind,
		"path":        artifact.Path,
	}
	if artifact.Title != "" {
		descriptor["title"] = artifact.Title
	}
	if artifact.SourcePath != "" {
		descriptor["source_path"] = artifact.SourcePath
	}
	if artifact.PreviewPath != "" {
		descriptor["preview_path"] = artifact.PreviewPath
	}
	if artifact.ResultGroupID != "" {
		descriptor["result_group_id"] = artifact.ResultGroupID
	}
	if artifact.MimeType != "" {
		descriptor["mime_type"] = artifact.MimeType
	}
	if artifact.SizeBytes > 0 {
		descriptor["size_bytes"] = artifact.SizeBytes
	}
	if artifact.SHA256 != "" {
		descriptor["sha256"] = artifact.SHA256
	}
	if artifact.StorageURI != "" {
		descriptor["storage_uri"] = artifact.StorageURI
	}
	if artifact.ToolName != "" {
		descriptor["tool_name"] = artifact.ToolName
	}
	if artifact.Category != "" {
		descriptor["category"] = artifact.Category
	}
	if outputID := anyString(artifact.Metadata["output_id"]); strings.TrimSpace(outputID) != "" {
		descriptor["output_id"] = strings.TrimSpace(outputID)
	}
	return descriptor
}

func mergeResourceDescriptors(primary []domain.JSONMap, secondary []domain.JSONMap) []domain.JSONMap {
	merged := make([]domain.JSONMap, 0, len(primary)+len(secondary))
	seen := map[string]bool{}
	for _, descriptors := range [][]domain.JSONMap{primary, secondary} {
		for _, descriptor := range descriptors {
			copied := cloneMap(descriptor)
			key := resourceDescriptorKey(copied)
			if key == "" {
				key = fmt.Sprint(copied)
			}
			if seen[key] {
				continue
			}
			seen[key] = true
			merged = append(merged, copied)
		}
	}
	return merged
}

func resourceDescriptorKey(descriptor domain.JSONMap) string {
	if value := strings.TrimSpace(anyString(descriptor["artifact_id"])); value != "" {
		return "artifact:" + value
	}
	if value := strings.TrimSpace(anyString(descriptor["output_id"])); value != "" {
		return "output:" + value
	}
	runID := strings.TrimSpace(anyString(descriptor["run_id"]))
	path := strings.TrimSpace(anyString(descriptor["path"]))
	if runID != "" && path != "" {
		return "run-path:" + runID + ":" + path
	}
	return ""
}

// reservedMetadataKeys are the keys in the metadata of a run and of its jobs that only
// the control plane writes, so that free-form metadata cannot set them. An idempotency
// key is not one of them: a caller may send it there.
var reservedMetadataKeys = []string{
	// The inputs of a run. A request has a field for each.
	domain.RemoteMutationIntentsMetadataKey,
	domain.BisqueAccountBindingMetadataKey,
	domain.ModelNotesProposalsEnabledMetadataKey,
	"file_ids",
	"resource_uris",
	"dataset_uris",
	"selected_tool_names",
	"knowledge_context",
	"workflow_hint",
	"selection_context",
	"reasoning_mode",
	"budgets",
	"benchmark",
	"resource_descriptors",
	// What the server notes itself.
	domain.NotePrivacyLineageMetadataKey,
	"bisque_session_id",
	"earlier_files",
	"internal",
	"job_dispatched_at",
	"requeue_dispatch_id",
	"requeue_reason",
	"runtime_facts",
	"visible_in_thread",
}

func withoutReservedMetadata(metadata domain.JSONMap) domain.JSONMap {
	allowed := cloneMap(metadata)
	for _, key := range reservedMetadataKeys {
		delete(allowed, key)
	}
	return allowed
}

func buildRunMetadata(req CreateRunRequest) domain.JSONMap {
	metadata := withoutReservedMetadata(req.Metadata)
	if len(req.RemoteMutationIntents) > 0 {
		metadata[domain.RemoteMutationIntentsMetadataKey] =
			domain.RemoteMutationIntentStrings(req.RemoteMutationIntents)
	}
	if len(req.BisqueAccountBinding) > 0 {
		metadata[domain.BisqueAccountBindingMetadataKey] = cloneMap(req.BisqueAccountBinding)
	}
	if len(req.FileIDs) > 0 {
		metadata["file_ids"] = copyStrings(req.FileIDs)
	}
	if len(req.ResourceURIs) > 0 {
		metadata["resource_uris"] = copyStrings(req.ResourceURIs)
	}
	if len(req.DatasetURIs) > 0 {
		metadata["dataset_uris"] = copyStrings(req.DatasetURIs)
	}
	if len(req.SelectedToolNames) > 0 {
		metadata["selected_tool_names"] = copyStrings(req.SelectedToolNames)
	}
	if len(req.KnowledgeContext) > 0 {
		metadata["knowledge_context"] = cloneMap(req.KnowledgeContext)
	}
	if len(req.WorkflowHint) > 0 {
		metadata["workflow_hint"] = cloneMap(req.WorkflowHint)
	}
	if len(req.SelectionContext) > 0 {
		metadata["selection_context"] = cloneMap(req.SelectionContext)
	}
	if _, present, valid := domain.ParseNoteAccessScope(req.SelectionContext); present && valid {
		metadata[domain.ModelNotesProposalsEnabledMetadataKey] = req.ModelNotesProposalsEnabled
	}
	if strings.TrimSpace(req.ReasoningMode) != "" {
		metadata["reasoning_mode"] = strings.TrimSpace(req.ReasoningMode)
	}
	if len(req.Budgets) > 0 {
		metadata["budgets"] = cloneMap(req.Budgets)
	}
	if len(req.Benchmark) > 0 {
		metadata["benchmark"] = cloneMap(req.Benchmark)
	}
	if len(req.ResourceDescriptors) > 0 {
		metadata["resource_descriptors"] = copyJSONMaps(req.ResourceDescriptors)
	}
	return metadata
}

func workflowKindForRun(req CreateRunRequest, metadata domain.JSONMap) string {
	// RareSpot prairie-dog detection is now the prairie-dog-detection Skill, run by
	// the normal Deep Agents worker in the code sandbox — there is no separate
	// rarespot dispatch worker/subject, so every run takes the deep_agents path.
	// (A stale client that still requests the old tool now falls through to the
	// agent + Skill instead of hanging on an unconsumed rarespot queue.)
	_ = req
	_ = metadata
	return "deep_agents"
}

func isInternalToolRunRequest(req CreateRunRequest) bool {
	if len(req.Messages) == 0 {
		return false
	}
	for _, message := range req.Messages {
		if !strings.EqualFold(strings.TrimSpace(message.Role), "tool") {
			return false
		}
	}
	return true
}

func isInternalRunRecord(run domain.RunRecord) bool {
	if value, ok := run.Metadata["internal"].(bool); ok && value {
		return true
	}
	if value, ok := run.Metadata["visible_in_thread"].(bool); ok && !value {
		return true
	}
	return false
}

func metadataStringSlice(value any) []string {
	switch typed := value.(type) {
	case []string:
		return typed
	case []any:
		out := make([]string, 0, len(typed))
		for _, item := range typed {
			if token := strings.TrimSpace(anyString(item)); token != "" {
				out = append(out, token)
			}
		}
		return out
	default:
		return nil
	}
}

func metadataJSONMaps(value any) []domain.JSONMap {
	switch typed := value.(type) {
	case []domain.JSONMap:
		return copyJSONMaps(typed)
	case []map[string]any:
		out := make([]domain.JSONMap, 0, len(typed))
		for _, item := range typed {
			out = append(out, cloneMap(domain.JSONMap(item)))
		}
		return out
	case []any:
		out := make([]domain.JSONMap, 0, len(typed))
		for _, item := range typed {
			switch descriptor := item.(type) {
			case domain.JSONMap:
				out = append(out, cloneMap(descriptor))
			case map[string]any:
				out = append(out, cloneMap(domain.JSONMap(descriptor)))
			}
		}
		return out
	default:
		return nil
	}
}

func metadataJSONMap(value any) domain.JSONMap {
	switch typed := value.(type) {
	case domain.JSONMap:
		return cloneMap(typed)
	case map[string]any:
		return cloneMap(domain.JSONMap(typed))
	default:
		return domain.JSONMap{}
	}
}

// conversation returns the messages that belong to a run: the chat as it was when the run was created, up to the
// last message of the run.
func (s *Service) conversation(ctx context.Context, run domain.RunRecord) ([]domain.ThreadMessage, error) {
	stored, err := s.store.ListThreadMessages(ctx, run.ThreadID)
	if err != nil {
		return nil, err
	}
	end := len(stored)
	for index, message := range stored {
		if message.RunID == run.RunID {
			end = index + 1
		}
	}
	return slices.DeleteFunc(stored[:end], func(message domain.ThreadMessage) bool {
		return !message.RemovedAt.IsZero() && !message.RemovedAt.After(run.CreatedAt)
	}), nil
}

// chatChange is what a request makes of the stored chat.
type chatChange struct {
	kept    []domain.ThreadMessage
	removed []string // ids
	added   []domain.ThreadMessage
}

// compareChat finds the stored messages that a request leaves out, and the ones it adds. A request brings the whole
// chat. The person may have changed or removed messages in one place before writing the new one.
func compareChat(stored []domain.ThreadMessage, sent []domain.ThreadMessage) chatChange {
	if len(sent) == 0 {
		return chatChange{kept: stored}
	}
	first := 0
	for first < min(len(stored), len(sent)) && sameTranscriptMessage(stored[first], sent[first]) {
		first++
	}
	next := first
	for !startsWith(sent[first:], stored[next:]) {
		next++
	}
	change := chatChange{kept: slices.Concat(stored[:first], stored[next:])}
	for _, message := range stored[first:next] {
		change.removed = append(change.removed, message.MessageID)
	}
	change.added = sent[len(change.kept):]
	return change
}

func startsWith(chat []domain.ThreadMessage, start []domain.ThreadMessage) bool {
	return len(start) <= len(chat) && slices.EqualFunc(chat[:len(start)], start, sameTranscriptMessage)
}

func copyStrings(values []string) []string {
	return append([]string(nil), values...)
}

func copyJSONMaps(values []domain.JSONMap) []domain.JSONMap {
	out := make([]domain.JSONMap, 0, len(values))
	for _, value := range values {
		out = append(out, cloneMap(value))
	}
	return out
}

func cloneMap(value domain.JSONMap) domain.JSONMap {
	out := domain.JSONMap{}
	for key, item := range value {
		out[key] = item
	}
	return out
}

func fallbackString(value string, fallback string) string {
	if strings.TrimSpace(value) != "" {
		return value
	}
	return fallback
}
