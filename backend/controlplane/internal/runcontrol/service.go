package runcontrol

import (
	"context"
	"errors"
	"fmt"
	"hash/fnv"
	"log/slog"
	"maps"
	"regexp"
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

var ErrRunEventPredecessorPending = errors.New("run event predecessor pending")

// ErrInvalidSteer marks a steering request rejected before any state change
// (empty or oversized text). Handlers map it to 400.
var ErrInvalidSteer = errors.New("invalid steering message")

// ErrJobTooLarge reports a run whose job does not fit into the queue even without the
// messages of the chat. Its text is meant for the person.
var ErrJobTooLarge = errors.New("this request is too large to send to the agent; attach a long text as a file, or start a new chat")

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

type RuntimeFactsConfig struct {
	ProductName         string
	AppName             string
	AppVersion          string
	Environment         string
	PublicURL           string
	DefaultUserTimezone string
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

type RequeueRunRequest struct {
	RunID    string
	Reason   string
	Metadata domain.JSONMap
}

type RecoverExpiredRunLeasesRequest struct {
	// Now is the time of the pass. Zero takes the clock of this host, and for a
	// lease the clock that it was written with.
	Now    time.Time
	Reason string
	Limit  int
	// RedispatchQueuedAfter bounds how long a queued run may sit without any
	// lease before its job is considered lost and re-dispatched. Zero applies
	// the default.
	RedispatchQueuedAfter time.Duration
	// WorkerHeartbeatStaleAfter bounds how long an unexpired run lease may go
	// without both lease renewal and owner heartbeat before recovery treats the
	// owner as gone. Zero applies the default.
	WorkerHeartbeatStaleAfter time.Duration
}

// defaultRedispatchQueuedAfter is how long a queued run may wait for a worker
// claim before recovery re-publishes its job. It must comfortably exceed the
// worst-case queue wait of a healthy worker pool to avoid duplicate dispatch.
const defaultRedispatchQueuedAfter = 2 * time.Minute

// defaultWorkerHeartbeatStaleAfter is intentionally longer than the Deep
// Agents busy heartbeat/lease-renewal cadence, but much shorter than the
// control-plane lease TTL so crashed workers do not pin runs for ten minutes.
const defaultWorkerHeartbeatStaleAfter = 2 * time.Minute

// zombieRunRequeueAfter is how long a running/waiting run may exist WITHOUT a
// lease before recovery reclaims it. Generous on purpose: it must exceed the
// job redelivery horizon (worker ack_wait 300s plus several delayed naks), and
// the recent-progress guard already vetoes any run whose worker is emitting.
// Too-short a grace double-executes expensive GPU runs.
const zombieRunRequeueAfter = 15 * time.Minute

type RecoverExpiredRunLeasesResult struct {
	Checked      int
	RequeuedRuns []domain.RunRecord
}

type AcquireRunLeaseRequest struct {
	RunID    string
	WorkerID string
	TTL      time.Duration
}

type RenewRunLeaseRequest struct {
	RunID      string
	LeaseToken string
	TTL        time.Duration
	// Now overrides the clock for lease-expiry evaluation. Zero uses the
	// store's real clock. Threaded (like AcquireRunLease) so lease renewal is
	// deterministically testable.
	Now time.Time
}

type ReleaseRunLeaseRequest struct {
	RunID      string
	LeaseToken string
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

func (s *Service) recoverQueuedRunDispatch(ctx context.Context, run domain.RunRecord) (domain.RunRecord, error) {
	if runJobDispatched(run) {
		return run, nil
	}
	acceptedEvent, found, err := s.store.GetRunEvent(ctx, acceptedRunEventID(run.RunID))
	if err != nil {
		return domain.RunRecord{}, err
	}
	if !found {
		events, err := s.store.ListRunEvents(ctx, run.RunID, 1000)
		if err != nil {
			return domain.RunRecord{}, err
		}
		for _, event := range events {
			if event.EventKind == domain.EventRunAccepted {
				acceptedEvent = event
				found = true
				break
			}
		}
	}
	if !found {
		acceptedEvent, err = s.appendAcceptedRunEvent(ctx, run, true)
		if err != nil {
			return domain.RunRecord{}, err
		}
	}
	messages, err := s.conversation(ctx, run)
	if err != nil {
		return domain.RunRecord{}, err
	}
	return s.sendNewRun(ctx, run, jobForRun(run, messages, "", nil), acceptedEvent)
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

func acceptedRunEventID(runID string) string {
	return "evt_" + strings.TrimSpace(runID) + "_accepted"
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

func (s *Service) RequeueRun(ctx context.Context, req RequeueRunRequest) (domain.RunRecord, error) {
	run, err := s.store.GetRun(ctx, strings.TrimSpace(req.RunID))
	if err != nil {
		return domain.RunRecord{}, err
	}
	if run.Status.Finished() {
		return domain.RunRecord{}, store.ErrConflict
	}
	messages, err := s.conversation(ctx, run)
	if err != nil {
		return domain.RunRecord{}, err
	}
	dispatchID := domain.NewID("dispatch")
	reason := strings.TrimSpace(req.Reason)
	if reason == "" {
		reason = "operator requeue"
	}
	additions := withoutReservedMetadata(req.Metadata)
	additions["requeue_reason"] = reason
	additions["requeue_dispatch_id"] = dispatchID
	job := jobForRun(run, messages, dispatchID, additions)
	// A fresh attempt accepts steers again: the previous attempt may have
	// closed the finalization barrier moments before it died.
	if err := s.store.OpenRunSteerBarrier(ctx, run.RunID); err != nil {
		return run, fmt.Errorf("reopen steer barrier for requeue: %w", err)
	}
	if err := s.publishRunJob(ctx, run, job); err != nil {
		return run, fmt.Errorf("publish requeued run job: %w", err)
	}
	evictedLease, leaseEvicted, err := s.store.ClearRunLease(ctx, run.RunID)
	if err != nil {
		return run, fmt.Errorf("clear requeued run lease: %w", err)
	}
	run = s.markRunJobDispatched(ctx, run)
	payload := withoutReservedMetadata(req.Metadata)
	payload["reason"] = reason
	payload["dispatch_id"] = dispatchID
	if leaseEvicted {
		payload["evicted_lease_worker_id"] = evictedLease.WorkerID
		payload["evicted_lease_expires_at"] = evictedLease.LeaseExpiresAt.Format(time.RFC3339Nano)
	}
	event, err := s.store.AppendRunEvent(ctx, domain.AppendRunEventInput{
		RunID:     run.RunID,
		ThreadID:  run.ThreadID,
		EventKind: domain.EventRunRequeued,
		EventType: "run",
		Level:     "info",
		Message:   "Run requeued.",
		Payload:   payload,
	})
	if err != nil {
		return run, err
	}
	_ = s.bus.PublishRunEvent(ctx, event)
	return run, nil
}

// requeueLostRun sends a run whose worker is gone again. A job that is too large stays
// too large, so such a run fails now instead of on every later pass.
func (s *Service) requeueLostRun(ctx context.Context, req RequeueRunRequest) (domain.RunRecord, error) {
	run, err := s.RequeueRun(ctx, req)
	if errors.Is(err, ErrJobTooLarge) {
		return s.failTooLargeRun(ctx, run)
	}
	return run, err
}

func (s *Service) RecoverExpiredRunLeases(ctx context.Context, req RecoverExpiredRunLeasesRequest) (RecoverExpiredRunLeasesResult, error) {
	now := req.Now
	if now.IsZero() {
		now = domain.Now()
	}
	limit := req.Limit
	if limit <= 0 {
		limit = 1000
	}
	reason := strings.TrimSpace(req.Reason)
	if reason == "" {
		reason = "automatic expired run lease recovery"
	}
	runs, err := s.listRecoverableRuns(ctx, limit)
	if err != nil {
		return RecoverExpiredRunLeasesResult{}, err
	}
	redispatchQueuedAfter := req.RedispatchQueuedAfter
	if redispatchQueuedAfter <= 0 {
		redispatchQueuedAfter = defaultRedispatchQueuedAfter
	}
	workerHeartbeatStaleAfter := req.WorkerHeartbeatStaleAfter
	if workerHeartbeatStaleAfter <= 0 {
		workerHeartbeatStaleAfter = defaultWorkerHeartbeatStaleAfter
	}
	result := RecoverExpiredRunLeasesResult{Checked: len(runs)}
	// A run that fails here must not hold up the runs behind it.
	var failures []error
	failed := func(run domain.RunRecord, err error) {
		failures = append(failures, fmt.Errorf("run %s: %w", run.RunID, err))
	}
	// A run whose events cannot be read may still have its worker, so it is left alone.
	mayBeAtWork := func(run domain.RunRecord, heartbeat domain.WorkerHeartbeatRecord) bool {
		atWork, err := s.runHasRecentWorkerProgress(ctx, run.RunID, heartbeat, now, workerHeartbeatStaleAfter)
		if err != nil {
			failed(run, err)
			return true
		}
		return atWork
	}
	for _, run := range runs {
		if !isRecoverableRunStatus(run.Status) {
			continue
		}
		lease, found, err := s.store.GetRunLease(ctx, run.RunID)
		if err != nil {
			failed(run, err)
			continue
		}
		if !req.Now.IsZero() {
			lease.ReadAt = now
		}
		if !found {
			if run.Status != domain.RunStatusQueued {
				// Zombie check: a running/waiting run with NO lease is
				// invisible to the other recovery branches (they all require
				// a lease row), so a worker that died after releasing or
				// never re-acquiring its lease would leave the run stuck
				// forever. Reclaim it only after a generous grace since
				// dispatch AND with no recent worker-progress events —
				// long silent GPU phases keep emitting heartbeat events, so
				// live runs are vetoed by the progress guard.
				dispatchedAt := runJobDispatchedAt(run)
				if dispatchedAt.IsZero() || now.Sub(dispatchedAt) < zombieRunRequeueAfter {
					continue
				}
				if mayBeAtWork(run, domain.WorkerHeartbeatRecord{}) {
					continue
				}
				requeued, err := s.requeueLostRun(ctx, RequeueRunRequest{
					RunID:  run.RunID,
					Reason: reason,
					Metadata: domain.JSONMap{
						"recovery":           "leaseless_run_without_progress",
						"last_dispatched_at": dispatchedAt.UTC().Format(time.RFC3339Nano),
						"run_status":         string(run.Status),
					},
				})
				if err != nil {
					failed(run, err)
					continue
				}
				result.RequeuedRuns = append(result.RequeuedRuns, requeued)
				continue
			}
			// A queued run with no lease and a stale dispatch means its job
			// was lost (consumed and dropped, or never delivered). Without
			// re-dispatch the run would stay queued forever.
			dispatchedAt := runJobDispatchedAt(run)
			if dispatchedAt.IsZero() || now.Sub(dispatchedAt) < redispatchQueuedAfter {
				continue
			}
			requeued, err := s.requeueLostRun(ctx, RequeueRunRequest{
				RunID:  run.RunID,
				Reason: reason,
				Metadata: domain.JSONMap{
					"recovery":           "stale_queued_run_without_lease",
					"last_dispatched_at": dispatchedAt.UTC().Format(time.RFC3339Nano),
				},
			})
			if err != nil {
				failed(run, err)
				continue
			}
			result.RequeuedRuns = append(result.RequeuedRuns, requeued)
			continue
		}
		if lease.Live() {
			heartbeat, stale, err := s.staleRunLeaseOwnerHeartbeat(ctx, lease, now, workerHeartbeatStaleAfter)
			if err != nil {
				failed(run, err)
				continue
			}
			if !stale {
				continue
			}
			if mayBeAtWork(run, heartbeat) {
				continue
			}
			metadata := domain.JSONMap{
				"recovery":         "stale_run_lease_worker_heartbeat",
				"lease_worker_id":  lease.WorkerID,
				"lease_expires_at": lease.LeaseExpiresAt.UTC().Format(time.RFC3339Nano),
				"lease_updated_at": lease.UpdatedAt.UTC().Format(time.RFC3339Nano),
			}
			if heartbeat.LastHeartbeatAt.IsZero() {
				metadata["worker_heartbeat_missing"] = true
			} else {
				metadata["worker_last_heartbeat_at"] = heartbeat.LastHeartbeatAt.UTC().Format(time.RFC3339Nano)
				metadata["worker_status"] = heartbeat.Status
				metadata["worker_current_run_id"] = heartbeat.CurrentRunID
			}
			requeued, err := s.requeueLostRun(ctx, RequeueRunRequest{
				RunID:    run.RunID,
				Reason:   reason,
				Metadata: metadata,
			})
			if err != nil {
				failed(run, err)
				continue
			}
			result.RequeuedRuns = append(result.RequeuedRuns, requeued)
			continue
		}
		// An expired lease alone does not prove the worker is dead: it may be
		// mid-renewal against a briefly unreachable control plane while its
		// events still flow. Fresh worker-progress events veto the requeue;
		// a truly dead worker stops emitting and is requeued next pass.
		if mayBeAtWork(run, domain.WorkerHeartbeatRecord{}) {
			continue
		}
		requeued, err := s.requeueLostRun(ctx, RequeueRunRequest{
			RunID:  run.RunID,
			Reason: reason,
			Metadata: domain.JSONMap{
				"recovery":         "expired_run_lease",
				"lease_worker_id":  lease.WorkerID,
				"lease_expires_at": lease.LeaseExpiresAt.UTC().Format(time.RFC3339Nano),
			},
		})
		if err != nil {
			failed(run, err)
			continue
		}
		result.RequeuedRuns = append(result.RequeuedRuns, requeued)
	}
	return result, errors.Join(failures...)
}

func (s *Service) listRecoverableRuns(ctx context.Context, limit int) ([]domain.RunRecord, error) {
	statuses := []domain.RunStatus{
		domain.RunStatusQueued,
		domain.RunStatusRunning,
		domain.RunStatusWaitingForTask,
	}
	runs := make([]domain.RunRecord, 0, len(statuses)*limit)
	for _, status := range statuses {
		batch, err := s.store.ListRuns(ctx, domain.RunListInput{Status: string(status), Limit: limit})
		if err != nil {
			return nil, err
		}
		runs = append(runs, batch...)
	}
	return runs, nil
}

func (s *Service) runHasRecentWorkerProgress(ctx context.Context, runID string, heartbeat domain.WorkerHeartbeatRecord, now time.Time, staleAfter time.Duration) (bool, error) {
	if staleAfter <= 0 {
		return false, nil
	}
	events, err := s.store.ListRunEvents(ctx, runID, 32)
	if err != nil {
		return false, err
	}
	for index := len(events) - 1; index >= 0; index-- {
		event := events[index]
		if !domain.IsSignOfLife(event.EventKind) {
			continue
		}
		if event.TS.IsZero() {
			continue
		}
		eventTS := event.TS.UTC()
		if !heartbeat.LastHeartbeatAt.IsZero() && !eventTS.After(heartbeat.LastHeartbeatAt.UTC()) {
			continue
		}
		if now.Sub(eventTS) <= staleAfter {
			return true, nil
		}
	}
	return false, nil
}

func (s *Service) staleRunLeaseOwnerHeartbeat(
	ctx context.Context,
	lease domain.RunLeaseRecord,
	now time.Time,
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
	if now.Sub(heartbeat.LastHeartbeatAt) < staleAfter {
		return heartbeat, false, nil
	}
	return heartbeat, true, nil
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

func isRecoverableRunStatus(status domain.RunStatus) bool {
	switch status {
	case domain.RunStatusQueued, domain.RunStatusRunning, domain.RunStatusWaitingForTask:
		return true
	default:
		return false
	}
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

func (s *Service) AcquireRunLease(ctx context.Context, req AcquireRunLeaseRequest) (domain.RunLeaseRecord, error) {
	return s.store.AcquireRunLease(ctx, domain.AcquireRunLeaseInput{
		RunID:    strings.TrimSpace(req.RunID),
		WorkerID: strings.TrimSpace(req.WorkerID),
		TTL:      req.TTL,
	})
}

func (s *Service) RenewRunLease(ctx context.Context, req RenewRunLeaseRequest) (domain.RunLeaseRecord, error) {
	return s.store.RenewRunLease(ctx, domain.RenewRunLeaseInput{
		RunID:      strings.TrimSpace(req.RunID),
		LeaseToken: strings.TrimSpace(req.LeaseToken),
		TTL:        req.TTL,
		Now:        req.Now,
	})
}

func (s *Service) ReleaseRunLease(ctx context.Context, req ReleaseRunLeaseRequest) error {
	return s.store.ReleaseRunLease(ctx, domain.ReleaseRunLeaseInput{
		RunID:      strings.TrimSpace(req.RunID),
		LeaseToken: strings.TrimSpace(req.LeaseToken),
	})
}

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

func (s *Service) eventIDLock(eventID string) *sync.Mutex {
	hash := fnv.New32a()
	_, _ = hash.Write([]byte(eventID))
	return &s.eventIDLocks[int(hash.Sum32())%len(s.eventIDLocks)]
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

func priorRunIDsFromMessages(messages []domain.ThreadMessage) []string {
	seen := map[string]bool{}
	runIDs := make([]string, 0)
	for index := len(messages) - 1; index >= 0; index-- {
		runID := strings.TrimSpace(messages[index].RunID)
		if runID == "" || seen[runID] {
			continue
		}
		seen[runID] = true
		runIDs = append(runIDs, runID)
	}
	return runIDs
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

func normalizeRuntimeFactsConfig(config RuntimeFactsConfig) RuntimeFactsConfig {
	config.ProductName = strings.TrimSpace(config.ProductName)
	if config.ProductName == "" {
		config.ProductName = "Ultra"
	}
	config.AppName = strings.TrimSpace(config.AppName)
	if config.AppName == "" {
		config.AppName = "BisQue Ultra Control Plane"
	}
	config.AppVersion = strings.TrimSpace(config.AppVersion)
	if config.AppVersion == "" {
		config.AppVersion = "dev"
	}
	config.Environment = strings.TrimSpace(config.Environment)
	if config.Environment == "" {
		config.Environment = "development"
	}
	config.PublicURL = strings.TrimRight(strings.TrimSpace(config.PublicURL), "/")
	config.DefaultUserTimezone = strings.TrimSpace(config.DefaultUserTimezone)
	if config.DefaultUserTimezone == "" {
		config.DefaultUserTimezone = "UTC"
	}
	return config
}

func (s *Service) stampRuntimeFacts(metadata domain.JSONMap) {
	now := s.now()
	if now.IsZero() {
		now = domain.Now()
	}
	now = now.UTC()
	timezone, location := runtimeFactsTimezone(metadata, s.runtimeFacts.DefaultUserTimezone)
	metadata["runtime_facts"] = domain.JSONMap{
		"run_started_at":         now.Format(time.RFC3339Nano),
		"current_datetime_utc":   now.Format(time.RFC3339Nano),
		"current_date_utc":       now.Format("Monday, January 2, 2006"),
		"user_timezone":          timezone,
		"local_datetime":         now.In(location).Format("Monday, January 2, 2006 15:04:05 MST"),
		"product_name":           s.runtimeFacts.ProductName,
		"app_name":               s.runtimeFacts.AppName,
		"app_version":            s.runtimeFacts.AppVersion,
		"deployment_environment": s.runtimeFacts.Environment,
		"public_url":             s.runtimeFacts.PublicURL,
	}
}

func runtimeFactsTimezone(metadata domain.JSONMap, fallback string) (string, *time.Location) {
	candidates := []string{
		strings.TrimSpace(anyString(metadata["user_timezone"])),
		strings.TrimSpace(anyString(metadata["timezone"])),
		strings.TrimSpace(fallback),
	}
	for _, candidate := range candidates {
		if candidate == "" {
			continue
		}
		location, err := time.LoadLocation(candidate)
		if err == nil {
			return candidate, location
		}
	}
	return "UTC", time.UTC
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

func anyString(value any) string {
	if value == nil {
		return ""
	}
	if text, ok := value.(string); ok {
		return text
	}
	return fmt.Sprint(value)
}

func copyStrings(values []string) []string {
	return append([]string(nil), values...)
}

func copyMessages(values []domain.ThreadMessage) []domain.ThreadMessage {
	return append([]domain.ThreadMessage(nil), values...)
}

func copyJSONMaps(values []domain.JSONMap) []domain.JSONMap {
	out := make([]domain.JSONMap, 0, len(values))
	for _, value := range values {
		out = append(out, cloneMap(value))
	}
	return out
}

func assignPriorAssistantRunIDs(messages []domain.ThreadMessage, priorRunID string) []domain.ThreadMessage {
	if strings.TrimSpace(priorRunID) == "" {
		return messages
	}
	for index := range messages {
		if messages[index].RunID != "" {
			continue
		}
		if strings.EqualFold(strings.TrimSpace(messages[index].Role), "assistant") {
			messages[index].RunID = priorRunID
		}
	}
	return messages
}

func sameTranscriptMessage(left domain.ThreadMessage, right domain.ThreadMessage) bool {
	leftRole := strings.TrimSpace(left.Role)
	rightRole := strings.TrimSpace(right.Role)
	if !strings.EqualFold(leftRole, rightRole) {
		return false
	}
	if strings.EqualFold(leftRole, "assistant") {
		return true
	}
	return left.Content == right.Content
}

func cloneMap(value domain.JSONMap) domain.JSONMap {
	out := domain.JSONMap{}
	for key, item := range value {
		out[key] = item
	}
	return out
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

func fallbackString(value string, fallback string) string {
	if strings.TrimSpace(value) != "" {
		return value
	}
	return fallback
}
