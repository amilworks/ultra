package domain

import (
	"time"
)

type RunStatus string

type RunRecord struct {
	RunID           string     `json:"run_id"`
	ThreadID        string     `json:"thread_id,omitempty"`
	UserID          string     `json:"user_id,omitempty"`
	Goal            string     `json:"goal"`
	Status          RunStatus  `json:"status"`
	WorkflowKind    string     `json:"workflow_kind"`
	Mode            string     `json:"mode,omitempty"`
	CurrentNode     string     `json:"current_node,omitempty"`
	ParentRunID     string     `json:"parent_run_id,omitempty"`
	PlannerVersion  string     `json:"planner_version,omitempty"`
	AgentRole       string     `json:"agent_role,omitempty"`
	TraceGroupID    string     `json:"trace_group_id,omitempty"`
	CheckpointID    string     `json:"checkpoint_id,omitempty"`
	CheckpointState JSONMap    `json:"checkpoint_state,omitempty"`
	BudgetState     JSONMap    `json:"budget_state,omitempty"`
	ResponseText    string     `json:"response_text,omitempty"`
	Error           string     `json:"error,omitempty"`
	CreatedAt       time.Time  `json:"created_at"`
	UpdatedAt       time.Time  `json:"updated_at"`
	StartedAt       *time.Time `json:"started_at,omitempty"`
	CompletedAt     *time.Time `json:"completed_at,omitempty"`
	Metadata        JSONMap    `json:"metadata"`
}

// RunHistorySearchOptions parameterizes an episodic-memory search over a single
// user's past runs. Query is matched (case-insensitively) against run goal,
// final response, and thread title; Since bounds recency; ExcludeRunID drops the
// current run so the agent never "recalls" the conversation it is in. Store
// implementations also exclude every run from a thread carrying Note privacy
// lineage so legacy unmarked descendants cannot become cross-conversation
// memory during a rolling upgrade.
type RunHistorySearchOptions struct {
	Query        string
	Since        *time.Time
	Limit        int
	ExcludeRunID string
}

// RunHistoryHit is one past run surfaced by episodic search.
type RunHistoryHit struct {
	RunID           string     `json:"run_id"`
	ThreadID        string     `json:"thread_id,omitempty"`
	Title           string     `json:"title,omitempty"`
	Goal            string     `json:"goal"`
	ResponseSnippet string     `json:"response_snippet,omitempty"`
	CompletedAt     *time.Time `json:"completed_at,omitempty"`
}

type RunEventRecord struct {
	EventID        string    `json:"event_id,omitempty"`
	Sequence       int64     `json:"sequence,omitempty"`
	SourceSequence int64     `json:"source_sequence,omitempty"`
	RunID          string    `json:"run_id"`
	ThreadID       string    `json:"thread_id,omitempty"`
	EventKind      string    `json:"event_kind"`
	EventType      string    `json:"event_type,omitempty"`
	NodeName       string    `json:"node_name,omitempty"`
	TaskID         string    `json:"task_id,omitempty"`
	CheckpointID   string    `json:"checkpoint_id,omitempty"`
	ScopeID        string    `json:"scope_id,omitempty"`
	AgentRole      string    `json:"agent_role,omitempty"`
	Level          string    `json:"level,omitempty"`
	TS             time.Time `json:"ts,omitempty"`
	Message        string    `json:"message,omitempty"`
	Payload        JSONMap   `json:"payload"`
}

type ArtifactRecord struct {
	ArtifactID    string    `json:"artifact_id"`
	RunID         string    `json:"run_id"`
	ThreadID      string    `json:"thread_id,omitempty"`
	Kind          string    `json:"kind"`
	Path          string    `json:"path,omitempty"`
	SourcePath    string    `json:"source_path,omitempty"`
	PreviewPath   string    `json:"preview_path,omitempty"`
	Title         string    `json:"title,omitempty"`
	ResultGroupID string    `json:"result_group_id,omitempty"`
	MimeType      string    `json:"mime_type,omitempty"`
	SizeBytes     int64     `json:"size_bytes,omitempty"`
	SHA256        string    `json:"sha256,omitempty"`
	StorageURI    string    `json:"storage_uri,omitempty"`
	ToolName      string    `json:"tool_name,omitempty"`
	Category      string    `json:"category,omitempty"`
	CreatedAt     time.Time `json:"created_at"`
	UpdatedAt     time.Time `json:"updated_at,omitempty"`
	Metadata      JSONMap   `json:"metadata"`
}

// Mid-run steering statuses. A steer is pending until the worker injects it
// into the running agent loop (applied) or the run reaches a terminal state
// without it ever being seen (missed).
const (
	RunSteerStatusPending = "pending"
	RunSteerStatusApplied = "applied"
	RunSteerStatusMissed  = "missed"
)

type RunSteerMessageRecord struct {
	SteerID   string `json:"steer_id"`
	RunID     string `json:"run_id"`
	ThreadID  string `json:"thread_id"`
	UserID    string `json:"user_id,omitempty"`
	MessageID string `json:"message_id"`
	Content   string `json:"content"`
	// FileIDs are uploads attached to the steer. They ride the trusted
	// control-plane channel because workers treat run-stamped file ids as the
	// only filesystem authority — ids appearing merely in message text are
	// rejected by the staging tools.
	FileIDs   []string   `json:"file_ids,omitempty"`
	Status    string     `json:"status"`
	CreatedAt time.Time  `json:"created_at"`
	AppliedAt *time.Time `json:"applied_at,omitempty"`
	UpdatedAt time.Time  `json:"updated_at"`
}

type CreateRunSteerMessageInput struct {
	SteerID   string
	RunID     string
	ThreadID  string
	UserID    string
	MessageID string
	Content   string
	FileIDs   []string
	CreatedAt time.Time
}

type WorkerHeartbeatRecord struct {
	WorkerID        string    `json:"worker_id"`
	WorkerKind      string    `json:"worker_kind"`
	Status          string    `json:"status"`
	CurrentRunID    string    `json:"current_run_id,omitempty"`
	Hostname        string    `json:"hostname,omitempty"`
	Version         string    `json:"version,omitempty"`
	StartedAt       time.Time `json:"started_at"`
	LastHeartbeatAt time.Time `json:"last_heartbeat_at"`
	UpdatedAt       time.Time `json:"updated_at"`
	Metadata        JSONMap   `json:"metadata"`
	// ReadAt is when the store read the heartbeat, by the clock that it stamps
	// heartbeats with.
	ReadAt time.Time `json:"-"`
}

type AcquireRunLeaseInput struct {
	RunID    string
	WorkerID string
	TTL      time.Duration
	Now      time.Time
}

type RenewRunLeaseInput struct {
	RunID      string
	LeaseToken string
	TTL        time.Duration
	Now        time.Time
}

type ReleaseRunLeaseInput struct {
	RunID      string
	LeaseToken string
}

type UpsertWorkerHeartbeatInput struct {
	WorkerID        string
	WorkerKind      string
	Status          string
	CurrentRunID    string
	Hostname        string
	Version         string
	StartedAt       time.Time
	LastHeartbeatAt time.Time
	Metadata        JSONMap
}

type CreateRunInput struct {
	ThreadID     string
	UserID       string
	Goal         string
	WorkflowKind string
	Mode         string
	// Messages are the ones that the chat did not have yet.
	Messages []ThreadMessage
	// RemovedMessageIDs are the stored messages that the chat no longer has.
	RemovedMessageIDs []string
	Metadata          JSONMap
	Internal          bool
}

// RunListInput selects runs, the latest change first. An empty field selects them all.
type RunListInput struct {
	UserID     string
	Status     string
	Unfinished bool   // only runs that have not ended
	Query      string // a part of the goal or of the run id, in upper or lower case
	Limit      int
	Offset     int
}

type CompleteRunInput struct {
	RunID        string
	ResponseText string
}

type AppendRunEventInput struct {
	EventID string `json:"event_id,omitempty"`
	// SourceSequence is the worker's own count of a run's events. It is zero for
	// an event that is not a worker's: such an event must not take a number,
	// because the worker's event with the same number would then be dropped.
	SourceSequence int64     `json:"sequence,omitempty"`
	RunID          string    `json:"run_id"`
	ThreadID       string    `json:"thread_id,omitempty"`
	EventKind      string    `json:"event_kind"`
	EventType      string    `json:"event_type,omitempty"`
	NodeName       string    `json:"node_name,omitempty"`
	TaskID         string    `json:"task_id,omitempty"`
	CheckpointID   string    `json:"checkpoint_id,omitempty"`
	ScopeID        string    `json:"scope_id,omitempty"`
	AgentRole      string    `json:"agent_role,omitempty"`
	Level          string    `json:"level,omitempty"`
	TS             time.Time `json:"ts,omitempty"`
	Message        string    `json:"message,omitempty"`
	Payload        JSONMap   `json:"payload"`
}

type CreateArtifactInput struct {
	ArtifactID    string
	RunID         string
	ThreadID      string
	Kind          string
	Path          string
	SourcePath    string
	PreviewPath   string
	Title         string
	ResultGroupID string
	MimeType      string
	SizeBytes     int64
	SHA256        string
	StorageURI    string
	ToolName      string
	Category      string
	Metadata      JSONMap
}
