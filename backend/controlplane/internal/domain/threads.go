package domain

import (
	"time"
)

type ThreadStatus string

const (
	ThreadStatusActive   ThreadStatus = "active"
	ThreadStatusArchived ThreadStatus = "archived"
	ThreadStatusDeleted  ThreadStatus = "deleted"

	RunStatusQueued          RunStatus = "queued"
	RunStatusRunning         RunStatus = "running"
	RunStatusWaitingForInput RunStatus = "waiting_for_input"
	RunStatusWaitingForTask  RunStatus = "waiting_for_task"
	RunStatusSucceeded       RunStatus = "succeeded"
	RunStatusFailed          RunStatus = "failed"
	RunStatusCanceled        RunStatus = "canceled"
)

type ThreadMessage struct {
	MessageID string    `json:"message_id,omitempty"`
	ThreadID  string    `json:"thread_id,omitempty"`
	Role      string    `json:"role"`
	Content   string    `json:"content"`
	CreatedAt time.Time `json:"created_at,omitempty"`
	Metadata  JSONMap   `json:"metadata,omitempty"`
	RunID     string    `json:"run_id,omitempty"`
	// RemovedAt is when the message was no longer in the chat, or zero. A person can remove a message, change it or
	// ask again. The runs from before that time keep it.
	RemovedAt time.Time `json:"-"`
}

type ThreadRecord struct {
	ThreadID     string       `json:"thread_id"`
	UserID       string       `json:"user_id,omitempty"`
	Title        string       `json:"title,omitempty"`
	Status       ThreadStatus `json:"status"`
	CreatedAt    time.Time    `json:"created_at"`
	UpdatedAt    time.Time    `json:"updated_at"`
	LatestRunID  string       `json:"latest_run_id,omitempty"`
	CheckpointID string       `json:"checkpoint_id,omitempty"`
	Summary      string       `json:"summary,omitempty"`
	Metadata     JSONMap      `json:"metadata"`
}

// ErasedThread says whose files a deleted conversation leaves on disk.
type ErasedThread struct {
	RunIDs       []string
	ArtifactURIs []string // of all artifacts that have one
}

type ThreadListPage struct {
	Threads    []ThreadRecord
	TotalCount int
	Limit      int
	Offset     int
}

type CreateThreadInput struct {
	UserID          string
	Title           string
	Metadata        JSONMap
	InitialMessages []ThreadMessage
}

type UpdateThreadInput struct {
	ThreadID string
	UserID   string
	Title    string
	Metadata JSONMap
}

type ApplyGeneratedThreadTitleInput struct {
	ThreadID   string
	RunID      string
	Title      string
	Generation JSONMap
}
