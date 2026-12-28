package domain

import (
	"strings"
	"time"
)

type UploadSessionRecord struct {
	SessionID          string    `json:"session_id"`
	OwnerUserID        string    `json:"owner_user_id"`
	OwnerOrgID         string    `json:"owner_org_id,omitempty"`
	OwnerRole          string    `json:"owner_role,omitempty"`
	ProjectID          string    `json:"project_id,omitempty"`
	SourceType         string    `json:"source_type"`
	Status             string    `json:"status"`
	TotalBytes         int64     `json:"total_bytes"`
	BytesReceived      int64     `json:"bytes_received"`
	BytesVerified      int64     `json:"bytes_verified"`
	BytesCommitted     int64     `json:"bytes_committed"`
	IdempotencyKey     string    `json:"idempotency_key,omitempty"`
	BrowserFingerprint string    `json:"browser_fingerprint,omitempty"`
	Error              string    `json:"error,omitempty"`
	CreatedAt          time.Time `json:"created_at"`
	UpdatedAt          time.Time `json:"updated_at"`
	CompletedAt        time.Time `json:"completed_at,omitempty"`
	Metadata           JSONMap   `json:"metadata"`
}

type CreateUploadSessionInput struct {
	SessionID          string
	OwnerUserID        string
	OwnerOrgID         string
	OwnerRole          string
	ProjectID          string
	SourceType         string
	Status             string
	TotalBytes         int64
	BytesReceived      int64
	BytesVerified      int64
	BytesCommitted     int64
	IdempotencyKey     string
	BrowserFingerprint string
	Error              string
	CreatedAt          time.Time
	UpdatedAt          time.Time
	CompletedAt        time.Time
	Metadata           JSONMap
}

// UpdateUploadSessionInput replaces the state of an upload. How much has arrived follows from its files and pieces.
type UpdateUploadSessionInput struct {
	SessionID   string
	OwnerUserID string
	OwnerOrgID  string
	Status      string
	Error       string
	UpdatedAt   time.Time
	CompletedAt time.Time
	Metadata    JSONMap
}

type UploadSessionTotals struct {
	BytesReceived  int64
	BytesVerified  int64
	BytesCommitted int64
	AllComplete    bool
}

type UploadSessionOperationalMetrics struct {
	Total          int   `json:"total"`
	Active         int   `json:"active"`
	Paused         int   `json:"paused"`
	Completed      int   `json:"completed"`
	Failed         int   `json:"failed"`
	Canceled       int   `json:"canceled"`
	Other          int   `json:"other"`
	BytesTotal     int64 `json:"bytes_total"`
	BytesReceived  int64 `json:"bytes_received"`
	BytesVerified  int64 `json:"bytes_verified"`
	BytesCommitted int64 `json:"bytes_committed"`
}

func (metrics *UploadSessionOperationalMetrics) AddSession(session UploadSessionRecord) {
	metrics.Total++
	switch strings.ToLower(strings.TrimSpace(session.Status)) {
	case "", "active":
		metrics.Active++
	case "paused":
		metrics.Paused++
	case "completed":
		metrics.Completed++
	case "failed":
		metrics.Failed++
	case "canceled", "cancelled":
		metrics.Canceled++
	default:
		metrics.Other++
	}
	metrics.BytesTotal += session.TotalBytes
	metrics.BytesReceived += session.BytesReceived
	metrics.BytesVerified += session.BytesVerified
	metrics.BytesCommitted += session.BytesCommitted
}

type UploadSessionEventRecord struct {
	EventID     string    `json:"event_id"`
	SessionID   string    `json:"session_id"`
	ActorUserID string    `json:"actor_user_id,omitempty"`
	ActorOrgID  string    `json:"actor_org_id,omitempty"`
	EventType   string    `json:"event_type"`
	TS          time.Time `json:"ts"`
	Metadata    JSONMap   `json:"metadata"`
}

type AppendUploadSessionEventInput struct {
	EventID     string
	SessionID   string
	ActorUserID string
	ActorOrgID  string
	EventType   string
	TS          time.Time
	Metadata    JSONMap
}

type UploadSessionFileRecord struct {
	SessionID      string    `json:"session_id"`
	FileToken      string    `json:"file_token"`
	ResourceID     string    `json:"resource_id,omitempty"`
	OriginalName   string    `json:"original_name"`
	RelativePath   string    `json:"relative_path,omitempty"`
	ContentType    string    `json:"content_type,omitempty"`
	SizeBytes      int64     `json:"size_bytes"`
	DeclaredSHA256 string    `json:"declared_sha256,omitempty"`
	ComputedSHA256 string    `json:"computed_sha256,omitempty"`
	Status         string    `json:"status"`
	Error          string    `json:"error,omitempty"`
	CreatedAt      time.Time `json:"created_at"`
	UpdatedAt      time.Time `json:"updated_at"`
	CompletedAt    time.Time `json:"completed_at,omitempty"`
	Metadata       JSONMap   `json:"metadata"`
}

// UploadedFile is a file of an upload with what the catalog says about the resource it became. The status is empty as
// long as the catalog has no such resource.
type UploadedFile struct {
	UploadSessionFileRecord
	ResourceStatus string
	StorageURI     string
	StoragePath    string
}

type UpsertUploadSessionFileInput struct {
	SessionID      string
	FileToken      string
	ResourceID     string
	OriginalName   string
	RelativePath   string
	ContentType    string
	SizeBytes      int64
	DeclaredSHA256 string
	ComputedSHA256 string
	Status         string
	Error          string
	CreatedAt      time.Time
	UpdatedAt      time.Time
	CompletedAt    time.Time
	Metadata       JSONMap
}

type UploadChunkRecord struct {
	SessionID  string    `json:"session_id"`
	FileToken  string    `json:"file_token"`
	ChunkIndex int       `json:"chunk_index"`
	Offset     int64     `json:"offset"`
	SizeBytes  int64     `json:"size_bytes"`
	SHA256     string    `json:"sha256"`
	Status     string    `json:"status"`
	StorageURI string    `json:"storage_uri,omitempty"`
	ReceivedAt time.Time `json:"received_at,omitempty"`
	VerifiedAt time.Time `json:"verified_at,omitempty"`
	Error      string    `json:"error,omitempty"`
	Metadata   JSONMap   `json:"metadata"`
}

type UpsertUploadChunkInput struct {
	SessionID  string
	FileToken  string
	ChunkIndex int
	Offset     int64
	SizeBytes  int64
	SHA256     string
	Status     string
	StorageURI string
	ReceivedAt time.Time
	VerifiedAt time.Time
	Error      string
	Metadata   JSONMap
}
