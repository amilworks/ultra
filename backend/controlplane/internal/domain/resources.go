package domain

import (
	"fmt"
	"strings"
	"time"
)

// ResourceLimit is how many files, and how many bytes in all, a person, an organization or a project may keep. Zero
// means no limit.
type ResourceLimit struct {
	ScopeType    string // user, org or project
	ScopeID      string
	MaxResources int
	MaxBytes     int64
}

// ResourceRequest is the room that new files need.
type ResourceRequest struct {
	ProjectID string
	Resources int
	Bytes     int64
}

// ResourceQuotaError refuses files that do not fit into a limit. Its JSON form is part of the API.
type ResourceQuotaError struct {
	ScopeType        string `json:"scope_type"`
	ScopeID          string `json:"scope_id"`
	ProjectID        string `json:"project_id,omitempty"`
	LimitResources   int    `json:"limit_resources,omitempty"`
	CurrentResources int    `json:"current_resources"`
	LimitBytes       int64  `json:"limit_bytes,omitempty"`
	CurrentBytes     int64  `json:"current_bytes"`
	RequestedBytes   int64  `json:"requested_bytes"`
}

func (err *ResourceQuotaError) Error() string {
	return fmt.Sprintf("%s resource quota exceeded for %s", err.ScopeType, err.ScopeID)
}

// Check refuses a request that does not fit beside the files and bytes that are kept already.
func (limit ResourceLimit) Check(resources int, bytes int64, request ResourceRequest) error {
	refusal := &ResourceQuotaError{
		ScopeType: limit.ScopeType, ScopeID: limit.ScopeID, ProjectID: request.ProjectID,
		CurrentResources: resources, CurrentBytes: bytes, RequestedBytes: request.Bytes,
	}
	switch {
	case limit.MaxResources > 0 && request.Resources > limit.MaxResources-resources:
		refusal.LimitResources = limit.MaxResources
	case limit.MaxBytes > 0 && request.Bytes > limit.MaxBytes-bytes:
		refusal.LimitBytes = limit.MaxBytes
	default:
		return nil
	}
	return refusal
}

// AdoptResourceInput enters a new file in the catalog, together with its event.
type AdoptResourceInput struct {
	Resource UpsertResourceInput
	Event    AppendResourceEventInput
	// DuplicateEvent, if set, is written instead to a file of the owner that has the same content already.
	DuplicateEvent *AppendResourceEventInput
	Limits         []ResourceLimit
}

// AdoptResourceResult is the new file, or the one that was in the catalog before: the same file, or one with the same
// content.
type AdoptResourceResult struct {
	Resource ResourceRecord
	Existing bool
}

const (
	PublicResourceGranteeUserID    = "__public__"
	ResourceStatusActive           = "active"
	ResourceStatusDeleted          = "deleted"
	ResourceStatusPurging          = "purging"
	ResourceStatusRetentionBlocked = "retention_blocked"
)

type ResourceRecord struct {
	ResourceID         string               `json:"resource_id"`
	OriginalName       string               `json:"original_name"`
	ContentType        string               `json:"content_type,omitempty"`
	SizeBytes          int64                `json:"size_bytes"`
	SHA256             string               `json:"sha256,omitempty"`
	StorageURI         string               `json:"storage_uri,omitempty"`
	StoragePath        string               `json:"storage_path,omitempty"`
	SourceType         string               `json:"source_type"`
	ResourceKind       string               `json:"resource_kind"`
	SourceURI          string               `json:"source_uri,omitempty"`
	ProjectID          string               `json:"project_id,omitempty"`
	OwnerUserID        string               `json:"owner_user_id"`
	OwnerOrgID         string               `json:"owner_org_id,omitempty"`
	OwnerRole          string               `json:"owner_role,omitempty"`
	Status             string               `json:"status"`
	CreatedAt          time.Time            `json:"created_at"`
	UpdatedAt          time.Time            `json:"updated_at"`
	DeletedAt          time.Time            `json:"deleted_at,omitempty"`
	RetentionExpiresAt time.Time            `json:"retention_expires_at,omitempty"`
	Tags               []string             `json:"tags,omitempty"`
	Metadata           JSONMap              `json:"metadata"`
	ShareSummary       ResourceShareSummary `json:"share_summary,omitempty"`
}

type ResourceShareSummary struct {
	ShareStatus      string `json:"share_status"`
	ActiveGrantCount int    `json:"active_grant_count"`
	SharedByMe       bool   `json:"shared_by_me,omitempty"`
	SharedWithMe     bool   `json:"shared_with_me,omitempty"`
	Public           bool   `json:"public,omitempty"`
}

type ResourceListInput struct {
	UserID          string
	OrgID           string
	Query           string
	Kind            string
	Source          string
	ProjectID       string
	Sharing         string
	Tags            []string
	Descriptors     []string
	MetadataFilters []ResourceMetadataFilter
	CreatedAfter    time.Time
	CreatedBefore   time.Time
	Status          string
	Limit           int
	Offset          int
}

type ResourceListPage struct {
	Resources  []ResourceRecord
	TotalCount int
	Limit      int
	Offset     int
}

type ResourceMetadataFilter struct {
	Path     string
	Operator string
	Value    string
}

type UpsertResourceInput struct {
	ResourceID         string
	OriginalName       string
	ContentType        string
	SizeBytes          int64
	SHA256             string
	StorageURI         string
	StoragePath        string
	SourceType         string
	ResourceKind       string
	SourceURI          string
	ProjectID          string
	OwnerUserID        string
	OwnerOrgID         string
	OwnerRole          string
	Status             string
	CreatedAt          time.Time
	UpdatedAt          time.Time
	DeletedAt          time.Time
	RetentionExpiresAt time.Time
	Tags               []string
	Metadata           JSONMap
}

// ResourceLifecycleMutationInput binds one reversible resource lifecycle
// transition to its audit evidence. Stores commit the status change and event
// in one transaction so a retry can never observe a transitioned resource
// whose required audit event was lost.
type ResourceLifecycleMutationInput struct {
	ResourceID  string
	OwnerUserID string
	OwnerOrgID  string
	ActorUserID string
	ActorOrgID  string
	EventID     string
	TS          time.Time
	Metadata    JSONMap
	Limits      []ResourceLimit // a restored file counts again, so it has to fit
}

type ResourceLifecycleMutationResult struct {
	Resource ResourceRecord
	Event    ResourceEventRecord
}

// UpdateResourceInput changes the name and the metadata of a file. The expectations belong to the calibrations in the
// patch: the file and the revision that they were made for.
type UpdateResourceInput struct {
	ResourceID                 string
	UserID                     string
	OrgID                      string
	OriginalName               string  // empty if the name stays
	Patch                      JSONMap // merged into the metadata
	ExpectedSourceSHA256       string
	SelectionExpectedRevisions map[string]int
	Scene3dExpectedRevision    *int
	Source                     string // what asks for the update, for the history of the file
	UpdatedAt                  time.Time
}

type ResourceEventRecord struct {
	EventID     string    `json:"event_id"`
	ResourceID  string    `json:"resource_id"`
	ActorUserID string    `json:"actor_user_id,omitempty"`
	ActorOrgID  string    `json:"actor_org_id,omitempty"`
	EventType   string    `json:"event_type"`
	TS          time.Time `json:"ts"`
	Metadata    JSONMap   `json:"metadata"`
}

type AppendResourceEventInput struct {
	EventID     string
	ResourceID  string
	ActorUserID string
	ActorOrgID  string
	EventType   string
	TS          time.Time
	Metadata    JSONMap
}

type ResourceShareGrantRecord struct {
	GrantID         string    `json:"grant_id"`
	ResourceID      string    `json:"resource_id"`
	OwnerUserID     string    `json:"owner_user_id"`
	OwnerOrgID      string    `json:"owner_org_id,omitempty"`
	OwnerRole       string    `json:"owner_role,omitempty"`
	GranteeUserID   string    `json:"grantee_user_id,omitempty"`
	GranteeOrgID    string    `json:"grantee_org_id,omitempty"`
	Role            string    `json:"role"`
	Status          string    `json:"status"`
	CreatedByUserID string    `json:"created_by_user_id,omitempty"`
	CreatedAt       time.Time `json:"created_at"`
	UpdatedAt       time.Time `json:"updated_at"`
	RevokedAt       time.Time `json:"revoked_at,omitempty"`
	Metadata        JSONMap   `json:"metadata"`
}

type CreateResourceShareGrantInput struct {
	GrantID         string
	ResourceID      string
	OwnerUserID     string
	OwnerOrgID      string
	OwnerRole       string
	GranteeUserID   string
	GranteeOrgID    string
	Public          bool
	Role            string
	Status          string
	CreatedByUserID string
	CreatedAt       time.Time
	UpdatedAt       time.Time
	Metadata        JSONMap
}

type ListResourceShareGrantsInput struct {
	ResourceID  string
	OwnerUserID string
	OwnerOrgID  string
	Status      string
	Limit       int
}

type RevokeResourceShareGrantInput struct {
	GrantID     string
	ResourceID  string
	OwnerUserID string
	OwnerOrgID  string
	RevokedAt   time.Time
}

type ResourceStorageStats struct {
	TotalResources int
	TotalBytes     int64
}

// ResourceRetentionBacklog separates reclaimable soft-deleted resources from
// terminal retention rows that require operator action (for example externally
// managed sources). This keeps blocked storage visible without letting poison
// rows starve ordinary reclamation.
type ResourceRetentionBacklog struct {
	Count        int64
	Bytes        int64
	BlockedCount int64
	BlockedBytes int64
	PurgingCount int64
	PurgingBytes int64
}

// IsCanonicalResourceID reports whether value is safe to use as both a catalog
// identity and a single filesystem path component. Resource IDs are immutable
// lifecycle identities, so accepting filepath aliases such as "." or ".." would
// create rows that cannot be reclaimed safely.
func IsCanonicalResourceID(value string) bool {
	if value == "" || value == "." || value == ".." || strings.TrimSpace(value) != value {
		return false
	}
	for _, char := range value {
		switch {
		case char >= 'a' && char <= 'z':
		case char >= 'A' && char <= 'Z':
		case char >= '0' && char <= '9':
		case char == '_' || char == '-' || char == '.' || char == ':':
		default:
			return false
		}
	}
	return true
}
