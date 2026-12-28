package domain

import "fmt"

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
