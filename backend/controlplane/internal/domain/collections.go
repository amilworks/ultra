package domain

import (
	"time"
)

type ResourceCollectionShareGrantRecord struct {
	GrantID         string    `json:"grant_id"`
	CollectionID    string    `json:"collection_id"`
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

type CreateResourceCollectionShareGrantInput struct {
	GrantID         string
	CollectionID    string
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

type CreateResourceCollectionShareGrantResult struct {
	Grant          ResourceCollectionShareGrantRecord
	ResourceGrants []ResourceShareGrantRecord
}

type ResourceCollectionRecord struct {
	CollectionID       string    `json:"collection_id"`
	OwnerUserID        string    `json:"owner_user_id"`
	OwnerOrgID         string    `json:"owner_org_id,omitempty"`
	OwnerRole          string    `json:"owner_role,omitempty"`
	ProjectID          string    `json:"project_id,omitempty"`
	ParentCollectionID string    `json:"parent_collection_id,omitempty"`
	Name               string    `json:"name"`
	Description        string    `json:"description,omitempty"`
	CollectionType     string    `json:"collection_type"`
	Status             string    `json:"status"`
	ResourceCount      int       `json:"resource_count"`
	CreatedAt          time.Time `json:"created_at"`
	UpdatedAt          time.Time `json:"updated_at"`
	Metadata           JSONMap   `json:"metadata"`
}

type CreateResourceCollectionInput struct {
	CollectionID       string
	OwnerUserID        string
	OwnerOrgID         string
	OwnerRole          string
	ProjectID          string
	ParentCollectionID string
	Name               string
	Description        string
	CollectionType     string
	Status             string
	CreatedAt          time.Time
	UpdatedAt          time.Time
	Metadata           JSONMap
}

type RenameResourceCollectionInput struct {
	CollectionID string
	UserID       string
	OrgID        string
	Name         string
	UpdatedAt    time.Time
}

type ResourceCollectionListInput struct {
	UserID    string
	OrgID     string
	Query     string
	Type      string
	ProjectID string
	Status    string
	Limit     int
	Offset    int
}

type ResourceCollectionListPage struct {
	Collections []ResourceCollectionRecord
	TotalCount  int
	Limit       int
	Offset      int
}

type ResourceCollectionMembershipRecord struct {
	CollectionID  string    `json:"collection_id"`
	ResourceID    string    `json:"resource_id"`
	Position      int64     `json:"position"`
	AddedByUserID string    `json:"added_by_user_id,omitempty"`
	AddedAt       time.Time `json:"added_at"`
	Metadata      JSONMap   `json:"metadata"`
}

type AddResourcesToCollectionInput struct {
	CollectionID  string
	OwnerUserID   string
	OwnerOrgID    string
	ResourceIDs   []string
	AddedByUserID string
	AddedAt       time.Time
	Metadata      JSONMap
}

type AddResourcesToCollectionResult struct {
	Collection           ResourceCollectionRecord
	AddedCount           int
	Memberships          []ResourceCollectionMembershipRecord
	InheritedShareGrants []ResourceShareGrantRecord
}

type RemoveResourcesFromCollectionInput struct {
	CollectionID string
	OwnerUserID  string
	OwnerOrgID   string
	ResourceIDs  []string
	RemovedAt    time.Time
}

type RemoveResourcesFromCollectionResult struct {
	Collection   ResourceCollectionRecord
	RemovedCount int
	Memberships  []ResourceCollectionMembershipRecord
}

type ResourceCollectionResourceListInput struct {
	CollectionID    string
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
	Limit           int
	Offset          int
}
