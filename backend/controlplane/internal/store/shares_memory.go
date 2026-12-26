package store

import (
	"context"
	"slices"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func (s *MemoryStore) CreateResourceCollectionShareGrant(ctx context.Context, input domain.CreateResourceCollectionShareGrantInput) (domain.CreateResourceCollectionShareGrantResult, error) {
	_ = ctx
	grant, err := newCollectionGrant(input)
	if err != nil {
		return domain.CreateResourceCollectionShareGrantResult{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	collection, err := s.ownActiveCollectionLocked(input.CollectionID, input.OwnerUserID, input.OwnerOrgID)
	if err != nil {
		return domain.CreateResourceCollectionShareGrantResult{}, err
	}
	sharedAt := grant.CreatedAt
	shares := s.activeCollectionShareGrantsLocked(collection.CollectionID)
	if there := slices.IndexFunc(shares, func(share domain.ResourceCollectionShareGrantRecord) bool {
		return share.GranteeUserID == grant.GranteeUserID && share.GranteeOrgID == grant.GranteeOrgID
	}); there >= 0 {
		grant = shares[there]
	} else if _, exists := s.collectionGrants[grant.GrantID]; exists {
		return domain.CreateResourceCollectionShareGrantResult{}, ErrConflict
	}
	grant.OwnerUserID, grant.OwnerOrgID, grant.OwnerRole = collection.OwnerUserID, collection.OwnerOrgID, collection.OwnerRole
	s.collectionGrants[grant.GrantID] = grant
	members := s.collectionMembersForCollectionLocked(collection.CollectionID)
	result := domain.CreateResourceCollectionShareGrantResult{Grant: grant, ResourceGrants: make([]domain.ResourceShareGrantRecord, 0, len(members))}
	for _, member := range members {
		resource, ok := s.resources[member.ResourceID]
		if !ok || !resourceVisibleToOwner(resource, input.OwnerUserID, input.OwnerOrgID) || strings.TrimSpace(resource.Status) != "active" {
			continue
		}
		resourceGrant, err := s.shareCollectionFileLocked(grant, resource, sharedAt, "resource_collection_share")
		if err != nil {
			return domain.CreateResourceCollectionShareGrantResult{}, err
		}
		result.ResourceGrants = append(result.ResourceGrants, resourceGrant)
	}
	return result, s.createResourceEventsLocked(shareEvents(
		"resource.shared", input.OwnerUserID, input.OwnerOrgID, sharedAt,
		&viaFolder{collection, "resource_collection_share"}, result.ResourceGrants...,
	))
}

func (s *MemoryStore) CreateResourceShareGrant(ctx context.Context, input domain.CreateResourceShareGrantInput) (domain.ResourceShareGrantRecord, error) {
	_ = ctx
	grant, err := newResourceGrant(input)
	if err != nil {
		return domain.ResourceShareGrantRecord{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	resource, ok := s.resources[grant.ResourceID]
	if !ok || !resourceVisibleToOwner(resource, input.OwnerUserID, input.OwnerOrgID) || strings.TrimSpace(resource.Status) != "active" {
		return domain.ResourceShareGrantRecord{}, ErrNotFound
	}
	sharedAt := grant.CreatedAt
	grant, err = s.shareResourceLocked(resource, grant)
	if err != nil {
		return domain.ResourceShareGrantRecord{}, err
	}
	return grant, s.createResourceEventsLocked(shareEvents("resource.shared", input.OwnerUserID, input.OwnerOrgID, sharedAt, nil, grant))
}

func (s *MemoryStore) activeCollectionShareGrantsLocked(collectionID string) []domain.ResourceCollectionShareGrantRecord {
	var shares []domain.ResourceCollectionShareGrantRecord
	for _, share := range s.collectionGrants {
		if share.CollectionID == collectionID && share.Status == "active" {
			shares = append(shares, share)
		}
	}
	slices.SortFunc(shares, func(a, b domain.ResourceCollectionShareGrantRecord) int { return strings.Compare(a.GrantID, b.GrantID) })
	return shares
}

func (s *MemoryStore) ListResourceShareGrantsForResource(ctx context.Context, input domain.ListResourceShareGrantsInput) ([]domain.ResourceShareGrantRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	resourceID := strings.TrimSpace(input.ResourceID)
	resource, ok := s.resources[resourceID]
	if !ok || !resourceVisibleToOwner(resource, input.OwnerUserID, input.OwnerOrgID) || strings.TrimSpace(resource.Status) != "active" {
		return nil, ErrNotFound
	}
	status := strings.TrimSpace(input.Status)
	grants := make([]domain.ResourceShareGrantRecord, 0)
	for _, grant := range s.resourceGrants {
		if grant.ResourceID == resourceID && (status == "" || grant.Status == status) {
			grants = append(grants, grant)
		}
	}
	grants = onePerPerson(grants)
	sortNewestFirst(grants, func(grant domain.ResourceShareGrantRecord) (time.Time, string) { return grant.CreatedAt, grant.GrantID })
	return pageOf(grants, input.Limit, 0, resourcePageSize), nil
}

// RevokeResourceShareGrant ends all of a person's access to a file, whether it comes from the file or from its folders.
func (s *MemoryStore) RevokeResourceShareGrant(ctx context.Context, input domain.RevokeResourceShareGrantInput) (domain.ResourceShareGrantRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	resourceID := strings.TrimSpace(input.ResourceID)
	resource, ok := s.resources[resourceID]
	if !ok || !resourceVisibleToOwner(resource, input.OwnerUserID, input.OwnerOrgID) || strings.TrimSpace(resource.Status) != "active" {
		return domain.ResourceShareGrantRecord{}, ErrNotFound
	}
	listed, ok := s.resourceGrants[strings.TrimSpace(input.GrantID)]
	if !ok || listed.ResourceID != resourceID || listed.Status != "active" {
		return domain.ResourceShareGrantRecord{}, ErrNotFound
	}
	revokedAt := timeOr(input.RevokedAt, domain.Now())
	s.revokeResourceGrantsLocked(revokedAt, func(grant domain.ResourceShareGrantRecord) bool {
		return grant.ResourceID == resourceID && samePerson(grant, listed)
	})
	revoked := s.resourceGrants[listed.GrantID]
	return revoked, s.createResourceEventsLocked(shareEvents("resource.share_revoked", input.OwnerUserID, input.OwnerOrgID, revokedAt, nil, revoked))
}

// resourceShareSummaryLocked tells the owner of everybody with whom a file is shared, and everybody else only of those
// shares that concern them.
func (s *MemoryStore) resourceShareSummaryLocked(resource domain.ResourceRecord, userID string, orgID string) domain.ResourceShareSummary {
	var active []domain.ResourceShareGrantRecord
	for _, grant := range s.resourceGrants {
		if grant.ResourceID == resource.ResourceID && grant.Status == "active" {
			active = append(active, grant)
		}
	}
	active = onePerPerson(active)
	public, personal := 0, 0
	for _, grant := range active {
		if grant.GranteeUserID == domain.PublicResourceGranteeUserID {
			public++
		} else if resourceGrantMatchesPrincipal(grant, userID, orgID) {
			personal++
		}
	}
	owned := resourceVisibleToOwner(resource, userID, orgID)
	summary := domain.ResourceShareSummary{ShareStatus: "private", SharedWithMe: !owned && personal > 0}
	switch {
	case public > 0:
		summary.ShareStatus, summary.ActiveGrantCount, summary.Public = "public", public, true
	case owned && len(active) > 0:
		summary.ShareStatus, summary.ActiveGrantCount, summary.SharedByMe = "shared_by_me", len(active), true
	case summary.SharedWithMe:
		summary.ShareStatus, summary.ActiveGrantCount = "shared_with_me", personal
	}
	return summary
}

func resourceGrantMatchesPrincipal(grant domain.ResourceShareGrantRecord, userID string, orgID string) bool {
	userID = strings.TrimSpace(userID)
	orgID = strings.TrimSpace(orgID)
	granteeUserID := strings.TrimSpace(grant.GranteeUserID)
	granteeOrgID := strings.TrimSpace(grant.GranteeOrgID)
	if granteeUserID == domain.PublicResourceGranteeUserID {
		return true
	}
	if granteeUserID != "" && granteeUserID == userID {
		return granteeOrgID == "" || granteeOrgID == orgID
	}
	return granteeUserID == "" && granteeOrgID != "" && granteeOrgID == orgID
}

func resourceMatchesSharingFilter(summary domain.ResourceShareSummary, sharing string) bool {
	switch sharing {
	case "", "all":
		return true
	case "shared":
		return summary.ShareStatus != "private"
	default:
		return summary.ShareStatus == sharing
	}
}

func collectionGrantMatchesPrincipal(grant domain.ResourceCollectionShareGrantRecord, userID string, orgID string) bool {
	userID = strings.TrimSpace(userID)
	orgID = strings.TrimSpace(orgID)
	granteeUserID := strings.TrimSpace(grant.GranteeUserID)
	granteeOrgID := strings.TrimSpace(grant.GranteeOrgID)
	if granteeUserID == domain.PublicResourceGranteeUserID {
		return true
	}
	if granteeUserID != "" && granteeUserID == userID {
		return granteeOrgID == "" || granteeOrgID == orgID
	}
	return granteeUserID == "" && granteeOrgID != "" && granteeOrgID == orgID
}

func (s *MemoryStore) ListResourceCollectionShareGrantsForCollection(ctx context.Context, collectionID string, ownerUserID string, ownerOrgID string) ([]domain.ResourceCollectionShareGrantRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	collection, err := s.ownCollectionLocked(collectionID, ownerUserID, ownerOrgID)
	if err != nil {
		return nil, err
	}
	grants := []domain.ResourceCollectionShareGrantRecord{}
	for _, grant := range s.collectionGrants {
		if grant.CollectionID == collection.CollectionID {
			grants = append(grants, grant)
		}
	}
	sortNewestFirst(grants, func(grant domain.ResourceCollectionShareGrantRecord) (time.Time, string) {
		return grant.CreatedAt, grant.GrantID
	})
	return grants, nil
}

func (s *MemoryStore) RevokeResourceCollectionShareGrant(ctx context.Context, collectionID string, grantID string, ownerUserID string, ownerOrgID string, revokedAt time.Time) (domain.ResourceCollectionShareGrantRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	collection, err := s.ownCollectionLocked(collectionID, ownerUserID, ownerOrgID)
	if err != nil {
		return domain.ResourceCollectionShareGrantRecord{}, err
	}
	share, ok := s.collectionGrants[strings.TrimSpace(grantID)]
	if !ok || share.CollectionID != collection.CollectionID || share.Status != "active" {
		return domain.ResourceCollectionShareGrantRecord{}, ErrNotFound
	}
	revokedAt = timeOr(revokedAt, domain.Now())
	share.Status, share.RevokedAt, share.UpdatedAt = "revoked", revokedAt, revokedAt
	s.collectionGrants[share.GrantID] = share
	lost := s.revokeResourceGrantsLocked(revokedAt, func(grant domain.ResourceShareGrantRecord) bool { return sourceGrantID(grant) == share.GrantID })
	return share, s.createResourceEventsLocked(shareEvents(
		"resource.share_revoked", ownerUserID, ownerOrgID, revokedAt, &viaFolder{collection, "resource_collection_share"}, lost...,
	))
}
