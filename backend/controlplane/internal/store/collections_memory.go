package store

import (
	"context"
	"fmt"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func (s *MemoryStore) CreateResourceCollection(ctx context.Context, input domain.CreateResourceCollectionInput) (domain.ResourceCollectionRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	collectionID := strings.TrimSpace(input.CollectionID)
	if collectionID == "" {
		collectionID = domain.NewID("collection")
	}
	ownerUserID := strings.TrimSpace(input.OwnerUserID)
	if ownerUserID == "" {
		ownerUserID = "local-user"
	}
	parentCollectionID := strings.TrimSpace(input.ParentCollectionID)
	if parentCollectionID != "" {
		parent, err := s.ownActiveCollectionLocked(parentCollectionID, ownerUserID, input.OwnerOrgID)
		if err != nil {
			return domain.ResourceCollectionRecord{}, err
		}
		if parent.CollectionType != "folder" {
			return domain.ResourceCollectionRecord{}, ErrParentNotFolder
		}
	}
	if _, exists := s.collections[collectionID]; exists {
		return domain.ResourceCollectionRecord{}, ErrConflict
	}
	now := domain.Now()
	createdAt := input.CreatedAt
	if createdAt.IsZero() {
		createdAt = now
	}
	updatedAt := input.UpdatedAt
	if updatedAt.IsZero() {
		updatedAt = createdAt
	}
	collectionType := strings.ToLower(strings.TrimSpace(input.CollectionType))
	if collectionType == "" {
		collectionType = "collection"
	}
	status := strings.TrimSpace(input.Status)
	if status == "" {
		status = "active"
	}
	collection := domain.ResourceCollectionRecord{
		CollectionID:       collectionID,
		OwnerUserID:        ownerUserID,
		OwnerOrgID:         strings.TrimSpace(input.OwnerOrgID),
		OwnerRole:          strings.TrimSpace(input.OwnerRole),
		ProjectID:          strings.TrimSpace(input.ProjectID),
		ParentCollectionID: parentCollectionID,
		Name:               strings.TrimSpace(input.Name),
		Description:        strings.TrimSpace(input.Description),
		CollectionType:     collectionType,
		Status:             status,
		ResourceCount:      0,
		CreatedAt:          createdAt.UTC(),
		UpdatedAt:          updatedAt.UTC(),
		Metadata:           mapOrEmpty(input.Metadata),
	}
	s.collections[collection.CollectionID] = collection
	return collection, nil
}

func (s *MemoryStore) GetResourceCollectionForUser(ctx context.Context, collectionID string, userID string, orgID string) (domain.ResourceCollectionRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	collection, ok := s.collections[strings.TrimSpace(collectionID)]
	if !ok || !s.collectionReadableByUserLocked(collection, userID, orgID) || strings.TrimSpace(collection.Status) != "active" {
		return domain.ResourceCollectionRecord{}, ErrNotFound
	}
	collection.ResourceCount = s.collectionResourceCountLocked(collection.CollectionID)
	return collection, nil
}

func (s *MemoryStore) RenameResourceCollectionForUser(ctx context.Context, input domain.RenameResourceCollectionInput) (domain.ResourceCollectionRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	name := strings.TrimSpace(input.Name)
	if name == "" {
		return domain.ResourceCollectionRecord{}, ErrNotFound
	}
	collection, err := s.ownActiveCollectionLocked(input.CollectionID, input.UserID, input.OrgID)
	if err != nil || collection.Name == name {
		return collection, err
	}
	change := domain.AppendResourceEventInput{
		EventType: "resource.collection_renamed", ActorUserID: input.UserID, ActorOrgID: input.OrgID,
		TS: timeOr(input.UpdatedAt, domain.Now()), Metadata: domain.JSONMap{"previous_name": collection.Name},
	}
	collection.Name = name
	return s.changeCollectionLocked(collection, change)
}

func (s *MemoryStore) ListResourceCollectionsForUser(ctx context.Context, input domain.ResourceCollectionListInput) (domain.ResourceCollectionListPage, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	status := strings.TrimSpace(input.Status)
	if status == "" {
		status = "active"
	}
	query := strings.ToLower(strings.TrimSpace(input.Query))
	collectionType := strings.ToLower(strings.TrimSpace(input.Type))
	projectID := strings.TrimSpace(input.ProjectID)
	collections := make([]domain.ResourceCollectionRecord, 0, len(s.collections))
	for _, collection := range s.collections {
		if collection.Status != status {
			continue
		}
		// Only its owner sees a folder that is not active.
		if !collectionVisibleToOwner(collection, input.UserID, input.OrgID) &&
			!(status == "active" && s.collectionReadableByUserLocked(collection, input.UserID, input.OrgID)) {
			continue
		}
		if collectionType != "" && collection.CollectionType != collectionType {
			continue
		}
		if projectID != "" && collection.ProjectID != projectID {
			continue
		}
		if query != "" && !resourceCollectionMatchesQuery(collection, query) {
			continue
		}
		collection.ResourceCount = s.collectionResourceCountLocked(collection.CollectionID)
		collections = append(collections, collection)
	}
	sortNewestFirst(collections, func(collection domain.ResourceCollectionRecord) (time.Time, string) {
		return collection.UpdatedAt, collection.CollectionID
	})
	return domain.ResourceCollectionListPage{
		Collections: pageOf(collections, input.Limit, input.Offset, resourcePageSize),
		TotalCount:  len(collections),
		Limit:       int(limit32(input.Limit, resourcePageSize)),
		Offset:      max(input.Offset, 0),
	}, nil
}

func (s *MemoryStore) SoftDeleteResourceCollectionForUser(ctx context.Context, collectionID string, userID string, orgID string, deletedAt time.Time) (domain.ResourceCollectionRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	collection, err := s.ownCollectionLocked(collectionID, userID, orgID)
	if err != nil {
		return domain.ResourceCollectionRecord{}, err
	}
	if collection.Status == "deleted" {
		return domain.ResourceCollectionRecord{}, ErrNotFound
	}
	// Mirror Postgres: a folder with active subfolders must not soft-delete.
	for _, candidate := range s.collections {
		if candidate.ParentCollectionID == collection.CollectionID && candidate.Status == "active" {
			return domain.ResourceCollectionRecord{}, fmt.Errorf("%w: collection has active subfolders", ErrConflict)
		}
	}
	collection.Status = "deleted"
	return s.changeCollectionLocked(collection, domain.AppendResourceEventInput{
		EventType: "resource.collection_deleted", ActorUserID: userID, ActorOrgID: orgID, TS: timeOr(deletedAt, domain.Now()),
	})
}

func (s *MemoryStore) RestoreResourceCollectionForUser(ctx context.Context, collectionID string, userID string, orgID string, restoredAt time.Time) (domain.ResourceCollectionRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	collection, err := s.ownCollectionLocked(collectionID, userID, orgID)
	if err != nil || collection.Status == "active" {
		return collection, err
	}
	collection.Status = "active"
	return s.changeCollectionLocked(collection, domain.AppendResourceEventInput{
		EventType: "resource.collection_restored", ActorUserID: userID, ActorOrgID: orgID, TS: timeOr(restoredAt, domain.Now()),
	})
}

// changeCollectionLocked stores a changed folder, and tells the history of its files about the change.
func (s *MemoryStore) changeCollectionLocked(collection domain.ResourceCollectionRecord, change domain.AppendResourceEventInput) (domain.ResourceCollectionRecord, error) {
	files := s.activeCollectionFilesLocked(collection.CollectionID)
	if err := s.createResourceEventsLocked(folderEvents(change, collection, files)); err != nil {
		return domain.ResourceCollectionRecord{}, err
	}
	collection.UpdatedAt = change.TS
	s.collections[collection.CollectionID] = collection
	return collection, nil
}

func (s *MemoryStore) AddResourcesToCollection(ctx context.Context, input domain.AddResourcesToCollectionInput) (domain.AddResourcesToCollectionResult, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	collection, err := s.ownActiveCollectionLocked(input.CollectionID, input.OwnerUserID, input.OwnerOrgID)
	if err != nil {
		return domain.AddResourcesToCollectionResult{}, err
	}
	resourceIDs := uniqueTrimmedStrings(input.ResourceIDs)
	for _, resourceID := range resourceIDs {
		resource, ok := s.resources[resourceID]
		if !ok || !resourceVisibleToOwner(resource, input.OwnerUserID, input.OwnerOrgID) || strings.TrimSpace(resource.Status) != "active" {
			return domain.AddResourcesToCollectionResult{}, ErrNotFound
		}
	}
	addedAt := timeOr(input.AddedAt, domain.Now())
	nextPosition := s.nextCollectionPositionLocked(collection.CollectionID)
	result := domain.AddResourcesToCollectionResult{Memberships: make([]domain.ResourceCollectionMembershipRecord, 0, len(resourceIDs))}
	var added []string
	for _, resourceID := range resourceIDs {
		key := collectionMemberKey(collection.CollectionID, resourceID)
		member, ok := s.collectionMembers[key]
		if !ok {
			member = domain.ResourceCollectionMembershipRecord{
				CollectionID:  collection.CollectionID,
				ResourceID:    resourceID,
				Position:      nextPosition,
				AddedByUserID: strings.TrimSpace(input.AddedByUserID),
				AddedAt:       addedAt,
				Metadata:      mapOrEmpty(input.Metadata),
			}
			s.collectionMembers[key] = member
			nextPosition++
			added = append(added, resourceID)
			for _, share := range s.activeCollectionShareGrantsLocked(collection.CollectionID) {
				grant, err := s.shareCollectionFileLocked(share, s.resources[resourceID], addedAt, "resource_collection_share_inherited")
				if err != nil {
					return domain.AddResourcesToCollectionResult{}, err
				}
				result.InheritedShareGrants = append(result.InheritedShareGrants, grant)
			}
		}
		result.Memberships = append(result.Memberships, member)
	}
	result.AddedCount = len(added)
	collection.UpdatedAt = addedAt
	collection.ResourceCount = s.collectionResourceCountLocked(collection.CollectionID)
	s.collections[collection.CollectionID] = collection
	result.Collection = collection
	return result, s.createResourceEventsLocked(append(folderEvents(domain.AppendResourceEventInput{
		EventType: "resource.collection_added", ActorUserID: input.OwnerUserID, ActorOrgID: input.OwnerOrgID, TS: addedAt,
	}, collection, added), shareEvents(
		"resource.shared", input.OwnerUserID, input.OwnerOrgID, addedAt,
		&viaFolder{collection, "resource_collection_share_inherited"}, result.InheritedShareGrants...,
	)...))
}

func (s *MemoryStore) RemoveResourcesFromCollection(ctx context.Context, input domain.RemoveResourcesFromCollectionInput) (domain.RemoveResourcesFromCollectionResult, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	collection, err := s.ownActiveCollectionLocked(input.CollectionID, input.OwnerUserID, input.OwnerOrgID)
	if err != nil {
		return domain.RemoveResourcesFromCollectionResult{}, err
	}
	resourceIDs := uniqueTrimmedStrings(input.ResourceIDs)
	for _, resourceID := range resourceIDs {
		if resource, ok := s.resources[resourceID]; !ok || !resourceVisibleToOwner(resource, input.OwnerUserID, input.OwnerOrgID) {
			return domain.RemoveResourcesFromCollectionResult{}, ErrNotFound
		}
	}
	removedAt := timeOr(input.RemovedAt, domain.Now())
	result := domain.RemoveResourcesFromCollectionResult{Memberships: make([]domain.ResourceCollectionMembershipRecord, 0, len(resourceIDs))}
	for _, member := range s.collectionMembersForCollectionLocked(collection.CollectionID) {
		if slices.Contains(resourceIDs, member.ResourceID) {
			delete(s.collectionMembers, collectionMemberKey(member.CollectionID, member.ResourceID))
			result.Memberships = append(result.Memberships, member)
		}
	}
	result.RemovedCount = len(result.Memberships)
	lost := s.revokeResourceGrantsLocked(removedAt, func(grant domain.ResourceShareGrantRecord) bool {
		return slices.Contains(resourceIDs, grant.ResourceID) && s.collectionGrants[sourceGrantID(grant)].CollectionID == collection.CollectionID
	})
	if result.RemovedCount > 0 {
		collection.UpdatedAt = removedAt
	}
	collection.ResourceCount = s.collectionResourceCountLocked(collection.CollectionID)
	s.collections[collection.CollectionID] = collection
	result.Collection = collection
	return result, s.createResourceEventsLocked(append(folderEvents(domain.AppendResourceEventInput{
		EventType: "resource.collection_removed", ActorUserID: input.OwnerUserID, ActorOrgID: input.OwnerOrgID, TS: removedAt,
	}, collection, filesOf(result.Memberships)), shareEvents(
		"resource.share_revoked", input.OwnerUserID, input.OwnerOrgID, removedAt,
		&viaFolder{collection, "resource_collection_membership"}, lost...,
	)...))
}

func (s *MemoryStore) ListResourcesForCollectionForUser(ctx context.Context, input domain.ResourceCollectionResourceListInput) (domain.ResourceListPage, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	collection, ok := s.collections[strings.TrimSpace(input.CollectionID)]
	if !ok || !s.collectionReadableByUserLocked(collection, input.UserID, input.OrgID) || strings.TrimSpace(collection.Status) != "active" {
		return domain.ResourceListPage{}, ErrNotFound
	}
	members := s.collectionMembersForCollectionLocked(collection.CollectionID)
	files := make([]domain.ResourceRecord, 0, len(members))
	for _, member := range members {
		files = append(files, s.resources[member.ResourceID])
	}
	return s.resourcePageLocked(files, collectionResourceFilter(input)), nil
}

func (s *MemoryStore) shareCollectionFileLocked(share domain.ResourceCollectionShareGrantRecord, resource domain.ResourceRecord, at time.Time, source string) (domain.ResourceShareGrantRecord, error) {
	metadata := cloneJSONMap(share.Metadata)
	metadata["collection_id"] = share.CollectionID
	metadata[sourceGrantKey] = share.GrantID
	metadata["source"] = source
	return s.shareResourceLocked(resource, domain.ResourceShareGrantRecord{
		GrantID:         domain.NewID("resource_grant"),
		GranteeUserID:   share.GranteeUserID,
		GranteeOrgID:    share.GranteeOrgID,
		Role:            share.Role,
		Status:          "active",
		CreatedByUserID: share.CreatedByUserID,
		CreatedAt:       at,
		UpdatedAt:       at,
		Metadata:        metadata,
	})
}

// ownCollectionLocked returns a folder of the owner, whatever its status.
func (s *MemoryStore) ownCollectionLocked(collectionID string, userID string, orgID string) (domain.ResourceCollectionRecord, error) {
	collection, ok := s.collections[strings.TrimSpace(collectionID)]
	if !ok || !collectionVisibleToOwner(collection, userID, orgID) {
		return domain.ResourceCollectionRecord{}, ErrNotFound
	}
	collection.ResourceCount = s.collectionResourceCountLocked(collection.CollectionID)
	return collection, nil
}

func (s *MemoryStore) ownActiveCollectionLocked(collectionID string, userID string, orgID string) (domain.ResourceCollectionRecord, error) {
	collection, err := s.ownCollectionLocked(collectionID, userID, orgID)
	if err == nil && collection.Status != "active" {
		return domain.ResourceCollectionRecord{}, ErrNotFound
	}
	return collection, err
}

func (s *MemoryStore) collectionMembersForCollectionLocked(collectionID string) []domain.ResourceCollectionMembershipRecord {
	collectionID = strings.TrimSpace(collectionID)
	members := make([]domain.ResourceCollectionMembershipRecord, 0)
	for _, member := range s.collectionMembers {
		if member.CollectionID == collectionID {
			members = append(members, member)
		}
	}
	sort.Slice(members, func(i, j int) bool {
		if members[i].Position == members[j].Position {
			if members[i].AddedAt.Equal(members[j].AddedAt) {
				return members[i].ResourceID < members[j].ResourceID
			}
			return members[i].AddedAt.Before(members[j].AddedAt)
		}
		return members[i].Position < members[j].Position
	})
	return members
}

func collectionVisibleToOwner(collection domain.ResourceCollectionRecord, userID string, orgID string) bool {
	if strings.TrimSpace(collection.OwnerUserID) != strings.TrimSpace(userID) {
		return false
	}
	ownerOrgID := strings.TrimSpace(collection.OwnerOrgID)
	return ownerOrgID == "" || ownerOrgID == strings.TrimSpace(orgID)
}

func (s *MemoryStore) collectionReadableByUserLocked(collection domain.ResourceCollectionRecord, userID string, orgID string) bool {
	if collectionVisibleToOwner(collection, userID, orgID) {
		return true
	}
	collectionID := strings.TrimSpace(collection.CollectionID)
	for _, grant := range s.collectionGrants {
		if strings.TrimSpace(grant.CollectionID) != collectionID || strings.TrimSpace(grant.Status) != "active" || strings.TrimSpace(grant.Role) != "read" {
			continue
		}
		if collectionGrantMatchesPrincipal(grant, userID, orgID) {
			return true
		}
	}
	return false
}

func collectionMemberKey(collectionID string, resourceID string) string {
	return strings.TrimSpace(collectionID) + "\x00" + strings.TrimSpace(resourceID)
}

func resourceCollectionMatchesQuery(collection domain.ResourceCollectionRecord, query string) bool {
	candidates := []string{
		collection.CollectionID,
		collection.Name,
		collection.Description,
	}
	for _, candidate := range candidates {
		if strings.Contains(strings.ToLower(strings.TrimSpace(candidate)), query) {
			return true
		}
	}
	return false
}

func (s *MemoryStore) collectionResourceCountLocked(collectionID string) int {
	return len(s.activeCollectionFilesLocked(collectionID))
}

func (s *MemoryStore) activeCollectionFilesLocked(collectionID string) []string {
	var files []string
	for _, member := range s.collectionMembers {
		if member.CollectionID == collectionID && s.resources[member.ResourceID].Status == domain.ResourceStatusActive {
			files = append(files, member.ResourceID)
		}
	}
	return files
}

func (s *MemoryStore) nextCollectionPositionLocked(collectionID string) int64 {
	var next int64
	for _, member := range s.collectionMembers {
		if member.CollectionID == collectionID && member.Position >= next {
			next = member.Position + 1
		}
	}
	return next
}
