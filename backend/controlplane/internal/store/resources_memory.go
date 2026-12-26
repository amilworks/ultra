package store

import (
	"context"
	"maps"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

const idleUploadSessionError = "canceled after a long time without activity"

func (s *MemoryStore) AdoptResource(_ context.Context, input domain.AdoptResourceInput) (domain.AdoptResourceResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	resource := input.Resource
	if existing, ok := s.resources[resource.ResourceID]; ok {
		if !resourceVisibleToOwner(existing, resource.OwnerUserID, resource.OwnerOrgID) || !sameStoredFile(existing, resource) {
			return domain.AdoptResourceResult{}, ErrConflict
		}
		return domain.AdoptResourceResult{Resource: existing, Existing: true}, nil
	}
	if input.DuplicateEvent != nil {
		if existing, ok := s.newestSameContentLocked(resource); ok {
			event := *input.DuplicateEvent
			event.ResourceID = existing.ResourceID
			_, err := s.createResourceEventLocked(event)
			return domain.AdoptResourceResult{Resource: existing, Existing: true}, err
		}
	}
	if err := s.checkResourceLimitsLocked(input.Limits, resourceRequest(resource)); err != nil {
		return domain.AdoptResourceResult{}, err
	}
	record, err := s.upsertResourceLocked(resource)
	if err != nil {
		return domain.AdoptResourceResult{}, err
	}
	event := input.Event
	event.ResourceID = record.ResourceID
	_, err = s.createResourceEventLocked(event)
	return domain.AdoptResourceResult{Resource: record}, err
}

// sameStoredFile reports whether a file in the catalog is still the one that input describes.
func sameStoredFile(existing domain.ResourceRecord, input domain.UpsertResourceInput) bool {
	return existing.Status == domain.ResourceStatusActive &&
		existing.SHA256 == input.SHA256 && existing.SizeBytes == input.SizeBytes && existing.StorageURI == input.StorageURI
}

func (s *MemoryStore) newestSameContentLocked(input domain.UpsertResourceInput) (domain.ResourceRecord, bool) {
	var same []domain.ResourceRecord
	for _, resource := range s.resources {
		if resource.Status == domain.ResourceStatusActive &&
			resource.SHA256 == input.SHA256 && resource.SizeBytes == input.SizeBytes &&
			resourceVisibleToOwner(resource, input.OwnerUserID, input.OwnerOrgID) {
			same = append(same, resource)
		}
	}
	if len(same) == 0 {
		return domain.ResourceRecord{}, false
	}
	sortResourcesNewestFirst(same)
	return same[0], true
}

func resourceRequest(input domain.UpsertResourceInput) domain.ResourceRequest {
	return domain.ResourceRequest{ProjectID: input.ProjectID, Resources: 1, Bytes: input.SizeBytes}
}

func (s *MemoryStore) CheckResourceLimits(_ context.Context, limits []domain.ResourceLimit, request domain.ResourceRequest) error {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.checkResourceLimitsLocked(limits, request)
}

func (s *MemoryStore) checkResourceLimitsLocked(limits []domain.ResourceLimit, request domain.ResourceRequest) error {
	for _, limit := range limits {
		var resources int
		var bytes int64
		for _, resource := range s.resources {
			if resource.Status == domain.ResourceStatusActive && countsFor(resource, limit) {
				resources++
				bytes += resource.SizeBytes
			}
		}
		if err := limit.Check(resources, bytes, request); err != nil {
			return err
		}
	}
	return nil
}

func countsFor(resource domain.ResourceRecord, limit domain.ResourceLimit) bool {
	switch limit.ScopeType {
	case "user":
		return resource.OwnerUserID == limit.ScopeID
	case "org":
		return resource.OwnerOrgID == limit.ScopeID
	default:
		return resource.ProjectID == limit.ScopeID
	}
}

func (s *MemoryStore) CloseIdleUploadSessions(_ context.Context, sessionIDs []string, idle time.Duration) (map[string]string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := domain.Now()
	statuses := make(map[string]string, len(sessionIDs))
	for _, sessionID := range sessionIDs {
		session, ok := s.uploadSessions[sessionID]
		if !ok {
			continue
		}
		open := session.Status != "completed" && session.Status != "canceled"
		if open && session.UpdatedAt.Before(now.Add(-idle)) {
			session.Status = "canceled"
			session.Error = idleUploadSessionError
			session.UpdatedAt = now
			s.uploadSessions[sessionID] = session
		}
		statuses[sessionID] = session.Status
	}
	return statuses, nil
}

func (s *MemoryStore) AbandonedFolders(_ context.Context, folderIDs []string, idle time.Duration) ([]string, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	abandoned := map[string]bool{}
	for _, file := range s.uploadFiles {
		upload := s.uploadSessions[file.SessionID]
		over := upload.Status == "canceled" || upload.Status == "completed" && time.Since(upload.UpdatedAt) > idle
		if _, known := s.resources[file.ResourceID]; over && !known && slices.Contains(folderIDs, file.ResourceID) {
			abandoned[file.ResourceID] = true
		}
	}
	return slices.Collect(maps.Keys(abandoned)), nil
}

func (s *MemoryStore) createResourceEventsLocked(events []domain.AppendResourceEventInput) error {
	for _, event := range events {
		if _, err := s.createResourceEventLocked(event); err != nil {
			return err
		}
	}
	return nil
}

func (s *MemoryStore) UpsertResource(ctx context.Context, input domain.UpsertResourceInput) (domain.ResourceRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.upsertResourceLocked(input)
}

func (s *MemoryStore) upsertResourceLocked(input domain.UpsertResourceInput) (domain.ResourceRecord, error) {
	resourceID := input.ResourceID
	if resourceID == "" {
		resourceID = domain.NewID("file")
	}
	if !domain.IsCanonicalResourceID(resourceID) {
		return domain.ResourceRecord{}, ErrConflict
	}
	if _, purged := s.resourcePurgeTombstones[resourceID]; purged {
		return domain.ResourceRecord{}, ErrConflict
	}
	existing, exists := s.resources[resourceID]
	ownerUserID := strings.TrimSpace(input.OwnerUserID)
	if ownerUserID == "" {
		ownerUserID = "local-user"
	}
	sourceType := strings.TrimSpace(input.SourceType)
	if sourceType == "" {
		sourceType = "upload"
	}
	resourceKind := strings.TrimSpace(input.ResourceKind)
	if resourceKind == "" {
		resourceKind = "file"
	}
	status := strings.TrimSpace(input.Status)
	if status == "" {
		status = "active"
	}
	now := domain.Now()
	createdAt := input.CreatedAt
	if createdAt.IsZero() {
		if exists && !existing.CreatedAt.IsZero() {
			createdAt = existing.CreatedAt
		} else {
			createdAt = now
		}
	}
	updatedAt := input.UpdatedAt
	if updatedAt.IsZero() {
		updatedAt = now
	}
	resource := domain.ResourceRecord{
		ResourceID:         resourceID,
		OriginalName:       strings.TrimSpace(input.OriginalName),
		ContentType:        strings.TrimSpace(input.ContentType),
		SizeBytes:          input.SizeBytes,
		SHA256:             strings.TrimSpace(input.SHA256),
		StorageURI:         strings.TrimSpace(input.StorageURI),
		StoragePath:        strings.TrimSpace(input.StoragePath),
		SourceType:         sourceType,
		ResourceKind:       resourceKind,
		SourceURI:          strings.TrimSpace(input.SourceURI),
		ProjectID:          strings.TrimSpace(input.ProjectID),
		OwnerUserID:        ownerUserID,
		OwnerOrgID:         strings.TrimSpace(input.OwnerOrgID),
		OwnerRole:          strings.TrimSpace(input.OwnerRole),
		Status:             status,
		CreatedAt:          createdAt.UTC(),
		UpdatedAt:          updatedAt.UTC(),
		DeletedAt:          input.DeletedAt,
		RetentionExpiresAt: input.RetentionExpiresAt,
		Tags:               normalizeResourceTags(input.Tags),
		Metadata:           mapOrEmpty(input.Metadata),
	}
	if len(resource.Tags) == 0 {
		resource.Tags = resourceTagsFromMetadata(resource.Metadata)
	}
	resource.Metadata = resourceMetadataWithTags(resource.Metadata, resource.Tags)
	if exists {
		if !resourceUpsertMayUpdateActiveOwner(existing, resource) {
			return domain.ResourceRecord{}, ErrConflict
		}
		resource.CreatedAt = existing.CreatedAt
	}
	s.resources[resource.ResourceID] = resource
	return resource, nil
}

// resourceUpsertMayUpdateActiveOwner preserves the historical active-resource
// update contract while preventing generic upsert from becoming an alternate
// restore, retention-claim bypass, or ownership-transfer API.
func resourceUpsertMayUpdateActiveOwner(existing, candidate domain.ResourceRecord) bool {
	return strings.TrimSpace(existing.Status) == domain.ResourceStatusActive &&
		strings.TrimSpace(candidate.Status) == domain.ResourceStatusActive &&
		existing.OwnerUserID == candidate.OwnerUserID &&
		existing.OwnerOrgID == candidate.OwnerOrgID
}

func (s *MemoryStore) GetResourceForUser(ctx context.Context, resourceID string, userID string, orgID string) (domain.ResourceRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	resource, ok := s.resources[strings.TrimSpace(resourceID)]
	if !ok || !s.resourceReadableByUserLocked(resource, userID, orgID) || strings.TrimSpace(resource.Status) != "active" {
		return domain.ResourceRecord{}, ErrNotFound
	}
	return resourceWithNormalizedTags(resource), nil
}

func (s *MemoryStore) GetResourceForOwner(ctx context.Context, resourceID string, userID string, orgID string) (domain.ResourceRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	resource, ok := s.resources[strings.TrimSpace(resourceID)]
	if !ok || !resourceVisibleToOwner(resource, userID, orgID) {
		return domain.ResourceRecord{}, ErrNotFound
	}
	return resourceWithNormalizedTags(resource), nil
}

// resourcePageLocked returns those of the files that the reader may see and that meet the filter, in the given order.
func (s *MemoryStore) resourcePageLocked(files []domain.ResourceRecord, input domain.ResourceListInput) domain.ResourceListPage {
	found := make([]domain.ResourceRecord, 0, len(files))
	for _, resource := range files {
		if !resourceMatchesFilter(resource, input) || !s.resourceReadableByUserLocked(resource, input.UserID, input.OrgID) {
			continue
		}
		summary := s.resourceShareSummaryLocked(resource, input.UserID, input.OrgID)
		if !resourceMatchesSharingFilter(summary, strings.ToLower(strings.TrimSpace(input.Sharing))) {
			continue
		}
		resource = resourceWithNormalizedTags(resource)
		resource.ShareSummary = summary
		found = append(found, resource)
	}
	return domain.ResourceListPage{
		Resources:  pageOf(found, input.Limit, input.Offset, resourcePageSize),
		TotalCount: len(found),
		Limit:      int(limit32(input.Limit, resourcePageSize)),
		Offset:     max(input.Offset, 0),
	}
}

func (s *MemoryStore) ListResourcesForUser(ctx context.Context, input domain.ResourceListInput) (domain.ResourceListPage, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	files := slices.Collect(maps.Values(s.resources))
	sortResourcesNewestFirst(files)
	return s.resourcePageLocked(files, input), nil
}

// ListResources pages through the files of everybody by id, so that none is missed while others come and go.
func (s *MemoryStore) ListResources(_ context.Context, afterResourceID string, limit int) ([]domain.ResourceRecord, error) {
	all := func(domain.ResourceRecord) bool { return true }
	return s.resourcesAfter(afterResourceID, all, limit, resourceScanPageSize), nil
}

// resourcesAfter returns the next wanted files in the order of their ids.
func (s *MemoryStore) resourcesAfter(id string, wanted func(domain.ResourceRecord) bool, limit int, fallback int) []domain.ResourceRecord {
	s.mu.RLock()
	defer s.mu.RUnlock()
	resources := []domain.ResourceRecord{}
	for _, resource := range s.resources {
		if resource.ResourceID > id && wanted(resource) {
			resources = append(resources, resourceWithNormalizedTags(resource))
		}
	}
	slices.SortFunc(resources, func(a, b domain.ResourceRecord) int { return strings.Compare(a.ResourceID, b.ResourceID) })
	return pageOf(resources, limit, 0, fallback)
}

func sortResourcesNewestFirst(resources []domain.ResourceRecord) {
	sortNewestFirst(resources, func(resource domain.ResourceRecord) (time.Time, string) {
		return resource.CreatedAt, resource.ResourceID
	})
}

func (s *MemoryStore) SoftDeleteResourceForUser(
	ctx context.Context,
	input domain.ResourceLifecycleMutationInput,
) (domain.ResourceLifecycleMutationResult, error) {
	if err := ctx.Err(); err != nil {
		return domain.ResourceLifecycleMutationResult{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	resourceID := strings.TrimSpace(input.ResourceID)
	resource, ok := s.resources[resourceID]
	if !ok || !resourceVisibleToOwner(resource, input.OwnerUserID, input.OwnerOrgID) ||
		strings.TrimSpace(resource.Status) != domain.ResourceStatusActive {
		return domain.ResourceLifecycleMutationResult{}, ErrNotFound
	}
	ts := input.TS
	if ts.IsZero() {
		ts = domain.Now()
	}
	ts = ts.UTC()
	resource.Status = domain.ResourceStatusDeleted
	resource.DeletedAt = ts
	resource.RetentionExpiresAt = ts.Add(defaultResourceRetention)
	resource.UpdatedAt = ts
	event, err := s.createResourceEventLocked(lifecycleEvent(input, "resource.deleted", ts))
	if err != nil {
		return domain.ResourceLifecycleMutationResult{}, err
	}
	s.resources[resource.ResourceID] = resource
	return domain.ResourceLifecycleMutationResult{Resource: resourceWithNormalizedTags(resource), Event: event}, nil
}

func (s *MemoryStore) RestoreResourceForUser(
	ctx context.Context,
	input domain.ResourceLifecycleMutationInput,
) (domain.ResourceLifecycleMutationResult, error) {
	if err := ctx.Err(); err != nil {
		return domain.ResourceLifecycleMutationResult{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	resourceID := strings.TrimSpace(input.ResourceID)
	resource, ok := s.resources[resourceID]
	if !ok || !resourceVisibleToOwner(resource, input.OwnerUserID, input.OwnerOrgID) ||
		strings.TrimSpace(resource.Status) != domain.ResourceStatusDeleted ||
		resource.RetentionExpiresAt.IsZero() || !resource.RetentionExpiresAt.After(domain.Now()) {
		return domain.ResourceLifecycleMutationResult{}, ErrNotFound
	}
	if err := s.checkResourceLimitsLocked(input.Limits, domain.ResourceRequest{
		ProjectID: resource.ProjectID, Resources: 1, Bytes: resource.SizeBytes,
	}); err != nil {
		return domain.ResourceLifecycleMutationResult{}, err
	}
	ts := input.TS
	if ts.IsZero() {
		ts = domain.Now()
	}
	ts = ts.UTC()
	resource.Status = domain.ResourceStatusActive
	resource.DeletedAt = time.Time{}
	resource.RetentionExpiresAt = time.Time{}
	resource.UpdatedAt = ts
	event, err := s.createResourceEventLocked(lifecycleEvent(input, "resource.restored", ts))
	if err != nil {
		return domain.ResourceLifecycleMutationResult{}, err
	}
	s.resources[resource.ResourceID] = resource
	return domain.ResourceLifecycleMutationResult{Resource: resourceWithNormalizedTags(resource), Event: event}, nil
}

func (s *MemoryStore) ResourceStorageStats(ctx context.Context) (domain.ResourceStorageStats, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	var stats domain.ResourceStorageStats
	for _, resource := range s.resources {
		if strings.TrimSpace(resource.Status) != "active" {
			continue
		}
		stats.TotalResources++
		stats.TotalBytes += resource.SizeBytes
	}
	return stats, nil
}

func (s *MemoryStore) createResourceEventLocked(input domain.AppendResourceEventInput) (domain.ResourceEventRecord, error) {
	if _, ok := s.resources[strings.TrimSpace(input.ResourceID)]; !ok {
		return domain.ResourceEventRecord{}, ErrNotFound
	}
	eventID := strings.TrimSpace(input.EventID)
	if eventID == "" {
		eventID = domain.NewID("resource_event")
	}
	ts := input.TS
	if ts.IsZero() {
		ts = domain.Now()
	}
	record := domain.ResourceEventRecord{
		EventID:     eventID,
		ResourceID:  strings.TrimSpace(input.ResourceID),
		ActorUserID: strings.TrimSpace(input.ActorUserID),
		ActorOrgID:  strings.TrimSpace(input.ActorOrgID),
		EventType:   strings.TrimSpace(input.EventType),
		TS:          ts.UTC(),
		Metadata:    cloneJSONMap(input.Metadata),
	}
	s.resourceEvents = append(s.resourceEvents, record)
	return record, nil
}

// shareResourceLocked keeps one active grant per file, person and source. Who shares again gets the one that is there.
func (s *MemoryStore) shareResourceLocked(resource domain.ResourceRecord, grant domain.ResourceShareGrantRecord) (domain.ResourceShareGrantRecord, error) {
	for _, there := range s.resourceGrants {
		if there.Status == "active" && there.ResourceID == resource.ResourceID && samePerson(there, grant) && sourceGrantID(there) == sourceGrantID(grant) {
			return there, nil
		}
	}
	if _, exists := s.resourceGrants[grant.GrantID]; exists {
		return domain.ResourceShareGrantRecord{}, ErrConflict
	}
	grant.ResourceID = resource.ResourceID
	grant.OwnerUserID, grant.OwnerOrgID, grant.OwnerRole = resource.OwnerUserID, resource.OwnerOrgID, resource.OwnerRole
	s.resourceGrants[grant.GrantID] = grant
	return grant, nil
}

// revokeResourceGrantsLocked ends the active grants for files that match. It returns one for each person who can no
// longer read a file, because it was their last one for it.
func (s *MemoryStore) revokeResourceGrantsLocked(at time.Time, matches func(domain.ResourceShareGrantRecord) bool) []domain.ResourceShareGrantRecord {
	var ended []domain.ResourceShareGrantRecord
	for id, grant := range s.resourceGrants {
		if grant.Status == "active" && matches(grant) {
			grant.Status, grant.RevokedAt, grant.UpdatedAt = "revoked", at, at
			s.resourceGrants[id] = grant
			ended = append(ended, grant)
		}
	}
	var last []domain.ResourceShareGrantRecord
	for _, grant := range ended {
		sameAccess := func(other domain.ResourceShareGrantRecord) bool {
			return other.ResourceID == grant.ResourceID && samePerson(other, grant)
		}
		if !slices.ContainsFunc(last, sameAccess) && !s.anyResourceGrantLocked(sameAccess) {
			last = append(last, grant)
		}
	}
	return last
}

func (s *MemoryStore) anyResourceGrantLocked(matches func(domain.ResourceShareGrantRecord) bool) bool {
	for _, grant := range s.resourceGrants {
		if grant.Status == "active" && matches(grant) {
			return true
		}
	}
	return false
}

func (s *MemoryStore) ListResourceEvents(ctx context.Context, resourceID string, limit int) ([]domain.ResourceEventRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	if _, ok := s.resources[strings.TrimSpace(resourceID)]; !ok {
		return nil, ErrNotFound
	}
	events := make([]domain.ResourceEventRecord, 0, len(s.resourceEvents))
	for _, event := range s.resourceEvents {
		if event.ResourceID == strings.TrimSpace(resourceID) {
			events = append(events, event)
		}
	}
	sort.Slice(events, func(i, j int) bool {
		if events[i].TS.Equal(events[j].TS) {
			return events[i].EventID < events[j].EventID
		}
		return events[i].TS.After(events[j].TS)
	})
	return take(events, limit), nil
}

func resourceVisibleToOwner(resource domain.ResourceRecord, userID string, orgID string) bool {
	if strings.TrimSpace(resource.OwnerUserID) != strings.TrimSpace(userID) {
		return false
	}
	ownerOrgID := strings.TrimSpace(resource.OwnerOrgID)
	return ownerOrgID == "" || ownerOrgID == strings.TrimSpace(orgID)
}

// resourceReadableByUserLocked: a deleted file is only for its owner.
func (s *MemoryStore) resourceReadableByUserLocked(resource domain.ResourceRecord, userID string, orgID string) bool {
	if resourceVisibleToOwner(resource, userID, orgID) {
		return true
	}
	if strings.TrimSpace(resource.Status) != "active" {
		return false
	}
	return s.anyResourceGrantLocked(func(grant domain.ResourceShareGrantRecord) bool {
		return grant.ResourceID == resource.ResourceID && resourceGrantMatchesPrincipal(grant, userID, orgID)
	})
}
