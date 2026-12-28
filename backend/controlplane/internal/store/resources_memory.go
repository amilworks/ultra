package store

import (
	"context"
	"maps"
	"slices"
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
