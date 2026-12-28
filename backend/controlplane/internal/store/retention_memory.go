package store

import (
	"context"
	"sort"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// ListResourceLifecycleFenceCandidates pages terminal and restorable deletion
// states by immutable resource ID. Startup reconciliation uses this to backfill
// publication fences for rows created before lifecycle fencing existed.
func (s *MemoryStore) ListResourceLifecycleFenceCandidates(_ context.Context, afterResourceID string, limit int) ([]domain.ResourceRecord, error) {
	goneOrGoing := func(resource domain.ResourceRecord) bool {
		switch strings.TrimSpace(resource.Status) {
		case domain.ResourceStatusDeleted, domain.ResourceStatusPurging, domain.ResourceStatusRetentionBlocked:
			return true
		}
		return false
	}
	return s.resourcesAfter(afterResourceID, goneOrGoing, limit, lifecycleFencePageSize), nil
}

func (s *MemoryStore) GetResourceLifecycleStatus(ctx context.Context, resourceID string) (string, bool, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	resource, ok := s.resources[resourceID]
	if !ok {
		return "", false, nil
	}
	return strings.TrimSpace(resource.Status), true, nil
}

// resourcePastRetention reports whether a resource is soft-deleted AND its undelete
// window has elapsed — i.e. it can no longer be restored, so it is safe to reclaim.
func resourcePastRetention(resource domain.ResourceRecord, now time.Time) bool {
	return strings.TrimSpace(resource.Status) == domain.ResourceStatusDeleted &&
		!resource.RetentionExpiresAt.IsZero() &&
		resource.RetentionExpiresAt.Before(now)
}

func (s *MemoryStore) RetentionBacklog(ctx context.Context, now time.Time) (domain.ResourceRetentionBacklog, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	var backlog domain.ResourceRetentionBacklog
	for _, resource := range s.resources {
		if resourcePastRetention(resource, now) {
			backlog.Count++
			backlog.Bytes += resource.SizeBytes
			continue
		}
		if strings.TrimSpace(resource.Status) == domain.ResourceStatusRetentionBlocked {
			backlog.BlockedCount++
			backlog.BlockedBytes += resource.SizeBytes
			continue
		}
		if strings.TrimSpace(resource.Status) == domain.ResourceStatusPurging {
			backlog.PurgingCount++
			backlog.PurgingBytes += resource.SizeBytes
		}
	}
	return backlog, nil
}

// ClaimResourcesPastRetention atomically moves eligible rows into a reclaimable
// purging lease. UpdatedAt is the exact claim token used by release and purge;
// callers must preserve it unchanged for the duration of filesystem cleanup.
func (s *MemoryStore) ClaimResourcesPastRetention(ctx context.Context, lease time.Duration, limit int) ([]domain.ResourceRecord, error) {
	_ = ctx
	if lease <= 0 {
		lease = 15 * time.Minute
	}
	if limit <= 0 {
		limit = 100
	}
	now := domain.Now()
	staleBefore := now.Add(-lease)
	s.mu.Lock()
	defer s.mu.Unlock()
	candidates := make([]domain.ResourceRecord, 0, limit)
	for _, resource := range s.resources {
		status := strings.TrimSpace(resource.Status)
		eligible := resourcePastRetention(resource, now) ||
			(status == domain.ResourceStatusPurging && !resource.UpdatedAt.IsZero() && resource.UpdatedAt.Before(staleBefore))
		if eligible {
			candidates = append(candidates, resource)
		}
	}
	sort.Slice(candidates, func(i, j int) bool {
		leftPriority := resourceRetentionClaimPriority(candidates[i])
		rightPriority := resourceRetentionClaimPriority(candidates[j])
		if leftPriority != rightPriority {
			return leftPriority < rightPriority
		}
		leftDeleted := strings.TrimSpace(candidates[i].Status) == domain.ResourceStatusDeleted
		rightDeleted := strings.TrimSpace(candidates[j].Status) == domain.ResourceStatusDeleted
		if leftDeleted != rightDeleted {
			return leftDeleted
		}
		left := candidates[i].RetentionExpiresAt
		right := candidates[j].RetentionExpiresAt
		if left.Equal(right) {
			if !candidates[i].UpdatedAt.Equal(candidates[j].UpdatedAt) {
				return candidates[i].UpdatedAt.Before(candidates[j].UpdatedAt)
			}
			return candidates[i].ResourceID < candidates[j].ResourceID
		}
		return left.Before(right)
	})
	if len(candidates) > limit {
		candidates = candidates[:limit]
	}
	for i := range candidates {
		resource := candidates[i]
		resource.Status = domain.ResourceStatusPurging
		resource.UpdatedAt = now
		s.resources[resource.ResourceID] = resource
		candidates[i] = resource
	}
	return candidates, nil
}

// resourceRetentionClaimPriority keeps provably managed resources ahead of
// poison/external rows. A bounded GC tick should reclaim owned storage even if
// older legacy rows must first be classified retention_blocked.
func resourceRetentionClaimPriority(resource domain.ResourceRecord) int {
	if !domain.IsCanonicalResourceID(resource.ResourceID) {
		return 3
	}
	storageURI := strings.TrimSpace(resource.StorageURI)
	if storageURI == "" && strings.TrimSpace(resource.StoragePath) != "" {
		return 0
	}
	if strings.HasPrefix(strings.ToLower(storageURI), "file://") {
		return 1
	}
	return 2
}

// RenewResourceRetentionClaim extends an exact live claim and returns its new
// timestamp token.
func (s *MemoryStore) RenewResourceRetentionClaim(ctx context.Context, resourceID string, claimedAt time.Time) (time.Time, bool, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	resource, ok := s.resources[resourceID]
	if !ok || strings.TrimSpace(resource.Status) != domain.ResourceStatusPurging || !resource.UpdatedAt.Equal(claimedAt) {
		return time.Time{}, false, nil
	}
	renewedAt := domain.Now()
	if !renewedAt.After(resource.UpdatedAt) {
		renewedAt = resource.UpdatedAt.Add(time.Nanosecond)
	}
	resource.UpdatedAt = renewedAt
	s.resources[resource.ResourceID] = resource
	return resource.UpdatedAt, true, nil
}

// ReleaseResourceRetentionClaim makes an exact failed claim immediately
// reclaimable without regressing the terminal purging state. A newer replica
// may already hold the claim while an older one finishes filesystem cleanup.
func (s *MemoryStore) ReleaseResourceRetentionClaim(ctx context.Context, resourceID string, claimedAt time.Time) (bool, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	resource, ok := s.resources[resourceID]
	if !ok || strings.TrimSpace(resource.Status) != domain.ResourceStatusPurging || !resource.UpdatedAt.Equal(claimedAt) {
		return false, nil
	}
	resource.UpdatedAt = time.Unix(0, 0).UTC()
	s.resources[resource.ResourceID] = resource
	return true, nil
}

// BlockResourceRetentionClaim moves a terminal, exact claim out of the retry
// queue when this control plane cannot prove it owns the authoritative source.
// The row remains a non-reactivatable, operator-visible tombstone.
func (s *MemoryStore) BlockResourceRetentionClaim(ctx context.Context, resourceID string, claimedAt time.Time) (bool, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	resource, ok := s.resources[resourceID]
	if !ok || strings.TrimSpace(resource.Status) != domain.ResourceStatusPurging || !resource.UpdatedAt.Equal(claimedAt) {
		return false, nil
	}
	resource.Status = domain.ResourceStatusRetentionBlocked
	resource.UpdatedAt = domain.Now()
	s.resources[resource.ResourceID] = resource
	return true, nil
}

// PurgeClaimedResource permanently deletes only the exact purging claim held
// by the caller. This prevents a stale GC listing from deleting a restored row.
func (s *MemoryStore) PurgeClaimedResource(ctx context.Context, resourceID string, claimedAt time.Time) (bool, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	resource, ok := s.resources[resourceID]
	if !ok || strings.TrimSpace(resource.Status) != domain.ResourceStatusPurging || !resource.UpdatedAt.Equal(claimedAt) {
		return false, nil
	}
	s.resourcePurgeTombstones[resource.ResourceID] = domain.Now()
	delete(s.resources, resource.ResourceID)
	events := s.resourceEvents[:0]
	for _, event := range s.resourceEvents {
		if event.ResourceID != resource.ResourceID {
			events = append(events, event)
		}
	}
	s.resourceEvents = events
	for grantID, grant := range s.resourceGrants {
		if grant.ResourceID == resource.ResourceID {
			delete(s.resourceGrants, grantID)
		}
	}
	for membershipID, membership := range s.collectionMembers {
		if membership.ResourceID == resource.ResourceID {
			delete(s.collectionMembers, membershipID)
		}
	}
	return true, nil
}
