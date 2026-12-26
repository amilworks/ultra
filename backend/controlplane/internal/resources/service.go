// Package resources holds the rules for people's files: how a file is stored and what happens to it later.
package resources

import (
	"context"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// Store is what the service needs from the database.
type Store interface {
	CloseIdleUploadSessions(ctx context.Context, sessionIDs []string, idle time.Duration) (map[string]string, error)

	GetResourceForOwner(ctx context.Context, resourceID, userID, orgID string) (domain.ResourceRecord, error)
	SoftDeleteResourceForUserWithEvent(context.Context, domain.ResourceLifecycleMutationInput) (domain.ResourceLifecycleMutationResult, error)
	RestoreResourceForUserWithEvent(context.Context, domain.ResourceLifecycleMutationInput) (domain.ResourceLifecycleMutationResult, error)

	// A stable, bounded catalog walk for restoring publication fences that predate the filesystem lifecycle contract.
	ListResourceLifecycleFenceCandidates(ctx context.Context, afterResourceID string, limit int) ([]domain.ResourceRecord, error)
	GetResourceLifecycleStatus(ctx context.Context, resourceID string) (status string, found bool, err error)

	// Claims are atomic, exact, and stale-reclaimable so multiple control-plane replicas cannot
	// delete the same resource or race an undelete.
	ClaimResourcesPastRetention(ctx context.Context, lease time.Duration, limit int) ([]domain.ResourceRecord, error)
	RenewResourceRetentionClaim(ctx context.Context, resourceID string, claimedAt time.Time) (time.Time, bool, error)
	ReleaseResourceRetentionClaim(ctx context.Context, resourceID string, claimedAt time.Time) (bool, error)
	BlockResourceRetentionClaim(ctx context.Context, resourceID string, claimedAt time.Time) (bool, error)
	PurgeClaimedResource(ctx context.Context, resourceID string, claimedAt time.Time) (bool, error)
}

var (
	_ Store = (*store.PostgresStore)(nil)
	_ Store = (*store.MemoryStore)(nil)
)

// Service applies the rules. HTTP handlers decode a request, call it and encode the answer.
type Service struct {
	root  string
	store Store
}

// New returns the service for the files under root.
func New(root string, store Store) *Service {
	return &Service{root: root, store: store}
}

// every runs a pass after each interval until ctx ends.
func every(ctx context.Context, interval time.Duration, pass func()) {
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			pass()
		}
	}
}
