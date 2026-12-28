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
	ListUploadedFiles(ctx context.Context, sessionID string) ([]domain.UploadedFile, error)

	GetUserByID(ctx context.Context, userID string) (domain.UserAccount, bool, error)
	GetOrganization(ctx context.Context, orgID string) (domain.Organization, bool, error)
	CheckResourceLimits(context.Context, []domain.ResourceLimit, domain.ResourceRequest) error
	AdoptResource(context.Context, domain.AdoptResourceInput) (domain.AdoptResourceResult, error)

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

// Formats is what others know about the contents of files.
type Formats interface {
	// Describe fills in the content type, the kind and what the header of the file at path says.
	Describe(path string, file *domain.UpsertResourceInput)
	// Adopted hears of every new resource, to prepare what its viewers need.
	Adopted(ctx context.Context, path string, file domain.ResourceRecord)
}

// InvalidError is a request that cannot be carried out as it was made. Its text is meant for the person.
type InvalidError string

func (err InvalidError) Error() string { return string(err) }

// Service applies the rules. HTTP handlers decode a request, call it and encode the answer.
type Service struct {
	root    string
	store   Store
	formats Formats
}

// New returns the service for the files under root. Without formats, every file is just a file.
func New(root string, store Store, formats Formats) *Service {
	return &Service{root: root, store: store, formats: formats}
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
