package runcontrol

import (
	"context"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

type AcquireRunLeaseRequest struct {
	RunID    string
	WorkerID string
	TTL      time.Duration
}

type RenewRunLeaseRequest struct {
	RunID      string
	LeaseToken string
	TTL        time.Duration
	// Now overrides the clock for lease-expiry evaluation. Zero uses the
	// store's real clock. Threaded (like AcquireRunLease) so lease renewal is
	// deterministically testable.
	Now time.Time
}

type ReleaseRunLeaseRequest struct {
	RunID      string
	LeaseToken string
}

func (s *Service) AcquireRunLease(ctx context.Context, req AcquireRunLeaseRequest) (domain.RunLeaseRecord, error) {
	return s.store.AcquireRunLease(ctx, domain.AcquireRunLeaseInput{
		RunID:    strings.TrimSpace(req.RunID),
		WorkerID: strings.TrimSpace(req.WorkerID),
		TTL:      req.TTL,
	})
}

func (s *Service) RenewRunLease(ctx context.Context, req RenewRunLeaseRequest) (domain.RunLeaseRecord, error) {
	return s.store.RenewRunLease(ctx, domain.RenewRunLeaseInput{
		RunID:      strings.TrimSpace(req.RunID),
		LeaseToken: strings.TrimSpace(req.LeaseToken),
		TTL:        req.TTL,
		Now:        req.Now,
	})
}

func (s *Service) ReleaseRunLease(ctx context.Context, req ReleaseRunLeaseRequest) error {
	return s.store.ReleaseRunLease(ctx, domain.ReleaseRunLeaseInput{
		RunID:      strings.TrimSpace(req.RunID),
		LeaseToken: strings.TrimSpace(req.LeaseToken),
	})
}
