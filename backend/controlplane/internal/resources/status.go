package resources

import (
	"context"
	"errors"
	"os"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// SoftDelete makes the restore window a cross-process invariant: once the
// catalog row is deleted, no publisher can replace its retained source generation. Ownership is checked before publishing the
// fence, and the state is re-read under the lifecycle lock to close races with
// concurrent delete/restore requests.
func (s *Service) SoftDelete(ctx context.Context, input domain.ResourceLifecycleMutationInput) (domain.ResourceRecord, domain.ResourceEventRecord, bool, error) {
	root, err := os.OpenRoot(s.root)
	if err != nil {
		return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, err
	}
	defer root.Close()
	resourceID := strings.TrimSpace(input.ResourceID)
	userID := strings.TrimSpace(input.OwnerUserID)
	orgID := strings.TrimSpace(input.OwnerOrgID)
	if !SafeID(resourceID) {
		return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, store.ErrNotFound
	}
	if _, err := s.store.GetResourceForOwner(ctx, resourceID, userID, orgID); err != nil {
		return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, err
	}
	lockCtx, cancelLock := context.WithTimeout(ctx, resourceLifecycleMutationLockWait)
	lock, err := acquireResourceLifecycleMutationLock(lockCtx, root, resourceID)
	cancelLock()
	if err != nil {
		if errors.Is(err, ErrDeleted) {
			return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, store.ErrNotFound
		}
		if errors.Is(err, context.DeadlineExceeded) && ctx.Err() == nil {
			return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, ErrBusy
		}
		return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, err
	}
	defer lock.Release() //nolint:errcheck // request result is already authoritative

	current, err := s.store.GetResourceForOwner(ctx, resourceID, userID, orgID)
	if err != nil {
		return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, err
	}
	switch strings.TrimSpace(current.Status) {
	case domain.ResourceStatusDeleted:
		if err := ensureResourceFilesystemDeleteFence(root, resourceID); err != nil {
			return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, err
		}
		return current, domain.ResourceEventRecord{}, false, nil
	case domain.ResourceStatusActive:
		// Continue below.
	default:
		return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, store.ErrNotFound
	}

	fenceExisted, err := resourceFilesystemSoftDeleteFenced(root, resourceID)
	if err != nil {
		return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, err
	}
	if err := ensureResourceFilesystemDeleteFence(root, resourceID); err != nil {
		return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, err
	}
	result, transitionErr := s.store.SoftDeleteResourceForUserWithEvent(ctx, input)
	if transitionErr == nil {
		return result.Resource, result.Event, true, nil
	}

	// A store error may be an ambiguous commit. Preserve the fence if the row
	// became deleted; remove only a fence created by this request if the row is
	// provably still active.
	resolutionCtx, cancelResolution := context.WithTimeout(
		context.WithoutCancel(ctx), resourceLifecycleCommitResolutionTimeout,
	)
	defer cancelResolution()
	current, lookupErr := s.store.GetResourceForOwner(
		resolutionCtx, resourceID, userID, orgID,
	)
	if lookupErr == nil {
		switch strings.TrimSpace(current.Status) {
		case domain.ResourceStatusDeleted:
			// This request observed active before issuing the transition, so a
			// deleted row proves the ambiguous write committed. Report the
			// transition to the handler so its audit event is not lost.
			return current, domain.ResourceEventRecord{}, true, nil
		case domain.ResourceStatusActive:
			if !fenceExisted {
				if removeErr := removeResourceFilesystemDeleteFence(root, resourceID); removeErr != nil {
					return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, errors.Join(transitionErr, removeErr)
				}
			}
		}
	}
	return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, transitionErr
}

// Restore performs the inverse transition while still
// holding the publication lock. The row becomes active before the reversible
// fence is removed, so a publisher can never observe an unfenced deleted row.
// An active row with a leftover fence is treated as an interrupted restore and
// reconciled idempotently.
func (s *Service) Restore(ctx context.Context, input domain.ResourceLifecycleMutationInput, allowActiveNoFence bool) (domain.ResourceRecord, domain.ResourceEventRecord, bool, error) {
	root, err := os.OpenRoot(s.root)
	if err != nil {
		return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, err
	}
	defer root.Close()
	resourceID := strings.TrimSpace(input.ResourceID)
	userID := strings.TrimSpace(input.OwnerUserID)
	orgID := strings.TrimSpace(input.OwnerOrgID)
	if !SafeID(resourceID) {
		return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, store.ErrNotFound
	}
	current, err := s.store.GetResourceForOwner(ctx, resourceID, userID, orgID)
	if err != nil {
		return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, err
	}
	if strings.TrimSpace(current.Status) == domain.ResourceStatusActive {
		fenced, fenceErr := resourceFilesystemSoftDeleteFenced(root, resourceID)
		if fenceErr != nil {
			return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, fenceErr
		}
		if !fenced {
			if allowActiveNoFence {
				return current, domain.ResourceEventRecord{}, false, nil
			}
			return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, store.ErrNotFound
		}
	} else if strings.TrimSpace(current.Status) != domain.ResourceStatusDeleted {
		return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, store.ErrNotFound
	}

	lockCtx, cancelLock := context.WithTimeout(ctx, resourceLifecycleMutationLockWait)
	lock, err := acquireResourceLifecycleMutationLock(lockCtx, root, resourceID)
	cancelLock()
	if err != nil {
		if errors.Is(err, ErrDeleted) {
			return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, store.ErrNotFound
		}
		if errors.Is(err, context.DeadlineExceeded) && ctx.Err() == nil {
			return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, ErrBusy
		}
		return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, err
	}
	defer lock.Release() //nolint:errcheck // request result is already authoritative

	current, err = s.store.GetResourceForOwner(ctx, resourceID, userID, orgID)
	if err != nil {
		return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, err
	}
	switch strings.TrimSpace(current.Status) {
	case domain.ResourceStatusActive:
		fenced, fenceErr := resourceFilesystemSoftDeleteFenced(root, resourceID)
		if fenceErr != nil {
			return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, fenceErr
		}
		if !fenced {
			if allowActiveNoFence {
				return current, domain.ResourceEventRecord{}, false, nil
			}
			return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, store.ErrNotFound
		}
		if err := removeResourceFilesystemDeleteFence(root, resourceID); err != nil {
			return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, err
		}
		return current, domain.ResourceEventRecord{}, false, nil
	case domain.ResourceStatusDeleted:
		if err := ensureResourceFilesystemDeleteFence(root, resourceID); err != nil {
			return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, err
		}
	default:
		return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, store.ErrNotFound
	}

	input.Limits, err = s.limits(ctx, Owner{UserID: current.OwnerUserID, OrgID: current.OwnerOrgID}, current.ProjectID)
	if err != nil {
		return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, err
	}
	result, transitionErr := s.store.RestoreResourceForUserWithEvent(ctx, input)
	if transitionErr == nil {
		if err := removeResourceFilesystemDeleteFence(root, resourceID); err != nil {
			return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, err
		}
		return result.Resource, result.Event, true, nil
	}

	resolutionCtx, cancelResolution := context.WithTimeout(
		context.WithoutCancel(ctx), resourceLifecycleCommitResolutionTimeout,
	)
	defer cancelResolution()
	current, lookupErr := s.store.GetResourceForOwner(
		resolutionCtx, resourceID, userID, orgID,
	)
	if lookupErr == nil && strings.TrimSpace(current.Status) == domain.ResourceStatusActive {
		if removeErr := removeResourceFilesystemDeleteFence(root, resourceID); removeErr != nil {
			return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, errors.Join(transitionErr, removeErr)
		}
		// This request observed deleted before issuing the transition, so an
		// active row proves the ambiguous write committed. Preserve the audit
		// signal even though the store acknowledgement was lost.
		return current, domain.ResourceEventRecord{}, true, nil
	}
	return domain.ResourceRecord{}, domain.ResourceEventRecord{}, false, transitionErr
}
