package resources

import (
	"context"
	"errors"
	"os"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// StatusChange is what SetStatus did.
type StatusChange struct {
	Resources []domain.ResourceRecord      // the files as they are now, in the order of the request
	Events    []domain.ResourceEventRecord // one for each file that changed
}

// SetStatus deletes files of a person, or restores them: the status is domain.ResourceStatusDeleted or
// domain.ResourceStatusActive. A file that has it already stays as it is. All files are the person's, or none changes.
// The events name the source of the change, if there is one.
func (s *Service) SetStatus(ctx context.Context, owner Owner, resourceIDs []string, status, source string) (StatusChange, error) {
	files, err := s.own(ctx, owner, resourceIDs)
	if err != nil {
		return StatusChange{}, err
	}
	for _, file := range files {
		if !canChangeStatus(file) {
			return StatusChange{}, store.ErrNotFound
		}
	}
	root, err := os.OpenRoot(s.root)
	if err != nil {
		return StatusChange{}, err
	}
	defer root.Close() //nolint:errcheck // nothing is written through it
	input := domain.ResourceLifecycleMutationInput{
		OwnerUserID: owner.UserID, OwnerOrgID: owner.OrgID, ActorUserID: owner.UserID, ActorOrgID: owner.OrgID, TS: domain.Now(),
	}
	if source != "" {
		input.Metadata = domain.JSONMap{"source": source, "batch_count": len(files)}
		if status == domain.ResourceStatusDeleted {
			input.Metadata["deleted_at"] = input.TS.Format(time.RFC3339Nano)
		} else {
			input.Metadata["restored_at"] = input.TS.Format(time.RFC3339Nano)
		}
	}
	change := StatusChange{Resources: make([]domain.ResourceRecord, 0, len(files)), Events: []domain.ResourceEventRecord{}}
	for _, file := range files {
		input.ResourceID = file.ResourceID
		result, err := s.setStatus(ctx, root, file, status, input)
		if err != nil {
			return StatusChange{}, err
		}
		change.Resources = append(change.Resources, result.Resource)
		if result.Event.EventID != "" {
			change.Events = append(change.Events, result.Event)
		}
	}
	return change, nil
}

// canChangeStatus is false for a file whose removal has begun.
func canChangeStatus(file domain.ResourceRecord) bool {
	return file.Status == domain.ResourceStatusActive || file.Status == domain.ResourceStatusDeleted
}

// setStatus changes one file. While a file is deleted it has a fence on the disk, so that a job that still works on it
// cannot replace what a restore brings back. The fence is there before the catalog says deleted, and goes after it says
// active. An active file with a fence was not restored completely.
func (s *Service) setStatus(ctx context.Context, root *os.Root, file domain.ResourceRecord, status string, input domain.ResourceLifecycleMutationInput) (domain.ResourceLifecycleMutationResult, error) {
	var none domain.ResourceLifecycleMutationResult
	fenced, err := resourceFilesystemSoftDeleteFenced(root, file.ResourceID)
	if err != nil {
		return none, err
	}
	if file.Status == status && fenced == (status == domain.ResourceStatusDeleted) {
		return domain.ResourceLifecycleMutationResult{Resource: file}, nil
	}

	wait, cancel := context.WithTimeout(ctx, resourceLifecycleMutationLockWait)
	lock, err := acquireResourceLifecycleMutationLock(wait, root, file.ResourceID)
	cancel()
	if errors.Is(err, ErrDeleted) {
		return none, store.ErrNotFound
	} else if errors.Is(err, context.DeadlineExceeded) && ctx.Err() == nil {
		return none, ErrBusy
	} else if err != nil {
		return none, err
	}
	defer lock.Release() //nolint:errcheck // the result is certain by then

	// Another request may have changed the file before this one got the lock.
	file, err = s.store.GetResourceForOwner(ctx, file.ResourceID, input.OwnerUserID, input.OwnerOrgID)
	if err != nil {
		return none, err
	}
	if !canChangeStatus(file) {
		return none, store.ErrNotFound
	}
	if file.Status == status {
		if status == domain.ResourceStatusDeleted {
			err = ensureResourceFilesystemDeleteFence(root, file.ResourceID)
		} else {
			err = removeResourceFilesystemDeleteFence(root, file.ResourceID)
		}
		return domain.ResourceLifecycleMutationResult{Resource: file}, err
	}
	if fenced, err = resourceFilesystemSoftDeleteFenced(root, file.ResourceID); err != nil {
		return none, err
	}
	if err := ensureResourceFilesystemDeleteFence(root, file.ResourceID); err != nil {
		return none, err
	}

	var result domain.ResourceLifecycleMutationResult
	if status == domain.ResourceStatusDeleted {
		result, err = s.store.SoftDeleteResourceForUserWithEvent(ctx, input)
	} else if input.Limits, err = s.limits(ctx, Owner{UserID: file.OwnerUserID, OrgID: file.OwnerOrgID}, file.ProjectID); err == nil {
		result, err = s.store.RestoreResourceForUserWithEvent(ctx, input)
	}
	now := status
	if err != nil {
		// The change may be saved although the answer was lost. As long as that is unknown, the fence stays.
		lookup, cancel := context.WithTimeout(context.WithoutCancel(ctx), resourceLifecycleCommitResolutionTimeout)
		defer cancel()
		current, lookupErr := s.store.GetResourceForOwner(lookup, file.ResourceID, input.OwnerUserID, input.OwnerOrgID)
		if lookupErr != nil {
			return none, err
		}
		if now = current.Status; now == status {
			result, err = domain.ResourceLifecycleMutationResult{Resource: current}, nil
		}
	}
	// A fence that was there before a delete failed is not this request's to remove.
	if now == domain.ResourceStatusActive && (status == now || !fenced) {
		if removeErr := removeResourceFilesystemDeleteFence(root, file.ResourceID); removeErr != nil {
			return none, errors.Join(err, removeErr)
		}
	}
	return result, err
}
