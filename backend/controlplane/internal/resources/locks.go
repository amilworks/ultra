package resources

import (
	"context"
	"errors"
	"fmt"
	"os"
	"slices"
	"syscall"
	"time"
)

var (
	// ErrDeleted means that a file is deleted, so that nothing may be written for it.
	ErrDeleted = errors.New("resource lifecycle is deletion-fenced")
	// ErrBusy means that another process holds a file; the request can be repeated.
	ErrBusy = errors.New("resource lifecycle is busy; retry the request")
)

const resourceLifecycleMutationLockWait = time.Second

// Lock is held on one file, across processes, until Release.
type Lock struct {
	directory *os.Root
	file      *os.File
	name      string
}

// resourceDerivationKinds names everything that holds a work lock while it derives something
// from a resource. NIfTI sidecars are made in this process, the others by the image worker
// (WorkKind in ultra_deepagents/derivatives/locks.py).
var resourceDerivationKinds = []string{"pyramid", "nifti", "scene3d", "video"}

func resourceLifecycleLockName(resourceID string) string {
	return "." + resourceID + "__pyramid.lock"
}

func resourceDerivationLockName(resourceID, kind string) (string, error) {
	if !SafeID(resourceID) {
		return "", errors.New("invalid resource derivation lock target")
	}
	if !slices.Contains(resourceDerivationKinds, kind) {
		return "", errors.New("invalid resource derivation lock kind")
	}
	return "." + resourceID + "__" + kind + ".work.lock", nil
}

// AcquireLock obtains the same cross-process advisory lock
// used by strict derivative publication. When requireSource is non-empty the
// source is checked before opening and again after locking; a publisher waiting
// behind deletion therefore cannot recreate the resource's namespace.
func AcquireLock(
	ctx context.Context,
	root *os.Root,
	resourceID string,
	requireSource string,
) (*Lock, error) {
	return acquireResourceLifecycleLockMode(
		ctx, root, resourceID, requireSource, resourceLifecycleLockName(resourceID), false, false,
	)
}

// AcquireDerivationLock serializes expensive work across processes.
// Deletion never waits on this lock; final visibility still requires the
// lifecycle lock and therefore fails closed after a concurrent deletion.
func AcquireDerivationLock(
	ctx context.Context,
	root *os.Root,
	resourceID string,
	kind string,
	requireSource string,
) (*Lock, error) {
	lockName, err := resourceDerivationLockName(resourceID, kind)
	if err != nil {
		return nil, err
	}
	return acquireResourceLifecycleLockMode(
		ctx, root, resourceID, requireSource, lockName, false, false,
	)
}

// acquireResourceDerivationCleanupLock drains a terminal resource's producer
// work queue after its permanent tombstone is durable. Publishers acquire work
// before lifecycle, so terminal reconciliation must use the same ordering.
func acquireResourceDerivationCleanupLock(
	ctx context.Context,
	root *os.Root,
	resourceID string,
	kind string,
) (*Lock, error) {
	lockName, err := resourceDerivationLockName(resourceID, kind)
	if err != nil {
		return nil, err
	}
	return acquireResourceLifecycleLockMode(
		ctx, root, resourceID, "", lockName, true, true,
	)
}

// acquireResourceLifecycleMutationLock serializes soft-delete and restore with
// every source/derivative publisher. It accepts the reversible soft-delete
// fence for idempotent retries, but never crosses a permanent purge tombstone.
func acquireResourceLifecycleMutationLock(
	ctx context.Context,
	root *os.Root,
	resourceID string,
) (*Lock, error) {
	return acquireResourceLifecycleLockMode(
		ctx, root, resourceID, "", resourceLifecycleLockName(resourceID), false, true,
	)
}

// acquireResourceLifecycleCleanupLock is the deletion-side form of the shared
// lifecycle fence. It may reopen a lock for a stale purging retry after the
// durable filesystem tombstone has already been published.
func acquireResourceLifecycleCleanupLock(
	ctx context.Context,
	root *os.Root,
	resourceID string,
	requireSource string,
) (*Lock, error) {
	return acquireResourceLifecycleLockMode(
		ctx, root, resourceID, requireSource, resourceLifecycleLockName(resourceID), true, true,
	)
}

func acquireResourceLifecycleLockMode(
	ctx context.Context,
	root *os.Root,
	resourceID string,
	requireSource string,
	lockName string,
	allowPermanentTombstone bool,
	allowDeleteFence bool,
) (*Lock, error) {
	if root == nil || !SafeID(resourceID) {
		return nil, errors.New("invalid resource lifecycle lock target")
	}
	if err := rejectResourceLifecycleFence(
		root,
		resourceID,
		allowPermanentTombstone,
		allowDeleteFence,
	); err != nil {
		return nil, err
	}
	if err := root.MkdirAll(resourceLockDir, 0o700); err != nil {
		return nil, fmt.Errorf("prepare derivative lock directory: %w", err)
	}
	lockDirectory, err := root.OpenRoot(resourceLockDir)
	if err != nil {
		return nil, fmt.Errorf("open derivative lock directory: %w", err)
	}
	for {
		if err := rejectResourceLifecycleFence(
			root,
			resourceID,
			allowPermanentTombstone,
			allowDeleteFence,
		); err != nil {
			_ = lockDirectory.Close()
			return nil, err
		}
		if requireSource != "" {
			if _, err := root.Lstat(requireSource); err != nil {
				_ = lockDirectory.Close()
				return nil, fmt.Errorf("resource source is unavailable: %w", err)
			}
		}
		file, err := lockDirectory.OpenFile(
			lockName,
			os.O_CREATE|os.O_RDWR|syscall.O_NOFOLLOW,
			0o600,
		)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				// Another lifecycle process may be creating or replacing the
				// shared lock directory during first-start reconciliation.
				// Re-open the anchored directory instead of treating that
				// transient namespace race as a permanent startup failure.
				_ = lockDirectory.Close()
				select {
				case <-ctx.Done():
					return nil, ctx.Err()
				case <-time.After(10 * time.Millisecond):
				}
				if err := root.MkdirAll(resourceLockDir, 0o700); err != nil {
					return nil, fmt.Errorf("reprepare derivative lock directory: %w", err)
				}
				lockDirectory, err = root.OpenRoot(resourceLockDir)
				if err != nil {
					return nil, fmt.Errorf("reopen derivative lock directory: %w", err)
				}
				continue
			}
			_ = lockDirectory.Close()
			return nil, fmt.Errorf("open resource lifecycle lock: %w", err)
		}
		locked, err := flockContext(ctx, file)
		if err != nil {
			_ = file.Close()
			_ = lockDirectory.Close()
			return nil, err
		}
		if !locked {
			_ = file.Close()
			_ = lockDirectory.Close()
			return nil, context.Canceled
		}
		openedInfo, openedErr := file.Stat()
		pathInfo, pathErr := lockDirectory.Lstat(lockName)
		if openedErr == nil && pathErr == nil && openedInfo.Mode().IsRegular() &&
			pathInfo.Mode().IsRegular() && os.SameFile(openedInfo, pathInfo) {
			if err := rejectResourceLifecycleFence(
				root,
				resourceID,
				allowPermanentTombstone,
				allowDeleteFence,
			); err != nil {
				_ = syscall.Flock(int(file.Fd()), syscall.LOCK_UN)
				_ = file.Close()
				_ = lockDirectory.Close()
				return nil, err
			}
			if requireSource != "" {
				if _, err := root.Lstat(requireSource); err != nil {
					_ = syscall.Flock(int(file.Fd()), syscall.LOCK_UN)
					_ = file.Close()
					_ = lockDirectory.Close()
					return nil, fmt.Errorf("resource source disappeared while waiting for lifecycle lock: %w", err)
				}
			}
			return &Lock{directory: lockDirectory, file: file, name: lockName}, nil
		}
		_ = syscall.Flock(int(file.Fd()), syscall.LOCK_UN)
		_ = file.Close()
		if openedErr != nil {
			_ = lockDirectory.Close()
			return nil, fmt.Errorf("inspect resource lifecycle lock: %w", openedErr)
		}
		if pathErr != nil && !errors.Is(pathErr, os.ErrNotExist) {
			_ = lockDirectory.Close()
			return nil, fmt.Errorf("inspect resource lifecycle lock path: %w", pathErr)
		}
		select {
		case <-ctx.Done():
			_ = lockDirectory.Close()
			return nil, ctx.Err()
		case <-time.After(10 * time.Millisecond):
		}
	}
}

func rejectResourceLifecycleFence(
	root *os.Root,
	resourceID string,
	allowPermanentTombstone bool,
	allowDeleteFence bool,
) error {
	if !allowPermanentTombstone {
		tombstoned, err := resourceFilesystemPermanentlyTombstoned(root, resourceID)
		if err != nil {
			return err
		}
		if tombstoned {
			return ErrDeleted
		}
	}
	if !allowDeleteFence {
		fenced, err := resourceFilesystemSoftDeleteFenced(root, resourceID)
		if err != nil {
			return err
		}
		if fenced {
			return ErrDeleted
		}
	}
	return nil
}

func flockContext(ctx context.Context, file *os.File) (bool, error) {
	for {
		err := syscall.Flock(int(file.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if err == nil {
			return true, nil
		}
		if !errors.Is(err, syscall.EWOULDBLOCK) && !errors.Is(err, syscall.EAGAIN) {
			return false, fmt.Errorf("lock resource lifecycle: %w", err)
		}
		timer := time.NewTimer(25 * time.Millisecond)
		select {
		case <-ctx.Done():
			if !timer.Stop() {
				<-timer.C
			}
			return false, ctx.Err()
		case <-timer.C:
		}
	}
}

// removePath unlinks the visible lock name while the descriptor remains
// locked. Existing waiters acquire the old inode and detect that its name has
// disappeared before retrying; publishers then fail their source recheck.
func (lock *Lock) removePath() error {
	if lock == nil || lock.file == nil || lock.directory == nil {
		return errors.New("resource lifecycle lock is not held")
	}
	openedInfo, err := lock.file.Stat()
	if err != nil {
		return err
	}
	pathInfo, err := lock.directory.Lstat(lock.name)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	if !os.SameFile(openedInfo, pathInfo) {
		return errors.New("resource lifecycle lock path was replaced")
	}
	if err := lock.directory.Remove(lock.name); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return SyncDirectory(lock.directory)
}

// drop releases the lock and removes its file, which nothing needs as long as nobody works on the resource.
func (lock *Lock) drop() error {
	return errors.Join(lock.removePath(), lock.Release())
}

func (lock *Lock) Release() error {
	if lock == nil {
		return nil
	}
	var errs []error
	if lock.file != nil {
		if err := syscall.Flock(int(lock.file.Fd()), syscall.LOCK_UN); err != nil {
			errs = append(errs, err)
		}
		if err := lock.file.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	if lock.directory != nil {
		if err := lock.directory.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

func removeResourceDerivationLocks(root *os.Root, resourceID string) error {
	locks, err := root.OpenRoot(resourceLockDir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	defer locks.Close()
	for _, kind := range resourceDerivationKinds {
		name, nameErr := resourceDerivationLockName(resourceID, kind)
		if nameErr != nil {
			return nameErr
		}
		if removeErr := locks.Remove(name); removeErr != nil && !errors.Is(removeErr, os.ErrNotExist) {
			return removeErr
		}
	}
	return SyncDirectory(locks)
}
