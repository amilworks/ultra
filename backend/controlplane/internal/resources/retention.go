package resources

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

const (
	resourceRetentionClaimLease          = 15 * time.Minute
	resourceRetentionClaimHeartbeat      = resourceRetentionClaimLease / 3
	resourceRetentionClassificationPages = 32
	resourceRetentionMaxBatch            = 100
	resourceRetentionMaxSweepBatches     = 100
	resourceRetentionLockWait            = 2 * time.Second
	resourceLifecycleFenceBackfillBatch  = 500
	resourceTerminalCleanupBatch         = 64
	resourceTerminalCleanupLockWait      = 50 * time.Millisecond
)

type resourceRetentionClaimGuard struct {
	cancel context.CancelFunc
	done   chan struct{}

	mu    sync.Mutex
	token time.Time
	lost  bool
	err   error
}

func startResourceRetentionClaimGuard(
	ctx context.Context,
	store Store,
	resourceID string,
	claimedAt time.Time,
) *resourceRetentionClaimGuard {
	return startResourceRetentionClaimGuardWithInterval(
		ctx,
		store,
		resourceID,
		claimedAt,
		resourceRetentionClaimHeartbeat,
	)
}

func startResourceRetentionClaimGuardWithInterval(
	ctx context.Context,
	store Store,
	resourceID string,
	claimedAt time.Time,
	heartbeatInterval time.Duration,
) *resourceRetentionClaimGuard {
	guard := &resourceRetentionClaimGuard{token: claimedAt, done: make(chan struct{})}
	heartbeatCtx, cancel := context.WithCancel(ctx)
	guard.cancel = cancel
	go func() {
		defer close(guard.done)
		ticker := time.NewTicker(heartbeatInterval)
		defer ticker.Stop()
		for {
			select {
			case <-heartbeatCtx.Done():
				return
			case <-ticker.C:
				guard.mu.Lock()
				token := guard.token
				guard.mu.Unlock()
				renewedAt, renewed, err := store.RenewResourceRetentionClaim(
					heartbeatCtx,
					resourceID,
					token,
				)
				if err != nil || !renewed {
					guard.mu.Lock()
					guard.lost = true
					guard.err = err
					guard.mu.Unlock()
					return
				}
				guard.mu.Lock()
				guard.token = renewedAt
				guard.mu.Unlock()
			}
		}
	}()
	return guard
}

func (guard *resourceRetentionClaimGuard) stop() (time.Time, bool, error) {
	guard.cancel()
	<-guard.done
	guard.mu.Lock()
	defer guard.mu.Unlock()
	return guard.token, guard.lost, guard.err
}

// resourceSourceRelativePath resolves only storage owned by the configured
// upload root. A configured external locator is authoritative data that this
// process cannot prove it deleted, so retention must preserve the catalog
// tombstone instead of purging the row and allowing stale publishers to run.
func resourceSourceRelativePath(root string, resource domain.ResourceRecord) (string, error) {
	storageURI := strings.TrimSpace(resource.StorageURI)
	if storageURI != "" {
		parsed, err := url.Parse(storageURI)
		if err != nil || parsed.Scheme != "file" || parsed.Host != "" || parsed.Path == "" {
			return "", fmt.Errorf("resource storage URI is not managed by the upload root")
		}
		if relative, ok := RelativePath(root, parsed.Path); ok {
			return relative, nil
		}
		return "", fmt.Errorf("resource storage URI is outside the upload root")
	}
	storagePath := strings.TrimSpace(resource.StoragePath)
	if storagePath == "" {
		return "", fmt.Errorf("resource has no managed source locator")
	}
	var candidate string
	if filepath.IsAbs(storagePath) {
		candidate = filepath.Clean(storagePath)
	} else {
		clean := filepath.Clean(storagePath)
		if clean == "." || clean == ".." || strings.HasPrefix(clean, ".."+string(filepath.Separator)) {
			return "", fmt.Errorf("resource storage path escapes the upload root")
		}
		candidate = filepath.Join(root, clean)
	}
	if relative, ok := RelativePath(root, candidate); ok {
		return relative, nil
	}
	return "", fmt.Errorf("resource storage path is outside the upload root")
}

func reconcileResourceFilesystemFenceState(root *os.Root, resourceID string, status string) error {
	switch status {
	case domain.ResourceStatusActive:
		permanent, err := resourceFilesystemPermanentlyTombstoned(root, resourceID)
		if err != nil {
			return err
		}
		if permanent {
			return errors.New("active resource has a permanent lifecycle tombstone")
		}
		return removeResourceFilesystemDeleteFence(root, resourceID)
	case domain.ResourceStatusDeleted:
		permanent, err := resourceFilesystemPermanentlyTombstoned(root, resourceID)
		if err != nil {
			return err
		}
		if permanent {
			return errors.New("restorable resource has a permanent lifecycle tombstone")
		}
		return ensureResourceFilesystemDeleteFence(root, resourceID)
	case domain.ResourceStatusPurging, domain.ResourceStatusRetentionBlocked:
		if err := ensureResourceFilesystemTombstone(root, resourceID); err != nil {
			return err
		}
		return removeResourceFilesystemDeleteFence(root, resourceID)
	default:
		return fmt.Errorf("unexpected lifecycle fence status %q", status)
	}
}

// RepairFences repairs only durable reversible
// markers. Unlike the full legacy backfill, this work is proportional to
// outstanding deletes and is safe to run periodically on every replica. It
// closes the HA crash boundary where one replica dies between the filesystem
// marker and catalog transition while another replica keeps serving.
func (s *Service) RepairFences(ctx context.Context) (int, error) {
	uploadRoot, err := os.OpenRoot(s.root)
	if errors.Is(err, os.ErrNotExist) {
		return 0, nil
	}
	if err != nil {
		return 0, fmt.Errorf("open upload root for soft-delete reconciliation: %w", err)
	}
	defer uploadRoot.Close()
	softFenceIDs, scanDiagnostics, scanErr := scanResourceFilesystemSoftDeleteFenceIDs(uploadRoot)
	reconciled := 0
	var reconciliationErrors []error
	if len(scanDiagnostics) > 0 {
		slog.WarnContext(
			ctx,
			"resource lifecycle soft-delete marker diagnostics",
			"error",
			errors.Join(scanDiagnostics...),
		)
	}
	if scanErr != nil {
		reconciliationErrors = append(reconciliationErrors, scanErr)
	}
	for _, resourceID := range softFenceIDs {
		if !domain.IsCanonicalResourceID(resourceID) {
			slog.WarnContext(ctx, "resource lifecycle reconciliation skipped non-canonical soft-delete fence",
				"resource_id", resourceID)
			continue
		}
		lockCtx, cancelLock := context.WithTimeout(ctx, resourceRetentionLockWait)
		lock, lockErr := acquireResourceLifecycleCleanupLock(lockCtx, uploadRoot, resourceID, "")
		cancelLock()
		if lockErr != nil {
			reconciliationErrors = append(
				reconciliationErrors,
				fmt.Errorf("acquire soft-delete fence reconciliation lock for %q: %w", resourceID, lockErr),
			)
			continue
		}
		status, found, stateErr := s.store.GetResourceLifecycleStatus(ctx, resourceID)
		if stateErr != nil {
			reconciliationErrors = append(
				reconciliationErrors,
				fmt.Errorf("re-read lifecycle state for soft-delete fence %q: %w", resourceID, stateErr),
			)
			if releaseErr := lock.Release(); releaseErr != nil {
				reconciliationErrors = append(
					reconciliationErrors,
					fmt.Errorf("release failed soft-delete fence lock for %q: %w", resourceID, releaseErr),
				)
			}
			continue
		}
		if !found {
			if releaseErr := lock.Release(); releaseErr != nil {
				reconciliationErrors = append(
					reconciliationErrors,
					fmt.Errorf("release orphan soft-delete fence lock for %q: %w", resourceID, releaseErr),
				)
			}
			continue
		}
		status = strings.TrimSpace(status)
		markerErr := reconcileResourceFilesystemFenceState(uploadRoot, resourceID, status)
		releaseErr := lock.Release()
		if markerErr != nil {
			reconciliationErrors = append(
				reconciliationErrors,
				fmt.Errorf("reconcile existing soft-delete fence for %q: %w", resourceID, markerErr),
			)
		}
		if releaseErr != nil {
			reconciliationErrors = append(
				reconciliationErrors,
				fmt.Errorf("release soft-delete fence reconciliation lock for %q: %w", resourceID, releaseErr),
			)
		}
		if markerErr == nil && releaseErr == nil && status == domain.ResourceStatusActive {
			reconciled++
		}
	}
	return reconciled, errors.Join(reconciliationErrors...)
}

type resourceTerminalCleanupTarget struct {
	resourceID    string
	workLocks     []*Lock
	lifecycleLock *Lock
}

func releaseResourceTerminalCleanupTarget(target resourceTerminalCleanupTarget) error {
	var releaseErr error
	if target.lifecycleLock != nil {
		releaseErr = target.lifecycleLock.Release()
	}
	for index := len(target.workLocks) - 1; index >= 0; index-- {
		releaseErr = errors.Join(releaseErr, target.workLocks[index].Release())
	}
	return releaseErr
}

// reconcileResourceLifecyclePermanentTombstoneBatch drains one bounded marker
// batch. It acquires every successful target's publication locks before taking
// one shared derivative inventory, keeping the batch O(D+B) instead of O(D*B).
func reconcileResourceLifecyclePermanentTombstoneBatch(
	ctx context.Context,
	uploadRoot *os.Root,
	resourceIDs []string,
) (int, error) {
	reconciled := 0
	var reconciliationErrors []error
	targets := make([]resourceTerminalCleanupTarget, 0, len(resourceIDs))
	for _, resourceID := range resourceIDs {
		if !domain.IsCanonicalResourceID(resourceID) {
			reconciliationErrors = append(
				reconciliationErrors,
				fmt.Errorf("terminal reconciliation skipped non-canonical resource %q", resourceID),
			)
			continue
		}
		var workLocks []*Lock
		workFailed := false
		for _, kind := range resourceDerivationKinds {
			lockCtx, cancelLock := context.WithTimeout(ctx, resourceTerminalCleanupLockWait)
			lock, lockErr := acquireResourceDerivationCleanupLock(
				lockCtx, uploadRoot, resourceID, kind,
			)
			cancelLock()
			if lockErr != nil {
				reconciliationErrors = append(
					reconciliationErrors,
					fmt.Errorf("drain %s work for terminal resource %q: %w", kind, resourceID, lockErr),
				)
				workFailed = true
				break
			}
			workLocks = append(workLocks, lock)
		}
		if workFailed {
			for index := len(workLocks) - 1; index >= 0; index-- {
				_ = workLocks[index].Release()
			}
			continue
		}
		lifecycleCtx, cancelLifecycle := context.WithTimeout(ctx, resourceTerminalCleanupLockWait)
		lifecycleLock, lifecycleErr := acquireResourceLifecycleCleanupLock(
			lifecycleCtx, uploadRoot, resourceID, "",
		)
		cancelLifecycle()
		if lifecycleErr != nil {
			reconciliationErrors = append(
				reconciliationErrors,
				fmt.Errorf("acquire terminal lifecycle lock for %q: %w", resourceID, lifecycleErr),
			)
			for index := len(workLocks) - 1; index >= 0; index-- {
				_ = workLocks[index].Release()
			}
			continue
		}
		targets = append(targets, resourceTerminalCleanupTarget{
			resourceID:    resourceID,
			workLocks:     workLocks,
			lifecycleLock: lifecycleLock,
		})
	}
	if len(targets) == 0 {
		return 0, errors.Join(reconciliationErrors...)
	}
	lockedResourceIDs := make([]string, 0, len(targets))
	for _, target := range targets {
		lockedResourceIDs = append(lockedResourceIDs, target.resourceID)
	}
	derivativesByResource, inventoryErr := scanOwnedDerivativeNamesForResources(
		uploadRoot,
		lockedResourceIDs,
	)
	if inventoryErr != nil {
		for _, target := range targets {
			reconciliationErrors = append(
				reconciliationErrors,
				releaseResourceTerminalCleanupTarget(target),
			)
		}
		return 0, errors.Join(
			errors.Join(reconciliationErrors...),
			fmt.Errorf("inventory terminal derivative namespaces: %w", inventoryErr),
		)
	}
	for _, target := range targets {
		resourceID := target.resourceID
		_, cleanupErr := finalizeOwnedResourceNamespaceFromInventory(
			uploadRoot,
			resourceID,
			derivativesByResource[resourceID],
		)
		if cleanupErr == nil {
			cleanupErr = removeResourceFilesystemTerminalCleanupMarker(uploadRoot, resourceID)
		}
		if cleanupErr == nil {
			cleanupErr = target.lifecycleLock.removePath()
		}
		releaseErr := releaseResourceTerminalCleanupTarget(target)
		if cleanupErr != nil || releaseErr != nil {
			reconciliationErrors = append(
				reconciliationErrors,
				fmt.Errorf(
					"finalize terminal resource %q: %w",
					resourceID,
					errors.Join(cleanupErr, releaseErr),
				),
			)
			continue
		}
		reconciled++
	}
	return reconciled, errors.Join(reconciliationErrors...)
}

// TerminalRepair drains producer work and reclaims stages created after the
// initial purge inventory. It is intentionally independent of RepairFences so
// busy terminal producers cannot starve restore safety.
type TerminalRepair struct {
	path    string
	root    *os.Root
	scanner *resourceFilesystemMarkerScanner
}

func (s *Service) NewTerminalRepair() *TerminalRepair {
	return &TerminalRepair{path: s.root}
}

// Pass works through one batch of markers and keeps its place in their
// directory for the next pass. The permanent tombstone remains durable, so
// every skipped marker is retryable.
func (repair *TerminalRepair) Pass(ctx context.Context) (int, error) {
	if repair.root == nil {
		root, err := os.OpenRoot(repair.path)
		if errors.Is(err, os.ErrNotExist) {
			return 0, nil
		}
		if err != nil {
			return 0, fmt.Errorf("open upload root for terminal repair: %w", err)
		}
		repair.root = root
	}
	if repair.scanner == nil {
		scanner, err := openResourceFilesystemMarkerScanner(
			repair.root,
			filepath.Join(resourceTombstoneDir, resourceTerminalCleanupDir),
			"terminal cleanup marker",
		)
		if err != nil || scanner == nil {
			repair.Close()
			return 0, err
		}
		repair.scanner = scanner
	}
	resourceIDs, diagnostics, exhausted, err := repair.scanner.next(resourceTerminalCleanupBatch)
	if len(diagnostics) > 0 {
		slog.WarnContext(
			ctx,
			"resource lifecycle terminal marker diagnostics",
			"error",
			errors.Join(diagnostics...),
		)
	}
	if err != nil {
		repair.Close()
		return 0, err
	}
	reconciled, err := reconcileResourceLifecyclePermanentTombstoneBatch(ctx, repair.root, resourceIDs)
	if exhausted {
		repair.Close()
	}
	return reconciled, err
}

// Close gives up the place in the directory; the next pass starts over.
func (repair *TerminalRepair) Close() {
	if repair.scanner != nil {
		_ = repair.scanner.close()
		repair.scanner = nil
	}
	if repair.root != nil {
		_ = repair.root.Close()
		repair.root = nil
	}
}

// ReconcileFences backfills the filesystem half of catalog
// deletion state before workers are allowed to publish. It is intentionally
// idempotent: every process startup may walk the same deleted rows, while the
// marker creation itself remains exclusive and durable under the shared lock.
func (s *Service) ReconcileFences(ctx context.Context) (int, error) {
	return s.reconcileFences(ctx, resourceLifecycleFenceBackfillBatch)
}

func (s *Service) reconcileFences(ctx context.Context, batch int) (int, error) {
	var uploadRoot *os.Root
	defer func() {
		if uploadRoot != nil {
			_ = uploadRoot.Close()
		}
	}()
	ensureUploadRoot := func() error {
		if uploadRoot != nil {
			return nil
		}
		if err := os.MkdirAll(s.root, 0o755); err != nil {
			return fmt.Errorf("prepare upload root for lifecycle reconciliation: %w", err)
		}
		opened, err := os.OpenRoot(s.root)
		if err != nil {
			return fmt.Errorf("open upload root for lifecycle reconciliation: %w", err)
		}
		uploadRoot = opened
		return nil
	}
	reconciled, err := s.RepairFences(ctx)
	if err != nil {
		return 0, err
	}

	afterResourceID := ""
	for {
		candidates, listErr := s.store.ListResourceLifecycleFenceCandidates(ctx, afterResourceID, batch)
		if listErr != nil {
			return reconciled, fmt.Errorf("list resource lifecycle fence candidates: %w", listErr)
		}
		if len(candidates) == 0 {
			return reconciled, nil
		}
		for _, resource := range candidates {
			resourceID := resource.ResourceID
			if resourceID <= afterResourceID {
				return reconciled, errors.New("resource lifecycle fence candidates are not in stable ascending order")
			}
			afterResourceID = resourceID
			if !domain.IsCanonicalResourceID(resourceID) {
				slog.WarnContext(ctx, "resource lifecycle fence backfill skipped non-canonical legacy resource",
					"resource_id", resourceID)
				continue
			}
			if err := ensureUploadRoot(); err != nil {
				return reconciled, err
			}

			lockCtx, cancelLock := context.WithTimeout(ctx, resourceRetentionLockWait)
			lock, lockErr := acquireResourceLifecycleCleanupLock(lockCtx, uploadRoot, resourceID, "")
			cancelLock()
			if lockErr != nil {
				return reconciled, fmt.Errorf("acquire lifecycle fence backfill lock for %q: %w", resourceID, lockErr)
			}

			status, found, stateErr := s.store.GetResourceLifecycleStatus(ctx, resourceID)
			if stateErr != nil {
				_ = lock.Release()
				return reconciled, fmt.Errorf("re-read lifecycle state for %q: %w", resourceID, stateErr)
			}
			if !found {
				if releaseErr := lock.Release(); releaseErr != nil {
					return reconciled, fmt.Errorf("release lifecycle fence backfill lock for removed %q: %w", resourceID, releaseErr)
				}
				continue
			}
			status = strings.TrimSpace(status)
			markerErr := reconcileResourceFilesystemFenceState(uploadRoot, resourceID, status)
			releaseErr := lock.Release()
			if markerErr != nil {
				return reconciled, fmt.Errorf("publish lifecycle fence for %q: %w", resourceID, markerErr)
			}
			if releaseErr != nil {
				return reconciled, fmt.Errorf("release lifecycle fence backfill lock for %q: %w", resourceID, releaseErr)
			}
			if status != domain.ResourceStatusActive {
				reconciled++
			}
		}
		if len(candidates) < batch {
			return reconciled, nil
		}
	}
}

// expiredResource is a resource whose undelete window has elapsed, while this process removes it: claimed in the catalog
// and locked on the disk.
type expiredResource struct {
	domain.ResourceRecord
	source string // its content, relative to the upload folder
	lock   *Lock
	claim  *resourceRetentionClaimGuard
}

// keep ends the work on resources that were not removed. A later pass takes them up again.
func (s *Service) keep(ctx context.Context, expired ...expiredResource) {
	for _, resource := range expired {
		token, lost, err := resource.claim.stop()
		if err != nil {
			slog.WarnContext(ctx, "retention gc: claim heartbeat failed", "resource_id", resource.ResourceID, "error", err)
		}
		if !lost {
			s.releaseRetentionClaim(ctx, resource.ResourceID, token)
		}
		_ = resource.lock.drop()
	}
}

func (s *Service) releaseRetentionClaim(ctx context.Context, resourceID string, token time.Time) {
	released, err := s.store.ReleaseResourceRetentionClaim(ctx, resourceID, token)
	if err != nil {
		slog.WarnContext(ctx, "retention gc: failed to release resource claim", "resource_id", resourceID, "error", err)
	} else if !released {
		slog.WarnContext(ctx, "retention gc: resource claim was no longer current", "resource_id", resourceID)
	}
}

// removeExpired deletes the content of a resource, then its row. The tombstone comes first, so that nobody writes into
// the namespace again. After an error a later pass tries once more.
func (s *Service) removeExpired(ctx context.Context, uploadRoot *os.Root, resource expiredResource, derivatives []string) (freed int64, err error) {
	if err := ensureResourceFilesystemTombstone(uploadRoot, resource.ResourceID); err != nil {
		return 0, fmt.Errorf("publish resource tombstone: %w", err)
	}
	if err := removeResourceFilesystemDeleteFence(uploadRoot, resource.ResourceID); err != nil {
		return 0, fmt.Errorf("retire reversible delete fence: %w", err)
	}
	freed, err = removeOwnedResourceNamespaceFromInventory(
		uploadRoot, resource.ResourceID, resource.source, derivatives, resource.SizeBytes,
	)
	if err != nil {
		return 0, fmt.Errorf("remove resource namespace: %w", err)
	}
	token, lost, err := resource.claim.stop()
	if lost {
		return 0, errors.Join(errors.New("claim was lost during filesystem cleanup"), err)
	}
	purged, err := s.store.PurgeClaimedResource(ctx, resource.ResourceID, token)
	if err != nil {
		return 0, fmt.Errorf("purge resource row: %w", err)
	}
	if !purged {
		return 0, errors.New("claim was lost before the purge")
	}
	return freed, nil
}

// reclaimBatch permanently removes resources whose undelete window has elapsed.
// One GC replica first claims each row, then holds the same cross-process lifecycle lock as
// derivative publishers from filesystem cleanup through conditional catalog purge.
func (s *Service) reclaimBatch(ctx context.Context, batch int, processed *int) (reclaimed int, bytes int64, err error) {
	uploadRoot, err := os.OpenRoot(s.root)
	if err != nil {
		return 0, 0, err
	}
	defer uploadRoot.Close()
	targets := make([]expiredResource, 0, batch)
	for page := 0; page < resourceRetentionClassificationPages && len(targets) < batch; page++ {
		claimLimit := batch - len(targets)
		claimed, claimErr := s.store.ClaimResourcesPastRetention(ctx, resourceRetentionClaimLease, claimLimit)
		if claimErr != nil {
			s.keep(ctx, targets...)
			return 0, 0, claimErr
		}
		if len(claimed) == 0 {
			break
		}
		madeProgress := false
		for _, resource := range claimed {
			claimedAt := resource.UpdatedAt
			blockClaim := func(reason error) {
				blocked, blockErr := s.store.BlockResourceRetentionClaim(ctx, resource.ResourceID, claimedAt)
				if blockErr != nil {
					slog.WarnContext(ctx, "retention gc: failed to block unsafe resource claim",
						"resource_id", resource.ResourceID, "reason", reason, "error", blockErr)
				} else if !blocked {
					slog.WarnContext(ctx, "retention gc: unsafe resource claim was no longer current",
						"resource_id", resource.ResourceID, "reason", reason)
				}
				if blocked {
					madeProgress = true
					if processed != nil {
						(*processed)++
					}
				}
			}
			blockClaimWithPermanentFence := func(reason error, lock *Lock) {
				if lock == nil {
					lockCtx, cancelLock := context.WithTimeout(ctx, resourceRetentionLockWait)
					var lockErr error
					lock, lockErr = acquireResourceLifecycleCleanupLock(lockCtx, uploadRoot, resource.ResourceID, "")
					cancelLock()
					if lockErr != nil {
						slog.WarnContext(ctx, "retention gc: failed to fence blocked resource",
							"resource_id", resource.ResourceID, "reason", reason, "error", lockErr)
						s.releaseRetentionClaim(ctx, resource.ResourceID, claimedAt)
						return
					}
				}
				if tombstoneErr := ensureResourceFilesystemTombstone(uploadRoot, resource.ResourceID); tombstoneErr != nil {
					slog.WarnContext(ctx, "retention gc: failed to publish blocked-resource tombstone",
						"resource_id", resource.ResourceID, "reason", reason, "error", tombstoneErr)
					s.releaseRetentionClaim(ctx, resource.ResourceID, claimedAt)
					_ = lock.drop()
					return
				}
				// The permanent marker is durable before the catalog becomes terminal,
				// so an already-queued publisher cannot orphan a new generation after
				// an external or unsafe source is classified as retention-blocked.
				blockClaim(reason)
				if fenceErr := removeResourceFilesystemDeleteFence(uploadRoot, resource.ResourceID); fenceErr != nil {
					slog.WarnContext(ctx, "retention gc: failed to retire blocked-resource delete fence",
						"resource_id", resource.ResourceID, "error", fenceErr)
				}
				if dropErr := lock.drop(); dropErr != nil {
					slog.WarnContext(ctx, "retention gc: failed to remove blocked-resource lifecycle lock",
						"resource_id", resource.ResourceID, "error", dropErr)
				}
			}
			if !domain.IsCanonicalResourceID(resource.ResourceID) {
				blockClaim(errors.New("resource id is not canonical"))
				continue
			}
			sourceRelative, sourceErr := resourceSourceRelativePath(s.root, resource)
			if sourceErr != nil {
				slog.WarnContext(ctx, "retention gc: resource storage is not locally managed",
					"resource_id", resource.ResourceID, "error", sourceErr)
				blockClaimWithPermanentFence(sourceErr, nil)
				continue
			}
			if sourceErr := ValidateSourcePath(uploadRoot, sourceRelative, true); sourceErr != nil {
				slog.WarnContext(ctx, "retention gc: resource source is not exclusively managed",
					"resource_id", resource.ResourceID, "error", sourceErr)
				blockClaimWithPermanentFence(sourceErr, nil)
				continue
			}
			lockCtx, cancelLock := context.WithTimeout(ctx, resourceRetentionLockWait)
			lock, lockErr := acquireResourceLifecycleCleanupLock(lockCtx, uploadRoot, resource.ResourceID, "")
			cancelLock()
			if lockErr != nil {
				slog.WarnContext(ctx, "retention gc: failed to acquire resource lifecycle lock",
					"resource_id", resource.ResourceID, "error", lockErr)
				s.releaseRetentionClaim(ctx, resource.ResourceID, claimedAt)
				continue
			}
			if sourceErr := ValidateSourcePath(uploadRoot, sourceRelative, true); sourceErr != nil {
				slog.WarnContext(ctx, "retention gc: resource source changed before cleanup",
					"resource_id", resource.ResourceID, "error", sourceErr)
				blockClaimWithPermanentFence(sourceErr, lock)
				continue
			}
			targets = append(targets, expiredResource{
				ResourceRecord: resource,
				source:         sourceRelative,
				lock:           lock,
				claim:          startResourceRetentionClaimGuard(ctx, s.store, resource.ResourceID, claimedAt),
			})
			madeProgress = true
		}
		if ctx.Err() != nil || len(claimed) < claimLimit || !madeProgress {
			break
		}
	}
	if ctx.Err() != nil {
		s.keep(ctx, targets...)
		return 0, 0, ctx.Err()
	}
	if len(targets) == 0 {
		return 0, 0, nil
	}
	resourceIDs := make([]string, 0, len(targets))
	for _, target := range targets {
		resourceIDs = append(resourceIDs, target.ResourceID)
	}
	derivativesByResource, inventoryErr := scanOwnedDerivativeNamesForResources(uploadRoot, resourceIDs)
	if inventoryErr != nil {
		s.keep(ctx, targets...)
		return 0, 0, fmt.Errorf("inventory claimed derivative namespaces: %w", inventoryErr)
	}
	for _, target := range targets {
		freed, removeErr := s.removeExpired(ctx, uploadRoot, target, derivativesByResource[target.ResourceID])
		if removeErr != nil {
			slog.WarnContext(ctx, "retention gc: failed to reclaim expired resource",
				"resource_id", target.ResourceID, "error", removeErr)
			s.keep(ctx, target)
			continue
		}
		if dropErr := target.lock.drop(); dropErr != nil {
			slog.WarnContext(ctx, "retention gc: purged resource but failed to remove lifecycle lock",
				"resource_id", target.ResourceID, "error", dropErr)
		}
		reclaimed++
		if processed != nil {
			(*processed)++
		}
		bytes += freed
		slog.InfoContext(ctx, "retention gc: reclaimed expired resource",
			"resource_id", target.ResourceID, "bytes_freed", freed)
	}
	return reclaimed, bytes, nil
}

// Reclaim permanently removes the resources whose undelete window has elapsed,
// batch after batch. The app runs it only when retention GC is explicitly enabled.
func (s *Service) Reclaim(ctx context.Context, batch int) (totalResources int, totalBytes int64, err error) {
	if batch > resourceRetentionMaxBatch {
		slog.WarnContext(ctx, "retention gc batch clamped", "requested_batch", batch, "max_batch", resourceRetentionMaxBatch)
		batch = resourceRetentionMaxBatch
	}
	for sweepBatch := 0; sweepBatch < resourceRetentionMaxSweepBatches; sweepBatch++ {
		processed := 0
		reclaimed, bytes, reclaimErr := s.reclaimBatch(ctx, batch, &processed)
		if reclaimErr != nil {
			return totalResources, totalBytes, reclaimErr
		}
		totalResources += reclaimed
		totalBytes += bytes
		// Blocked poison rows are forward progress too. Continue draining when
		// they consumed a full classification window so managed resources just
		// beyond that window do not wait for the next hourly pass.
		if processed < batch {
			break
		}
	}
	return totalResources, totalBytes, nil
}
