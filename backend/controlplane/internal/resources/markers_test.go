package resources

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestResourceLifecycleMarkersAreInjectiveForDottedResourceIDs(t *testing.T) {
	t.Parallel()
	rootPath := t.TempDir()
	root, err := os.OpenRoot(rootPath)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	const baseID = "file_collision"
	const dottedID = baseID + ".deleted"
	if err := ensureResourceFilesystemTombstone(root, dottedID); err != nil {
		t.Fatal(err)
	}
	if err := ensureResourceFilesystemDeleteFence(root, baseID); err != nil {
		t.Fatal(err)
	}
	if resourceFilesystemTombstoneName(dottedID) == resourceFilesystemDeleteFenceName(baseID) {
		t.Fatal("permanent and reversible marker names alias")
	}
	checks := []struct {
		name string
		got  func() (bool, error)
		want bool
	}{
		{name: "base permanent", got: func() (bool, error) { return resourceFilesystemPermanentlyTombstoned(root, baseID) }, want: false},
		{name: "base reversible", got: func() (bool, error) { return resourceFilesystemSoftDeleteFenced(root, baseID) }, want: true},
		{name: "dotted permanent", got: func() (bool, error) { return resourceFilesystemPermanentlyTombstoned(root, dottedID) }, want: true},
		{name: "dotted reversible", got: func() (bool, error) { return resourceFilesystemSoftDeleteFenced(root, dottedID) }, want: false},
	}
	for _, check := range checks {
		got, err := check.got()
		if err != nil || got != check.want {
			t.Fatalf("%s = %v err=%v, want %v", check.name, got, err, check.want)
		}
	}
	if err := removeResourceFilesystemDeleteFence(root, baseID); err != nil {
		t.Fatal(err)
	}
	if permanent, err := resourceFilesystemPermanentlyTombstoned(root, dottedID); err != nil || !permanent {
		t.Fatalf("removing base reversible fence changed dotted permanent marker: %v err=%v", permanent, err)
	}
}

func TestReconcileResourceLifecycleFencesBackfillsLegacyCatalogStates(t *testing.T) {
	t.Parallel()
	rootPath := t.TempDir()
	mem := store.NewMemoryStore()
	ctx := context.Background()
	for _, fixture := range []struct {
		id     string
		status string
	}{
		{id: "file_active_unfenced", status: domain.ResourceStatusActive},
		{id: "file_legacy_deleted", status: domain.ResourceStatusDeleted},
		{id: "file_legacy_purging", status: domain.ResourceStatusPurging},
		{id: "file_legacy_retention_blocked", status: domain.ResourceStatusRetentionBlocked},
	} {
		if _, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{
			ResourceID: fixture.id, OwnerUserID: "u", OwnerOrgID: "o", Status: fixture.status,
		}); err != nil {
			t.Fatalf("seed %s: %v", fixture.id, err)
		}
	}

	for attempt := 1; attempt <= 2; attempt++ {
		reconciled, err := New(rootPath, mem, nil).reconcileFences(ctx, 2)
		if err != nil {
			t.Fatalf("reconcile attempt %d: %v", attempt, err)
		}
		if reconciled != 3 {
			t.Fatalf("reconcile attempt %d = %d, want three deletion states", attempt, reconciled)
		}
	}

	root, err := os.OpenRoot(rootPath)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	if fenced, err := resourceFilesystemSoftDeleteFenced(root, "file_legacy_deleted"); err != nil || !fenced {
		t.Fatalf("legacy deleted fence = %v err=%v, want reversible fence", fenced, err)
	}
	for _, resourceID := range []string{"file_legacy_purging", "file_legacy_retention_blocked"} {
		if fenced, err := resourceFilesystemPermanentlyTombstoned(root, resourceID); err != nil || !fenced {
			t.Fatalf("legacy terminal fence for %s = %v err=%v, want permanent fence", resourceID, fenced, err)
		}
	}
	if err := rejectResourceLifecycleFence(root, "file_active_unfenced", false, false); err != nil {
		t.Fatalf("active resource fence = %v, want none", err)
	}
	if lock, err := AcquireLock(ctx, root, "file_legacy_deleted", ""); !errors.Is(err, ErrDeleted) {
		if lock != nil {
			_ = lock.Release()
		}
		t.Fatalf("publisher lock after legacy backfill error = %v, want deletion fence", err)
	}
}

// softDelete puts a file into the trash.
func softDelete(t *testing.T, mem *store.MemoryStore, resourceID, userID, orgID string, at time.Time) {
	t.Helper()
	if _, err := mem.SoftDeleteResourceForUser(t.Context(), domain.ResourceLifecycleMutationInput{
		ResourceID: resourceID, OwnerUserID: userID, OwnerOrgID: orgID, TS: at,
	}); err != nil {
		t.Fatal(err)
	}
}

func TestReconcileResourceLifecycleFencesRechecksStateUnderLock(t *testing.T) {
	t.Parallel()
	rootPath := t.TempDir()
	mem := store.NewMemoryStore()
	ctx := context.Background()
	const resourceID = "file_restored_during_backfill"
	if _, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID: resourceID, OwnerUserID: "u", OwnerOrgID: "o", Status: domain.ResourceStatusActive,
	}); err != nil {
		t.Fatal(err)
	}
	softDelete(t, mem, resourceID, "u", "o", time.Now())
	flipping := &restoreDuringLifecycleListStore{MemoryStore: mem, resourceID: resourceID}
	reconciled, err := New(rootPath, flipping, nil).reconcileFences(ctx, 10)
	if err != nil {
		t.Fatal(err)
	}
	if reconciled != 0 || !flipping.restored {
		t.Fatalf("reconciled = %d restored=%v, want stale candidate skipped after active re-read", reconciled, flipping.restored)
	}
	root, err := os.OpenRoot(rootPath)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	if err := rejectResourceLifecycleFence(root, resourceID, false, false); err != nil {
		t.Fatalf("restored resource fence = %v, want none", err)
	}
}

func TestReconcileResourceLifecycleFencesHealsActiveSoftDeleteCrashBoundaries(t *testing.T) {
	t.Parallel()
	for _, scenario := range []string{"delete_before_catalog_commit", "restore_after_catalog_commit"} {
		t.Run(scenario, func(t *testing.T) {
			t.Parallel()
			rootPath := t.TempDir()
			root, err := os.OpenRoot(rootPath)
			if err != nil {
				t.Fatal(err)
			}
			defer root.Close()
			mem := store.NewMemoryStore()
			ctx := context.Background()
			resourceID := "file_active_soft_fence_" + scenario
			if _, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{
				ResourceID: resourceID, OwnerUserID: "u", OwnerOrgID: "o", Status: domain.ResourceStatusActive,
			}); err != nil {
				t.Fatal(err)
			}
			if scenario == "restore_after_catalog_commit" {
				softDelete(t, mem, resourceID, "u", "o", time.Now())
			}
			if err := ensureResourceFilesystemDeleteFence(root, resourceID); err != nil {
				t.Fatal(err)
			}
			if scenario == "restore_after_catalog_commit" {
				if _, err := mem.RestoreResourceForUser(ctx, domain.ResourceLifecycleMutationInput{
					ResourceID: resourceID, OwnerUserID: "u", OwnerOrgID: "o",
				}); err != nil {
					t.Fatal(err)
				}
			}
			reconciled, err := New(rootPath, mem, nil).reconcileFences(ctx, 1)
			if err != nil {
				t.Fatal(err)
			}
			if reconciled != 1 {
				t.Fatalf("reconciled = %d, want one active soft-delete fence repair", reconciled)
			}
			if fenced, err := resourceFilesystemSoftDeleteFenced(root, resourceID); err != nil || fenced {
				t.Fatalf("active soft-delete fence = %v err=%v, want removed", fenced, err)
			}
		})
	}
}

func TestSoftDeleteFenceRepairContinuesPastBusyResource(t *testing.T) {
	rootPath := t.TempDir()
	root, err := os.OpenRoot(rootPath)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	mem := store.NewMemoryStore()
	ctx := context.Background()
	const busyID = "file_a_busy_soft_fence"
	const healID = "file_b_active_soft_fence"
	for _, resourceID := range []string{busyID, healID} {
		if _, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{
			ResourceID:  resourceID,
			OwnerUserID: "u",
			OwnerOrgID:  "o",
			Status:      domain.ResourceStatusActive,
		}); err != nil {
			t.Fatal(err)
		}
		if err := ensureResourceFilesystemDeleteFence(root, resourceID); err != nil {
			t.Fatal(err)
		}
	}
	softDelete(t, mem, busyID, "u", "o", time.Now())
	held, err := acquireResourceLifecycleMutationLock(ctx, root, busyID)
	if err != nil {
		t.Fatal(err)
	}
	defer held.Release() //nolint:errcheck // test cleanup

	reconciled, reconcileErr := New(rootPath, mem, nil).RepairFences(ctx)
	if reconcileErr == nil || !strings.Contains(reconcileErr.Error(), busyID) {
		t.Fatalf("reconciliation error = %v, want isolated busy-resource error", reconcileErr)
	}
	if reconciled != 1 {
		t.Fatalf("reconciled = %d, want later active resource healed", reconciled)
	}
	if fenced, err := resourceFilesystemSoftDeleteFenced(root, healID); err != nil || fenced {
		t.Fatalf("later active resource fence = %v err=%v, want removed", fenced, err)
	}
	if fenced, err := resourceFilesystemSoftDeleteFenced(root, busyID); err != nil || !fenced {
		t.Fatalf("busy deleted resource fence = %v err=%v, want retained", fenced, err)
	}
}

func TestLifecycleFenceStartupContinuesPastMalformedMarker(t *testing.T) {
	rootPath := t.TempDir()
	root, err := os.OpenRoot(rootPath)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	mem := store.NewMemoryStore()
	ctx := context.Background()
	const malformedID = "file_a_malformed_soft_fence"
	const validID = "file_b_valid_soft_fence"
	if _, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID: validID, OwnerUserID: "u", OwnerOrgID: "o", Status: domain.ResourceStatusActive,
	}); err != nil {
		t.Fatal(err)
	}
	if err := ensureResourceFilesystemDeleteFence(root, validID); err != nil {
		t.Fatal(err)
	}
	malformed := filepath.Join(
		rootPath, resourceTombstoneDir, resourceSoftDeleteFenceDir, malformedID,
	)
	if err := os.Mkdir(malformed, 0o700); err != nil {
		t.Fatal(err)
	}

	reconciled, reconcileErr := New(rootPath, mem, nil).reconcileFences(ctx, 1)

	if reconcileErr != nil {
		t.Fatalf("entry-local malformed marker made reconciliation fatal: %v", reconcileErr)
	}
	if reconciled != 1 {
		t.Fatalf("reconciled = %d, want valid marker repaired", reconciled)
	}
	if fenced, err := resourceFilesystemSoftDeleteFenced(root, validID); err != nil || fenced {
		t.Fatalf("valid active fence = %v err=%v, want removed", fenced, err)
	}
	if info, err := os.Stat(malformed); err != nil || !info.IsDir() {
		t.Fatalf("malformed marker changed: info=%v err=%v", info, err)
	}
}

func repairTerminalOnce(ctx context.Context, root string) (int, error) {
	repair := New(root, nil, nil).NewTerminalRepair()
	defer repair.Close()
	return repair.Pass(ctx)
}

func TestTerminalReconciliationUsesBoundedBatches(t *testing.T) {
	rootPath := t.TempDir()
	root, err := os.OpenRoot(rootPath)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	ctx := context.Background()
	for index := 0; index < resourceTerminalCleanupBatch+1; index++ {
		resourceID := fmt.Sprintf("file_terminal_batch_%03d", index)
		if err := ensureResourceFilesystemTombstone(root, resourceID); err != nil {
			t.Fatal(err)
		}
	}

	repair := New(rootPath, nil, nil).NewTerminalRepair()
	defer repair.Close()
	reconciled, reconcileErr := repair.Pass(ctx)
	if reconcileErr != nil {
		t.Fatal(reconcileErr)
	}
	if reconciled != resourceTerminalCleanupBatch {
		t.Fatalf("first terminal batch = %d, want %d", reconciled, resourceTerminalCleanupBatch)
	}
	remaining, err := os.ReadDir(filepath.Join(
		rootPath,
		resourceTombstoneDir,
		resourceTerminalCleanupDir,
	))
	if err != nil {
		t.Fatal(err)
	}
	if len(remaining) != 1 {
		t.Fatalf("terminal markers remaining = %d, want 1", len(remaining))
	}

	reconciled, reconcileErr = repair.Pass(ctx)
	if reconcileErr != nil || reconciled != 1 {
		t.Fatalf("second terminal batch = %d err=%v, want final marker", reconciled, reconcileErr)
	}
}

func TestTerminalReconciliationDrainsLatePublisherStages(t *testing.T) {
	for _, kind := range resourceDerivationKinds {
		t.Run(kind, func(t *testing.T) { testTerminalReconciliationDrains(t, kind) })
	}
}

func testTerminalReconciliationDrains(t *testing.T, kind string) {
	rootPath := t.TempDir()
	root, err := os.OpenRoot(rootPath)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	ctx := context.Background()
	const resourceID = "file_terminal_late_stage"
	held, err := AcquireDerivationLock(ctx, root, resourceID, kind, "")
	if err != nil {
		t.Fatal(err)
	}
	if err := ensureResourceFilesystemTombstone(root, resourceID); err != nil {
		_ = held.Release()
		t.Fatal(err)
	}
	staging := filepath.Join(rootPath, resourceStagingDir, resourceID, "pyramid")
	if err := os.MkdirAll(staging, 0o700); err != nil {
		_ = held.Release()
		t.Fatal(err)
	}
	latePyramid := filepath.Join(staging, "artifact.tif")
	if err := os.WriteFile(latePyramid, []byte("late-publisher-stage"), 0o600); err != nil {
		_ = held.Release()
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(rootPath, DerivedDir), 0o755); err != nil {
		_ = held.Release()
		t.Fatal(err)
	}
	lateNifti := filepath.Join(rootPath, DerivedDir, "."+resourceID+"__nifti.stage.nii")
	if err := os.WriteFile(lateNifti, []byte("late-nifti-stage"), 0o600); err != nil {
		_ = held.Release()
		t.Fatal(err)
	}

	blockedCtx, cancel := context.WithTimeout(ctx, 50*time.Millisecond)
	reconciled, reconcileErr := repairTerminalOnce(blockedCtx, rootPath)
	cancel()
	if reconciled != 0 || reconcileErr == nil {
		t.Fatalf("blocked reconciliation = %d err=%v, want retryable busy result", reconciled, reconcileErr)
	}
	for _, path := range []string{latePyramid, lateNifti} {
		if _, err := os.Stat(path); err != nil {
			t.Fatalf("busy producer stage %q changed before drain: %v", path, err)
		}
	}
	if err := held.Release(); err != nil {
		t.Fatal(err)
	}

	reconciled, reconcileErr = repairTerminalOnce(ctx, rootPath)
	if reconcileErr != nil || reconciled != 1 {
		t.Fatalf("terminal reconciliation = %d err=%v, want one cleanup", reconciled, reconcileErr)
	}
	for _, path := range []string{
		latePyramid,
		lateNifti,
		filepath.Join(rootPath, resourceStagingDir, resourceID),
		filepath.Join(rootPath, resourceTombstoneDir, resourceTerminalCleanupDir, resourceID),
	} {
		if _, err := os.Lstat(path); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("terminal path survived %q: %v", path, err)
		}
	}
	if _, err := os.Stat(filepath.Join(
		rootPath, resourceTombstoneDir, resourceFilesystemTombstoneName(resourceID),
	)); err != nil {
		t.Fatalf("durable permanent tombstone was removed: %v", err)
	}
	for _, kind := range resourceDerivationKinds {
		name, _ := resourceDerivationLockName(resourceID, kind)
		if _, err := os.Lstat(filepath.Join(rootPath, resourceLockDir, name)); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("%s work lock survived terminal cleanup: %v", kind, err)
		}
	}
}

func TestConcurrentLifecycleFenceReconcilersHealActiveMarkerIdempotently(t *testing.T) {
	t.Parallel()
	rootPath := t.TempDir()
	root, err := os.OpenRoot(rootPath)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	mem := store.NewMemoryStore()
	ctx := context.Background()
	const resourceID = "file_concurrent_active_fence"
	if _, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{
		ResourceID: resourceID, OwnerUserID: "u", OwnerOrgID: "o", Status: domain.ResourceStatusActive,
	}); err != nil {
		t.Fatal(err)
	}
	if err := ensureResourceFilesystemDeleteFence(root, resourceID); err != nil {
		t.Fatal(err)
	}
	start := make(chan struct{})
	results := make(chan error, 2)
	for range 2 {
		go func() {
			<-start
			_, err := New(rootPath, mem, nil).reconcileFences(ctx, 1)
			results <- err
		}()
	}
	close(start)
	for range 2 {
		if err := <-results; err != nil {
			t.Fatal(err)
		}
	}
	if fenced, err := resourceFilesystemSoftDeleteFenced(root, resourceID); err != nil || fenced {
		t.Fatalf("active soft-delete fence = %v err=%v, want removed", fenced, err)
	}
}

type restoreDuringLifecycleListStore struct {
	*store.MemoryStore
	resourceID string
	restored   bool
}

func (s *restoreDuringLifecycleListStore) ListResourceLifecycleFenceCandidates(ctx context.Context, afterResourceID string, limit int) ([]domain.ResourceRecord, error) {
	resources, err := s.MemoryStore.ListResourceLifecycleFenceCandidates(ctx, afterResourceID, limit)
	if err != nil || s.restored || len(resources) == 0 {
		return resources, err
	}
	if _, err := s.RestoreResourceForUser(ctx, domain.ResourceLifecycleMutationInput{
		ResourceID: s.resourceID, OwnerUserID: "u", OwnerOrgID: "o",
	}); err != nil {
		return nil, err
	}
	s.restored = true
	return resources, nil
}
