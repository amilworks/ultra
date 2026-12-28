package resources

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func uploadWithPieces(t *testing.T, files *Service, mem *store.MemoryStore, id string, status string, updatedAt time.Time) {
	t.Helper()
	if status != "" {
		if _, err := mem.CreateUploadSession(context.Background(), domain.CreateUploadSessionInput{
			SessionID: id, OwnerUserID: "ada", Status: status, CreatedAt: updatedAt, UpdatedAt: updatedAt,
		}); err != nil {
			t.Fatal(err)
		}
	}
	piece := files.PiecePath(id, "file", 0)
	if err := os.MkdirAll(filepath.Dir(piece), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(piece, []byte("piece"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(files.uploadPieces(id), updatedAt, updatedAt); err != nil {
		t.Fatal(err)
	}
}

func uploadsWithPieces(t *testing.T, root string) []string {
	t.Helper()
	entries, err := os.ReadDir(filepath.Join(root, piecesFolder))
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, entry := range entries {
		names = append(names, entry.Name())
	}
	return names
}

func TestSweepUploadsRemovesThePiecesOfUploadsThatAreOver(t *testing.T) {
	ctx := context.Background()
	root, mem := t.TempDir(), store.NewMemoryStore()
	files := New(root, mem, nil)
	if removed, err := files.SweepUploads(ctx, 10); removed != 0 || err != nil {
		t.Fatalf("sweep without any upload = %d, %v", removed, err)
	}
	recent, longAgo := time.Now().Add(-6*24*time.Hour), time.Now().Add(-8*24*time.Hour)
	uploadWithPieces(t, files, mem, "active", "active", recent)
	uploadWithPieces(t, files, mem, "paused", "paused", recent)
	uploadWithPieces(t, files, mem, "completed", "completed", recent)
	uploadWithPieces(t, files, mem, "canceled", "canceled", recent)
	uploadWithPieces(t, files, mem, "idle", "active", longAgo)
	uploadWithPieces(t, files, mem, "unknown-new", "", recent)
	uploadWithPieces(t, files, mem, "unknown-old", "", longAgo)

	removed, err := files.SweepUploads(ctx, 10)
	if err != nil || removed != 4 {
		t.Fatalf("sweep = %d, %v, want 4 uploads removed", removed, err)
	}
	if left := uploadsWithPieces(t, root); !slices.Equal(left, []string{"active", "paused", "unknown-new"}) {
		t.Fatalf("uploads with pieces after the sweep = %v", left)
	}
	idle, err := mem.GetUploadSessionForUser(ctx, "idle", "ada", "")
	if err != nil || idle.Status != "canceled" || idle.Error == "" {
		t.Fatalf("idle upload = %q (%q), %v, want it canceled with a reason", idle.Status, idle.Error, err)
	}
}

func TestSweepFoldersRemovesOnlyWhatWillNotBecomeAResource(t *testing.T) {
	ctx := context.Background()
	mem := store.NewMemoryStore()
	files := New(t.TempDir(), mem, nil)
	recent, longAgo := time.Now().Add(-6*24*time.Hour), time.Now().Add(-8*24*time.Hour)
	put := func(name string) {
		t.Helper()
		path := filepath.Join(files.root, name)
		if err := errors.Join(os.MkdirAll(filepath.Dir(path), 0o755), os.WriteFile(path, nil, 0o600)); err != nil {
			t.Fatal(err)
		}
	}
	folder := func(id string, status string, updatedAt time.Time) {
		t.Helper()
		put("bundles/" + id + "/scan.ome.zarr/0/0")
		if status == "" {
			return
		}
		uploadWithPieces(t, files, mem, "upload-"+id, "active", updatedAt)
		_, err := mem.UpsertUploadSessionFile(ctx, domain.UpsertUploadSessionFileInput{
			SessionID: "upload-" + id, FileToken: "0", OriginalName: "0", Status: "completed", ResourceID: id,
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err = mem.UpdateUploadSession(ctx, domain.UpdateUploadSessionInput{
			SessionID: "upload-" + id, OwnerUserID: "ada", Status: status, UpdatedAt: updatedAt,
		}); err != nil {
			t.Fatal(err)
		}
	}
	folder("file_canceled", "canceled", recent)
	folder("file_idle", "active", longAgo)
	folder("file_refused", "completed", longAgo)
	folder("file_active", "active", recent)
	folder("file_arrived", "completed", recent)
	folder("file_unknown", "", longAgo)
	folder("file_adopted", "canceled", longAgo)
	put(".meta/file_adopted.json")
	folder("file_interrupted", "canceled", longAgo)
	put(".catalog-reconcile/file_interrupted.catalog-reconcile.json")
	folder("file_busy", "canceled", longAgo)
	root, err := os.OpenRoot(files.root)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	busy, err := AcquireLock(ctx, root, "file_busy", "")
	if err != nil {
		t.Fatal(err)
	}

	left := func() []string {
		t.Helper()
		if _, err := files.Sweep(ctx); err != nil {
			t.Fatal(err)
		}
		entries, err := os.ReadDir(filepath.Join(files.root, BundlesDir))
		if err != nil {
			t.Fatal(err)
		}
		var names []string
		for _, entry := range entries {
			names = append(names, entry.Name())
		}
		return names
	}
	want := []string{"file_active", "file_adopted", "file_arrived", "file_busy", "file_interrupted", "file_unknown"}
	if got := left(); !slices.Equal(got, want) {
		t.Fatalf("folders after the sweep = %v, want %v", got, want)
	}
	if err := busy.Release(); err != nil {
		t.Fatal(err)
	}
	if got := left(); slices.Contains(got, "file_busy") {
		t.Fatalf("folders after the next sweep = %v, want the one that was in use removed", got)
	}
}

func TestSweepUploadsStopsAtItsLimitAndGoesOnLater(t *testing.T) {
	ctx := context.Background()
	root, mem := t.TempDir(), store.NewMemoryStore()
	files := New(root, mem, nil)
	for _, id := range []string{"one", "two", "three"} {
		uploadWithPieces(t, files, mem, id, "completed", time.Now())
	}
	for pass, want := range []int{2, 1, 0} {
		if removed, err := files.SweepUploads(ctx, 2); removed != want || err != nil {
			t.Fatalf("pass %d removed %d uploads, %v, want %d", pass, removed, err, want)
		}
	}
	uploadWithPieces(t, files, mem, "four", "completed", time.Now())
	stopped, cancel := context.WithCancel(ctx)
	cancel()
	if removed, _ := files.SweepUploads(stopped, 2); removed != 0 {
		t.Fatalf("a pass whose time is over removed %d uploads", removed)
	}
}

func TestSweepRemovesContentThatACrashLeft(t *testing.T) {
	files := New(t.TempDir(), store.NewMemoryStore(), nil)
	put := func(name string, age time.Duration) {
		t.Helper()
		path := filepath.Join(files.root, name)
		if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, nil, 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.Chtimes(path, time.Now().Add(-age), time.Now().Add(-age)); err != nil {
			t.Fatal(err)
		}
	}
	if err := files.sweepStaged(); err != nil {
		t.Fatalf("sweep without any upload: %v", err)
	}
	put(".incoming/file_new__a.txt", 23*time.Hour)
	put(".incoming/file_old__a.txt", 25*time.Hour)
	put(".incoming/file_waits__a.txt", 25*time.Hour)
	put(".catalog-reconcile/file_waits.catalog-reconcile.json", 25*time.Hour)
	if err := files.sweepStaged(); err != nil {
		t.Fatal(err)
	}
	want := []string{".catalog-reconcile/file_waits.catalog-reconcile.json", ".incoming/file_new__a.txt", ".incoming/file_waits__a.txt"}
	if got := onDisk(t, files); !slices.Equal(got, want) {
		t.Fatalf("after the sweep: %v, want %v", got, want)
	}
}
