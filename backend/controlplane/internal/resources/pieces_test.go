package resources

import (
	"context"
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
	files := New(root, mem)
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

func TestSweepUploadsStopsAtItsLimitAndGoesOnLater(t *testing.T) {
	ctx := context.Background()
	root, mem := t.TempDir(), store.NewMemoryStore()
	files := New(root, mem)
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
