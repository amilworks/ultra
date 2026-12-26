package resources

import (
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

const annsNote = `{"principal":{"user_id":"ann","org_id":"lab","role":"admin"},"source_uri":"bisque://1","source_type":"bisque_import","project_id":"cells"}`

// put writes files below the upload folder; the arguments are names and contents in turn.
func put(t *testing.T, files *Service, namesAndTexts ...string) {
	t.Helper()
	for pair := range slices.Chunk(namesAndTexts, 2) {
		path := filepath.Join(files.root, pair[0])
		if err := errors.Join(os.MkdirAll(filepath.Dir(path), 0o700), os.WriteFile(path, []byte(pair[1]), 0o600)); err != nil {
			t.Fatal(err)
		}
	}
}

func scan(t *testing.T, files *Service, want ScanCounts) {
	t.Helper()
	if counts, err := files.Scan(context.Background()); err != nil || counts != want {
		t.Fatalf("scan = %+v, %v, want %+v", counts, err, want)
	}
}

// described counts what the scan asks about the contents of files. Nobody orders tiles for hundreds of old images.
type described struct {
	t     *testing.T
	files []string
}

func (d *described) Describe(_ string, file *domain.UpsertResourceInput) {
	d.files = append(d.files, file.ResourceID)
}
func (d *described) Adopted(_ context.Context, path string, _ domain.ResourceRecord) {
	d.t.Errorf("%s was treated like a new upload", path)
}

func TestScanEntersAFileOfAnOlderVersion(t *testing.T) {
	files, mem := newService(t)
	formats := &described{t: t}
	files.formats = formats
	mem.limit(t, "ann", 1)
	put(t, files, "old__a.txt", "content", ".meta/old.json", annsNote, "older__b.txt", "text", ".meta/older.json", `{"principal":{"user_id":"ann"}}`)
	lastJune := time.Date(2026, time.June, 3, 0, 0, 0, 0, time.UTC)
	if err := os.Chtimes(filepath.Join(files.root, "old__a.txt"), lastJune, lastJune); err != nil {
		t.Fatal(err)
	}
	scan(t, files, ScanCounts{Entered: 2})
	resource, err := mem.GetResourceForOwner(context.Background(), "old", "ann", "lab")
	if err != nil || resource.OriginalName != "a.txt" || resource.SizeBytes != 7 || !strings.HasPrefix(resource.SHA256, "ed7002b4") ||
		resource.OwnerRole != "admin" || resource.ProjectID != "cells" || resource.SourceURI != "bisque://1" ||
		resource.SourceType != "bisque_import" || resource.StoragePath != "old__a.txt" || !resource.CreatedAt.Equal(lastJune) {
		t.Fatalf("row = %+v, %v", resource, err)
	}
	if events := mem.events(t, "old"); len(events) != 1 || events["resource.migrated"]["source_uri"] != "bisque://1" {
		t.Fatalf("events = %v", events)
	}
	scan(t, files, ScanCounts{Known: 2})
	if len(formats.files) != 2 || len(mem.events(t, "old")) != 1 {
		t.Fatalf("a second scan entered files again: %v", formats.files)
	}
	if got, want := onDisk(t, files), []string{".meta/old.json", ".meta/older.json", "old__a.txt", "older__b.txt"}; !slices.Equal(got, want) {
		t.Fatalf("on disk: %v, want %v", got, want)
	}
}

func TestScanLeavesOutWhatIsNoFinishedUpload(t *testing.T) {
	outside := filepath.Join(t.TempDir(), "secret.txt")
	if err := os.WriteFile(outside, []byte("content"), 0o600); err != nil {
		t.Fatal(err)
	}
	for name, prepare := range map[string]func(*testing.T, *Service){
		"half of a file":    func(t *testing.T, files *Service) { put(t, files, "x__a.txt.tmp-commit_1", "cont") },
		"a file of nobody":  func(t *testing.T, files *Service) { put(t, files, "x__a.txt", "content") },
		"a damaged note":    func(t *testing.T, files *Service) { put(t, files, "x__a.txt", "content", ".meta/x.json", `{"princ`) },
		"a name without ID": func(t *testing.T, files *Service) { put(t, files, "x.txt", "content", ".meta/x.json", annsNote) },
		"an unusual ID":     func(t *testing.T, files *Service) { put(t, files, "x y__a.txt", "content", ".meta/x y.json", annsNote) },
		"an interrupted upload": func(t *testing.T, files *Service) {
			put(t, files, "x__a.txt", "content", ".meta/x.json", annsNote, ".catalog-reconcile/x.catalog-reconcile.json", "{}")
		},
		"a deleted file": func(t *testing.T, files *Service) {
			put(t, files, "x__a.txt", "content", ".meta/x.json", annsNote, ".tombstones/deleted/x", "")
		},
		"a link": func(t *testing.T, files *Service) {
			put(t, files, ".meta/x.json", annsNote)
			if err := os.Symlink(outside, filepath.Join(files.root, "x__a.txt")); err != nil {
				t.Fatal(err)
			}
		},
		"a file that is in use": func(t *testing.T, files *Service) {
			put(t, files, "x__a.txt", "content", ".meta/x.json", annsNote)
			inRoot(t, files, func(root *os.Root) error {
				lock, err := AcquireLock(context.Background(), root, "x", "")
				t.Cleanup(func() { _ = lock.Release() })
				return err
			})
		},
	} {
		t.Run(name, func(t *testing.T) {
			files, mem := newService(t)
			prepare(t, files)
			put(t, files, "z__last.txt", "text", ".meta/z.json", annsNote, "bundles/y/cells.zarr/zarr.json", "{}", ".DS_Store", "")
			scan(t, files, ScanCounts{Entered: 1, LeftOut: 1})
			if _, known, err := mem.GetResourceLifecycleStatus(context.Background(), "x"); known || err != nil {
				t.Fatalf("the file was entered (%v)", err)
			}
		})
	}
}

// The database decides what is known, not the folder: a file keeps its owner when its note is gone.
func TestScanLeavesTheFilesOfTheCatalogAlone(t *testing.T) {
	files, mem := newService(t)
	kept, err := files.Ingest(context.Background(), ann("a.txt"), strings.NewReader("content"))
	if err != nil {
		t.Fatal(err)
	}
	deleted, err := files.Ingest(context.Background(), ann("b.txt"), strings.NewReader("other"))
	if err != nil {
		t.Fatal(err)
	}
	deleteFile(t, files, deleted.ResourceID)
	if err := os.RemoveAll(filepath.Join(files.root, metaDir)); err != nil {
		t.Fatal(err)
	}
	scan(t, files, ScanCounts{Known: 2})
	if after, err := mem.GetResourceForOwner(context.Background(), kept.ResourceID, "ann", "lab"); err != nil || !after.UpdatedAt.Equal(kept.UpdatedAt) {
		t.Fatalf("row = %+v, %v, want it unchanged", after, err)
	}
}

func TestScanStopsWhenTheDatabaseFails(t *testing.T) {
	files, mem := newService(t)
	put(t, files, "x__a.txt", "content", ".meta/x.json", annsNote)
	mem.adopt = func(domain.AdoptResourceInput) (domain.AdoptResourceResult, error) {
		return domain.AdoptResourceResult{}, store.ErrConflict // for example a file that was removed for good
	}
	scan(t, files, ScanCounts{LeftOut: 1})
	mem.adopt = func(domain.AdoptResourceInput) (domain.AdoptResourceResult, error) {
		return domain.AdoptResourceResult{}, io.ErrUnexpectedEOF
	}
	if counts, err := files.Scan(context.Background()); !errors.Is(err, io.ErrUnexpectedEOF) || !strings.Contains(err.Error(), "x__a.txt") {
		t.Fatalf("scan = %+v, %v, want the error with the name of the file", counts, err)
	}
	if err := os.RemoveAll(files.root); err != nil {
		t.Fatal(err)
	}
	if _, err := files.Scan(context.Background()); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("a missing folder: %v", err)
	}
}
