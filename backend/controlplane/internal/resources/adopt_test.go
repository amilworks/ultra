package resources

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// catalog is a store whose answers to an adoption a test can change.
type catalog struct {
	*store.MemoryStore
	adopt func(domain.AdoptResourceInput) (domain.AdoptResourceResult, error)
}

func (c *catalog) AdoptResource(ctx context.Context, input domain.AdoptResourceInput) (domain.AdoptResourceResult, error) {
	if ctx.Err() != nil {
		return domain.AdoptResourceResult{}, ctx.Err()
	}
	if c.adopt != nil {
		return c.adopt(input)
	}
	return c.MemoryStore.AdoptResource(ctx, input)
}

func newService(t *testing.T) (*Service, *catalog) {
	t.Helper()
	mem := &catalog{MemoryStore: store.NewMemoryStore()}
	return New(t.TempDir(), mem, nil), mem
}

func (c *catalog) limit(t *testing.T, userID string, files int) {
	t.Helper()
	if _, err := c.CreateUser(context.Background(), domain.CreateUserInput{
		UserID: userID, Email: userID + "@example.org", Metadata: domain.JSONMap{"resource_quota_count": files},
	}); err != nil {
		t.Fatal(err)
	}
}

func (c *catalog) events(t *testing.T, resourceID string) map[string]domain.JSONMap {
	t.Helper()
	records, err := c.ListResourceEvents(context.Background(), resourceID, 10)
	if err != nil {
		t.Fatal(err)
	}
	events := map[string]domain.JSONMap{}
	for _, record := range records {
		events[record.EventType] = record.Metadata
	}
	return events
}

// onDisk lists all files below the upload folder of s.
func onDisk(t *testing.T, s *Service) []string {
	t.Helper()
	files := []string{}
	if err := filepath.WalkDir(s.root, func(path string, entry fs.DirEntry, err error) error {
		if err == nil && !entry.IsDir() {
			name, _ := filepath.Rel(s.root, path)
			files = append(files, name)
		}
		return err
	}); err != nil {
		t.Fatal(err)
	}
	return files
}

func ann(name string) Upload {
	return Upload{
		Owner: Owner{UserID: "ann", OrgID: "lab"}, Name: name, ProjectID: "cells",
		SourceType: "upload", SourceURI: "upload-session://1/2", Event: "resource.uploaded",
	}
}

func deleteFile(t *testing.T, files *Service, id string) {
	t.Helper()
	if _, _, _, err := files.SoftDelete(context.Background(), domain.ResourceLifecycleMutationInput{ResourceID: id, OwnerUserID: "ann", OwnerOrgID: "lab"}); err != nil {
		t.Fatal(err)
	}
}

func TestIngestStoresAFileOnce(t *testing.T) {
	files, mem := newService(t)
	upload := ann("../a plan.txt")
	upload.RunID, upload.EventData = "run_1", domain.JSONMap{"file_token": "2"}
	resource, err := files.Ingest(context.Background(), upload, strings.NewReader("content"))
	if err != nil {
		t.Fatal(err)
	}
	place := resource.ResourceID + "__a_plan.txt"
	want := []string{".meta/" + resource.ResourceID + ".json", place}
	if got := onDisk(t, files); !slices.Equal(got, want) {
		t.Fatalf("on disk: %v, want %v", got, want)
	}
	if data, _ := os.ReadFile(filepath.Join(files.root, place)); string(data) != "content" {
		t.Fatalf("content = %q", data)
	}
	stored, err := mem.GetResourceForOwner(context.Background(), resource.ResourceID, "ann", "lab")
	if err != nil || stored.OriginalName != "a_plan.txt" || stored.SizeBytes != 7 || stored.StoragePath != place ||
		stored.SHA256 != "ed7002b439e9ac845f22357d822bac1444730fbdb6016d3ec9432297b9ec9f73" ||
		stored.OwnerRole != "researcher" || stored.ProjectID != "cells" || stored.Metadata["source_run_id"] != "run_1" {
		t.Fatalf("row = %+v, %v", stored, err)
	}
	event := mem.events(t, resource.ResourceID)["resource.uploaded"]
	if event["file_token"] != "2" || event["size_bytes"] != int64(7) || event["source_uri"] != upload.SourceURI {
		t.Fatalf("event = %v", event)
	}
}

func TestAnUploadThatIsNotEnteredLeavesNothing(t *testing.T) {
	for name, test := range map[string]struct {
		prepare func(*testing.T, *Service, *catalog)
		check   func(error) bool
	}{
		"over the limit": {
			prepare: func(t *testing.T, _ *Service, mem *catalog) { mem.limit(t, "ann", 1) },
			check: func(err error) bool {
				var quota *domain.ResourceQuotaError
				return errors.As(err, &quota)
			},
		},
		"same content": {
			check: func(err error) bool { return err == nil },
		},
		"failure of the database": {
			prepare: func(_ *testing.T, _ *Service, mem *catalog) {
				mem.adopt = func(domain.AdoptResourceInput) (domain.AdoptResourceResult, error) {
					return domain.AdoptResourceResult{}, io.ErrUnexpectedEOF
				}
			},
			check: func(err error) bool { return errors.Is(err, io.ErrUnexpectedEOF) },
		},
	} {
		t.Run(name, func(t *testing.T) {
			files, mem := newService(t)
			first, err := files.Ingest(context.Background(), ann("a.txt"), strings.NewReader("same content"))
			if err != nil {
				t.Fatal(err)
			}
			before := onDisk(t, files)
			if test.prepare != nil {
				test.prepare(t, files, mem)
			}
			upload := ann("b.txt")
			upload.Dedupe = name == "same content"
			resource, err := files.Ingest(context.Background(), upload, strings.NewReader("same content"))
			if !test.check(err) || err == nil && resource.ResourceID != first.ResourceID {
				t.Fatalf("answer = %+v, %v", resource, err)
			}
			if after := onDisk(t, files); !slices.Equal(after, before) {
				t.Fatalf("on disk: %v, want only the first file %v", after, before)
			}
		})
	}
}

// putFolder uploads a folder that is one resource, up to the point where it is adopted.
func putFolder(t *testing.T, files *Service) StagedFile {
	t.Helper()
	folder := StagedFile{ID: domain.NewID("file"), SizeBytes: 9}
	folder.Path = filepath.Join(files.root, "bundles", folder.ID, "scan.ome.zarr")
	manifest := "manifest"
	for name, content := range map[string]string{".zgroup": "{", TreeManifestPath: manifest} {
		path := filepath.Join(folder.Path, name)
		if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	digest := sha256.Sum256([]byte(manifest))
	folder.SHA256 = hex.EncodeToString(digest[:])
	return folder
}

func TestAFolderIsAdoptedWhereItStands(t *testing.T) {
	files, mem := newService(t)
	ctx, folder := context.Background(), putFolder(t, files)
	content := onDisk(t, files)

	mem.limit(t, "ann", 1)
	other, err := files.Ingest(ctx, ann("a.txt"), strings.NewReader("a"))
	if err != nil {
		t.Fatal(err)
	}
	var quota *domain.ResourceQuotaError
	if _, err := files.Adopt(ctx, ann("scan.ome.zarr"), folder); !errors.As(err, &quota) {
		t.Fatalf("error = %v, want the limit", err)
	}
	if _, _, _, err := files.SoftDelete(ctx, domain.ResourceLifecycleMutationInput{ResourceID: other.ResourceID, OwnerUserID: "ann", OwnerOrgID: "lab"}); err != nil {
		t.Fatal(err)
	}
	for _, existing := range []bool{false, true} {
		adopted, err := files.Adopt(ctx, ann("scan.ome.zarr"), folder)
		if err != nil || adopted.Existing != existing || adopted.Resource.ResourceID != folder.ID {
			t.Fatalf("adopted = %+v, %v", adopted, err)
		}
		if resource := adopted.Resource; resource.StorageURI != StorageURI(folder.Path) || resource.SizeBytes != 9 || resource.SHA256 != folder.SHA256 {
			t.Fatalf("row = %+v", resource)
		}
	}
	for _, name := range append(content, ".meta/"+folder.ID+".json") {
		if !slices.Contains(onDisk(t, files), name) {
			t.Fatalf("on disk: %v, want %s", onDisk(t, files), name)
		}
	}
	if _, _, _, err := files.SoftDelete(ctx, domain.ResourceLifecycleMutationInput{ResourceID: folder.ID, OwnerUserID: "ann", OwnerOrgID: "lab"}); err != nil {
		t.Fatal(err)
	}
	if _, err := files.Adopt(ctx, ann("scan.ome.zarr"), folder); !errors.Is(err, ErrDeleted) {
		t.Fatalf("error = %v, want that the folder is deleted", err)
	}
}

func TestRecoverAFolder(t *testing.T) {
	for _, damaged := range []bool{false, true} {
		files, mem := newService(t)
		folder := putFolder(t, files)
		content := onDisk(t, files)
		mem.adopt = func(domain.AdoptResourceInput) (domain.AdoptResourceResult, error) {
			return domain.AdoptResourceResult{}, store.ErrOutcomeUnknown
		}
		if _, err := files.Adopt(context.Background(), ann("scan.ome.zarr"), folder); !errors.Is(err, store.ErrOutcomeUnknown) {
			t.Fatal(err)
		}
		mem.adopt = nil
		if damaged {
			if err := os.WriteFile(filepath.Join(folder.Path, TreeManifestPath), nil, 0o600); err != nil {
				t.Fatal(err)
			}
		}
		if err := files.Recover(context.Background()); err != nil {
			t.Fatal(err)
		}
		want := content
		_, err := mem.GetResourceForOwner(context.Background(), folder.ID, "ann", "lab")
		if damaged {
			if !errors.Is(err, store.ErrNotFound) {
				t.Fatalf("lookup of the damaged folder: %v, want no row", err)
			}
		} else {
			if err != nil {
				t.Fatal(err)
			}
			want = append([]string{".meta/" + folder.ID + ".json"}, content...)
		}
		if got := onDisk(t, files); !slices.Equal(got, want) {
			t.Fatalf("on disk: %v, want %v", got, want)
		}
	}
}

func TestAdoptionGoesOnWhenTheRequestEnds(t *testing.T) {
	files, _ := newService(t)
	ctx, cancel := context.WithCancel(context.Background())
	body := io.MultiReader(strings.NewReader("content"), readerFunc(func([]byte) (int, error) {
		cancel() // the last byte is here when the browser goes away
		return 0, io.EOF
	}))
	if _, err := files.Ingest(ctx, ann("a.txt"), body); err != nil {
		t.Fatal(err)
	}
}

type readerFunc func([]byte) (int, error)

func (read readerFunc) Read(p []byte) (int, error) { return read(p) }

func TestAnAnswerOfTheDatabaseThatGotLost(t *testing.T) {
	files, mem := newService(t)
	calls := 0
	mem.adopt = func(input domain.AdoptResourceInput) (domain.AdoptResourceResult, error) {
		calls++
		result, err := mem.MemoryStore.AdoptResource(context.Background(), input)
		if calls == 1 {
			return domain.AdoptResourceResult{}, store.ErrOutcomeUnknown
		}
		return result, err
	}
	resource, err := files.Ingest(context.Background(), ann("a.txt"), strings.NewReader("content"))
	if err != nil || resource.ResourceID == "" {
		t.Fatalf("answer = %+v, %v, want the file that was entered", resource, err)
	}

	// Now the database stays silent. Nothing may be removed until it can be asked.
	mem.adopt = func(domain.AdoptResourceInput) (domain.AdoptResourceResult, error) {
		return domain.AdoptResourceResult{}, store.ErrOutcomeUnknown
	}
	before := onDisk(t, files)
	upload := ann("b.txt")
	upload.EventData = domain.JSONMap{"file_token": "2"}
	if _, err := files.Ingest(context.Background(), upload, strings.NewReader("more")); !errors.Is(err, store.ErrOutcomeUnknown) {
		t.Fatalf("error = %v, want an unknown outcome", err)
	}
	if err := files.Recover(context.Background()); !errors.Is(err, store.ErrOutcomeUnknown) {
		t.Fatalf("recovery without the database: %v", err)
	}
	mem.adopt = nil
	if err := files.Recover(context.Background()); err != nil {
		t.Fatal(err)
	}
	page, err := mem.ListResources(context.Background(), 10, 0)
	if err != nil || len(page) != 2 {
		t.Fatalf("catalog = %+v, %v, want both files", page, err)
	}
	for _, entered := range page {
		if entered.ResourceID != resource.ResourceID {
			if event := mem.events(t, entered.ResourceID)["resource.uploaded"]; event["file_token"] != "2" {
				t.Fatalf("event = %v, want the one of the upload", event)
			}
			before = append(before, ".meta/"+entered.ResourceID+".json", entered.ResourceID+"__b.txt")
		}
	}
	slices.Sort(before)
	after := onDisk(t, files)
	if slices.Sort(after); !slices.Equal(after, before) {
		t.Fatalf("on disk: %v, want %v", after, before)
	}
}

func TestRecover(t *testing.T) {
	// interrupted leaves an adoption behind as a crash does, right after its recovery file was written.
	interrupted := func(t *testing.T, files *Service) adoption {
		t.Helper()
		staged, err := files.stage("a.txt", func(out io.Writer) error {
			_, err := io.WriteString(out, "content")
			return err
		})
		if err != nil {
			t.Fatal(err)
		}
		upload := ann("a.txt")
		entry := adoption{
			ResourceID: staged.ID, Place: filepath.Base(staged.Path), Owner: Owner{UserID: "ann", OrgID: "lab", Role: "admin"},
			CreatedAt: time.Now().Add(-time.Hour).UTC(), SizeBytes: staged.SizeBytes, SHA256: staged.SHA256, Upload: &upload,
		}
		inRoot(t, files, func(root *os.Root) error { return writeNote(root, entry.note(), entry) })
		return entry
	}
	move := func(t *testing.T, files *Service, entry adoption) {
		inRoot(t, files, func(root *os.Root) error { return files.moveIntoPlace(root, entry) })
	}
	overwrite := func(t *testing.T, files *Service, name, text string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(files.root, name), []byte(text), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	for name, test := range map[string]struct {
		prepare func(*testing.T, *Service, *catalog, adoption) adoption
		event   string // of the file that is entered; empty if none is
		stays   bool   // the recovery file is still needed
		err     error
	}{
		"before the move": {event: "resource.uploaded"},
		"after the move": {
			prepare: func(t *testing.T, files *Service, _ *catalog, entry adoption) adoption {
				move(t, files, entry)
				return entry
			},
			event: "resource.uploaded",
		},
		"half of the content is lost": {
			prepare: func(t *testing.T, files *Service, _ *catalog, entry adoption) adoption {
				overwrite(t, files, entry.staged(), "cont")
				return entry
			},
		},
		"all of the content is lost": {
			prepare: func(t *testing.T, files *Service, _ *catalog, entry adoption) adoption {
				if err := os.Remove(filepath.Join(files.root, entry.staged())); err != nil {
					t.Fatal(err)
				}
				return entry
			},
		},
		"over the limit": {
			prepare: func(t *testing.T, files *Service, mem *catalog, entry adoption) adoption {
				if _, err := files.Ingest(context.Background(), ann("b.txt"), strings.NewReader("other")); err != nil {
					t.Fatal(err)
				}
				mem.limit(t, "ann", 1)
				return entry
			},
		},
		"the database fails": {
			prepare: func(t *testing.T, _ *Service, mem *catalog, entry adoption) adoption {
				mem.adopt = func(domain.AdoptResourceInput) (domain.AdoptResourceResult, error) {
					return domain.AdoptResourceResult{}, io.ErrUnexpectedEOF
				}
				return entry
			},
			stays: true,
			err:   io.ErrUnexpectedEOF,
		},
		"still going on": {
			prepare: func(t *testing.T, files *Service, _ *catalog, entry adoption) adoption {
				inRoot(t, files, func(root *os.Root) error {
					lock, err := AcquireLock(context.Background(), root, entry.ResourceID, "")
					t.Cleanup(func() { _ = lock.Release() })
					return err
				})
				return entry
			},
			stays: true,
		},
		"a file of an older version": {
			prepare: func(t *testing.T, files *Service, _ *catalog, entry adoption) adoption {
				move(t, files, entry)
				overwrite(t, files, entry.note(), `{"resource_id":"`+entry.ResourceID+`","source_relative":"`+entry.Place+
					`","principal":{"user_id":"ann","org_id":"lab","role":"admin"},"created_at":"`+entry.CreatedAt.Format(time.RFC3339Nano)+`"}`)
				return entry
			},
			event: "resource.reconciled",
		},
	} {
		t.Run(name, func(t *testing.T) {
			files, mem := newService(t)
			entry := interrupted(t, files)
			if test.prepare != nil {
				entry = test.prepare(t, files, mem, entry)
			}
			if err := files.Recover(context.Background()); !errors.Is(err, test.err) {
				t.Fatalf("error = %v, want %v", err, test.err)
			}
			if test.stays != slices.Contains(onDisk(t, files), entry.note()) {
				t.Fatalf("recovery file: %v, want it to stay: %v", onDisk(t, files), test.stays)
			}
			resource, lookupErr := mem.GetResourceForOwner(context.Background(), entry.ResourceID, "ann", "lab")
			if test.event == "" {
				if !errors.Is(lookupErr, store.ErrNotFound) {
					t.Fatalf("row = %+v, %v, want none", resource, lookupErr)
				}
				if !test.stays && slices.ContainsFunc(onDisk(t, files), func(name string) bool { return strings.Contains(name, entry.ResourceID) }) {
					t.Fatalf("on disk: %v, want nothing of the upload", onDisk(t, files))
				}
				return
			}
			if lookupErr != nil {
				t.Fatal(lookupErr)
			}
			if resource.OriginalName != "a.txt" || resource.SizeBytes != 7 || resource.SHA256 != entry.SHA256 || resource.OwnerRole != "admin" ||
				resource.ProjectID != "cells" || resource.SourceURI != entry.Upload.SourceURI || !resource.CreatedAt.Equal(entry.CreatedAt) {
				t.Fatalf("row = %+v, want what was uploaded", resource)
			}
			if got := slices.Collect(maps.Keys(mem.events(t, entry.ResourceID))); !slices.Equal(got, []string{test.event}) {
				t.Fatalf("events = %v, want %s", got, test.event)
			}
			if got := onDisk(t, files); !slices.Equal(got, []string{entry.ownerNote(), entry.Place}) {
				t.Fatalf("on disk: %v, want the file and its owner", got)
			}
		})
	}
}

// A crash can come between the answer of the database and the end of the adoption. The file may even be deleted by then.
func TestRecoverLeavesAFileOfTheCatalogAlone(t *testing.T) {
	for _, deleted := range []bool{false, true} {
		files, mem := newService(t)
		resource, err := files.Ingest(context.Background(), ann("a.txt"), strings.NewReader("content"))
		if err != nil {
			t.Fatal(err)
		}
		if deleted {
			if _, _, _, err := files.SoftDelete(context.Background(), domain.ResourceLifecycleMutationInput{
				ResourceID: resource.ResourceID, OwnerUserID: "ann", OwnerOrgID: "lab",
			}); err != nil {
				t.Fatal(err)
			}
		}
		upload := ann("a.txt")
		entry := adoption{ResourceID: resource.ResourceID, Place: resource.StoragePath, Owner: Owner{UserID: "ann", OrgID: "lab"}, Upload: &upload}
		inRoot(t, files, func(root *os.Root) error { return writeNote(root, entry.note(), entry) })
		if err := files.Recover(context.Background()); err != nil {
			t.Fatal(err)
		}
		if got := onDisk(t, files); !slices.Contains(got, entry.Place) || slices.Contains(got, entry.note()) {
			t.Fatalf("on disk: %v, want the file without the recovery file", got)
		}
		if events := mem.events(t, resource.ResourceID); events["resource.uploaded"] == nil || events["resource.deleted"] != nil != deleted {
			t.Fatalf("events = %v", events)
		}
	}
}

func inRoot(t *testing.T, files *Service, do func(*os.Root) error) {
	t.Helper()
	root, err := os.OpenRoot(files.root)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	if err := do(root); err != nil {
		t.Fatal(err)
	}
}

// Files and connections bring their own way to copy, with a small buffer.
type shortcut struct{ io.Reader }

func (shortcut) WriteTo(io.Writer) (int64, error) { return 0, errors.New("the shortcut was used") }

func TestCopyUsesItsOwnBuffer(t *testing.T) {
	var out bytes.Buffer
	if size, err := Copy(&out, shortcut{strings.NewReader("tile")}); err != nil || size != 4 || out.String() != "tile" {
		t.Fatalf("copied %d bytes, %q, %v", size, out.String(), err)
	}
}
