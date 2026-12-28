package resources

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func newService(t *testing.T) (*Service, *store.MemoryStore) {
	t.Helper()
	mem := store.NewMemoryStore()
	return New(t.TempDir(), mem), mem
}

// putFile puts a file of ann into the catalog and into its place on disk.
func putFile(t *testing.T, files *Service, mem *store.MemoryStore, id string, content string) domain.ResourceRecord {
	t.Helper()
	name := id + "__plan.txt"
	resource, err := mem.UpsertResource(t.Context(), domain.UpsertResourceInput{
		ResourceID: id, OriginalName: "plan.txt", OwnerUserID: "ann", OwnerOrgID: "lab", Status: domain.ResourceStatusActive,
		SizeBytes: int64(len(content)), StoragePath: name,
	})
	if err = errors.Join(err, os.WriteFile(filepath.Join(files.root, name), []byte(content), 0o600)); err != nil {
		t.Fatal(err)
	}
	return resource
}

func deleteFile(t *testing.T, mem *store.MemoryStore, id string) {
	t.Helper()
	if _, err := mem.SoftDeleteResourceForUser(t.Context(), id, "ann", "lab", domain.Now()); err != nil {
		t.Fatal(err)
	}
}

// putFolder puts a folder that is one image on disk. It holds only the file .zgroup, with 17 bytes.
func putFolder(t *testing.T, files *Service, id string) {
	t.Helper()
	folder := filepath.Join(files.root, BundlesDir, id, "scan.ome.zarr")
	manifest := filepath.Join(folder, TreeManifestPath)
	if err := errors.Join(
		os.MkdirAll(filepath.Dir(manifest), 0o755),
		os.WriteFile(manifest, []byte(`{}`), 0o600),
		os.WriteFile(filepath.Join(folder, ".zgroup"), []byte(`{"zarr_format":2}`), 0o600),
	); err != nil {
		t.Fatal(err)
	}
}

// putUpload enters an upload of ann that is over. Each of its files still has its pieces.
func putUpload(t *testing.T, files *Service, mem *store.MemoryStore, id string, sent ...domain.UpsertUploadSessionFileInput) {
	t.Helper()
	if _, err := mem.CreateUploadSession(t.Context(), domain.CreateUploadSessionInput{
		SessionID: id, OwnerUserID: "ann", OwnerOrgID: "lab", Status: "completed",
	}); err != nil {
		t.Fatal(err)
	}
	for _, file := range sent {
		file.SessionID, file.OriginalName = id, file.FileToken
		piece := files.PiecePath(id, file.FileToken, 0)
		_, err := mem.UpsertUploadSessionFile(t.Context(), file)
		if err = errors.Join(err, os.MkdirAll(filepath.Dir(piece), 0o755), os.WriteFile(piece, nil, 0o600)); err != nil {
			t.Fatal(err)
		}
	}
}

func completedFile(token string, resource domain.ResourceRecord) domain.UpsertUploadSessionFileInput {
	return domain.UpsertUploadSessionFileInput{
		FileToken: token, Status: "completed", ResourceID: resource.ResourceID, SizeBytes: resource.SizeBytes,
	}
}

func member(token string, folderID string, path string, size int64) domain.UpsertUploadSessionFileInput {
	return domain.UpsertUploadSessionFileInput{
		FileToken: token, Status: "completed", ResourceID: folderID, RelativePath: "scan.ome.zarr/" + path, SizeBytes: size,
	}
}

// filesWithPieces lists the files of an upload that still have pieces.
func filesWithPieces(t *testing.T, files *Service, id string) []string {
	t.Helper()
	folders, err := filepath.Glob(filepath.Join(files.uploadPieces(id), "*"))
	if err != nil {
		t.Fatal(err)
	}
	names := []string{}
	for _, folder := range folders {
		names = append(names, filepath.Base(folder))
	}
	return names
}

func TestPiecesOfADamagedFileStay(t *testing.T) {
	files, mem := newService(t)
	whole, cutOff := putFile(t, files, mem, "file_whole", "whole"), putFile(t, files, mem, "file_cut", "cut off")
	missing, deleted := putFile(t, files, mem, "file_missing", "missing"), putFile(t, files, mem, "file_deleted", "deleted")
	putUpload(t, files, mem, "upload", completedFile("whole", whole), completedFile("cut-off", cutOff), completedFile("missing", missing),
		completedFile("deleted", deleted), domain.UpsertUploadSessionFileInput{FileToken: "never-completed", Status: "uploading", SizeBytes: 9})
	place := func(resource domain.ResourceRecord) string { return filepath.Join(files.root, resource.StoragePath) }
	deleteFile(t, mem, deleted.ResourceID)
	if err := errors.Join(os.Truncate(place(cutOff), 3), os.Remove(place(missing)), os.Remove(place(deleted))); err != nil {
		t.Fatal(err)
	}

	for _, step := range []struct {
		name        string
		do          func() error
		wantPieces  []string
		wantRemoved int
	}{
		{"with two damaged files", func() error { return nil }, []string{"cut-off", "missing"}, 0},
		{"after one of them is whole again", func() error { return os.WriteFile(place(cutOff), []byte("cut off"), 0o600) }, []string{"missing"}, 0},
		{"after the other was deleted", func() error { deleteFile(t, mem, missing.ResourceID); return nil }, []string{}, 1},
	} {
		if err := step.do(); err != nil {
			t.Fatal(err)
		}
		if removed, err := files.SweepUploads(t.Context(), 10); removed != step.wantRemoved || err != nil {
			t.Fatalf("sweep %s removed %d uploads, %v, want %d", step.name, removed, err, step.wantRemoved)
		}
		if left := filesWithPieces(t, files, "upload"); !slices.Equal(left, step.wantPieces) {
			t.Fatalf("pieces after a sweep %s: %v, want %v", step.name, left, step.wantPieces)
		}
	}
}

func TestPiecesOfADamagedFileInAFolderStay(t *testing.T) {
	files, mem := newService(t)
	putFolder(t, files, "file_folder")
	if _, err := mem.UpsertResource(t.Context(), domain.UpsertResourceInput{
		ResourceID: "file_folder", OriginalName: "scan.ome.zarr", OwnerUserID: "ann", OwnerOrgID: "lab", Status: domain.ResourceStatusActive,
		StorageURI: "file://" + filepath.Join(files.root, BundlesDir, "file_folder", "scan.ome.zarr"), StoragePath: "scan.ome.zarr",
	}); err != nil {
		t.Fatal(err)
	}
	// The server has written the manifest anew, so it may have another size than the one that was sent.
	putUpload(t, files, mem, "upload", member("whole", "file_folder", ".zgroup", 17), member("cut-off", "file_folder", ".zgroup", 18),
		member("missing", "file_folder", "0/0", 17), member("manifest", "file_folder", TreeManifestPath, 12345))
	if removed, err := files.SweepUploads(t.Context(), 10); removed != 0 || err != nil {
		t.Fatalf("sweep = %d, %v", removed, err)
	}
	if left := filesWithPieces(t, files, "upload"); !slices.Equal(left, []string{"cut-off", "missing"}) {
		t.Fatalf("pieces after the sweep: %v", left)
	}
}

func TestUploadIsStored(t *testing.T) {
	files, mem := newService(t)
	whole, cutOff, deleted := putFile(t, files, mem, "file_whole", "whole"), putFile(t, files, mem, "file_cut", "cut off"), putFile(t, files, mem, "file_deleted", "deleted")
	putFolder(t, files, "file_folder") // it waits to become a resource
	deleteFile(t, mem, deleted.ResourceID)
	if err := os.Truncate(filepath.Join(files.root, cutOff.StoragePath), 3); err != nil {
		t.Fatal(err)
	}
	outside := member("member", "file_folder", "", 17)
	outside.RelativePath = "../file_folder/scan.ome.zarr/.zgroup"
	for name, test := range map[string]struct {
		files []domain.UpsertUploadSessionFileInput
		want  bool
	}{
		"nothing-known":  {nil, false},
		"all-there":      {[]domain.UpsertUploadSessionFileInput{completedFile("a", whole), member("member", "file_folder", ".zgroup", 17)}, true},
		"not-completed":  {[]domain.UpsertUploadSessionFileInput{completedFile("a", whole), {FileToken: "b", Status: "uploading"}}, false},
		"cut-off":        {[]domain.UpsertUploadSessionFileInput{completedFile("a", whole), completedFile("b", cutOff)}, false},
		"deleted":        {[]domain.UpsertUploadSessionFileInput{completedFile("a", deleted)}, false},
		"member-missing": {[]domain.UpsertUploadSessionFileInput{member("member", "file_folder", "0/0", 17)}, false},
		"other-folder":   {[]domain.UpsertUploadSessionFileInput{outside}, false},
	} {
		putUpload(t, files, mem, name, test.files...)
		if stored, err := files.UploadIsStored(t.Context(), name); stored != test.want || err != nil {
			t.Errorf("%s: stored = %v, %v, want %v", name, stored, err, test.want)
		}
	}
}
