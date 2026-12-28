package resources

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// putUpload enters an upload of ann that is over. Each of its files still has its pieces.
func putUpload(t *testing.T, files *Service, mem *catalog, id string, sent ...domain.UpsertUploadSessionFileInput) {
	t.Helper()
	if _, err := mem.CreateUploadSession(t.Context(), domain.CreateUploadSessionInput{SessionID: id, OwnerUserID: "ann", OwnerOrgID: "lab"}); err != nil {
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
	if _, err := mem.UpdateUploadSession(t.Context(), domain.UpdateUploadSessionInput{
		SessionID: id, OwnerUserID: "ann", OwnerOrgID: "lab", Status: "completed",
	}); err != nil {
		t.Fatal(err)
	}
}

func ingest(t *testing.T, files *Service, content string) domain.ResourceRecord {
	t.Helper()
	upload := ann("plan.txt")
	upload.Dedupe = true
	resource, err := files.Ingest(context.Background(), upload, strings.NewReader(content))
	if err != nil {
		t.Fatal(err)
	}
	return resource
}

func completedFile(token string, resource domain.ResourceRecord) domain.UpsertUploadSessionFileInput {
	return domain.UpsertUploadSessionFileInput{
		FileToken: token, Status: "completed", ResourceID: resource.ResourceID, SizeBytes: resource.SizeBytes,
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
	whole, cutOff, missing, deleted := ingest(t, files, "whole"), ingest(t, files, "cut off"), ingest(t, files, "missing"), ingest(t, files, "deleted")
	putUpload(t, files, mem, "upload", completedFile("whole", whole), completedFile("cut-off", cutOff), completedFile("missing", missing),
		completedFile("deleted", deleted), domain.UpsertUploadSessionFileInput{FileToken: "never-completed", Status: "uploading", SizeBytes: 9})
	place := func(resource domain.ResourceRecord) string { return filepath.Join(files.root, resource.StoragePath) }
	deleteFile(t, files, deleted.ResourceID)
	if err := errors.Join(os.Truncate(place(cutOff), 3), os.Remove(place(missing)), os.Remove(place(deleted))); err != nil {
		t.Fatal(err)
	}

	for _, step := range []struct {
		name        string
		do          func()
		wantPieces  []string
		wantRemoved int
	}{
		{"with two damaged files", func() {}, []string{"cut-off", "missing"}, 0},
		{"after one of them came again", func() { ingest(t, files, "cut off") }, []string{"missing"}, 0},
		{"after the other was deleted", func() { deleteFile(t, files, missing.ResourceID) }, []string{}, 1},
	} {
		step.do()
		removed, err := files.SweepUploads(t.Context(), 10)
		if err != nil || removed != step.wantRemoved {
			t.Fatalf("sweep %s removed %d uploads, %v, want %d", step.name, removed, err, step.wantRemoved)
		}
		if left := filesWithPieces(t, files, "upload"); !slices.Equal(left, step.wantPieces) {
			t.Fatalf("pieces after a sweep %s: %v, want %v", step.name, left, step.wantPieces)
		}
	}
}

func TestPiecesOfADamagedFileInAFolderStay(t *testing.T) {
	files, mem := newService(t)
	folder := putFolder(t, files)
	if _, err := files.Adopt(t.Context(), ann("scan.ome.zarr"), folder); err != nil {
		t.Fatal(err)
	}
	member := func(token, path string, size int64) domain.UpsertUploadSessionFileInput {
		return domain.UpsertUploadSessionFileInput{
			FileToken: token, Status: "completed", ResourceID: folder.ID, RelativePath: "scan.ome.zarr/" + path, SizeBytes: size,
		}
	}
	size := info(t, filepath.Join(folder.Path, ".zgroup")).Size()
	// The server has written the manifest anew, so it may have another size than the one that was sent.
	putUpload(t, files, mem, "upload", member("whole", ".zgroup", size), member("cut-off", ".zgroup", size+1),
		member("missing", "0/0", size), member("manifest", TreeManifestPath, 12345))
	if removed, err := files.SweepUploads(t.Context(), 10); removed != 0 || err != nil {
		t.Fatalf("sweep = %d, %v", removed, err)
	}
	if left := filesWithPieces(t, files, "upload"); !slices.Equal(left, []string{"cut-off", "missing"}) {
		t.Fatalf("pieces after the sweep: %v", left)
	}
}

func TestTheSameContentAgainRepairsADamagedFile(t *testing.T) {
	for name, damage := range map[string]func(string) error{
		"whole":   func(string) error { return nil },
		"cut off": func(path string) error { return os.Truncate(path, 3) },
		"missing": os.Remove,
	} {
		files, mem := newService(t)
		resource := ingest(t, files, "content")
		place := filepath.Join(files.root, resource.StoragePath)
		opened, err := os.Open(place) // Linux gives the number of a file that is gone to the next one
		if err != nil {
			t.Fatal(err)
		}
		defer opened.Close()
		before, stored := onDisk(t, files), info(t, place)
		if err := damage(place); err != nil {
			t.Fatal(err)
		}
		if again := ingest(t, files, "content"); again.ResourceID != resource.ResourceID {
			t.Fatalf("%s: the same content became %s, want %s", name, again.ResourceID, resource.ResourceID)
		}
		if content, err := os.ReadFile(place); err != nil || string(content) != "content" {
			t.Fatalf("%s: content = %q, %v", name, content, err)
		}
		if after := onDisk(t, files); !slices.Equal(after, before) {
			t.Fatalf("%s: on disk: %v, want %v", name, after, before)
		}
		if os.SameFile(stored, info(t, place)) != (name == "whole") {
			t.Fatalf("%s: only a damaged file may be replaced", name)
		}
		if events := mem.events(t, resource.ResourceID); events["resource.upload_deduplicated"] == nil {
			t.Fatalf("%s: events = %v", name, events)
		}
	}
}

func info(t *testing.T, path string) os.FileInfo {
	t.Helper()
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	return info
}

func TestUploadIsStored(t *testing.T) {
	files, mem := newService(t)
	whole, cutOff, deleted := ingest(t, files, "whole"), ingest(t, files, "cut off"), ingest(t, files, "deleted")
	folder := putFolder(t, files) // it waits to become a resource
	deleteFile(t, files, deleted.ResourceID)
	if err := os.Truncate(filepath.Join(files.root, cutOff.StoragePath), 3); err != nil {
		t.Fatal(err)
	}
	member := func(path string) domain.UpsertUploadSessionFileInput {
		size := info(t, filepath.Join(folder.Path, ".zgroup")).Size()
		return domain.UpsertUploadSessionFileInput{FileToken: "member", Status: "completed", ResourceID: folder.ID, RelativePath: path, SizeBytes: size}
	}
	for name, test := range map[string]struct {
		files []domain.UpsertUploadSessionFileInput
		want  bool
	}{
		"nothing-known":  {nil, false},
		"all-there":      {[]domain.UpsertUploadSessionFileInput{completedFile("a", whole), member("scan.ome.zarr/.zgroup")}, true},
		"not-completed":  {[]domain.UpsertUploadSessionFileInput{completedFile("a", whole), {FileToken: "b", Status: "uploading"}}, false},
		"cut-off":        {[]domain.UpsertUploadSessionFileInput{completedFile("a", whole), completedFile("b", cutOff)}, false},
		"deleted":        {[]domain.UpsertUploadSessionFileInput{completedFile("a", deleted)}, false},
		"member-missing": {[]domain.UpsertUploadSessionFileInput{member("scan.ome.zarr/0/0")}, false},
		"other-folder":   {[]domain.UpsertUploadSessionFileInput{member("../" + folder.ID + "/scan.ome.zarr/.zgroup")}, false},
	} {
		putUpload(t, files, mem, name, test.files...)
		if stored, err := files.UploadIsStored(t.Context(), name); stored != test.want || err != nil {
			t.Errorf("%s: stored = %v, %v, want %v", name, stored, err, test.want)
		}
	}
}
