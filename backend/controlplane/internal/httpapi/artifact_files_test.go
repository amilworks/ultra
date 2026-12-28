package httpapi

import (
	"errors"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// writeFiles writes files whose content is their own path.
func writeFiles(t *testing.T, paths ...string) {
	t.Helper()
	for _, path := range paths {
		if err := errors.Join(os.MkdirAll(filepath.Dir(path), 0o755), os.WriteFile(path, []byte(path), 0o644)); err != nil {
			t.Fatal(err)
		}
	}
}

func TestAnArtifactIsAFileInTheFolderOfItsRun(t *testing.T) {
	t.Parallel()
	root, elsewhere := t.TempDir(), t.TempDir()
	run := filepath.Join(root, "run_1")
	odd := filepath.Join(run, "50% of #2?.png")
	writeFiles(t, filepath.Join(run, "plots", "figure.png"), odd, filepath.Join(root, "run_2", "figure.png"), filepath.Join(elsewhere, "figure.png"))
	for link, target := range map[string]string{
		"same run":  "plots/figure.png",
		"next run":  "../run_2/figure.png",
		"elsewhere": filepath.Join(elsewhere, "figure.png"),
		"folder":    elsewhere,
		"nothing":   "plots/none.png",
	} {
		if err := os.Symlink(target, filepath.Join(run, link)); err != nil {
			t.Fatal(err)
		}
	}
	if err := syscall.Mkfifo(filepath.Join(run, "pipe"), 0o600); err != nil {
		t.Fatal(err)
	}

	for name, c := range map[string]struct {
		artifact domain.ArtifactRecord
		content  string // of the file that is opened
		err      error
	}{
		"a path in the run":           {domain.ArtifactRecord{Path: "plots/figure.png"}, filepath.Join(run, "plots", "figure.png"), nil},
		"an address":                  {domain.ArtifactRecord{StorageURI: "file://" + run + "/50%25%20of%20%232%3F.png"}, odd, nil},
		"an address without escapes":  {domain.ArtifactRecord{StorageURI: "file://" + odd, SourcePath: odd}, odd, nil},
		"an address of a moved file":  {domain.ArtifactRecord{StorageURI: "file://" + root + "/old/figure.png", Path: "plots/figure.png"}, filepath.Join(run, "plots", "figure.png"), nil},
		"a path of the sandbox":       {domain.ArtifactRecord{SourcePath: "/outputs/plots/figure.png", Path: "plots/figure.png"}, filepath.Join(run, "plots", "figure.png"), nil},
		"a link to a file of the run": {domain.ArtifactRecord{Path: "same run"}, filepath.Join(run, "plots", "figure.png"), nil},
		"a link to another run":       {domain.ArtifactRecord{Path: "next run"}, "", errUnsafeArtifactPath},
		"a link to another place":     {domain.ArtifactRecord{Path: "elsewhere"}, "", errUnsafeArtifactPath},
		"a file in a linked folder":   {domain.ArtifactRecord{SourcePath: filepath.Join(run, "folder", "figure.png")}, "", errUnsafeArtifactPath},
		"a link to nothing":           {domain.ArtifactRecord{Path: "nothing"}, "", errArtifactFileGone},
		"a missing file":              {domain.ArtifactRecord{Path: "none.png"}, "", errArtifactFileGone},
		"a missing run":               {domain.ArtifactRecord{SourcePath: filepath.Join(root, "run_3", "figure.png")}, "", errArtifactFileGone},
		"a folder":                    {domain.ArtifactRecord{Path: "plots"}, "", errArtifactFileGone},
		"a pipe":                      {domain.ArtifactRecord{Path: "pipe"}, "", errArtifactFileGone},
		"a path out of the run":       {domain.ArtifactRecord{Path: "../run_2/figure.png"}, "", errUnsafeArtifactPath},
		"a path out of the root":      {domain.ArtifactRecord{SourcePath: filepath.Join(elsewhere, "figure.png")}, "", errUnsafeArtifactPath},
		"no path":                     {domain.ArtifactRecord{}, "", errNoArtifactFile},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			c.artifact.RunID = "run_1"
			file, info, err := openArtifactFile(root, c.artifact)
			if err != nil || c.err != nil {
				if !errors.Is(err, c.err) || strings.Contains(err.Error(), root) {
					t.Fatalf("error = %v, want %v", err, c.err)
				}
				return
			}
			defer file.Close()
			content, err := io.ReadAll(file)
			if err != nil || string(content) != c.content || info.Size() != int64(len(content)) {
				t.Fatalf("content = %q (%v), want %q", content, err, c.content)
			}
		})
	}
}

func TestDeletingAChatRemovesTheFilesOfItsRuns(t *testing.T) {
	t.Parallel()
	root, elsewhere := t.TempDir(), t.TempDir()
	db := store.NewMemoryStore()
	runs := runcontrol.NewService(db, eventbus.NewMemoryBus())
	router := NewRouter(ServerDeps{Runs: runs, Store: db, ArtifactRoot: root})
	newRun := func() domain.RunRecord {
		thread, err := runs.CreateThread(t.Context(), runcontrol.CreateThreadRequest{UserID: "ada"})
		if err != nil {
			t.Fatal(err)
		}
		run, err := runs.CreateRun(t.Context(), runcontrol.CreateRunRequest{ThreadID: thread.ThreadID, UserID: "ada", Goal: "plot"})
		if err != nil {
			t.Fatal(err)
		}
		return run
	}
	deleted, kept := newRun(), newRun()
	figure, other := filepath.Join(root, deleted.RunID, "figure.png"), filepath.Join(root, "older", deleted.RunID, "figure.png")
	for _, path := range []string{figure, other} {
		if _, err := db.CreateArtifact(t.Context(), domain.CreateArtifactInput{
			RunID: deleted.RunID, ThreadID: deleted.ThreadID, Path: "figure.png", StorageURI: "file://" + path,
		}); err != nil {
			t.Fatal(err)
		}
	}
	gone := []string{
		figure, other,
		filepath.Join(root, deleted.RunID, "notes", "draft.txt"), // never became an artifact
		filepath.Join(root, ".captions", deleted.RunID, "figure.txt"),
	}
	stays := []string{
		filepath.Join(root, kept.RunID, "figure.png"), filepath.Join(root, "older", "notes.txt"),
		filepath.Join(root, ".captions", kept.RunID, "figure.txt"), filepath.Join(elsewhere, "figure.png"),
	}
	writeFiles(t, append(gone, stays...)...)
	if err := os.Symlink(elsewhere, filepath.Join(root, deleted.RunID, "elsewhere")); err != nil {
		t.Fatal(err)
	}

	if answer := asAda(router, http.MethodDelete, "/v2/threads/"+deleted.ThreadID, ""); answer.Code != http.StatusNoContent {
		t.Fatalf("answer = %d %s", answer.Code, answer.Body.String())
	}
	for _, path := range append(gone, filepath.Join(root, deleted.RunID)) {
		if _, err := os.Lstat(path); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("%s is still there (%v)", path, err)
		}
	}
	for _, path := range stays {
		if _, err := os.Lstat(path); err != nil {
			t.Error(err)
		}
	}
}
