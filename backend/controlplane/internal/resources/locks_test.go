package resources

import (
	"bufio"
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

// The Python image worker and this process must agree on every lock file name.
func TestGoLocksContendWithPythonWorker(t *testing.T) {
	t.Parallel()
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 is unavailable")
	}
	_, testFile, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("resolve test source path")
	}
	pythonSource := filepath.Clean(filepath.Join(filepath.Dir(testFile), "..", "..", "..", "deepagents_runtime", "src"))
	const resourceID = "file_cross_language"
	type acquire func(context.Context, *os.Root) (*Lock, error)
	locks := map[string]acquire{
		"publication_lock(target)": func(ctx context.Context, root *os.Root) (*Lock, error) {
			return AcquireLock(ctx, root, resourceID, "")
		},
	}
	for _, kind := range []string{"pyramid", "scene3d", "video"} {
		locks[fmt.Sprintf("work_lock(target, %q)", kind)] = func(ctx context.Context, root *os.Root) (*Lock, error) {
			return AcquireDerivationLock(ctx, root, resourceID, kind, "")
		}
	}
	for pythonLock, acquireInGo := range locks {
		t.Run(pythonLock, func(t *testing.T) {
			t.Parallel()
			root := t.TempDir()
			source := filepath.Join(root, resourceID+"__source.tif")
			if err := os.WriteFile(source, []byte("source"), 0o644); err != nil {
				t.Fatal(err)
			}
			uploadRoot, err := os.OpenRoot(root)
			if err != nil {
				t.Fatal(err)
			}
			defer uploadRoot.Close()
			lock, err := acquireInGo(context.Background(), uploadRoot)
			if err != nil {
				t.Fatal(err)
			}
			lockReleased := false
			defer func() {
				if !lockReleased {
					_ = lock.Release()
				}
			}()

			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			command := exec.CommandContext(ctx, python, "-c", `
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from ultra_deepagents.derivatives.locks import DerivativeTarget, publication_lock, work_lock
target = DerivativeTarget(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
print("ready", flush=True)
with `+pythonLock+`:
    print("acquired", flush=True)
`, pythonSource, root, resourceID, source)
			stdout, err := command.StdoutPipe()
			if err != nil {
				t.Fatal(err)
			}
			var stderr strings.Builder
			command.Stderr = &stderr
			if err := command.Start(); err != nil {
				t.Fatal(err)
			}
			scanner := bufio.NewScanner(stdout)
			if !scanner.Scan() || scanner.Text() != "ready" {
				_ = command.Wait()
				t.Fatalf("python worker did not become ready: line=%q err=%v stderr=%s", scanner.Text(), scanner.Err(), stderr.String())
			}
			acquired := make(chan string, 1)
			go func() {
				scanner.Scan()
				acquired <- scanner.Text()
			}()
			select {
			case line := <-acquired:
				t.Fatalf("python worker did not wait for the lock that Go holds: line=%q", line)
			case <-time.After(150 * time.Millisecond):
			}
			if err := lock.Release(); err != nil {
				t.Fatal(err)
			}
			lockReleased = true
			line := <-acquired
			if err := command.Wait(); err != nil || line != "acquired" {
				t.Fatalf("python worker did not get the lock that Go released: line=%q err=%v stderr=%s", line, err, stderr.String())
			}
		})
	}
}
