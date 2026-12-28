package app

import (
	"encoding/json"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/config"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
)

type runContract struct {
	RunStatuses map[string]struct {
		Finished bool `json:"finished"`
	} `json:"run_statuses"`
	RunEvents map[string]struct {
		SignOfLife bool   `json:"sign_of_life"`
		EndsRunAs  string `json:"ends_run_as"`
	} `json:"run_events"`
	Queue            map[string]any      `json:"queue"`
	ControlPlanePort int                 `json:"control_plane_port"`
	JobFields        map[string][]string `json:"job_fields"`
	WorkerHeaders    []string            `json:"worker_headers"`
}

// The names that this side uses must be those of the common list, which the agent runtime and the frontend follow too.
func TestRunContract(t *testing.T) {
	raw, err := os.ReadFile("../../../shared/run_contract.json")
	if err != nil {
		t.Fatal(err)
	}
	var contract runContract
	if err := json.Unmarshal(raw, &contract); err != nil {
		t.Fatal(err)
	}

	t.Run("run statuses", func(t *testing.T) {
		sameNames(t, stringConstants(t, "../domain/*.go", "RunStatus"), slices.Collect(maps.Keys(contract.RunStatuses)))
		for status, want := range contract.RunStatuses {
			if got := domain.RunStatus(status).Finished(); got != want.Finished {
				t.Errorf("%s: finished = %v, the list says %v", status, got, want.Finished)
			}
		}
	})

	t.Run("run events", func(t *testing.T) {
		sameNames(t, stringConstants(t, "../domain/run_contract.go", "Event"), slices.Collect(maps.Keys(contract.RunEvents)))
		for kind, want := range contract.RunEvents {
			if status, _ := domain.StatusAfter(kind); string(status) != want.EndsRunAs {
				t.Errorf("%s ends a run as %q, the list says %q", kind, status, want.EndsRunAs)
			}
			if got := domain.IsSignOfLife(kind); got != want.SignOfLife {
				t.Errorf("%s: sign of life = %v, the list says %v", kind, got, want.SignOfLife)
			}
		}
	})

	for _, setting := range os.Environ() {
		if name, _, _ := strings.Cut(setting, "="); strings.HasPrefix(name, "ULTRA_") {
			t.Setenv(name, "") // the default
		}
	}
	cfg := config.Load()

	t.Run("control plane port", func(t *testing.T) {
		if want := fmt.Sprintf("127.0.0.1:%d", contract.ControlPlanePort); cfg.HTTPAddr != want {
			t.Errorf("the control plane listens on %s, want %s", cfg.HTTPAddr, want)
		}
	})

	t.Run("queue", func(t *testing.T) {
		got := map[string]any{
			"stream":               cfg.NATSStream,
			"run_jobs":             cfg.NATSJobsSubject,
			"run_worker":           cfg.NATSWorkerDurable,
			"run_events":           cfg.NATSEventsSubject,
			"run_event_partitions": float64(cfg.NATSEventPartitions),
			"run_cancel":           cfg.NATSCancelSubject,
			"image_jobs":           cfg.NATSImageJobsSubject,
			"image_worker":         cfg.NATSImageWorkerDurable,
			"training_jobs":        cfg.NATSTrainingJobsSubject,
			"training_worker":      cfg.NATSTrainingWorkerDurable,
		}
		if !reflect.DeepEqual(got, contract.Queue) {
			t.Errorf("defaults = %v, the list says %v", got, contract.Queue)
		}

		shownToAdmins := map[any]any{}
		for _, target := range natsBusConfig(cfg).ConsumerTargets {
			shownToAdmins[target.Name] = target.Subject
		}
		for name, worker := range contract.Queue {
			if kind, isWorker := strings.CutSuffix(name, "_worker"); isWorker && shownToAdmins[worker] != contract.Queue[kind+"_jobs"] {
				t.Errorf("the admin's list of queues has %v, want also %s", shownToAdmins, worker)
			}
		}
	})

	t.Run("job fields", func(t *testing.T) {
		for name, job := range map[string]any{
			"run": eventbus.Job{}, "image": eventbus.ImageJob{}, "training": eventbus.TrainingJob{},
		} {
			var fields []string
			for _, field := range reflect.VisibleFields(reflect.TypeOf(job)) {
				tag, _, _ := strings.Cut(field.Tag.Get("json"), ",")
				fields = append(fields, tag)
			}
			sameNames(t, fields, contract.JobFields[name])
		}
	})

	t.Run("worker headers", func(t *testing.T) {
		// X-Ultra-Cache is in an answer and tells how an image was made.
		sameNames(t, headersInCode(t), append(contract.WorkerHeaders, "X-Ultra-Cache"))
	})
}

func sameNames(t *testing.T, got, want []string) {
	t.Helper()
	got, want = slices.Sorted(slices.Values(got)), slices.Sorted(slices.Values(want))
	if !slices.Equal(got, want) {
		t.Errorf("the code has %q, the list %q", got, want)
	}
}

// stringConstants returns the values of the string constants in the files whose names start with prefix.
func stringConstants(t *testing.T, files, prefix string) []string {
	t.Helper()
	paths, err := filepath.Glob(files)
	if err != nil {
		t.Fatal(err)
	}
	var values []string
	for _, path := range paths {
		parsed, err := parser.ParseFile(token.NewFileSet(), path, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		ast.Inspect(parsed, func(node ast.Node) bool {
			spec, ok := node.(*ast.ValueSpec)
			if !ok || !strings.HasPrefix(spec.Names[0].Name, prefix) || len(spec.Values) == 0 {
				return true
			}
			if literal, ok := spec.Values[0].(*ast.BasicLit); ok && literal.Kind == token.STRING {
				value, err := strconv.Unquote(literal.Value)
				if err != nil {
					t.Fatal(err)
				}
				values = append(values, value)
			}
			return true
		})
	}
	return values
}

func headersInCode(t *testing.T) []string {
	t.Helper()
	header := regexp.MustCompile(`X-Ultra-[A-Za-z-]+`)
	found := map[string]bool{}
	err := filepath.WalkDir("..", func(path string, entry fs.DirEntry, err error) error {
		if err != nil || !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
			return err
		}
		source, err := os.ReadFile(path)
		for _, name := range header.FindAllString(string(source), -1) {
			found[name] = true
		}
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	return slices.Collect(maps.Keys(found))
}
