package store

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/testdb"
)

type lifecycleContractStore interface {
	trainingResultStore
	CreateTrainingModelVersion(context.Context, domain.CreateTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error)
	GetTrainingModelVersion(context.Context, string) (domain.TrainingModelVersionRecord, error)
	ListTrainingModelVersions(context.Context, string, int, int) ([]domain.TrainingModelVersionRecord, error)
	ListTrainingLineages(context.Context, string, int, int) ([]domain.TrainingLineageRecord, error)
	PromoteTrainingModelVersion(context.Context, domain.PromoteTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error)
	RollbackTrainingModelVersion(context.Context, domain.RollbackTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error)
	RejectTrainingModelVersion(context.Context, domain.RejectTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error)
	ListTrainingModelVersionEvents(context.Context, string, int) ([]domain.TrainingModelVersionEventRecord, error)
	ListTrainingModelEvents(context.Context, string, int) ([]domain.TrainingModelEvent, error)
	GetLatestTrainingBenchmarkRun(context.Context, string, string) (domain.TrainingBenchmarkRunRecord, error)
	ListTrainingGoldItems(context.Context, string, int, int) ([]domain.TrainingGoldItemRecord, error)
	InsertTrainingCanaryObservation(context.Context, domain.InsertTrainingCanaryObservationInput) (domain.TrainingCanaryObservationRecord, error)
	CountTrainingTrialRuns(context.Context, string) (int, error)
	ListTrainingJobs(context.Context, string, string, int) ([]domain.TrainingJobRecord, error)
}

func TestMemoryTrainingLifecycleContract(t *testing.T) {
	memory := NewMemoryStore()
	trainingLifecycleContract(t, memory, func(model string) {
		memory.SeedTrainingModel(
			domain.TrainingModelRecord{ModelKey: model},
			domain.TrainingDomainRecord{},
			domain.TrainingLineageRecord{LineageID: model + "-shared", DomainID: TrainingSeedDomainID, ModelKey: model, Scope: "shared", ActiveVersionID: model + "-active"},
			domain.TrainingModelVersionRecord{},
			domain.TrainingModelStatusRecord{ModelKey: model, ActiveModelVersion: model + "-active"},
			domain.TrainingGatePolicyRecord{},
			nil,
		)
	})
}

func TestPostgresTrainingLifecycleContract(t *testing.T) {
	ctx := context.Background()
	pool := testdb.Pool(t)
	if err := ApplyPostgresSchema(ctx, pool); err != nil {
		t.Fatal(err)
	}
	trainingLifecycleContract(t, NewPostgresStore(pool), func(model string) {
		for _, statement := range []string{
			`INSERT INTO control_training_models (model_key, task_type, display_name, dataset_format, metric_schema) VALUES ($1::text, 'detection', $1, '', 'detection.v1')`,
			`INSERT INTO control_training_lineages (lineage_id, domain_id, model_key, active_version_id) VALUES ($1::text || '-shared', 'ecology', $1, $1 || '-active')`,
			`INSERT INTO control_training_model_status (model_key, active_model_version) VALUES ($1::text, $1 || '-active')`,
		} {
			if _, err := pool.Exec(ctx, statement, model); err != nil {
				t.Fatal(err)
			}
		}
		t.Cleanup(func() {
			for _, table := range []string{"jobs", "canary_observations", "model_status", "model_versions", "lineages", "gold_sets", "models"} {
				if _, err := pool.Exec(ctx, `DELETE FROM control_training_`+table+` WHERE model_key = $1`, model); err != nil {
					t.Error(err)
				}
			}
		})
	})
}

// trainingLifecycleContract is what both stores promise about the active
// version. seed registers a model whose active version is "<model>-active".
func trainingLifecycleContract(t *testing.T, s lifecycleContractStore, seed func(model string)) {
	ctx := context.Background()
	newModel := func(t *testing.T) string {
		t.Helper()
		model := domain.NewID("lifecycle_model")
		seed(model)
		for _, status := range []string{"active", "retired", "candidate", "canary", "rejected"} {
			if _, err := s.CreateTrainingModelVersion(ctx, domain.CreateTrainingModelVersionInput{
				VersionID: model + "-" + status, LineageID: model + "-shared", ModelKey: model, Status: status,
			}); err != nil {
				t.Fatal(err)
			}
		}
		return model
	}
	// pass stores a verdict that lets the version replace the baseline. Verdicts
	// from before the baseline was kept have none.
	pass := func(t *testing.T, gold domain.TrainingGoldSetRecord, version, baseline string) {
		t.Helper()
		if _, err := storeTrainingResult(t, s, gold.ModelKey, domain.StoreTrainingResultInput{Benchmark: &domain.TrainingBenchmarkResult{
			Run:            domain.TrainingBenchmarkRunInput{ModelVersionID: version, GoldSetID: gold.GoldSetID, GoldSetContentHash: gold.ContentHash, GuardrailsPassed: true},
			VersionMetrics: domain.JSONMap{"promotion_benchmark_ready": true},
			Guardrails:     domain.JSONMap{"baseline_version_id": baseline},
		}}); err != nil {
			t.Fatal(err)
		}
	}
	// passed adds versions that passed the gate, as candidates or in a live trial.
	passed := func(t *testing.T, model, status, baseline string, count int) []string {
		t.Helper()
		gold := freezeGoldSet(t, s, model, "gold of "+model)
		versions := make([]string, count)
		for i := range versions {
			versions[i] = fmt.Sprintf("%s-passed-%d", model, i)
			if _, err := s.CreateTrainingModelVersion(ctx, domain.CreateTrainingModelVersionInput{VersionID: versions[i], LineageID: model + "-shared", ModelKey: model, Status: status}); err != nil {
				t.Fatal(err)
			}
			pass(t, gold, versions[i], baseline)
		}
		return versions
	}
	setAside := func(t *testing.T, version string) {
		t.Helper()
		if _, err := s.RejectTrainingModelVersion(ctx, domain.RejectTrainingModelVersionInput{VersionID: version, FromStatus: "canary", ActorUserID: "admin"}); err != nil {
			t.Fatal(err)
		}
	}
	// end walks a job to its end, and says when that was.
	end := func(t *testing.T, model, jobType, status string, params domain.JSONMap) *time.Time {
		t.Helper()
		job, err := s.CreateTrainingJob(ctx, domain.CreateTrainingJobInput{ModelKey: model, JobType: jobType, Params: params})
		if err != nil {
			t.Fatal(err)
		}
		lease := leaseTrainingJob(t, s, job.JobID, "trainer", time.Time{})
		ended, err := s.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: job.JobID, LeaseToken: lease.LeaseToken, Status: status})
		if err != nil {
			t.Fatal(err)
		}
		return &ended.CompletedAt
	}
	requireActive := func(t *testing.T, model, versionID string) {
		t.Helper()
		status, err := s.GetTrainingModelStatus(ctx, model)
		if err != nil || status.ActiveModelVersion != versionID {
			t.Fatalf("active version = %q (err %v), want %q", status.ActiveModelVersion, err, versionID)
		}
		if version, err := s.GetTrainingModelVersion(ctx, versionID); err != nil || version.Status != "active" {
			t.Fatalf("version %s = %+v (err %v), want active", versionID, version, err)
		}
	}

	t.Run("a rollback restores only a version that was active before", func(t *testing.T) {
		model := newModel(t)
		active := model + "-active"
		for _, status := range []string{"candidate", "canary", "rejected", "active"} {
			_, err := s.RollbackTrainingModelVersion(ctx, domain.RollbackTrainingModelVersionInput{
				VersionID: active, TargetVersionID: model + "-" + status, ActorUserID: "admin",
			})
			if !errors.Is(err, ErrConflict) {
				t.Fatalf("rollback to a %s version: err = %v, want ErrConflict", status, err)
			}
			requireActive(t, model, active)
		}
		restored, err := s.RollbackTrainingModelVersion(ctx, domain.RollbackTrainingModelVersionInput{
			VersionID: active, TargetVersionID: model + "-retired", ActorUserID: "admin",
		})
		if err != nil || restored.VersionID != model+"-retired" {
			t.Fatalf("rollback to the retired version = %+v (err %v)", restored, err)
		}
		requireActive(t, model, model+"-retired")
	})

	t.Run("a version that failed the checks is refused with what failed", func(t *testing.T) {
		model := newModel(t)
		setAside(t, model+"-canary")
		gold := freezeGoldSet(t, s, model, "gold of "+model)
		if _, err := storeTrainingResult(t, s, model, domain.StoreTrainingResultInput{Benchmark: &domain.TrainingBenchmarkResult{
			Run: domain.TrainingBenchmarkRunInput{ModelVersionID: model + "-candidate", GoldSetID: gold.GoldSetID, GoldSetContentHash: gold.ContentHash, GuardrailsReasons: []string{"finds too few burrows"}},
		}}); err != nil {
			t.Fatal(err)
		}
		_, err := s.PromoteTrainingModelVersion(ctx, domain.PromoteTrainingModelVersionInput{
			VersionID: model + "-candidate", ActorUserID: "admin",
			RequiredMetricKeysCheck: func(domain.JSONMap) error { return errors.New("a number is missing") },
		})
		var refused *domain.TrainingGateFailedError
		want := []string{"the latest benchmark on the current gold hash did not pass the gate", "finds too few burrows"}
		if !errors.As(err, &refused) || !slices.Equal(refused.Reasons, want) {
			t.Fatalf("promotion of a failed version = %+v, want the reasons %q", err, want)
		}
	})

	t.Run("promotions and rollbacks at the same time leave one active version", func(t *testing.T) {
		model := newModel(t)
		var changes sync.WaitGroup
		for _, version := range passed(t, model, "canary", "", 20) {
			changes.Go(func() {
				if _, err := s.PromoteTrainingModelVersion(ctx, domain.PromoteTrainingModelVersionInput{VersionID: version, ActorUserID: "admin"}); err != nil {
					t.Errorf("promote %s: %v", version, err)
				}
			})
			changes.Go(func() {
				// A conflict means that another change was faster.
				for err := ErrConflict; errors.Is(err, ErrConflict); {
					var status domain.TrainingModelStatusRecord
					if status, err = s.GetTrainingModelStatus(ctx, model); err == nil {
						_, err = s.RollbackTrainingModelVersion(ctx, domain.RollbackTrainingModelVersionInput{VersionID: status.ActiveModelVersion, ActorUserID: "admin"})
					}
					if err != nil && !errors.Is(err, ErrConflict) {
						t.Errorf("rollback: %v", err)
					}
				}
			})
		}
		changes.Wait()

		lineages, err := s.ListTrainingLineages(ctx, TrainingSeedDomainID, 1000, 0)
		if err != nil {
			t.Fatal(err)
		}
		var served, active []string
		for _, lineage := range lineages {
			if lineage.ModelKey == model {
				served = append(served, lineage.ActiveVersionID)
			}
		}
		versions, err := s.ListTrainingModelVersions(ctx, model+"-shared", 0, 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, version := range versions {
			if version.Status == "active" {
				active = append(active, version.VersionID)
			}
		}
		if len(served) != 1 || !slices.Equal(active, served) {
			t.Fatalf("active versions = %v, served = %v, want one and the same", active, served)
		}
		requireActive(t, model, served[0])
	})

	t.Run("one version of a model is in a live trial at a time", func(t *testing.T) {
		model := newModel(t)
		candidates := passed(t, model, "candidate", "", 11)
		promote := func(version string) error {
			_, err := s.PromoteTrainingModelVersion(ctx, domain.PromoteTrainingModelVersionInput{VersionID: version, ActorUserID: "admin"})
			return err
		}
		taken := func(err error) bool {
			var gate *domain.TrainingGateFailedError
			return errors.As(err, &gate) && slices.Equal(gate.Reasons, []string{trainingTrialTaken})
		}
		if err := promote(candidates[0]); !taken(err) {
			t.Fatalf("a second trial: err = %v, want it to wait", err)
		}
		setAside(t, model+"-canary")

		var starts sync.WaitGroup
		var started atomic.Pointer[string]
		for _, version := range candidates[1:] {
			starts.Go(func() {
				if err := promote(version); err == nil {
					if other := started.Swap(&version); other != nil {
						t.Errorf("%s and %s are both in a live trial", *other, version)
					}
				} else if !taken(err) {
					t.Errorf("%s: %v", version, err)
				}
			})
		}
		starts.Wait()
		if started.Load() == nil {
			t.Fatal("no trial was started")
		}
		if err := errors.Join(promote(*started.Load()), promote(candidates[0])); err != nil {
			t.Fatalf("the next trial after the end of the last one: %v", err)
		}
	})

	t.Run("a live trial lasts as long as asked", func(t *testing.T) {
		model := newModel(t)
		setAside(t, model+"-canary")
		gold, version := freezeGoldSet(t, s, model, "gold of "+model), model+"-candidate"
		pass(t, gold, version, model+"-active")
		start := domain.Now().Add(-time.Hour).Truncate(time.Microsecond)
		promote := func(after time.Duration) (domain.TrainingModelVersionRecord, error) {
			return s.PromoteTrainingModelVersion(ctx, domain.PromoteTrainingModelVersionInput{
				VersionID: version, ActorUserID: "admin", Now: start.Add(after), MinTrialRuns: 2, MinTrialHours: 24,
			})
		}
		refused := func(after time.Duration, sofar string) {
			t.Helper()
			var gate *domain.TrainingGateFailedError
			if got, err := promote(after); !errors.As(err, &gate) || !slices.Equal(gate.Reasons, []string{"the live trial is not over: " + sofar + " so far"}) {
				t.Fatalf("after %s the version is %q (err %v), want it to wait: %s", after, got.Status, err, sofar)
			}
			requireActive(t, model, model+"-active")
		}
		finished := func(run string, want int) {
			t.Helper()
			_, err := s.InsertTrainingCanaryObservation(ctx, domain.InsertTrainingCanaryObservationInput{ModelKey: model, CanaryVersionID: version, ActiveVersionID: model + "-active", RunID: run})
			runs, countErr := s.CountTrainingTrialRuns(ctx, version)
			if err := errors.Join(err, countErr); err != nil || runs != want {
				t.Fatalf("after %s the trial has %d runs (err %v), want %d", run, runs, err, want)
			}
		}
		if got, err := promote(0); err != nil || got.Status != "canary" {
			t.Fatalf("the start of the trial = %+v (err %v)", got, err)
		}
		refused(24*time.Hour, "0 of 2 runs and 24 of 24 hours")
		finished("run-1", 1)
		finished("run-1", 1)
		refused(24*time.Hour, "1 of 2 runs and 24 of 24 hours")
		finished("run-2", 2)
		// Another measurement does not start the trial again.
		pass(t, gold, version, model+"-active")
		refused(24*time.Hour-time.Second, "2 of 2 runs and 23 of 24 hours")
		if got, err := promote(24 * time.Hour); err != nil || got.Status != "active" {
			t.Fatalf("the end of the trial = %+v (err %v)", got, err)
		}
		requireActive(t, model, version)
	})

	t.Run("a verdict counts against the version that is in use", func(t *testing.T) {
		model := newModel(t)
		gold := freezeGoldSet(t, s, model, "gold of "+model)
		first, second, active := model+"-canary", model+"-candidate", model+"-active"
		pass(t, gold, first, active)
		pass(t, gold, second, active)
		promote := func(version, want string) {
			t.Helper()
			got, err := s.PromoteTrainingModelVersion(ctx, domain.PromoteTrainingModelVersionInput{VersionID: version, ActorUserID: "admin"})
			if err != nil || got.Status != want {
				t.Fatalf("%s is %q (err %v), want %s", version, got.Status, err, want)
			}
		}
		refused := func(baseline, inUse string) {
			t.Helper()
			var gate *domain.TrainingGateFailedError
			want := []string{fmt.Sprintf("%s was compared with %s, and %s is in use now: compare it again", second, baseline, inUse)}
			if _, err := s.PromoteTrainingModelVersion(ctx, domain.PromoteTrainingModelVersionInput{VersionID: second, ActorUserID: "admin"}); !errors.As(err, &gate) || !slices.Equal(gate.Reasons, want) {
				t.Fatalf("err = %v, want %v", err, want)
			}
		}
		promote(first, "active")
		refused(active, first)
		pass(t, gold, second, first)
		promote(second, "canary")
		if _, err := s.RollbackTrainingModelVersion(ctx, domain.RollbackTrainingModelVersionInput{VersionID: first, TargetVersionID: active, ActorUserID: "admin"}); err != nil {
			t.Fatal(err)
		}
		refused(first, active)
		pass(t, gold, second, active)
		promote(second, "active")
	})

	t.Run("a version is replaced by one of those that were compared with it", func(t *testing.T) {
		model := newModel(t)
		var promotions sync.WaitGroup
		var promoted atomic.Int32
		for _, version := range passed(t, model, "canary", model+"-active", 10) {
			promotions.Go(func() {
				if _, err := s.PromoteTrainingModelVersion(ctx, domain.PromoteTrainingModelVersionInput{VersionID: version, ActorUserID: "admin"}); err == nil {
					promoted.Add(1)
				}
			})
		}
		promotions.Wait()
		if count := promoted.Load(); count != 1 {
			t.Fatalf("%d versions were promoted, want one", count)
		}
	})

	t.Run("a version is set aside in the status that was decided on", func(t *testing.T) {
		model := newModel(t)
		reject := func(status, from string) (domain.TrainingModelVersionRecord, error) {
			return s.RejectTrainingModelVersion(ctx, domain.RejectTrainingModelVersionInput{
				VersionID: model + "-" + status, FromStatus: from, ActorUserID: "admin", Reason: "too many false burrows",
			})
		}
		if _, err := reject("unknown", "candidate"); !errors.Is(err, ErrNotFound) {
			t.Fatalf("an unknown version: err = %v, want ErrNotFound", err)
		}
		for status, from := range map[string]string{"active": "active", "retired": "retired", "rejected": "rejected", "canary": "candidate"} {
			before, err := s.GetTrainingModelVersion(ctx, model+"-"+status)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := reject(status, from); !errors.Is(err, ErrConflict) {
				t.Fatalf("a version that is %s, decided on as %s: err = %v, want ErrConflict", status, from, err)
			}
			if after, err := s.GetTrainingModelVersion(ctx, before.VersionID); err != nil || after.Status != status || !after.UpdatedAt.Equal(before.UpdatedAt) {
				t.Fatalf("after a refusal the version is %+v (err %v), want it unchanged", after, err)
			}
		}
		for _, status := range []string{"candidate", "canary"} {
			if version, err := reject(status, status); err != nil || version.VersionID != model+"-"+status || version.Status != "rejected" {
				t.Fatalf("the %s version = %+v (err %v), want it set aside", status, version, err)
			}
			events, err := s.ListTrainingModelVersionEvents(ctx, model+"-"+status, 0)
			if err != nil || len(events) != 1 {
				t.Fatalf("events = %+v (err %v), want one", events, err)
			}
			if got := events[0]; got.EventType != "rejected" || got.FromStatus != status || got.ToStatus != "rejected" || got.ActorUserID != "admin" || got.Reason != "too many false burrows" {
				t.Fatalf("event = %+v", got)
			}
		}
	})

	t.Run("a version is promoted or set aside, never both", func(t *testing.T) {
		model := newModel(t)
		var decisions sync.WaitGroup
		for _, version := range passed(t, model, "canary", "", 20) {
			var done atomic.Int32
			decide := func(step func() error) {
				if err := step(); err == nil {
					if done.Add(1) > 1 {
						t.Errorf("%s was promoted and set aside", version)
					}
				} else if !errors.Is(err, ErrConflict) {
					t.Errorf("%s: %v", version, err)
				}
			}
			decisions.Go(func() {
				decide(func() error {
					_, err := s.PromoteTrainingModelVersion(ctx, domain.PromoteTrainingModelVersionInput{VersionID: version, ActorUserID: "admin"})
					return err
				})
			})
			decisions.Go(func() {
				decide(func() error {
					_, err := s.RejectTrainingModelVersion(ctx, domain.RejectTrainingModelVersionInput{VersionID: version, FromStatus: "canary", ActorUserID: "admin"})
					return err
				})
			})
		}
		decisions.Wait()
		status, err := s.GetTrainingModelStatus(ctx, model)
		if err != nil {
			t.Fatal(err)
		}
		requireActive(t, model, status.ActiveModelVersion)
	})

	t.Run("the newest things that happened to a model are listed", func(t *testing.T) {
		model, other := newModel(t), newModel(t)
		gold := freezeGoldSet(t, s, model, "gold of "+model)
		active, trial, waiting := model+"-active", model+"-canary", model+"-candidate"
		for _, step := range []func() error{
			func() error {
				_, err := storeTrainingResult(t, s, model, domain.StoreTrainingResultInput{Benchmark: &domain.TrainingBenchmarkResult{
					Run: domain.TrainingBenchmarkRunInput{ModelVersionID: waiting, GoldSetID: gold.GoldSetID, GoldSetContentHash: gold.ContentHash, ReportURI: "https://reports.example.org/1"},
				}})
				return err
			},
			func() error { pass(t, gold, trial, active); return nil },
			func() error {
				_, err := s.PromoteTrainingModelVersion(ctx, domain.PromoteTrainingModelVersionInput{VersionID: trial, ActorUserID: "admin"})
				return err
			},
			func() error {
				_, err := s.RollbackTrainingModelVersion(ctx, domain.RollbackTrainingModelVersionInput{VersionID: trial, TargetVersionID: active, ActorUserID: "admin"})
				return err
			},
			func() error {
				_, err := s.RejectTrainingModelVersion(ctx, domain.RejectTrainingModelVersionInput{VersionID: waiting, FromStatus: "candidate", ActorUserID: "admin"})
				return err
			},
			func() error {
				end(t, model, "training.benchmark", "failed", domain.JSONMap{"model_version_id": active})
				return nil
			},
			func() error { end(t, model, "training.sync", "failed", nil); return nil },
		} {
			if err := step(); err != nil {
				t.Fatal(err)
			}
			time.Sleep(time.Millisecond) // the next thing happens later
		}
		end(t, model, "training.sync", "succeeded", nil)
		end(t, model, "training.sync", "failed", domain.JSONMap{"review_pool_digest": "somebody's own reviews"})
		end(t, other, "training.sync", "failed", nil)

		list := func(limit int) []domain.TrainingModelEvent {
			t.Helper()
			events, err := s.ListTrainingModelEvents(ctx, model, limit)
			if err != nil {
				t.Fatal(err)
			}
			for i := range events {
				if time.Since(events[i].At) > time.Minute {
					t.Errorf("event %+v did not happen just now", events[i])
				}
				events[i].At = time.Time{}
			}
			return events
		}
		want := []domain.TrainingModelEvent{
			{Kind: "training.sync.failed"},
			{Kind: "training.benchmark.failed", VersionID: active},
			{Kind: "rejected", VersionID: waiting},
			{Kind: "restored_active", VersionID: active},
			{Kind: "promoted_active", VersionID: trial},
			{Kind: "benchmark_passed", VersionID: trial, GoldSetContentHash: gold.ContentHash},
			{Kind: "benchmark_failed", VersionID: waiting, GoldSetContentHash: gold.ContentHash, ReportURI: "https://reports.example.org/1"},
		}
		if got := list(len(want)); !slices.Equal(got, want) {
			t.Errorf("newest events = %+v, want %+v", got, want)
		}
		added := map[domain.TrainingModelEvent]bool{}
		for _, event := range list(0)[len(want):] {
			added[event] = true
		}
		for _, status := range []string{"active", "retired", "candidate", "canary", "rejected"} {
			if first := (domain.TrainingModelEvent{Kind: "added", VersionID: model + "-" + status}); !added[first] || len(added) != 5 {
				t.Errorf("first events = %+v, want %+v among five", added, first)
			}
		}
	})

	t.Run("a sync never moves the active version", func(t *testing.T) {
		model := newModel(t)
		synced, err := s.GetTrainingModelStatus(ctx, model)
		if err != nil {
			t.Fatal(err)
		}
		synced.ReviewedImages = 64
		if _, err := s.RollbackTrainingModelVersion(ctx, domain.RollbackTrainingModelVersionInput{
			VersionID: model + "-active", ActorUserID: "admin",
		}); err != nil {
			t.Fatal(err)
		}
		if _, err := storeTrainingResult(t, s, model, domain.StoreTrainingResultInput{ModelStatus: &synced}); !errors.Is(err, ErrActiveVersionChanged) || !errors.Is(err, ErrConflict) {
			t.Fatalf("status read before the rollback: err = %v, want ErrActiveVersionChanged, a conflict", err)
		}
		requireActive(t, model, model+"-retired")
		current, err := s.GetTrainingModelStatus(ctx, model)
		if err != nil || current.ReviewedImages != 0 {
			t.Fatalf("a refused write must change nothing: %+v (err %v)", current, err)
		}
		current.ReviewedImages = 64
		if _, err := storeTrainingResult(t, s, model, domain.StoreTrainingResultInput{ModelStatus: &current}); err != nil {
			t.Fatalf("status read after the rollback: %v", err)
		}
		if stored, err := s.GetTrainingModelStatus(ctx, model); err != nil || stored.ReviewedImages != 64 {
			t.Fatalf("status = %+v (err %v), want it stored", stored, err)
		}
		requireActive(t, model, model+"-retired")
	})

	t.Run("the last training with the shared labels counts, when it went well", func(t *testing.T) {
		model, other := newModel(t), newModel(t)
		want := func(want *time.Time) {
			t.Helper()
			status, err := s.GetTrainingModelStatus(ctx, model)
			if err != nil || !reflect.DeepEqual(status.LastRetrainAt, want) {
				t.Fatalf("last training = %v (err %v), want %v", status.LastRetrainAt, err, want)
			}
		}
		end(t, model, "training.assemble", "failed", nil)
		end(t, model, "training.sync", "succeeded", nil)
		end(t, other, "training.assemble", "succeeded", nil)
		want(nil)
		want(end(t, model, "training.assemble", "succeeded", nil))
		last := end(t, model, "training.assemble", "succeeded", nil)
		want(last)
		if _, err := storeTrainingResult(t, s, model, domain.StoreTrainingResultInput{ModelStatus: &domain.TrainingModelStatusRecord{ModelKey: model, ActiveModelVersion: model + "-active"}}); err != nil {
			t.Fatal(err)
		}
		want(last)
	})

	// results is everything that the result of a job can change.
	results := func(t *testing.T, model, goldSetID string) []any {
		t.Helper()
		status, statusErr := s.GetTrainingModelStatus(ctx, model)
		version, versionErr := s.GetTrainingModelVersion(ctx, model+"-active")
		run, runErr := s.GetLatestTrainingBenchmarkRun(ctx, version.VersionID, "")
		gold, goldErr := s.GetTrainingGoldSet(ctx, goldSetID)
		items, itemsErr := s.ListTrainingGoldItems(ctx, goldSetID, 0, 0)
		if errors.Is(runErr, ErrNotFound) {
			runErr = nil
		}
		if err := errors.Join(statusErr, versionErr, runErr, goldErr, itemsErr); err != nil {
			t.Fatal(err)
		}
		return []any{status, version, run, gold, items}
	}

	t.Run("a result is stored once", func(t *testing.T) {
		model := newModel(t)
		gold, err := s.CreateTrainingGoldSetDraft(ctx, domain.CreateTrainingGoldSetInput{ModelKey: model})
		if err == nil {
			_, err = startGoldFreeze(s, gold)
		}
		if err != nil {
			t.Fatal(err)
		}
		// Whoever does the work of a job again finds out something a little different.
		for kind, result := range map[string]func(n int) domain.StoreTrainingResultInput{
			"benchmark": func(n int) domain.StoreTrainingResultInput {
				return domain.StoreTrainingResultInput{Benchmark: &domain.TrainingBenchmarkResult{
					Run:            domain.TrainingBenchmarkRunInput{ModelVersionID: model + "-active", GoldSetID: gold.GoldSetID, GuardrailsReasons: []string{fmt.Sprint("reason ", n)}},
					VersionMetrics: domain.JSONMap{"map50": float64(n)},
				}}
			},
			"gold freeze": func(n int) domain.StoreTrainingResultInput {
				return goldFreeze(gold.GoldSetID, fmt.Sprint(model, n), goldTile(fmt.Sprint(n)))
			},
			"sync": func(n int) domain.StoreTrainingResultInput {
				return domain.StoreTrainingResultInput{ModelStatus: &domain.TrainingModelStatusRecord{ModelKey: model, ActiveModelVersion: model + "-active", ReviewedImages: int64(n)}}
			},
		} {
			t.Run(kind, func(t *testing.T) {
				job, err := s.CreateTrainingJob(ctx, domain.CreateTrainingJobInput{ModelKey: model, JobType: "training.sync"})
				if err != nil {
					t.Fatal(err)
				}
				send := func(token string, n int) string {
					t.Helper()
					input := result(n)
					input.JobID, input.LeaseToken = job.JobID, token
					receipt, err := s.StoreTrainingResult(ctx, input)
					if err != nil {
						t.Errorf("result %d: %v", n, err)
					}
					return string(receipt)
				}
				first := leaseTrainingJob(t, s, job.JobID, "first", job.UpdatedAt)
				receipts := make([]string, 10)
				var sending sync.WaitGroup
				for n := range receipts {
					sending.Go(func() { receipts[n] = send(first.LeaseToken, n) })
				}
				sending.Wait()
				receipt, stored := receipts[0], results(t, model, gold.GoldSetID)
				if slices.ContainsFunc(receipts, func(other string) bool { return other != receipt }) {
					t.Fatalf("one job has several answers: %v", receipts)
				}
				again := func(when, token string) {
					t.Helper()
					if got := send(token, 20); got != receipt {
						t.Errorf("%s the answer is %s, want the first one: %s", when, got, receipt)
					}
					if now := results(t, model, gold.GoldSetID); !reflect.DeepEqual(now, stored) {
						t.Errorf("%s a repeat changed %+v to %+v", when, stored, now)
					}
				}
				recoverTrainingJobAt(t, s, job.JobID, "second", first.LeaseExpiresAt.Add(15*time.Minute))
				second := leaseTrainingJob(t, s, job.JobID, "second", time.Time{})
				again("for the next worker of the job", second.LeaseToken)
				if _, err := s.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: job.JobID, LeaseToken: second.LeaseToken, Status: "succeeded"}); err != nil {
					t.Fatal(err)
				}
				again("after the end of the job", second.LeaseToken)
			})
		}
	})

	t.Run("a gold set is being frozen for as long as its job is open", func(t *testing.T) {
		model := newModel(t)
		gold, err := s.CreateTrainingGoldSetDraft(ctx, domain.CreateTrainingGoldSetInput{ModelKey: model})
		if err != nil {
			t.Fatal(err)
		}
		want := func(when, status string, jobs int) {
			t.Helper()
			set, err := s.GetTrainingGoldSet(ctx, gold.GoldSetID)
			all, listErr := s.ListTrainingJobs(ctx, model, "", 0)
			if err := errors.Join(err, listErr); err != nil || set.Status != status || len(all) != jobs {
				t.Fatalf("%s the set is %q and has %d jobs (err %v), want %q and %d", when, set.Status, len(all), err, status, jobs)
			}
		}
		first, err := startGoldFreeze(s, gold)
		if err != nil {
			t.Fatal(err)
		}
		want("with its job", "freezing", 1)
		if _, err := startGoldFreeze(s, gold); !errors.Is(err, ErrConflict) {
			t.Fatalf("a second freeze: err = %v, want ErrConflict", err)
		}
		want("after a second request", "freezing", 1)
		if _, err := s.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: first.JobID, Status: "failed"}); err != nil {
			t.Fatal(err)
		}
		want("after the job", "failed", 1)
		if _, err := s.CreateTrainingJob(ctx, domain.CreateTrainingJobInput{JobID: first.JobID, ModelKey: model, JobType: first.JobType, Params: first.Params}); !errors.Is(err, ErrConflict) {
			t.Fatalf("a job that exists: err = %v, want ErrConflict", err)
		}
		want("after a job that could not be stored", "failed", 1)
		if _, err := startGoldFreeze(s, domain.TrainingGoldSetRecord{GoldSetID: "unknown", ModelKey: model}); !errors.Is(err, ErrNotFound) {
			t.Fatalf("an unknown set: err = %v, want ErrNotFound", err)
		}
		want("after a request for an unknown set", "failed", 1)
		second, err := startGoldFreeze(s, gold)
		if err != nil {
			t.Fatal(err)
		}
		want("after another try", "freezing", 2)
		lease := leaseTrainingJob(t, s, second.JobID, "trainer", time.Time{})
		if _, err := s.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: second.JobID, LeaseToken: lease.LeaseToken, Status: "succeeded"}); err != nil {
			t.Fatal(err)
		}
		want("after a job without a result", "failed", 2)
	})

	t.Run("a gold set is frozen once and as a whole", func(t *testing.T) {
		model := newModel(t)
		gold, err := s.CreateTrainingGoldSetDraft(ctx, domain.CreateTrainingGoldSetInput{ModelKey: model})
		if err != nil {
			t.Fatal(err)
		}
		refused := func(when string, result domain.StoreTrainingResultInput) {
			t.Helper()
			before := results(t, model, gold.GoldSetID)
			if _, err := storeTrainingResult(t, s, model, result); err == nil {
				t.Errorf("%s was accepted", when)
			}
			if after := results(t, model, gold.GoldSetID); !reflect.DeepEqual(after, before) {
				t.Errorf("%s changed %+v to %+v", when, before, after)
			}
		}
		refused("the result for a draft", goldFreeze(gold.GoldSetID, model, goldTile("a")))
		var starts sync.WaitGroup
		var started atomic.Int32
		for range 10 {
			starts.Go(func() {
				_, err := startGoldFreeze(s, gold)
				if err == nil {
					started.Add(1)
				} else if !errors.Is(err, ErrConflict) {
					t.Error(err)
				}
			})
		}
		starts.Wait()
		if started.Load() != 1 {
			t.Fatalf("the freeze was started %d times", started.Load())
		}
		refused("an item without an id", goldFreeze(gold.GoldSetID, model, goldTile("a"), goldTile(" ")))
		refused("an item that comes twice", goldFreeze(gold.GoldSetID, model, goldTile("a"), goldTile("b"), goldTile("a")))
		if _, err := storeTrainingResult(t, s, model, goldFreeze(gold.GoldSetID, model, goldTile("b"), goldTile("a"))); err != nil {
			t.Fatal(err)
		}
		frozen, err := s.GetTrainingGoldSet(ctx, gold.GoldSetID)
		if err != nil || frozen.Status != "frozen" || frozen.ContentHash != model || frozen.ItemCount != 2 || frozen.FrozenAt == nil {
			t.Fatalf("the gold set is %+v (err %v), want it frozen", frozen, err)
		}
		if items, err := s.ListTrainingGoldItems(ctx, gold.GoldSetID, 0, 0); err != nil || len(items) != 2 || items[0].ItemID != "a" || items[1].ItemID != "b" {
			t.Fatalf("items = %+v (err %v), want a and b", items, err)
		}
		refused("another job for the same set", goldFreeze(gold.GoldSetID, model+"-other", goldTile("c")))
	})
}
