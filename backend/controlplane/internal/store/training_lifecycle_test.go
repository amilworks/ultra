package store

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/testdb"
)

type lifecycleContractStore interface {
	CreateTrainingModelVersion(context.Context, domain.CreateTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error)
	GetTrainingModelVersion(context.Context, string) (domain.TrainingModelVersionRecord, error)
	ListTrainingModelVersions(context.Context, string, int, int) ([]domain.TrainingModelVersionRecord, error)
	ListTrainingLineages(context.Context, string, int, int) ([]domain.TrainingLineageRecord, error)
	GetTrainingModelStatus(context.Context, string) (domain.TrainingModelStatusRecord, error)
	PromoteTrainingModelVersion(context.Context, domain.PromoteTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error)
	RollbackTrainingModelVersion(context.Context, domain.RollbackTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error)
	RejectTrainingModelVersion(context.Context, domain.RejectTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error)
	ListTrainingModelVersionEvents(context.Context, string, int) ([]domain.TrainingModelVersionEventRecord, error)
	UpsertTrainingModelStatus(context.Context, domain.TrainingModelStatusRecord) (domain.TrainingModelStatusRecord, error)
	CreateTrainingGoldSetDraft(context.Context, domain.CreateTrainingGoldSetInput) (domain.TrainingGoldSetRecord, error)
	UpdateTrainingGoldSetState(context.Context, domain.UpdateTrainingGoldSetStateInput) (domain.TrainingGoldSetRecord, error)
	InsertTrainingBenchmarkRun(context.Context, domain.InsertTrainingBenchmarkRunInput) (domain.TrainingBenchmarkRunRecord, error)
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
			for _, table := range []string{"model_status", "model_versions", "lineages", "gold_sets", "models"} {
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
	// onTrial adds versions that passed the gate and are in their live trial.
	onTrial := func(t *testing.T, model string, count int) []string {
		t.Helper()
		gold, err := s.CreateTrainingGoldSetDraft(ctx, domain.CreateTrainingGoldSetInput{ModelKey: model})
		for _, status := range []string{"freezing", "frozen"} {
			if err == nil {
				gold, err = s.UpdateTrainingGoldSetState(ctx, domain.UpdateTrainingGoldSetStateInput{GoldSetID: gold.GoldSetID, Status: status, ContentHash: "gold of " + model})
			}
		}
		versions := make([]string, count)
		for i := range versions {
			versions[i] = fmt.Sprintf("%s-trial-%d", model, i)
			if err == nil {
				_, err = s.CreateTrainingModelVersion(ctx, domain.CreateTrainingModelVersionInput{
					VersionID: versions[i], LineageID: model + "-shared", ModelKey: model, Status: "canary", Metrics: domain.JSONMap{"promotion_benchmark_ready": true},
				})
			}
			if err == nil {
				_, err = s.InsertTrainingBenchmarkRun(ctx, domain.InsertTrainingBenchmarkRunInput{
					ModelVersionID: versions[i], GoldSetID: gold.GoldSetID, GoldSetContentHash: gold.ContentHash, GuardrailsPassed: true,
				})
			}
		}
		if err != nil {
			t.Fatal(err)
		}
		return versions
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

	t.Run("promotions and rollbacks at the same time leave one active version", func(t *testing.T) {
		model := newModel(t)
		var changes sync.WaitGroup
		for _, version := range onTrial(t, model, 20) {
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
		for _, version := range onTrial(t, model, 20) {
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
		if _, err := s.UpsertTrainingModelStatus(ctx, synced); !errors.Is(err, ErrConflict) {
			t.Fatalf("status read before the rollback: err = %v, want ErrConflict", err)
		}
		requireActive(t, model, model+"-retired")
		current, err := s.GetTrainingModelStatus(ctx, model)
		if err != nil || current.ReviewedImages != 0 {
			t.Fatalf("a refused write must change nothing: %+v (err %v)", current, err)
		}
		current.ReviewedImages = 64
		if stored, err := s.UpsertTrainingModelStatus(ctx, current); err != nil || stored.ReviewedImages != 64 {
			t.Fatalf("status read after the rollback = %+v (err %v)", stored, err)
		}
		requireActive(t, model, model+"-retired")
	})
}
