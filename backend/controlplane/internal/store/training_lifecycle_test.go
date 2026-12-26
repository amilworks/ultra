package store

import (
	"context"
	"errors"
	"os"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/jackc/pgx/v5/pgxpool"
)

type lifecycleContractStore interface {
	CreateTrainingModelVersion(context.Context, domain.CreateTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error)
	GetTrainingModelVersion(context.Context, string) (domain.TrainingModelVersionRecord, error)
	GetTrainingModelStatus(context.Context, string) (domain.TrainingModelStatusRecord, error)
	RollbackTrainingModelVersion(context.Context, domain.RollbackTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error)
	UpsertTrainingModelStatus(context.Context, domain.TrainingModelStatusRecord) (domain.TrainingModelStatusRecord, error)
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
	dsn := os.Getenv("ULTRA_CONTROL_TEST_DATABASE_URL")
	if dsn == "" {
		t.Skip("ULTRA_CONTROL_TEST_DATABASE_URL not set")
	}
	ctx := context.Background()
	pool, err := pgxpool.New(ctx, dsn)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(pool.Close)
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
			for _, table := range []string{"model_status", "model_versions", "lineages", "models"} {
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
