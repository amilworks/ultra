package store

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

type trainingResultStore interface {
	trainingJobStore
	CreateTrainingGoldSetDraft(context.Context, domain.CreateTrainingGoldSetInput) (domain.TrainingGoldSetRecord, error)
	GetTrainingGoldSet(context.Context, string) (domain.TrainingGoldSetRecord, error)
	GetTrainingModelStatus(context.Context, string) (domain.TrainingModelStatusRecord, error)
}

// storeTrainingResult stores a result as the worker of a new job does.
func storeTrainingResult(t *testing.T, s trainingJobStore, modelKey string, result domain.StoreTrainingResultInput) (json.RawMessage, error) {
	t.Helper()
	job, err := s.CreateTrainingJob(context.Background(), domain.CreateTrainingJobInput{ModelKey: modelKey, JobType: "training.sync"})
	if err != nil {
		t.Fatal(err)
	}
	result.JobID, result.LeaseToken = job.JobID, leaseTrainingJob(t, s, job.JobID, "trainer", time.Time{}).LeaseToken
	return s.StoreTrainingResult(context.Background(), result)
}

func goldTile(id string) domain.TrainingGoldItemInput {
	return domain.TrainingGoldItemInput{ItemID: id, Slice: "held_out_test", LabelKind: "boxes"}
}

// startGoldFreeze is what happens when somebody asks to freeze a gold set.
func startGoldFreeze(s trainingJobStore, gold domain.TrainingGoldSetRecord) (domain.TrainingJobRecord, error) {
	return s.CreateTrainingJob(context.Background(), domain.CreateTrainingJobInput{
		ModelKey: gold.ModelKey, JobType: "training.gold_freeze", Params: domain.JSONMap{"gold_set_id": gold.GoldSetID},
	})
}

// goldFreeze is the result of a freeze that went well.
func goldFreeze(goldSetID, contentHash string, items ...domain.TrainingGoldItemInput) domain.StoreTrainingResultInput {
	return domain.StoreTrainingResultInput{GoldFreeze: &domain.TrainingGoldFreezeResult{Items: items, State: domain.UpdateTrainingGoldSetStateInput{
		GoldSetID: goldSetID, Status: "frozen", ContentHash: contentHash, ItemCount: int64(len(items)),
	}}}
}

// freezeGoldSet gives a model a new frozen gold set.
func freezeGoldSet(t *testing.T, s trainingResultStore, modelKey, contentHash string, items ...domain.TrainingGoldItemInput) domain.TrainingGoldSetRecord {
	t.Helper()
	ctx := context.Background()
	gold, err := s.CreateTrainingGoldSetDraft(ctx, domain.CreateTrainingGoldSetInput{ModelKey: modelKey})
	if err == nil {
		_, err = startGoldFreeze(s, gold)
	}
	if err == nil {
		_, err = storeTrainingResult(t, s, modelKey, goldFreeze(gold.GoldSetID, contentHash, items...))
	}
	if err == nil {
		gold, err = s.GetTrainingGoldSet(ctx, gold.GoldSetID)
	}
	if err != nil {
		t.Fatal(err)
	}
	return gold
}
