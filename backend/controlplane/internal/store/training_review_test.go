package store

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/jackc/pgx/v5/pgxpool"
)

type reviewContractStore interface {
	CreateTrainingJob(context.Context, domain.CreateTrainingJobInput) (domain.TrainingJobRecord, error)
	AcquireTrainingJobLease(context.Context, domain.AcquireTrainingJobLeaseInput) (domain.TrainingJobLeaseRecord, domain.TrainingJobRecord, error)
	UpdateTrainingJobStatus(context.Context, domain.UpdateTrainingJobStatusInput) (domain.TrainingJobRecord, error)
	UpdateTrainingGoldSetState(context.Context, domain.UpdateTrainingGoldSetStateInput) (domain.TrainingGoldSetRecord, error)
	GetTrainingModelVersion(context.Context, string) (domain.TrainingModelVersionRecord, error)
	ReviewActivity(context.Context, string, string) (domain.ReviewActivity, error)
	CreateTrainingReviewFrame(context.Context, domain.TrainingReviewFrame) (domain.TrainingReviewFrame, error)
	GetTrainingReviewFrame(context.Context, string, string, string) (domain.TrainingReviewFrame, error)
	ListTrainingReviewFrames(context.Context, string, string, int, int) ([]domain.TrainingReviewFrame, error)
	UpdateTrainingReviewFrame(context.Context, domain.UpdateTrainingReviewInput) (domain.TrainingReviewReceipt, error)
	UpsertResource(context.Context, domain.UpsertResourceInput) (domain.ResourceRecord, error)
	SoftDeleteResourceForUser(context.Context, string, string, string, time.Time) (domain.ResourceRecord, error)
	CreateTrainingGoldSetDraft(context.Context, domain.CreateTrainingGoldSetInput) (domain.TrainingGoldSetRecord, error)
	InsertTrainingGoldItems(context.Context, string, []domain.TrainingGoldItemInput) (int, error)
}

func TestMemoryTrainingReviewContract(t *testing.T) { trainingReviewContract(t, NewMemoryStore()) }
func TestPostgresTrainingReviewContract(t *testing.T) {
	dsn := os.Getenv("ULTRA_CONTROL_TEST_DATABASE_URL")
	if dsn == "" {
		t.Skip("ULTRA_CONTROL_TEST_DATABASE_URL not set")
	}
	pool, err := pgxpool.New(context.Background(), dsn)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(pool.Close)
	if err = ApplyPostgresSchema(context.Background(), pool); err != nil {
		t.Fatal(err)
	}
	trainingReviewContract(t, NewPostgresStore(pool))
	t.Run("candidate lock order", func(t *testing.T) { reviewCandidateLockOrderContract(t, pool) })
}

// A review candidate receipt must not wait on a version row that a promotion
// has already locked: promotion then updates control_training_model_status,
// which the receipt holds FOR SHARE, and the two would deadlock (40P01).
func reviewCandidateLockOrderContract(t *testing.T, pool *pgxpool.Pool) {
	ctx := context.Background()
	model := TrainingSeedModelKey
	receipt, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer receipt.Rollback(ctx) //nolint:errcheck
	var active string
	if err = receipt.QueryRow(ctx, `SELECT COALESCE(active_model_version,'') FROM control_training_model_status WHERE model_key=$1 FOR SHARE`, model).Scan(&active); err != nil {
		t.Fatal(err)
	}
	promotion, err := pool.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer promotion.Rollback(ctx) //nolint:errcheck
	// PromoteTrainingModelVersion's first write: retire the active version.
	if _, err = promotion.Exec(ctx, `UPDATE control_training_model_versions SET status='retired', updated_at=now() WHERE version_id=$1`, active); err != nil {
		t.Fatal(err)
	}
	wait, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	var lineage, hash string
	if err = receipt.QueryRow(wait, reviewCandidateLineageSQL, active, model).Scan(&lineage, &hash); err != nil {
		t.Fatalf("candidate lineage read blocked behind a promotion's version lock: %v", err)
	}
	if lineage == "" || hash == "" {
		t.Fatalf("candidate lineage %q gold %q", lineage, hash)
	}
}

func trainingReviewContract(t *testing.T, s reviewContractStore) {
	ctx := context.Background()
	owner := domain.NewID("review_owner")
	t.Run("scoring", func(t *testing.T) { reviewScoreContract(t, s) })
	t.Run("lease fence", func(t *testing.T) { reviewLeaseContract(t, s) })
	t.Run("receipt retention", func(t *testing.T) { reviewReceiptRetentionContract(t, s) })
	resource := domain.NewID("review_source")
	sum := sha256.Sum256([]byte(resource))
	sha := hex.EncodeToString(sum[:])
	input := domain.UpsertResourceInput{ResourceID: resource, OwnerUserID: owner, Status: "active", SHA256: sha}
	if _, err := s.UpsertResource(ctx, input); err != nil {
		t.Fatal(err)
	}
	predictionID := domain.NewID("review_predictions")
	predictionHash := sha256.Sum256([]byte(predictionID))
	origin := domain.TrainingReviewPredictionSource{ResourceID: predictionID, SHA256: hex.EncodeToString(predictionHash[:]), OriginalName: "predictions.json"}
	predictionInput := domain.UpsertResourceInput{ResourceID: predictionID, OwnerUserID: owner, Status: "active", SHA256: origin.SHA256}
	if _, err := s.UpsertResource(ctx, predictionInput); err != nil {
		t.Fatal(err)
	}
	box := domain.TrainingReviewBox{X: 11.25, Y: 20.5, Width: 30.75, Height: 40.25}
	frameInput := domain.TrainingReviewFrame{ModelKey: "yolov5_rarespot", ResourceID: resource, OwnerUserID: owner, SourceSHA256: sha, SourceName: "survey.JPG", Width: 512, Height: 512, PredictionSource: &origin, Proposals: []domain.TrainingReviewProposal{{ID: "p1", ClassName: "prairie_dog", Box: box}, {ID: "p2", ClassName: "burrow", Box: box}}}
	invalidOrigin := origin
	invalidOrigin.ResourceID = resource
	frameInput.PredictionSource = &invalidOrigin
	if _, err := s.CreateTrainingReviewFrame(ctx, frameInput); !errors.Is(err, ErrConflict) {
		t.Fatalf("prediction digest mismatch: %v", err)
	}
	invalidOrigin.ResourceID = "unowned-predictions"
	if _, err := s.CreateTrainingReviewFrame(ctx, frameInput); !errors.Is(err, ErrNotFound) {
		t.Fatalf("prediction ownership: %v", err)
	}
	frameInput.PredictionSource = &origin
	f, err := s.CreateTrainingReviewFrame(ctx, frameInput)
	if err != nil {
		t.Fatal(err)
	}
	if f.PredictionSource == nil || *f.PredictionSource != origin {
		t.Fatalf("prediction provenance: %+v", f.PredictionSource)
	}
	req := domain.UpdateTrainingReviewInput{FrameID: f.FrameID, ModelKey: f.ModelKey, UserID: owner, MutationID: "m1", ExpectedRevision: 1, Status: "draft", Annotations: []domain.TrainingReviewAnnotation{{ID: "p1", Decision: "accepted", ClassName: "prairie_dog", Box: box}}}
	wrong := req
	wrong.UserID = "another-owner"
	if _, err = s.UpdateTrainingReviewFrame(ctx, wrong); !errors.Is(err, ErrNotFound) {
		t.Fatalf("foreign write: %v", err)
	}
	if _, err = s.GetTrainingReviewFrame(ctx, f.FrameID, f.ModelKey, wrong.UserID); !errors.Is(err, ErrNotFound) {
		t.Fatalf("foreign read: %v", err)
	}
	if list, err := s.ListTrainingReviewFrames(ctx, f.ModelKey, wrong.UserID, 100, 0); err != nil || len(list) != 0 {
		t.Fatalf("foreign list: %v %v", list, err)
	}
	first, err := s.UpdateTrainingReviewFrame(ctx, req)
	if err != nil || first.Frame.Revision != 2 {
		t.Fatalf("first: %+v %v", first, err)
	}
	duplicate, err := s.CreateTrainingReviewFrame(ctx, f)
	if err != nil || duplicate.FrameID != f.FrameID || len(duplicate.Annotations) != 1 || duplicate.PredictionSource == nil || *duplicate.PredictionSource != origin {
		t.Fatalf("duplicate import lost review: %+v %v", duplicate, err)
	}
	// A complete frame must contain every decision and an explicit full-frame check.
	complete := req
	complete.MutationID = "complete"
	complete.ExpectedRevision = 2
	complete.Status = "complete"
	complete.FullFrameReviewed = true
	if _, err = s.UpdateTrainingReviewFrame(ctx, complete); !errors.Is(err, ErrInvalidTrainingReview) {
		t.Fatalf("incomplete accepted: %v", err)
	}
	complete.Annotations = append(append([]domain.TrainingReviewAnnotation{}, req.Annotations...), domain.TrainingReviewAnnotation{ID: "p2", Decision: "deferred", ClassName: "burrow", Box: box})
	if _, err = s.UpdateTrainingReviewFrame(ctx, complete); !errors.Is(err, ErrInvalidTrainingReview) {
		t.Fatalf("uncertain accepted: %v", err)
	}
	complete.Annotations[1].Decision = "rejected"
	complete.FullFrameReviewed = false
	if _, err = s.UpdateTrainingReviewFrame(ctx, complete); !errors.Is(err, ErrInvalidTrainingReview) {
		t.Fatalf("missing attestation: %v", err)
	}
	complete.FullFrameReviewed = true
	final, err := s.UpdateTrainingReviewFrame(ctx, complete)
	if err != nil || final.Frame.Revision != 3 || len(final.Frame.Annotations) != 2 {
		t.Fatalf("completion: %+v %v", final, err)
	}
	// Replaying an interrupted save returns its original receipt, even after newer edits.
	replay, err := s.UpdateTrainingReviewFrame(ctx, req)
	if err != nil || replay.Frame.Revision != 2 || replay.Frame.Annotations[0].Box != box || replay.Frame.PredictionSource == nil || *replay.Frame.PredictionSource != origin {
		t.Fatalf("replay: %+v %v", replay, err)
	}
	changed := req
	changed.Status = "complete"
	if _, err = s.UpdateTrainingReviewFrame(ctx, changed); !errors.Is(err, ErrConflict) {
		t.Fatalf("mutation reuse: %v", err)
	}
	stale := req
	stale.MutationID = "stale"
	if _, err = s.UpdateTrainingReviewFrame(ctx, stale); !errors.Is(err, ErrConflict) {
		t.Fatalf("stale write: %v", err)
	}
	reopen := req
	reopen.MutationID = "reopen"
	reopen.ExpectedRevision = 3
	reopen.Annotations = final.Frame.Annotations
	if _, err = s.UpdateTrainingReviewFrame(ctx, reopen); err != nil {
		t.Fatal(err)
	}
	invalid := reopen
	invalid.MutationID = "invalid"
	invalid.ExpectedRevision = 4
	invalid.Annotations = append([]domain.TrainingReviewAnnotation{}, reopen.Annotations...)
	invalid.Annotations[0].Box.Width = 900
	if _, err = s.UpdateTrainingReviewFrame(ctx, invalid); !errors.Is(err, ErrInvalidTrainingReview) {
		t.Fatalf("out of bounds: %v", err)
	}
	// Two clients racing on the same revision can commit only one edit.
	var wg sync.WaitGroup
	outcomes := make(chan error, 2)
	for _, id := range []string{"race_a", "race_b"} {
		wg.Add(1)
		go func(id string) {
			defer wg.Done()
			r := reopen
			r.MutationID = id
			r.ExpectedRevision = 4
			_, e := s.UpdateTrainingReviewFrame(ctx, r)
			outcomes <- e
		}(id)
	}
	wg.Wait()
	close(outcomes)
	success, conflicts := 0, 0
	for e := range outcomes {
		if e == nil {
			success++
		} else if errors.Is(e, ErrConflict) {
			conflicts++
		} else {
			t.Fatal(e)
		}
	}
	if success != 1 || conflicts != 1 {
		t.Fatalf("concurrent outcomes %d/%d", success, conflicts)
	}
	// Removing the artifact later must not destroy the annotation history.
	if _, err = s.SoftDeleteResourceForUser(ctx, predictionID, owner, "", domain.Now()); err != nil {
		t.Fatal(err)
	}
	retained, err := s.GetTrainingReviewFrame(ctx, f.FrameID, f.ModelKey, owner)
	if err != nil || retained.PredictionSource == nil || *retained.PredictionSource != origin {
		t.Fatalf("provenance after artifact deletion: %+v %v", retained, err)
	}
	// Gold membership revokes eligibility, without destroying prior retry receipts.
	gold, err := s.CreateTrainingGoldSetDraft(ctx, domain.CreateTrainingGoldSetInput{ModelKey: f.ModelKey, CreatedByUserID: owner})
	if err != nil {
		t.Fatal(err)
	}
	if pg, ok := s.(*PostgresStore); ok {
		t.Cleanup(func() {
			_, _ = pg.pool.Exec(ctx, `DELETE FROM control_training_gold_sets WHERE gold_set_id=$1`, gold.GoldSetID)
			_, _ = pg.pool.Exec(ctx, `DELETE FROM control_resources WHERE resource_id=$1`, resource)
			_, _ = pg.pool.Exec(ctx, `DELETE FROM control_resources WHERE resource_id=$1`, predictionID)
		})
	}
	_, err = s.InsertTrainingGoldItems(ctx, gold.GoldSetID, []domain.TrainingGoldItemInput{{ItemID: resource, ContentSHA256: sha, Slice: "held_out_test", LabelKind: "boxes", SourceRef: domain.JSONMap{}, Metadata: domain.JSONMap{}, StrataTags: domain.JSONMap{}}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err = s.GetTrainingReviewFrame(ctx, f.FrameID, f.ModelKey, owner); !errors.Is(err, ErrNotFound) {
		t.Fatalf("gold read: %v", err)
	}
	f.PredictionSource = nil
	if _, err = s.CreateTrainingReviewFrame(ctx, f); !errors.Is(err, ErrConflict) {
		t.Fatalf("gold import: %v", err)
	}
	if _, err = s.UpdateTrainingReviewFrame(ctx, req); err != nil {
		t.Fatalf("gold revoked receipt: %v", err)
	}
	revoked := reopen
	revoked.MutationID = "gold_write"
	revoked.ExpectedRevision = 5
	if _, err = s.UpdateTrainingReviewFrame(ctx, revoked); !errors.Is(err, ErrConflict) {
		t.Fatalf("gold write: %v", err)
	}
	if _, err = s.SoftDeleteResourceForUser(ctx, resource, owner, "", domain.Now()); err != nil {
		t.Fatal(err)
	}
	if _, err = s.UpdateTrainingReviewFrame(ctx, req); !errors.Is(err, ErrNotFound) {
		t.Fatalf("deleted source receipt access: %v", err)
	}
}

func reviewScoreContract(t *testing.T, s reviewContractStore) {
	ctx := context.Background()
	owner := domain.NewID("scorer")
	model := TrainingSeedModelKey
	active := "yolov5_rarespot-v0"
	sources := map[string]string{}
	var results []domain.JSONMap
	var frames []domain.TrainingReviewFrame
	for i := 0; i < 2; i++ {
		id := domain.NewID("img")
		digest := sha256.Sum256([]byte(id))
		sha := hex.EncodeToString(digest[:])
		_, err := s.UpsertResource(ctx, domain.UpsertResourceInput{ResourceID: id, OwnerUserID: owner, SHA256: sha, Status: "active"})
		if err != nil {
			t.Fatal(err)
		}
		f, err := s.CreateTrainingReviewFrame(ctx, domain.TrainingReviewFrame{ModelKey: model, OwnerUserID: owner, ResourceID: id, SourceName: id + ".jpg", SourceSHA256: sha, Width: 100, Height: 100, Suggestion: &domain.ReviewSuggestion{Revision: 1}})
		if err != nil {
			t.Fatal(err)
		}
		frames = append(frames, f)
		sources[f.FrameID] = sha + "/1"
		results = append(results, domain.JSONMap{"frame_id": f.FrameID, "source_sha256": sha, "revision": 1, "phash": "abcdef0123456789", "proposals": []any{}})
	}
	request := domain.CreateTrainingJobInput{OwnerUserID: owner, ModelKey: model, JobType: "training.sync", Params: domain.JSONMap{"purpose": "review_score", "review_active_version": active, "review_sources": sources, "review_pool_digest": "snapshot"}}
	job, err := s.CreateTrainingJob(ctx, request)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = s.CreateTrainingJob(ctx, request); !errors.Is(err, ErrConflict) {
		t.Fatal("duplicate batch", err)
	}
	lease, _, err := s.AcquireTrainingJobLease(ctx, domain.AcquireTrainingJobLeaseInput{JobID: job.JobID, WorkerID: "scorer"})
	if err != nil {
		t.Fatal(err)
	}
	_, err = s.UpdateTrainingReviewFrame(ctx, domain.UpdateTrainingReviewInput{FrameID: frames[0].FrameID, ModelKey: model, UserID: owner, MutationID: "human", ExpectedRevision: 1, Status: "draft"})
	if err != nil {
		t.Fatal(err)
	}
	receipt := domain.UpdateTrainingJobStatusInput{JobID: job.JobID, Status: "succeeded", OutputSummary: domain.JSONMap{"weights_sha256": strings.Repeat("e", 64), "configuration": map[string]any{"tile_overlap": 0.25, "stability": true}, "suggestions": results}}
	if _, err = s.UpdateTrainingJobStatus(ctx, receipt); !errors.Is(err, ErrConflict) {
		t.Fatal("unleased receipt accepted", err)
	}
	receipt.LeaseToken = lease.LeaseToken
	for i := 0; i < 2; i++ {
		stored, err := s.UpdateTrainingJobStatus(ctx, receipt)
		if err != nil {
			t.Fatal(err)
		}
		// The compact receipt keeps the inference settings, never the proposals.
		config, _ := stored.OutputSummary["configuration"].(map[string]any)
		if config["tile_overlap"] != 0.25 || stored.OutputSummary["suggestions"] != nil {
			t.Fatalf("score receipt summary %+v", stored.OutputSummary)
		}
	}
	for i, f := range frames {
		got, err := s.GetTrainingReviewFrame(ctx, f.FrameID, model, owner)
		if err != nil || got.Revision != 2 || got.Suggestion == nil || (got.Suggestion.JobID == job.JobID) != (i == 1) || got.CanSuggest(active) {
			t.Fatalf("result %d: %+v %v", i, got, err)
		}
		if got.CanSuggest("next") != (i == 1) {
			t.Fatalf("rescoring changed a human review")
		}
	}
	activity, err := s.ReviewActivity(ctx, model, owner)
	if err != nil || activity.Score.JobID != job.JobID || activity.Sync.JobID != "" {
		t.Fatal(activity, err)
	}
	// A leased training success produces exactly one candidate, never a new active model.
	g, e := s.CreateTrainingGoldSetDraft(ctx, domain.CreateTrainingGoldSetInput{ModelKey: model, CreatedByUserID: owner})
	if e != nil {
		t.Fatal(e)
	}
	for _, state := range []string{"freezing", "frozen"} {
		g, e = s.UpdateTrainingGoldSetState(ctx, domain.UpdateTrainingGoldSetStateInput{GoldSetID: g.GoldSetID, Status: state, ContentHash: frames[0].SourceSHA256})
		if e != nil {
			t.Fatal(e)
		}
	}
	request.JobType = "training.assemble"
	request.Params["purpose"] = "finetune_mix"
	request.Params["gold_content_hash"] = g.ContentHash
	job, err = s.CreateTrainingJob(ctx, request)
	if err != nil {
		t.Fatal(err)
	}
	lease, _, err = s.AcquireTrainingJobLease(ctx, domain.AcquireTrainingJobLeaseInput{JobID: job.JobID, WorkerID: "trainer"})
	if err != nil {
		t.Fatal(err)
	}
	receipt = domain.UpdateTrainingJobStatusInput{JobID: job.JobID, LeaseToken: lease.LeaseToken, Status: "succeeded", OutputSummary: domain.JSONMap{"weights_uri": "test-candidate.pt", "review_pool_digest": "snapshot", "hyp_sha256": strings.Repeat("a", 64), "data_manifest_sha256": strings.Repeat("c", 64)}}
	// The candidate must name the bytes it was trained into.
	if _, e := s.UpdateTrainingJobStatus(ctx, receipt); !errors.Is(e, ErrConflict) {
		t.Fatal("candidate without a weights digest accepted", e)
	}
	receipt.OutputSummary["weights_sha256"] = strings.Repeat("b", 64)
	got, e := s.UpdateTrainingJobStatus(ctx, receipt)
	if e != nil {
		t.Fatal(e)
	}
	again, e := s.UpdateTrainingJobStatus(ctx, receipt)
	if e != nil || again.OutputSummary["version_id"] != got.OutputSummary["version_id"] {
		t.Fatal("candidate replay", e)
	}
	v, e := s.GetTrainingModelVersion(ctx, got.OutputSummary["version_id"].(string))
	if e != nil || v.Status != "candidate" || v.SourceJobID != job.JobID {
		t.Fatal("candidate provenance", e)
	}
	provenance, _ := v.Metadata["provenance"].(map[string]any)
	if provenance == nil {
		if typed, ok := v.Metadata["provenance"].(domain.JSONMap); ok {
			provenance = typed
		}
	}
	if provenance["weights_sha256"] != strings.Repeat("b", 64) || provenance["review_pool_digest"] != "snapshot" {
		t.Fatalf("candidate provenance: %+v", v.Metadata)
	}
}

// A status receipt is fenced by its lease token alone, the rule lease renewal
// uses: a lease that expired while nobody took the job over is still held, and
// a takeover rotates the token so the old holder is refused.
func reviewLeaseContract(t *testing.T, s reviewContractStore) {
	ctx := context.Background()
	past := domain.Now().Add(-2 * time.Hour)
	reviewJob := func() domain.TrainingJobRecord {
		job, err := s.CreateTrainingJob(ctx, domain.CreateTrainingJobInput{OwnerUserID: domain.NewID("lease_owner"), ModelKey: TrainingSeedModelKey, JobType: "training.sync", Params: domain.JSONMap{"purpose": "sync", "review_pool_digest": "lease-snapshot"}})
		if err != nil {
			t.Fatal(err)
		}
		return job
	}
	expired := reviewJob()
	lease, _, err := s.AcquireTrainingJobLease(ctx, domain.AcquireTrainingJobLeaseInput{JobID: expired.JobID, WorkerID: "survivor", TTL: time.Minute, Now: past})
	if err != nil {
		t.Fatal(err)
	}
	// Conflicts read as their reason alone and still match ErrConflict (409).
	if _, err = s.CreateTrainingJob(ctx, domain.CreateTrainingJobInput{OwnerUserID: expired.OwnerUserID, ModelKey: TrainingSeedModelKey, JobType: "training.sync", Params: domain.JSONMap{"purpose": "sync", "review_pool_digest": "lease-snapshot"}}); !errors.Is(err, ErrConflict) || err.Error() != "a review job is already running for this model" {
		t.Fatalf("second review job while one runs: %v", err)
	}
	if _, err = s.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: expired.JobID, Status: "failed", Error: "boom"}); !errors.Is(err, ErrConflict) || err.Error() != "the training job lease is no longer held" {
		t.Fatalf("review receipt without a lease token: %v", err)
	}
	// An unknown status is a request error (400), whoever holds the lease.
	if _, err = s.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: expired.JobID, LeaseToken: lease.LeaseToken, Status: "finished"}); !errors.Is(err, ErrInvalidTrainingJobStatus) {
		t.Fatalf("unknown status: %v", err)
	}
	if _, err = s.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: expired.JobID, LeaseToken: lease.LeaseToken, Status: "failed", Error: "boom"}); err != nil {
		t.Fatalf("expired but unreplaced lease refused: %v", err)
	}
	// Terminal receipts are immutable: the same status replays, another conflicts.
	if again, err := s.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: expired.JobID, LeaseToken: lease.LeaseToken, Status: "failed", Error: "later"}); err != nil || again.Status != "failed" || again.Error != "boom" {
		t.Fatalf("terminal replay: %+v %v", again, err)
	}
	if _, err = s.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: expired.JobID, LeaseToken: lease.LeaseToken, Status: "queued"}); !errors.Is(err, ErrConflict) {
		t.Fatalf("terminal job reopened: %v", err)
	}
	replaced := reviewJob()
	stale, _, err := s.AcquireTrainingJobLease(ctx, domain.AcquireTrainingJobLeaseInput{JobID: replaced.JobID, WorkerID: "lost", TTL: time.Minute, Now: past})
	if err != nil {
		t.Fatal(err)
	}
	current, _, err := s.AcquireTrainingJobLease(ctx, domain.AcquireTrainingJobLeaseInput{JobID: replaced.JobID, WorkerID: "taker", TTL: time.Minute})
	if err != nil || current.LeaseToken == stale.LeaseToken {
		t.Fatalf("takeover: %+v %v", current, err)
	}
	if _, err = s.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: replaced.JobID, LeaseToken: stale.LeaseToken, Status: "failed"}); !errors.Is(err, ErrConflict) {
		t.Fatalf("replaced lease holder accepted: %v", err)
	}
	if _, err = s.UpdateTrainingJobStatus(ctx, domain.UpdateTrainingJobStatusInput{JobID: replaced.JobID, LeaseToken: current.LeaseToken, Status: "failed"}); err != nil {
		t.Fatalf("current lease holder refused: %v", err)
	}
}

// Receipts are bounded per frame: the newest saves still replay exactly, and an
// old save whose receipt was pruned falls through to the revision check.
func reviewReceiptRetentionContract(t *testing.T, s reviewContractStore) {
	ctx := context.Background()
	owner := domain.NewID("retention_owner")
	resource := domain.NewID("retention_source")
	sum := sha256.Sum256([]byte(resource))
	sha := hex.EncodeToString(sum[:])
	if _, err := s.UpsertResource(ctx, domain.UpsertResourceInput{ResourceID: resource, OwnerUserID: owner, Status: "active", SHA256: sha}); err != nil {
		t.Fatal(err)
	}
	f, err := s.CreateTrainingReviewFrame(ctx, domain.TrainingReviewFrame{ModelKey: TrainingSeedModelKey, ResourceID: resource, OwnerUserID: owner, SourceSHA256: sha, SourceName: "retention.JPG", Width: 64, Height: 64})
	if err != nil {
		t.Fatal(err)
	}
	saves := make([]domain.UpdateTrainingReviewInput, 0, reviewReceiptsPerFrame+3)
	for i := 0; i < reviewReceiptsPerFrame+3; i++ {
		in := domain.UpdateTrainingReviewInput{FrameID: f.FrameID, ModelKey: f.ModelKey, UserID: owner, MutationID: fmt.Sprintf("save_%02d", i), ExpectedRevision: int64(i + 1), Status: "draft", Annotations: []domain.TrainingReviewAnnotation{{ID: "a", Decision: "accepted", ClassName: "burrow", Box: domain.TrainingReviewBox{X: float64(i), Y: 1, Width: 4, Height: 4}}}}
		if _, err = s.UpdateTrainingReviewFrame(ctx, in); err != nil {
			t.Fatalf("save %d: %v", i, err)
		}
		saves = append(saves, in)
	}
	newest := saves[len(saves)-1]
	replay, err := s.UpdateTrainingReviewFrame(ctx, newest)
	if err != nil || replay.MutationID != newest.MutationID || replay.Frame.Revision != int64(len(saves)+1) {
		t.Fatalf("newest replay: %+v %v", replay, err)
	}
	if _, err = s.UpdateTrainingReviewFrame(ctx, saves[len(saves)-reviewReceiptsPerFrame]); err != nil {
		t.Fatalf("oldest retained replay: %v", err)
	}
	if _, err = s.UpdateTrainingReviewFrame(ctx, saves[0]); !errors.Is(err, ErrConflict) {
		t.Fatalf("pruned replay must fall through to the revision check: %v", err)
	}
}
