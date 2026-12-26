package store

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/jackc/pgx/v5"
)

var ErrReviewPoolFull = fmt.Errorf("%w: this collection already contains 1,000 images", ErrInvalidTrainingReview)
var validWeights = regexp.MustCompile("^[a-f0-9]{64}$")
var validPhash = regexp.MustCompile("^[a-f0-9]{16}$")

// One review job of each kind (suggestions, or checks and training) runs per
// owner and model at a time.
var errReviewJobBusy = Conflictf("a review job is already running for this model")

func captureReviewJob(a *domain.ReviewActivity, j domain.TrainingJobRecord) {
	newer := func(dst *domain.TrainingJobRecord) {
		if j.CreatedAt.After(dst.CreatedAt) {
			*dst = cloneTrainingJob(j)
		}
	}
	if j.Params["purpose"] == "review_score" {
		newer(&a.Score)
		return
	}
	newer(&a.Latest)
	if j.Status != "succeeded" {
		return
	}
	if j.JobType == "training.sync" {
		newer(&a.Sync)
	} else if j.JobType == "training.assemble" {
		newer(&a.Train)
	}
}

func (s *MemoryStore) ReviewActivity(ctx context.Context, model, user string) (domain.ReviewActivity, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	var a domain.ReviewActivity
	for _, j := range s.training.jobs {
		if j.ModelKey == model && j.OwnerUserID == user && j.Params["review_pool_digest"] != nil {
			captureReviewJob(&a, j)
		}
	}
	return a, nil
}
func (s *PostgresStore) ReviewActivity(ctx context.Context, model, user string) (domain.ReviewActivity, error) {
	var a domain.ReviewActivity
	rows, err := s.pool.Query(ctx, `SELECT DISTINCT ON (params->>'purpose',status) `+trainingJobSelectColumns+` FROM control_training_jobs
        WHERE model_key=$1 AND owner_user_id=$2 AND params ? 'review_pool_digest'
        ORDER BY params->>'purpose',status,created_at DESC`, model, user)
	if err != nil {
		return a, err
	}
	defer rows.Close()
	for rows.Next() {
		j, e := scanTrainingJobRow(rows)
		if e != nil {
			return a, e
		}
		captureReviewJob(&a, j)
	}
	return a, rows.Err()
}

type scoreResult struct {
	FrameID   string                          `json:"frame_id"`
	Source    string                          `json:"source_sha256"`
	Revision  int64                           `json:"revision"`
	Phash     string                          `json:"phash"`
	Proposals []domain.TrainingReviewProposal `json:"proposals"`
}

// Validate the entire receipt before writing any frame. A concurrent human
// decision wins, even if they subsequently undid every annotation.
func reviewResults(j domain.TrainingJobRecord, input *domain.UpdateTrainingJobStatusInput, active string, load func(string) (domain.TrainingReviewFrame, error)) ([]domain.TrainingReviewFrame, error) {
	if input.Status != "succeeded" || j.Params["review_pool_digest"] == nil {
		return nil, nil
	}
	if active == "" || j.Params["review_active_version"] != active {
		return nil, Conflictf("the active model changed while this review job ran")
	}
	if j.Params["purpose"] != "review_score" {
		if j.JobType == "training.sync" && input.OutputSummary["review_pool_digest"] != j.Params["review_pool_digest"] {
			return nil, Conflictf("the review check receipt is for another snapshot")
		}
		return nil, nil
	}
	var result struct {
		Weights string        `json:"weights_sha256"`
		Rows    []scoreResult `json:"suggestions"`
	}
	raw, _ := json.Marshal(input.OutputSummary)
	expected := map[string]string{}
	bounds, _ := json.Marshal(j.Params["review_sources"])
	if json.Unmarshal(bounds, &expected) != nil || json.Unmarshal(raw, &result) != nil || !validWeights.MatchString(result.Weights) || len(result.Rows) == 0 || len(result.Rows) != len(expected) || len(result.Rows) > 16 {
		return nil, ErrInvalidTrainingReview
	}
	updates := []domain.TrainingReviewFrame{}
	for _, row := range result.Rows {
		if expected[row.FrameID] != fmt.Sprintf("%s/%d", row.Source, row.Revision) || !validPhash.MatchString(row.Phash) || row.Proposals == nil {
			return nil, ErrInvalidTrainingReview
		}
		delete(expected, row.FrameID)
		f, err := load(row.FrameID)
		if errors.Is(err, ErrNotFound) {
			continue
		}
		if err != nil {
			return nil, err
		}
		if !f.CanSuggest(active) || f.SourceSHA256 != row.Source || f.Revision != row.Revision || f.OwnerUserID != j.OwnerUserID || f.ModelKey != j.ModelKey {
			continue
		}
		f.Revision++
		f.UpdatedAt = domain.Now()
		f.Suggestion = &domain.ReviewSuggestion{VersionID: active, WeightsSHA256: result.Weights, JobID: j.JobID, Phash: row.Phash, Revision: f.Revision}
		f.Proposals = row.Proposals
		f.Provenance = "RareSpot suggestions"
		if err = ValidateTrainingReviewFrame(f); err != nil {
			return nil, err
		}
		updates = append(updates, f)
	}
	summary := domain.JSONMap{"weights_sha256": result.Weights, "scored": len(updates), "skipped": len(result.Rows) - len(updates)}
	// The same weights suggest differently under other tiling or stability
	// settings, so the compact receipt keeps the worker's inference settings.
	if config, ok := input.OutputSummary["configuration"].(map[string]any); ok && len(config) <= 16 {
		summary["configuration"] = config
	}
	input.OutputSummary = summary
	return updates, nil
}

var (
	errTrainingLeaseLost = Conflictf("the training job lease is no longer held")
	errTrainingJobOver   = Conflictf("the training job is over")
)

// checkTrainingLease is the rule for everything that a worker reports about a
// job: it comes with the token of the lease on the job, or with none as long as
// nobody has taken the job. The token alone decides, matching
// RenewTrainingJobLease: a worker whose lease expired while nobody else took the
// job is still the current holder (acquiring an expired lease rotates the token,
// so a replaced holder fails).
func checkTrainingLease(token, heldToken string) error {
	if token != heldToken {
		return errTrainingLeaseLost
	}
	return nil
}

// checkTrainingJobHeld is the rule for a result: the job is open, and in the
// hands of the worker that sends it.
func checkTrainingJobHeld(j domain.TrainingJobRecord, token, heldToken string) error {
	if trainingJobStatusIsTerminal(j.Status) {
		return errTrainingJobOver
	}
	if heldToken == "" {
		return errTrainingLeaseLost
	}
	return checkTrainingLease(token, heldToken)
}

// checkTrainingJobUpdate is the rule for a new status. It counts like a result,
// with two exceptions: the end of a job that has ended this way before is a
// repeat that changes nothing, and a job can fail before a worker takes it, when
// it could not be sent or no worker knows its model.
func checkTrainingJobUpdate(j domain.TrainingJobRecord, in domain.UpdateTrainingJobStatusInput, heldToken string) (repeated bool, err error) {
	if trainingJobStatusIsTerminal(j.Status) && j.Status == in.Status {
		return true, nil
	}
	if j.Status == "queued" && in.Status == "failed" {
		return false, checkTrainingLease(in.LeaseToken, heldToken)
	}
	return false, checkTrainingJobHeld(j, in.LeaseToken, heldToken)
}

// reviewCandidateLineageSQL reads the warm-start lineage and the newest frozen
// gold hash for a review candidate. It locks only the gold set row:
// PromoteTrainingModelVersion row-locks the old active version before it
// updates control_training_model_status, so also locking the version here,
// after the model_status FOR SHARE, inverts that order and can deadlock. The
// lineage of a version never changes, and the model_status share lock already
// holds a promotion back until this receipt commits.
const reviewCandidateLineageSQL = `SELECT v.lineage_id,g.content_hash FROM control_training_model_versions v JOIN control_training_gold_sets g ON g.model_key=v.model_key WHERE v.version_id=$1 AND g.model_key=$2 AND g.status='frozen' ORDER BY g.version DESC LIMIT 1 FOR SHARE OF g`

// Keep the candidate and successful receipt in the same transaction as
// the lease and active-version checks. The active pointer stays unchanged.
func reviewCandidate(j domain.TrainingJobRecord, in *domain.UpdateTrainingJobStatusInput, lineage, gold string) (domain.TrainingModelVersionRecord, error) {
	var v domain.TrainingModelVersionRecord
	output := in.OutputSummary
	weights, _ := output["weights_uri"].(string)
	data, _ := output["data_manifest_sha256"].(string)
	hyp, _ := output["hyp_sha256"].(string)
	weightsSHA, _ := output["weights_sha256"].(string)
	if weights == "" || weights == j.Params["weights_uri"] || lineage == "" || gold == "" || j.Params["gold_content_hash"] != gold || j.Params["review_pool_digest"] != output["review_pool_digest"] || !validWeights.MatchString(hyp) || !validWeights.MatchString(data) || !validWeights.MatchString(weightsSHA) {
		return v, Conflictf("the candidate receipt does not match its review job")
	}
	now := domain.Now()
	v = domain.TrainingModelVersionRecord{VersionID: domain.NewID("version"), ModelKey: j.ModelKey, LineageID: lineage, Status: "candidate", SourceJobID: j.JobID, WeightsURI: weights, CreatedAt: now, UpdatedAt: now, Metrics: domain.JSONMap{},
		Metadata: domain.JSONMap{"provenance": domain.JSONMap{"job_id": j.JobID, "warm_start_version_id": j.Params["review_active_version"], "gold_content_hash": gold, "review_pool_digest": j.Params["review_pool_digest"], "hyp_sha256": hyp, "data_manifest_sha256": data, "weights_sha256": weightsSHA}}}
	in.OutputSummary = cloneJSONMap(output)
	in.OutputSummary["version_id"] = v.VersionID
	return v, nil
}

// retrainRequestStatus is how a retrain request ends when its job does.
func retrainRequestStatus(jobStatus string) string {
	if jobStatus == "succeeded" {
		return "completed"
	}
	return "failed"
}

func (s *MemoryStore) applyTrainingResultLocked(j domain.TrainingJobRecord, in *domain.UpdateTrainingJobStatusInput, now time.Time) error {
	updates, err := reviewResults(j, in, s.training.statuses[j.ModelKey].ActiveModelVersion, func(id string) (domain.TrainingReviewFrame, error) {
		f, ok := s.training.reviewFrames[id]
		if !ok || !s.reviewAccessibleLocked(f, j.OwnerUserID) || s.reviewGoldLocked(f) {
			return f, ErrNotFound
		}
		return f, nil
	})
	if err != nil {
		return err
	}
	if in.Status == "succeeded" && j.JobType == "training.assemble" && j.Params["review_pool_digest"] != nil {
		var hash string
		var version int64
		for _, g := range s.training.goldSets {
			if g.ModelKey == j.ModelKey && g.Status == "frozen" && g.Version > version {
				hash = g.ContentHash
				version = g.Version
			}
		}
		active := s.training.versions[s.training.statuses[j.ModelKey].ActiveModelVersion]
		candidate, e := reviewCandidate(j, in, active.LineageID, hash)
		if e != nil {
			return e
		}
		s.training.versions[candidate.VersionID] = candidate
	}
	for _, f := range updates {
		s.training.reviewFrames[f.FrameID] = cloneReview(f)
	}
	if j.JobType == "training.gold_freeze" && (in.Status == "failed" || in.Status == "canceled") {
		id, _ := j.Params["gold_set_id"].(string)
		if g, ok := s.training.goldSets[id]; ok && g.Status == "freezing" && g.ModelKey == j.ModelKey {
			g.Status = "failed"
			g.Provenance = domain.JSONMap{"worker_failure": in.Error}
			s.training.goldSets[id] = g
		}
	}
	if trainingJobStatusIsTerminal(in.Status) {
		requests := s.training.retrainRequests[j.ModelKey]
		for i := range requests {
			if requests[i].TrainingJobID != j.JobID {
				continue
			}
			requests[i].Status = retrainRequestStatus(in.Status)
			requests[i].Error = strings.TrimSpace(in.Error)
			requests[i].FinishedAt = &now
		}
	}
	return nil
}

func applyTrainingResultTx(ctx context.Context, tx pgx.Tx, j domain.TrainingJobRecord, in *domain.UpdateTrainingJobStatusInput, now time.Time) error {
	var active string
	if j.Params["review_pool_digest"] != nil && in.Status == "succeeded" {
		if err := tx.QueryRow(ctx, `SELECT COALESCE(active_model_version,'') FROM control_training_model_status WHERE model_key=$1 FOR SHARE`, j.ModelKey).Scan(&active); err != nil {
			return err
		}
	}
	updates, err := reviewResults(j, in, active, func(id string) (domain.TrainingReviewFrame, error) {
		return scanReview(tx.QueryRow(ctx, `SELECT `+reviewColumns+` FROM control_training_review_frames f `+reviewSourceAccess+` WHERE f.frame_id=$1 AND f.model_key=$2 AND f.owner_user_id=$3 AND `+reviewNotGold+` FOR UPDATE OF f`, id, j.ModelKey, j.OwnerUserID))
	})
	if err != nil {
		return err
	}
	if in.Status == "succeeded" && j.JobType == "training.assemble" && j.Params["review_pool_digest"] != nil {
		var lineage, hash string
		if err = tx.QueryRow(ctx, reviewCandidateLineageSQL, active, j.ModelKey).Scan(&lineage, &hash); err != nil {
			return mapPgError(err)
		}
		v, e := reviewCandidate(j, in, lineage, hash)
		if e != nil {
			return e
		}
		if _, e = tx.Exec(ctx, `INSERT INTO control_training_model_versions (version_id,lineage_id,model_key,status,is_frozen,weights_uri,source_job_id,metrics,metadata,created_at,updated_at) VALUES($1,$2,$3,'candidate',false,$4,$5,'{}',$6,$7,$7)`, v.VersionID, v.LineageID, v.ModelKey, v.WeightsURI, v.SourceJobID, jsonBytes(v.Metadata), v.CreatedAt); e != nil {
			return mapPgError(e)
		}
	}
	for _, f := range updates {
		if _, err = tx.Exec(ctx, `UPDATE control_training_review_frames SET suggestion=$2,proposals=$3,revision=$4,updated_at=$5,provenance=$6 WHERE frame_id=$1`, f.FrameID, f.Suggestion, f.Proposals, f.Revision, f.UpdatedAt, f.Provenance); err != nil {
			return err
		}
	}
	if j.JobType == "training.gold_freeze" && (in.Status == "failed" || in.Status == "canceled") {
		if _, err = tx.Exec(ctx, `UPDATE control_training_gold_sets SET status='failed', provenance=jsonb_build_object('worker_failure',$3::text) WHERE gold_set_id=$1 AND model_key=$2 AND status='freezing'`, j.Params["gold_set_id"], j.ModelKey, in.Error); err != nil {
			return err
		}
	}
	if trainingJobStatusIsTerminal(in.Status) {
		_, err = tx.Exec(ctx, `UPDATE control_training_retrain_requests SET status=$2, error=NULLIF($3,''), finished_at=$4 WHERE training_job_id=$1`, j.JobID, retrainRequestStatus(in.Status), strings.TrimSpace(in.Error), now)
	}
	return err
}
