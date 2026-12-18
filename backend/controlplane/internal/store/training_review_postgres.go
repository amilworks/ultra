package store

import (
	"context"
	"encoding/json"
	"errors"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/jackc/pgx/v5"
)

const reviewColumns = `f.frame_id,f.model_key,f.resource_id,f.owner_user_id,f.source_name,f.source_sha256,f.width,f.height,f.provenance,f.suggestion,f.prediction_source,f.proposals,f.annotations,f.status,f.revision,f.created_at,f.updated_at`
const reviewSourceAccess = `JOIN control_resources r ON r.resource_id=f.resource_id AND r.owner_user_id=f.owner_user_id AND r.status='active' AND r.sha256=f.source_sha256`
const reviewNotGold = `NOT EXISTS (SELECT 1 FROM control_training_gold_items i JOIN control_training_gold_sets g ON g.gold_set_id=i.gold_set_id WHERE g.model_key=f.model_key AND i.content_sha256=f.source_sha256)`

func scanReview(row interface{ Scan(...any) error }) (domain.TrainingReviewFrame, error) {
	var f domain.TrainingReviewFrame
	err := row.Scan(&f.FrameID, &f.ModelKey, &f.ResourceID, &f.OwnerUserID, &f.SourceName, &f.SourceSHA256, &f.Width, &f.Height, &f.Provenance, &f.Suggestion, &f.PredictionSource, &f.Proposals, &f.Annotations, &f.Status, &f.Revision, &f.CreatedAt, &f.UpdatedAt)
	return f, mapPgError(err)
}

func (s *PostgresStore) CreateTrainingReviewFrame(ctx context.Context, f domain.TrainingReviewFrame) (domain.TrainingReviewFrame, error) {
	if err := ValidateTrainingReviewFrame(f); err != nil {
		return domain.TrainingReviewFrame{}, err
	}
	tx, err := s.pool.Begin(ctx)
	if err != nil {
		return domain.TrainingReviewFrame{}, err
	}
	defer tx.Rollback(ctx) //nolint:errcheck
	var sha string
	if err = tx.QueryRow(ctx, `SELECT sha256 FROM control_resources WHERE resource_id=$1 AND owner_user_id=$2 AND status='active' FOR KEY SHARE`, f.ResourceID, f.OwnerUserID).Scan(&sha); err != nil {
		return domain.TrainingReviewFrame{}, mapPgError(err)
	}
	if sha != f.SourceSHA256 {
		return domain.TrainingReviewFrame{}, ErrConflict
	}
	if origin := f.PredictionSource; origin != nil {
		var digest string
		if err = tx.QueryRow(ctx, `SELECT sha256 FROM control_resources WHERE resource_id=$1 AND owner_user_id=$2 AND status='active' FOR KEY SHARE`, origin.ResourceID, f.OwnerUserID).Scan(&digest); err != nil {
			return domain.TrainingReviewFrame{}, mapPgError(err)
		}
		if digest != origin.SHA256 {
			return domain.TrainingReviewFrame{}, ErrConflict
		}
	}
	var gold bool
	if err = tx.QueryRow(ctx, `SELECT EXISTS(SELECT 1 FROM control_training_gold_items i JOIN control_training_gold_sets g ON g.gold_set_id=i.gold_set_id WHERE g.model_key=$1 AND i.content_sha256=$2)`, f.ModelKey, f.SourceSHA256).Scan(&gold); err != nil {
		return domain.TrainingReviewFrame{}, err
	}
	if gold {
		return domain.TrainingReviewFrame{}, ErrConflict
	}
	if f.Proposals == nil {
		f.Proposals = []domain.TrainingReviewProposal{}
	}
	if _, err = tx.Exec(ctx, `SELECT pg_advisory_xact_lock(hashtextextended($1,0))`, "review:"+f.ModelKey+":"+f.OwnerUserID); err != nil {
		return domain.TrainingReviewFrame{}, err
	}
	var full bool
	if err = tx.QueryRow(ctx, `SELECT count(*)>=1000 AND count(*) FILTER(WHERE f.source_sha256=$3)=0 FROM control_training_review_frames f `+reviewSourceAccess+` WHERE f.owner_user_id=$1 AND f.model_key=$2 AND `+reviewNotGold, f.OwnerUserID, f.ModelKey, f.SourceSHA256).Scan(&full); err != nil {
		return domain.TrainingReviewFrame{}, err
	}
	if full {
		return domain.TrainingReviewFrame{}, ErrReviewPoolFull
	}
	_, err = tx.Exec(ctx, `INSERT INTO control_training_review_frames(frame_id,model_key,resource_id,owner_user_id,source_name,source_sha256,width,height,provenance,proposals,prediction_source,suggestion) VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12) ON CONFLICT(owner_user_id,model_key,source_sha256) DO NOTHING`, domain.NewID("review"), f.ModelKey, f.ResourceID, f.OwnerUserID, f.SourceName, f.SourceSHA256, f.Width, f.Height, f.Provenance, f.Proposals, f.PredictionSource, f.Suggestion)
	if err != nil {
		return domain.TrainingReviewFrame{}, mapPgError(err)
	}
	result, err := scanReview(tx.QueryRow(ctx, `SELECT `+reviewColumns+` FROM control_training_review_frames f `+reviewSourceAccess+` WHERE f.owner_user_id=$1 AND f.model_key=$2 AND f.source_sha256=$3`, f.OwnerUserID, f.ModelKey, f.SourceSHA256))
	if err != nil {
		return domain.TrainingReviewFrame{}, err
	}
	if err = tx.Commit(ctx); err != nil {
		return domain.TrainingReviewFrame{}, err
	}
	return result, nil
}

func (s *PostgresStore) ListTrainingReviewFrames(ctx context.Context, model, user string, limit, offset int) ([]domain.TrainingReviewFrame, error) {
	rows, err := s.pool.Query(ctx, `SELECT `+reviewColumns+` FROM control_training_review_frames f `+reviewSourceAccess+` WHERE f.owner_user_id=$1 AND f.model_key=$2 AND `+reviewNotGold+` ORDER BY f.created_at,f.frame_id LIMIT $3 OFFSET $4`, user, model, limit, offset)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	frames := []domain.TrainingReviewFrame{}
	for rows.Next() {
		f, err := scanReview(rows)
		if err != nil {
			return nil, err
		}
		frames = append(frames, f)
	}
	return frames, rows.Err()
}

func (s *PostgresStore) GetTrainingReviewFrame(ctx context.Context, id, model, user string) (domain.TrainingReviewFrame, error) {
	return scanReview(s.pool.QueryRow(ctx, `SELECT `+reviewColumns+` FROM control_training_review_frames f `+reviewSourceAccess+` WHERE f.frame_id=$1 AND f.model_key=$2 AND f.owner_user_id=$3 AND `+reviewNotGold, id, model, user))
}

func (s *PostgresStore) UpdateTrainingReviewFrame(ctx context.Context, in domain.UpdateTrainingReviewInput) (domain.TrainingReviewReceipt, error) {
	tx, err := s.pool.Begin(ctx)
	if err != nil {
		return domain.TrainingReviewReceipt{}, err
	}
	defer tx.Rollback(ctx) //nolint:errcheck
	f, err := scanReview(tx.QueryRow(ctx, `SELECT `+reviewColumns+` FROM control_training_review_frames f `+reviewSourceAccess+` WHERE f.frame_id=$1 AND f.model_key=$2 AND f.owner_user_id=$3 FOR UPDATE OF f`, in.FrameID, in.ModelKey, in.UserID))
	if err != nil {
		return domain.TrainingReviewReceipt{}, err
	}
	var hash string
	var data []byte
	err = tx.QueryRow(ctx, `SELECT request_hash,receipt FROM control_training_review_receipts WHERE frame_id=$1 AND mutation_id=$2`, in.FrameID, in.MutationID).Scan(&hash, &data)
	if err == nil {
		if hash != reviewRequestHash(in) {
			return domain.TrainingReviewReceipt{}, ErrConflict
		}
		var saved domain.TrainingReviewReceipt
		if err = json.Unmarshal(data, &saved); err != nil {
			return saved, err
		}
		saved.Frame.OwnerUserID = in.UserID
		return saved, tx.Commit(ctx)
	}
	if !errors.Is(err, pgx.ErrNoRows) {
		return domain.TrainingReviewReceipt{}, err
	}
	var notGold bool
	if err = tx.QueryRow(ctx, `SELECT `+reviewNotGold+` FROM control_training_review_frames f WHERE frame_id=$1`, f.FrameID).Scan(&notGold); err != nil {
		return domain.TrainingReviewReceipt{}, err
	}
	if !notGold {
		return domain.TrainingReviewReceipt{}, ErrConflict
	}
	if err = validateReviewUpdate(f, in); err != nil {
		return domain.TrainingReviewReceipt{}, err
	}
	f = applyReviewUpdate(f, in)
	f, err = scanReview(tx.QueryRow(ctx, `UPDATE control_training_review_frames AS f SET annotations=$2,status=$3,revision=revision+1,updated_at=now() WHERE frame_id=$1 RETURNING `+reviewColumns, f.FrameID, f.Annotations, f.Status))
	if err != nil {
		return domain.TrainingReviewReceipt{}, err
	}
	receipt := domain.TrainingReviewReceipt{MutationID: in.MutationID, Frame: f}
	data, err = json.Marshal(receipt)
	if err != nil {
		return receipt, err
	}
	_, err = tx.Exec(ctx, `INSERT INTO control_training_review_receipts(frame_id,mutation_id,request_hash,receipt) VALUES($1,$2,$3,$4)`, f.FrameID, in.MutationID, reviewRequestHash(in), data)
	if err != nil {
		return domain.TrainingReviewReceipt{}, err
	}
	// The frame row lock above serializes receipts per frame, so created_at
	// orders them; the receipt just written is always kept.
	_, err = tx.Exec(ctx, `DELETE FROM control_training_review_receipts WHERE frame_id=$1 AND mutation_id<>$2 AND mutation_id NOT IN (SELECT mutation_id FROM control_training_review_receipts WHERE frame_id=$1 ORDER BY created_at DESC, mutation_id DESC LIMIT $3)`, f.FrameID, in.MutationID, reviewReceiptsPerFrame)
	if err != nil {
		return domain.TrainingReviewReceipt{}, err
	}
	return receipt, tx.Commit(ctx)
}
