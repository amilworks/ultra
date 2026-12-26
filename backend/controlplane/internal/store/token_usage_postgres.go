package store

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/jackc/pgx/v5"
)

func (s *PostgresStore) RecordRunTokenUsage(ctx context.Context, input domain.RecordRunTokenUsageInput) (domain.RunTokenUsageRecord, bool, error) {
	runID := strings.TrimSpace(input.RunID)
	usageEventID := strings.TrimSpace(input.UsageEventID)
	userID := strings.TrimSpace(input.UserID)
	if runID == "" || usageEventID == "" || userID == "" {
		return domain.RunTokenUsageRecord{}, false, nil
	}
	totalTokens := input.TotalTokens
	if totalTokens <= 0 {
		totalTokens = input.InputTokens + input.OutputTokens
	}
	if totalTokens <= 0 && input.InputTokens <= 0 && input.OutputTokens <= 0 {
		return domain.RunTokenUsageRecord{}, false, nil
	}
	now := input.OccurredAt
	if now.IsZero() {
		now = domain.Now()
	}
	day := tokenUsageBucketDay(input.Day, now)
	var record domain.RunTokenUsageRecord
	inserted := false
	err := s.inTx(ctx, func(tx pgx.Tx) (err error) {
		record, inserted, err = insertRunTokenUsageTx(ctx, tx, domain.RecordRunTokenUsageInput{
			RunID:        runID,
			UsageEventID: usageEventID,
			UserID:       userID,
			Model:        strings.TrimSpace(input.Model),
			Day:          day,
			InputTokens:  input.InputTokens,
			OutputTokens: input.OutputTokens,
			TotalTokens:  totalTokens,
			OccurredAt:   now,
		})
		if err != nil || !inserted {
			return err
		}
		_, err = incrementUserTokenUsageTx(ctx, tx, userID, day, input.InputTokens, input.OutputTokens, totalTokens, 0, now)
		return err
	})
	if err != nil {
		return domain.RunTokenUsageRecord{}, false, err
	}
	return record, inserted, nil
}

func (s *PostgresStore) FinalizeRunTokenUsage(ctx context.Context, input domain.FinalizeRunTokenUsageInput) (domain.RunTokenUsageSummary, bool, error) {
	runID := strings.TrimSpace(input.RunID)
	if runID == "" {
		return domain.RunTokenUsageSummary{}, false, nil
	}
	completedAt := input.CompletedAt
	if completedAt.IsZero() {
		completedAt = domain.Now()
	}
	day := completedAt.UTC().Truncate(24 * time.Hour)
	summary := domain.RunTokenUsageSummary{RunID: runID, Day: day}
	first := false
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		err := tx.QueryRow(ctx, `
SELECT user_id,
       COALESCE(MAX(NULLIF(model, '')), '') AS model,
       COALESCE(SUM(input_tokens), 0) AS input_tokens,
       COALESCE(SUM(output_tokens), 0) AS output_tokens,
       COALESCE(SUM(total_tokens), 0) AS total_tokens
FROM control_run_token_usage
WHERE run_id = $1
GROUP BY user_id
ORDER BY user_id
LIMIT 1`, runID).Scan(
			&summary.UserID,
			&summary.Model,
			&summary.InputTokens,
			&summary.OutputTokens,
			&summary.TotalTokens,
		)
		if errors.Is(err, pgx.ErrNoRows) {
			return nil
		}
		if err != nil {
			return err
		}
		if summary.UserID == "" || (summary.TotalTokens <= 0 && summary.InputTokens <= 0 && summary.OutputTokens <= 0) {
			return nil
		}
		tag, err := tx.Exec(ctx, `
INSERT INTO control_run_token_usage_finalized (run_id, user_id, day, finalized_at)
VALUES ($1, $2, $3, $4)
ON CONFLICT (run_id) DO NOTHING`, runID, summary.UserID, day, timestamptz(completedAt))
		if err != nil {
			return err
		}
		summary.Finalized = true
		first = tag.RowsAffected() == 1
		if first {
			_, err = incrementUserTokenUsageTx(ctx, tx, summary.UserID, day, 0, 0, 0, 1, completedAt)
		}
		return err
	})
	if err != nil {
		return domain.RunTokenUsageSummary{}, false, err
	}
	return summary, first, nil
}

func insertRunTokenUsageTx(ctx context.Context, tx pgx.Tx, input domain.RecordRunTokenUsageInput) (domain.RunTokenUsageRecord, bool, error) {
	record, err := scanRunTokenUsage(tx.QueryRow(ctx, `
INSERT INTO control_run_token_usage (run_id, usage_event_id, user_id, model, day, input_tokens, output_tokens, total_tokens, occurred_at, created_at)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
ON CONFLICT (run_id, usage_event_id) DO NOTHING
RETURNING `+runTokenUsageColumns,
		input.RunID,
		input.UsageEventID,
		input.UserID,
		input.Model,
		input.Day,
		input.InputTokens,
		input.OutputTokens,
		input.TotalTokens,
		timestamptz(input.OccurredAt),
		timestamptz(input.OccurredAt),
	))
	if err == nil {
		return record, true, nil
	}
	if !errors.Is(err, ErrNotFound) {
		return domain.RunTokenUsageRecord{}, false, err
	}
	record, err = scanRunTokenUsage(tx.QueryRow(ctx, `
SELECT `+runTokenUsageColumns+`
FROM control_run_token_usage
WHERE run_id = $1 AND usage_event_id = $2`, input.RunID, input.UsageEventID))
	return record, false, err
}

func incrementUserTokenUsageTx(ctx context.Context, tx pgx.Tx, userID string, day time.Time, inputTokens int64, outputTokens int64, totalTokens int64, runCount int64, now time.Time) (int64, error) {
	var newDailyTotal int64
	if err := tx.QueryRow(ctx, `
INSERT INTO control_user_token_usage_daily (user_id, day, input_tokens, output_tokens, total_tokens, run_count, updated_at)
VALUES ($1, $2, $3, $4, $5, $6, $7)
ON CONFLICT (user_id, day) DO UPDATE SET
  input_tokens = control_user_token_usage_daily.input_tokens + EXCLUDED.input_tokens,
  output_tokens = control_user_token_usage_daily.output_tokens + EXCLUDED.output_tokens,
  total_tokens = control_user_token_usage_daily.total_tokens + EXCLUDED.total_tokens,
  run_count = control_user_token_usage_daily.run_count + EXCLUDED.run_count,
  updated_at = EXCLUDED.updated_at
RETURNING total_tokens`,
		userID, day, inputTokens, outputTokens, totalTokens, runCount, now,
	).Scan(&newDailyTotal); err != nil {
		return 0, err
	}

	_, err := tx.Exec(ctx, `
INSERT INTO control_user_token_usage_lifetime (user_id, input_tokens, output_tokens, total_tokens, peak_daily_total, last_active_day, updated_at)
VALUES ($1, $2, $3, $4, $5, $6, $7)
ON CONFLICT (user_id) DO UPDATE SET
  input_tokens = control_user_token_usage_lifetime.input_tokens + EXCLUDED.input_tokens,
  output_tokens = control_user_token_usage_lifetime.output_tokens + EXCLUDED.output_tokens,
  total_tokens = control_user_token_usage_lifetime.total_tokens + EXCLUDED.total_tokens,
  peak_daily_total = GREATEST(control_user_token_usage_lifetime.peak_daily_total, EXCLUDED.peak_daily_total),
  last_active_day = EXCLUDED.last_active_day,
  updated_at = EXCLUDED.updated_at`,
		userID, inputTokens, outputTokens, totalTokens, newDailyTotal, day, now,
	)
	return newDailyTotal, err
}

func (s *PostgresStore) GetUserTokenUsageStats(ctx context.Context, userID string) (domain.UserTokenUsageStats, error) {
	userID = strings.TrimSpace(userID)
	if userID == "" {
		return domain.UserTokenUsageStats{}, nil
	}
	row := s.pool.QueryRow(ctx, `
SELECT user_id, input_tokens, output_tokens, total_tokens, peak_daily_total, last_active_day, updated_at
FROM control_user_token_usage_lifetime
WHERE user_id = $1`, userID)
	var stats domain.UserTokenUsageStats
	var lastActive *time.Time
	if err := row.Scan(
		&stats.UserID,
		&stats.InputTokens,
		&stats.OutputTokens,
		&stats.TotalTokens,
		&stats.PeakDailyTotal,
		&lastActive,
		&stats.UpdatedAt,
	); err != nil {
		if errors.Is(err, pgx.ErrNoRows) {
			return domain.UserTokenUsageStats{UserID: userID}, nil
		}
		return domain.UserTokenUsageStats{}, err
	}
	stats.LastActiveDay = lastActive
	return stats, nil
}

func (s *PostgresStore) ListUserTokenUsageDaily(ctx context.Context, userID string, since time.Time) ([]domain.UserTokenUsageDaily, error) {
	userID = strings.TrimSpace(userID)
	if userID == "" {
		return []domain.UserTokenUsageDaily{}, nil
	}
	sinceDay := since.UTC().Truncate(24 * time.Hour)
	rows, err := s.pool.Query(ctx, `
SELECT day, input_tokens, output_tokens, total_tokens, run_count
FROM control_user_token_usage_daily
WHERE user_id = $1 AND day >= $2
ORDER BY day ASC`, userID, sinceDay)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	daily := []domain.UserTokenUsageDaily{}
	for rows.Next() {
		var record domain.UserTokenUsageDaily
		if err := rows.Scan(
			&record.Day,
			&record.InputTokens,
			&record.OutputTokens,
			&record.TotalTokens,
			&record.RunCount,
		); err != nil {
			return nil, err
		}
		daily = append(daily, record)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	return daily, nil
}

func (s *PostgresStore) GetUserLongestRunSeconds(ctx context.Context, userID string) (int64, error) {
	userID = strings.TrimSpace(userID)
	if userID == "" {
		return 0, nil
	}
	var seconds float64
	err := s.pool.QueryRow(ctx, `
SELECT COALESCE(MAX(EXTRACT(EPOCH FROM (completed_at - started_at))), 0)
FROM control_runs
WHERE user_id = $1
  AND started_at IS NOT NULL
  AND completed_at IS NOT NULL
  AND completed_at >= started_at`, userID).Scan(&seconds)
	if err != nil {
		if errors.Is(err, pgx.ErrNoRows) {
			return 0, nil
		}
		return 0, err
	}
	if seconds < 0 {
		seconds = 0
	}
	return int64(seconds), nil
}

const runTokenUsageColumns = `run_id, usage_event_id, user_id, model, day, input_tokens, output_tokens, total_tokens, occurred_at, created_at`

func scanRunTokenUsage(row scanner) (domain.RunTokenUsageRecord, error) {
	var record domain.RunTokenUsageRecord
	if err := row.Scan(
		&record.RunID,
		&record.UsageEventID,
		&record.UserID,
		&record.Model,
		&record.Day,
		&record.InputTokens,
		&record.OutputTokens,
		&record.TotalTokens,
		&record.OccurredAt,
		&record.CreatedAt,
	); err != nil {
		return domain.RunTokenUsageRecord{}, mapPgError(err)
	}
	return record, nil
}
