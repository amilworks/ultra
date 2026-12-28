package store

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// M4 lifecycle transactions, Postgres side: everything happens inside ONE DB
// transaction with the model's lineage and the version rows locked (plan
// section 8.1's "the transaction is the law") - re-reading the benchmark
// verdict and the gold hash under the lock defends against a stale-passing
// candidate sneaking through after gold changed.

func (s *PostgresStore) PromoteTrainingModelVersion(ctx context.Context, input domain.PromoteTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error) {
	versionID := strings.TrimSpace(input.VersionID)
	now := input.Now
	if now.IsZero() {
		now = domain.Now()
	}
	var version domain.TrainingModelVersionRecord
	err := s.inTx(ctx, func(tx pgx.Tx) (err error) {
		activeID, err := lockTrainingLineageTx(ctx, tx, versionID)
		if err != nil {
			return err
		}
		if version, err = lockTrainingVersionTx(ctx, tx, versionID); err != nil {
			return err
		}
		var fromStatus, toStatus string
		switch version.Status {
		case "candidate":
			fromStatus, toStatus = "candidate", "canary"
		case "canary":
			fromStatus, toStatus = "canary", "active"
		default:
			return ErrConflict
		}

		gold, goldOK, err := currentFrozenGoldTx(ctx, tx, version.ModelKey)
		if err != nil {
			return err
		}
		reasons := []string{}
		heldOutPending := false
		if !goldOK {
			reasons = append(reasons, "no frozen gold set exists - nothing can be promoted without the gate")
		} else {
			heldOutPending = goldHeldOutState(gold) == "pending_new_survey"
			run, runOK, err := latestBenchmarkRunTx(ctx, tx, versionID, gold.ContentHash)
			if err != nil {
				return err
			}
			switch {
			case !runOK:
				reasons = append(reasons, "no benchmark run on the current gold content hash - benchmark the version first (section 7.5)")
			case !run.GuardrailsPassed:
				reasons = append(reasons, "the latest benchmark on the current gold hash did not pass the gate")
				reasons = append(reasons, run.GuardrailsReasons...)
			default:
				if ready, _ := version.Metrics["promotion_benchmark_ready"].(bool); !ready {
					reasons = append(reasons, "promotion_benchmark_ready is not set on the version metrics")
				}
				if input.RequiredMetricKeysCheck != nil {
					if err := input.RequiredMetricKeysCheck(run.Metrics); err != nil {
						reasons = append(reasons, "metrics blob failed the required-keys check: "+err.Error())
					}
				}
			}
		}
		reasons = append(reasons, trainingVerdictOutdated(version, activeID)...)
		if toStatus == "active" {
			runs, err := countTrainingTrialRuns(ctx, tx, versionID)
			if err != nil {
				return err
			}
			reasons = append(reasons, trainingTrialShortfall(version, runs, now, input)...)
		} else {
			var onTrial bool
			if err := tx.QueryRow(ctx, `SELECT EXISTS(SELECT 1 FROM control_training_model_versions WHERE model_key = $1 AND status = 'canary')`, version.ModelKey).Scan(&onTrial); err != nil {
				return err
			}
			if onTrial {
				reasons = append(reasons, trainingTrialTaken)
			}
		}
		if toStatus == "active" && heldOutPending && strings.TrimSpace(input.OverrideReason) == "" {
			reasons = append(reasons,
				"held-out slice is pending new survey data - promoting to active requires an audited override_reason")
		}
		if len(reasons) > 0 {
			return &domain.TrainingGateFailedError{Reasons: reasons}
		}

		if toStatus == "active" {
			rows, _ := tx.Query(ctx, `
UPDATE control_training_model_versions
SET status = 'retired', updated_at = $1
WHERE model_key = $2 AND status = 'active' AND version_id <> $3
RETURNING version_id`, now.UTC(), version.ModelKey, versionID)
			demoted, err := pgx.CollectRows(rows, pgx.RowTo[string])
			if err != nil {
				return err
			}
			for _, id := range demoted {
				if err := appendTrainingVersionEventTx(ctx, tx, id, "retired", input.ActorUserID, "active", "retired", "", now); err != nil {
					return err
				}
			}
			if err := repointTrainingLineageTx(ctx, tx, version.ModelKey, versionID, now); err != nil {
				return err
			}
			if _, err := tx.Exec(ctx, `
UPDATE control_training_model_versions SET status = 'active', activated_at = $1, updated_at = $1
WHERE version_id = $2`, now.UTC(), versionID); err != nil {
				return err
			}
		} else {
			if _, err := tx.Exec(ctx, `
UPDATE control_training_model_versions SET status = 'canary', updated_at = $1
WHERE version_id = $2`, now.UTC(), versionID); err != nil {
				return err
			}
		}
		eventType := "promoted_" + toStatus
		if toStatus == "active" && heldOutPending {
			eventType = "promote_with_pending_held_out"
		}
		if err := appendTrainingVersionEventTx(ctx, tx, versionID, eventType, input.ActorUserID, fromStatus, toStatus, strings.TrimSpace(input.OverrideReason), now); err != nil {
			return err
		}
		version, err = lockTrainingVersionTx(ctx, tx, versionID)
		return err
	})
	if err != nil {
		return domain.TrainingModelVersionRecord{}, err
	}
	return version, nil
}

func (s *PostgresStore) RollbackTrainingModelVersion(ctx context.Context, input domain.RollbackTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error) {
	activeID := strings.TrimSpace(input.VersionID)
	var target domain.TrainingModelVersionRecord
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		if _, err := lockTrainingLineageTx(ctx, tx, activeID); err != nil {
			return err
		}
		active, err := lockTrainingVersionTx(ctx, tx, activeID)
		if err != nil {
			return err
		}
		if active.Status != "active" {
			return ErrConflict
		}
		targetID := strings.TrimSpace(input.TargetVersionID)
		if targetID == "" {
			if err := tx.QueryRow(ctx, `
SELECT version_id FROM control_training_model_versions
WHERE model_key = $1 AND status = 'retired'
ORDER BY updated_at DESC LIMIT 1`, active.ModelKey).Scan(&targetID); err != nil {
				return err
			}
		}
		if target, err = lockTrainingVersionTx(ctx, tx, targetID); err != nil {
			return err
		}
		if target.ModelKey != active.ModelKey {
			return ErrNotFound
		}
		if target.Status != "retired" {
			return rollbackTargetConflict(target)
		}

		now := domain.Now()
		if _, err := tx.Exec(ctx, `
UPDATE control_training_model_versions SET status = 'retired', updated_at = $1 WHERE version_id = $2`,
			now.UTC(), activeID); err != nil {
			return err
		}
		if _, err := tx.Exec(ctx, `
UPDATE control_training_model_versions SET status = 'active', activated_at = $1, updated_at = $1 WHERE version_id = $2`,
			now.UTC(), targetID); err != nil {
			return err
		}
		if err := repointTrainingLineageTx(ctx, tx, target.ModelKey, targetID, now); err != nil {
			return err
		}
		if err := appendTrainingVersionEventTx(ctx, tx, activeID, "rolled_back", input.ActorUserID, "active", "retired", "", now); err != nil {
			return err
		}
		if err := appendTrainingVersionEventTx(ctx, tx, targetID, "restored_active", input.ActorUserID, "retired", "active", "", now); err != nil {
			return err
		}
		target, err = lockTrainingVersionTx(ctx, tx, targetID)
		return err
	})
	if err != nil {
		return domain.TrainingModelVersionRecord{}, err
	}
	return target, nil
}

func (s *PostgresStore) RejectTrainingModelVersion(ctx context.Context, input domain.RejectTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error) {
	var version domain.TrainingModelVersionRecord
	err := s.inTx(ctx, func(tx pgx.Tx) (err error) {
		if version, err = lockTrainingVersionTx(ctx, tx, input.VersionID); err != nil {
			return err
		}
		if err := checkTrainingVersionReject(version, input); err != nil {
			return err
		}
		now := domain.Now()
		version, err = scanTrainingModelVersionRow(tx.QueryRow(ctx, `
UPDATE control_training_model_versions SET status = 'rejected', updated_at = $1
WHERE version_id = $2
RETURNING version_id, lineage_id, model_key, status, is_frozen, COALESCE(weights_uri, ''),
          COALESCE(source_job_id, ''), COALESCE(artifact_run_id, ''), metrics, metadata,
          activated_at, created_at, updated_at`, now, version.VersionID))
		if err != nil {
			return err
		}
		return appendTrainingVersionEventTx(ctx, tx, version.VersionID, "rejected", input.ActorUserID, input.FromStatus, "rejected", input.Reason, now)
	})
	if err != nil {
		return domain.TrainingModelVersionRecord{}, err
	}
	return version, nil
}

// --- tx helpers ---------------------------------------------------------------

// lockTrainingLineageTx keeps every other change of the active version waiting
// until the transaction ends, and says which one is active. A change takes it
// before it reads anything, so it sees what the change before it has done.
func lockTrainingLineageTx(ctx context.Context, tx pgx.Tx, versionID string) (activeID string, err error) {
	err = tx.QueryRow(ctx, `
SELECT COALESCE(l.active_version_id, '')
FROM control_training_lineages l
JOIN control_training_model_versions v USING (model_key)
WHERE v.version_id = $1 AND l.scope = 'shared'
FOR NO KEY UPDATE OF l`, versionID).Scan(&activeID)
	return activeID, err
}

// repointTrainingLineageTx names the active version where it is read: in the
// lineage, which is served, and in the status row.
func repointTrainingLineageTx(ctx context.Context, tx pgx.Tx, modelKey, versionID string, now time.Time) error {
	if _, err := tx.Exec(ctx, `
UPDATE control_training_lineages SET active_version_id = $1, updated_at = $2
WHERE model_key = $3 AND scope = 'shared'`, versionID, now.UTC(), modelKey); err != nil {
		return err
	}
	_, err := tx.Exec(ctx, `
UPDATE control_training_model_status SET active_model_version = $1 WHERE model_key = $2`, versionID, modelKey)
	return err
}

func lockTrainingVersionTx(ctx context.Context, tx pgx.Tx, versionID string) (domain.TrainingModelVersionRecord, error) {
	return scanTrainingModelVersionRow(tx.QueryRow(ctx, `
SELECT version_id, lineage_id, model_key, status, is_frozen, COALESCE(weights_uri, ''),
       COALESCE(source_job_id, ''), COALESCE(artifact_run_id, ''), metrics, metadata,
       activated_at, created_at, updated_at
FROM control_training_model_versions
WHERE version_id = $1
FOR UPDATE`, strings.TrimSpace(versionID)))
}

func currentFrozenGoldTx(ctx context.Context, tx pgx.Tx, modelKey string) (domain.TrainingGoldSetRecord, bool, error) {
	row := tx.QueryRow(ctx, `
SELECT gold_set_id, model_key, version, COALESCE(content_hash, ''), item_count, label_stats,
       strata_summary, COALESCE(split_manifest_uri, ''), provenance, status, created_at,
       COALESCE(created_by_user_id, ''), frozen_at
FROM control_training_gold_sets
WHERE model_key = $1 AND status = 'frozen'
ORDER BY version DESC LIMIT 1`, strings.TrimSpace(modelKey))
	record, err := scanTrainingGoldSetRow(row)
	if errors.Is(err, pgx.ErrNoRows) {
		return domain.TrainingGoldSetRecord{}, false, nil
	}
	return record, err == nil, err
}

func latestBenchmarkRunTx(ctx context.Context, tx pgx.Tx, versionID string, goldHash string) (domain.TrainingBenchmarkRunRecord, bool, error) {
	row := tx.QueryRow(ctx, `
SELECT run_id, model_version_id, gold_set_id, gold_set_content_hash, metric_schema,
       kernel_version, metrics, guardrails_passed, guardrails_reasons, report_uri, created_at
FROM control_training_benchmark_runs
WHERE model_version_id = $1 AND gold_set_content_hash = $2
ORDER BY created_at DESC LIMIT 1`, strings.TrimSpace(versionID), strings.TrimSpace(goldHash))
	record, err := scanTrainingBenchmarkRunRow(row)
	if errors.Is(err, pgx.ErrNoRows) {
		return domain.TrainingBenchmarkRunRecord{}, false, nil
	}
	return record, err == nil, err
}

func appendTrainingVersionEventTx(ctx context.Context, tx pgx.Tx, versionID, eventType, actor, fromStatus, toStatus, reason string, now time.Time) error {
	_, err := tx.Exec(ctx, `
INSERT INTO control_training_model_version_events (
  event_id, version_id, event_type, actor_user_id, from_status, to_status, reason, created_at
) VALUES ($1, $2, $3, $4, NULLIF($5, ''), NULLIF($6, ''), NULLIF($7, ''), $8)`,
		domain.NewID("training_version_event"), versionID, eventType, actor, fromStatus, toStatus, reason, now.UTC())
	return err
}
