package store

import (
	"context"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/jackc/pgx/v5/pgtype"
)

// AdminUserMessageStats aggregates per-user thread-message activity for the
// admin dashboard in one grouped query, replacing a ListThreadMessages call
// per thread.
func (s *PostgresStore) AdminUserMessageStats(ctx context.Context, since24h, since7d, since30d time.Time) ([]domain.AdminUserMessageStats, error) {
	rows, err := s.pool.Query(ctx, `
SELECT t.user_id,
  count(*)::int,
  count(*) FILTER (WHERE m.created_at >= $1)::int,
  count(*) FILTER (WHERE m.created_at >= $2)::int,
  count(*) FILTER (WHERE m.created_at >= $3)::int,
  count(*) FILTER (WHERE lower(m.role) = 'user')::int,
  count(*) FILTER (WHERE lower(m.role) = 'user' AND m.created_at >= $1)::int,
  count(*) FILTER (WHERE lower(m.role) = 'user' AND m.created_at >= $2)::int,
  count(*) FILTER (WHERE lower(m.role) = 'user' AND m.created_at >= $3)::int,
  count(*) FILTER (WHERE lower(m.role) = 'assistant')::int,
  count(*) FILTER (WHERE lower(m.role) = 'assistant' AND m.created_at >= $1)::int,
  count(*) FILTER (WHERE lower(m.role) = 'assistant' AND m.created_at >= $2)::int,
  count(*) FILTER (WHERE lower(m.role) = 'assistant' AND m.created_at >= $3)::int
FROM control_thread_messages m
JOIN control_threads t ON t.thread_id = m.thread_id
GROUP BY t.user_id
`, timestamptz(since24h), timestamptz(since7d), timestamptz(since30d))
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	stats := []domain.AdminUserMessageStats{}
	for rows.Next() {
		var stat domain.AdminUserMessageStats
		if err := rows.Scan(
			&stat.UserID,
			&stat.Messages.Total, &stat.Messages.Last24h, &stat.Messages.Last7d, &stat.Messages.Last30d,
			&stat.UserMessages.Total, &stat.UserMessages.Last24h, &stat.UserMessages.Last7d, &stat.UserMessages.Last30d,
			&stat.AssistantMessages.Total, &stat.AssistantMessages.Last24h, &stat.AssistantMessages.Last7d, &stat.AssistantMessages.Last30d,
		); err != nil {
			return nil, err
		}
		stats = append(stats, stat)
	}
	return stats, rows.Err()
}

// AdminUserEventStats aggregates per-user tool-call/artifact event activity
// in one grouped query (backed by a partial index on those event kinds),
// replacing a full ListRunEvents scan per run.
func (s *PostgresStore) AdminUserEventStats(ctx context.Context, since24h, since7d, since30d time.Time) ([]domain.AdminUserEventStats, error) {
	rows, err := s.pool.Query(ctx, `
SELECT r.user_id,
  count(*) FILTER (WHERE e.event_kind = 'tool_call.started')::int,
  count(*) FILTER (WHERE e.event_kind = 'tool_call.started' AND e.ts >= $1)::int,
  count(*) FILTER (WHERE e.event_kind = 'tool_call.started' AND e.ts >= $2)::int,
  count(*) FILTER (WHERE e.event_kind = 'tool_call.started' AND e.ts >= $3)::int,
  count(*) FILTER (WHERE e.event_kind = 'artifact.created')::int,
  count(*) FILTER (WHERE e.event_kind = 'artifact.created' AND e.ts >= $1)::int,
  count(*) FILTER (WHERE e.event_kind = 'artifact.created' AND e.ts >= $2)::int,
  count(*) FILTER (WHERE e.event_kind = 'artifact.created' AND e.ts >= $3)::int
FROM control_run_events e
JOIN control_runs r ON r.run_id = e.run_id
WHERE e.event_kind IN ('tool_call.started', 'artifact.created')
GROUP BY r.user_id
`, timestamptz(since24h), timestamptz(since7d), timestamptz(since30d))
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	stats := []domain.AdminUserEventStats{}
	for rows.Next() {
		var stat domain.AdminUserEventStats
		if err := rows.Scan(
			&stat.UserID,
			&stat.ToolCalls.Total, &stat.ToolCalls.Last24h, &stat.ToolCalls.Last7d, &stat.ToolCalls.Last30d,
			&stat.Artifacts.Total, &stat.Artifacts.Last24h, &stat.Artifacts.Last7d, &stat.Artifacts.Last30d,
		); err != nil {
			return nil, err
		}
		stats = append(stats, stat)
	}
	return stats, rows.Err()
}

// AdminUserThreadStats counts each user's conversations.
func (s *PostgresStore) AdminUserThreadStats(ctx context.Context, since24h, since7d, since30d time.Time) ([]domain.AdminUserThreadStats, error) {
	rows, err := s.pool.Query(ctx, `
SELECT user_id,
  count(*)::int,
  count(*) FILTER (WHERE created_at >= $1)::int,
  count(*) FILTER (WHERE created_at >= $2)::int,
  count(*) FILTER (WHERE created_at >= $3)::int,
  max(updated_at)
FROM control_threads
GROUP BY user_id
`, timestamptz(since24h), timestamptz(since7d), timestamptz(since30d))
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	stats := []domain.AdminUserThreadStats{}
	for rows.Next() {
		var stat domain.AdminUserThreadStats
		if err := rows.Scan(
			&stat.UserID,
			&stat.Threads.Total, &stat.Threads.Last24h, &stat.Threads.Last7d, &stat.Threads.Last30d,
			&stat.LastActivityAt,
		); err != nil {
			return nil, err
		}
		stat.LastActivityAt = stat.LastActivityAt.UTC()
		stats = append(stats, stat)
	}
	return stats, rows.Err()
}

// AdminUserRunStats counts each user's runs.
func (s *PostgresStore) AdminUserRunStats(ctx context.Context, since24h, since7d, since30d time.Time) ([]domain.AdminUserRunStats, error) {
	rows, err := s.pool.Query(ctx, `
SELECT user_id,
  count(*)::int,
  count(*) FILTER (WHERE created_at >= $1)::int,
  count(*) FILTER (WHERE created_at >= $2)::int,
  count(*) FILTER (WHERE created_at >= $3)::int,
  count(*) FILTER (WHERE status = 'succeeded')::int,
  count(*) FILTER (WHERE status = 'succeeded' AND created_at >= $1)::int,
  count(*) FILTER (WHERE status = 'succeeded' AND created_at >= $2)::int,
  count(*) FILTER (WHERE status = 'succeeded' AND created_at >= $3)::int,
  count(*) FILTER (WHERE status = 'failed')::int,
  count(*) FILTER (WHERE status = 'failed' AND created_at >= $1)::int,
  count(*) FILTER (WHERE status = 'failed' AND created_at >= $2)::int,
  count(*) FILTER (WHERE status = 'failed' AND created_at >= $3)::int,
  count(*) FILTER (WHERE status NOT IN ('succeeded', 'failed', 'canceled'))::int,
  max(updated_at)
FROM control_runs
GROUP BY user_id
`, timestamptz(since24h), timestamptz(since7d), timestamptz(since30d))
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	stats := []domain.AdminUserRunStats{}
	for rows.Next() {
		var stat domain.AdminUserRunStats
		if err := rows.Scan(
			&stat.UserID,
			&stat.Runs.Total, &stat.Runs.Last24h, &stat.Runs.Last7d, &stat.Runs.Last30d,
			&stat.Succeeded.Total, &stat.Succeeded.Last24h, &stat.Succeeded.Last7d, &stat.Succeeded.Last30d,
			&stat.Failed.Total, &stat.Failed.Last24h, &stat.Failed.Last7d, &stat.Failed.Last30d,
			&stat.Unfinished,
			&stat.LastActivityAt,
		); err != nil {
			return nil, err
		}
		stat.LastActivityAt = stat.LastActivityAt.UTC()
		stats = append(stats, stat)
	}
	return stats, rows.Err()
}

// AdminResourceStats aggregates resource-catalog accounting in the store,
// replacing a 100k-row ListResources scan per admin request.
func (s *PostgresStore) AdminResourceStats(ctx context.Context) (domain.AdminResourceStats, error) {
	stats := domain.AdminResourceStats{}
	err := s.pool.QueryRow(ctx, `
SELECT count(*) FILTER (WHERE status = 'active')::int,
  count(*) FILTER (WHERE status = 'deleted')::int,
  COALESCE(sum(size_bytes) FILTER (WHERE status = 'active'), 0)::bigint
FROM control_resources
`).Scan(&stats.ActiveResources, &stats.SoftDeletedResources, &stats.ActiveBytes)
	if err != nil {
		return domain.AdminResourceStats{}, err
	}
	rows, err := s.pool.Query(ctx, `
SELECT 'user' AS dimension, COALESCE(NULLIF(trim(owner_user_id), ''), 'local-user') AS owner, count(*)::int, COALESCE(sum(size_bytes), 0)::bigint
FROM control_resources WHERE status = 'active' GROUP BY 2
UNION ALL
SELECT 'org', trim(owner_org_id), count(*)::int, COALESCE(sum(size_bytes), 0)::bigint
FROM control_resources WHERE status = 'active' AND trim(COALESCE(owner_org_id, '')) <> '' GROUP BY 2
UNION ALL
SELECT 'project', trim(project_id), count(*)::int, COALESCE(sum(size_bytes), 0)::bigint
FROM control_resources WHERE status = 'active' AND trim(COALESCE(project_id, '')) <> '' GROUP BY 2
`)
	if err != nil {
		return domain.AdminResourceStats{}, err
	}
	defer rows.Close()
	for rows.Next() {
		var dimension string
		var owner domain.AdminResourceOwnerStats
		if err := rows.Scan(&dimension, &owner.Owner, &owner.Uploads, &owner.StorageBytes); err != nil {
			return domain.AdminResourceStats{}, err
		}
		switch dimension {
		case "user":
			stats.Users = append(stats.Users, owner)
		case "org":
			stats.Orgs = append(stats.Orgs, owner)
		case "project":
			stats.Projects = append(stats.Projects, owner)
		}
	}
	return stats, rows.Err()
}

// AdminUploadsByHour counts the files that arrived since a time, hour by hour.
func (s *PostgresStore) AdminUploadsByHour(ctx context.Context, since time.Time) ([]domain.AdminHourCount, error) {
	rows, err := s.pool.Query(ctx, `
SELECT date_trunc('hour', created_at AT TIME ZONE 'UTC') AS hour, count(*)::int
FROM control_resources WHERE created_at >= $1 GROUP BY 1 ORDER BY 1
`, timestamptz(since))
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	hours := []domain.AdminHourCount{}
	for rows.Next() {
		var hour domain.AdminHourCount
		if err := rows.Scan(&hour.Hour, &hour.Count); err != nil {
			return nil, err
		}
		hours = append(hours, hour)
	}
	return hours, rows.Err()
}

// AdminRunsByHour counts the runs that began since a time, hour by hour.
func (s *PostgresStore) AdminRunsByHour(ctx context.Context, since time.Time) ([]domain.AdminHourRuns, error) {
	rows, err := s.pool.Query(ctx, `
SELECT date_trunc('hour', created_at AT TIME ZONE 'UTC') AS hour,
  count(*)::int,
  count(*) FILTER (WHERE status = 'succeeded')::int,
  count(*) FILTER (WHERE status = 'failed')::int
FROM control_runs WHERE created_at >= $1 GROUP BY 1 ORDER BY 1
`, timestamptz(since))
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	hours := []domain.AdminHourRuns{}
	for rows.Next() {
		var hour domain.AdminHourRuns
		if err := rows.Scan(&hour.Hour, &hour.Runs, &hour.Succeeded, &hour.Failed); err != nil {
			return nil, err
		}
		hours = append(hours, hour)
	}
	return hours, rows.Err()
}

// AdminRunActivity sums up the events of each of these runs.
func (s *PostgresStore) AdminRunActivity(ctx context.Context, runIDs []string) (map[string]domain.AdminRunActivity, error) {
	rows, err := s.pool.Query(ctx, `
SELECT run.run_id,
  COALESCE(events, 0), COALESCE(deltas, 0), COALESCE(tool_calls, 0), COALESCE(artifacts, 0), COALESCE(heartbeats, 0),
  first_delta, first_tool_call, first_artifact,
  COALESCE(latest.event_kind, ''), latest.ts, latest.sequence_number,
  COALESCE(tool.payload->>'tool_name', ''), tool.ts,
  worker_id, lease_token, lease_expires_at, lease.created_at, lease.updated_at, clock_timestamp()
FROM unnest($1::text[]) AS run(run_id)
LEFT JOIN (
  SELECT run_id,
    count(*)::int AS events,
    count(*) FILTER (WHERE event_kind = 'message.delta')::int AS deltas,
    count(*) FILTER (WHERE event_kind = 'tool_call.started')::int AS tool_calls,
    count(*) FILTER (WHERE event_kind = 'artifact.created')::int AS artifacts,
    count(*) FILTER (WHERE event_kind = 'run.heartbeat')::int AS heartbeats,
    min(ts) FILTER (WHERE event_kind = 'message.delta') AS first_delta,
    min(ts) FILTER (WHERE event_kind = 'tool_call.started') AS first_tool_call,
    min(ts) FILTER (WHERE event_kind = 'artifact.created') AS first_artifact,
    max(sequence_number) AS last_event,
    max(sequence_number) FILTER (WHERE starts_with(event_kind, 'tool_call.')) AS last_tool_event
  FROM control_run_events WHERE run_id = ANY($1) GROUP BY run_id
) counted ON counted.run_id = run.run_id
LEFT JOIN control_run_events latest ON latest.run_id = run.run_id AND latest.sequence_number = last_event
LEFT JOIN control_run_events tool ON tool.run_id = run.run_id AND tool.sequence_number = last_tool_event
LEFT JOIN control_run_leases lease ON lease.run_id = run.run_id
`, runIDs)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	runs := make(map[string]domain.AdminRunActivity, len(runIDs))
	for rows.Next() {
		var (
			runID                     string
			run                       domain.AdminRunActivity
			workerID, token           pgtype.Text
			expires, created, updated pgtype.Timestamptz
			readAt                    time.Time
		)
		if err := rows.Scan(
			&runID,
			&run.EventCount, &run.MessageDeltaCount, &run.ToolCallCount, &run.ArtifactCount, &run.HeartbeatCount,
			&run.FirstDeltaAt, &run.FirstToolAt, &run.FirstArtifactAt,
			&run.LastEventKind, &run.LastEventAt, &run.LastEventSequence,
			&run.LastToolName, &run.LastToolAt,
			&workerID, &token, &expires, &created, &updated, &readAt,
		); err != nil {
			return nil, err
		}
		for _, at := range []*time.Time{run.FirstDeltaAt, run.FirstToolAt, run.FirstArtifactAt, run.LastEventAt, run.LastToolAt} {
			if at != nil {
				*at = at.UTC()
			}
		}
		if token.Valid {
			run.Lease = &domain.RunLeaseRecord{RunID: runID, Lease: domain.Lease{
				WorkerID: workerID.String, LeaseToken: token.String, LeaseExpiresAt: expires.Time.UTC(),
				CreatedAt: created.Time.UTC(), UpdatedAt: updated.Time.UTC(), ReadAt: readAt.UTC(),
			}}
		}
		runs[runID] = run
	}
	return runs, rows.Err()
}

// AdminToolUsage counts, for each tool, the runs that called it since a time. The most
// used comes first.
func (s *PostgresStore) AdminToolUsage(ctx context.Context, since time.Time) ([]domain.AdminToolUsage, error) {
	rows, err := s.pool.Query(ctx, `
SELECT called.tool, count(*)::int,
  count(*) FILTER (WHERE r.status = 'succeeded')::int,
  count(*) FILTER (WHERE r.status = 'failed')::int
FROM (
  SELECT DISTINCT run_id, payload->>'tool_name' AS tool
  FROM control_run_events
  WHERE event_kind = 'tool_call.started' AND ts >= $1
) called
JOIN control_runs r ON r.run_id = called.run_id
WHERE called.tool <> ''
GROUP BY called.tool ORDER BY 2 DESC, 1
`, timestamptz(since))
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	tools := []domain.AdminToolUsage{}
	for rows.Next() {
		var tool domain.AdminToolUsage
		if err := rows.Scan(&tool.ToolName, &tool.Runs, &tool.Succeeded, &tool.Failed); err != nil {
			return nil, err
		}
		tools = append(tools, tool)
	}
	return tools, rows.Err()
}

// AdminMetrics computes the value-proving ("platform value") metric set from
// existing run/message/token/artifact data. A "useful run" is a succeeded run
// that produced at least one artifact; user activity counts runs created plus
// user thread-messages, so engagement without a completed run still registers.
// Cost in currency is layered on by the handler from the configured price map.
func (s *PostgresStore) AdminMetrics(ctx context.Context, p domain.AdminMetricsParams) (domain.AdminMetrics, error) {
	rangeStart := timestamptz(p.RangeStart)
	metrics := domain.AdminMetrics{ActivationWindowDays: p.ActivationWindowDays}

	weekly, err := s.adminNorthStarWeekly(ctx, rangeStart)
	if err != nil {
		return domain.AdminMetrics{}, err
	}
	metrics.NorthStar.Weekly = weekly

	if err := s.pool.QueryRow(ctx, `SELECT count(*)::int FROM control_users WHERE created_at >= $1`, rangeStart).Scan(&metrics.NewUsers); err != nil {
		return domain.AdminMetrics{}, err
	}

	wauStart := timestamptz(p.Now.Add(-7 * 24 * time.Hour))
	mauStart := timestamptz(p.Now.Add(-28 * 24 * time.Hour))
	if err := s.pool.QueryRow(ctx, `
WITH active AS (
  SELECT user_id, created_at AS ts FROM control_runs WHERE created_at >= $2
  UNION ALL
  SELECT t.user_id, m.created_at FROM control_thread_messages m
    JOIN control_threads t ON t.thread_id = m.thread_id
   WHERE m.created_at >= $2 AND lower(m.role) = 'user'
)
SELECT count(DISTINCT user_id) FILTER (WHERE ts >= $1)::int, count(DISTINCT user_id)::int FROM active
`, wauStart, mauStart).Scan(&metrics.WAU, &metrics.MAU); err != nil {
		return domain.AdminMetrics{}, err
	}

	activationCutoff := timestamptz(p.Now.Add(-time.Duration(p.ActivationWindowDays) * 24 * time.Hour))
	if err := s.pool.QueryRow(ctx, `
WITH cohort AS (
  SELECT user_id, created_at FROM control_users WHERE created_at >= $1 AND created_at < $2
),
useful AS (
  SELECT user_id, min(created_at) AS first_useful
  FROM control_runs r
  WHERE r.status = 'succeeded' AND EXISTS (SELECT 1 FROM control_artifacts a WHERE a.run_id = r.run_id)
  GROUP BY user_id
)
SELECT
  count(*) FILTER (WHERE u.first_useful IS NOT NULL AND u.first_useful <= c.created_at + make_interval(days => $3))::int,
  count(*)::int
FROM cohort c LEFT JOIN useful u ON u.user_id = c.user_id
`, rangeStart, activationCutoff, p.ActivationWindowDays).Scan(&metrics.ActivationActivated, &metrics.ActivationCohort); err != nil {
		return domain.AdminMetrics{}, err
	}

	cohorts, err := s.adminRetentionCohorts(ctx, rangeStart, p.CohortMaxPeriods)
	if err != nil {
		return domain.AdminMetrics{}, err
	}
	metrics.RetentionCohorts = cohorts

	curve, err := s.adminPowerUserCurve(ctx, p.Now, p.PowerUserWindowDays, p.PowerUserThreshold)
	if err != nil {
		return domain.AdminMetrics{}, err
	}
	metrics.PowerUserCurve = curve

	funnel, err := s.adminActivationFunnel(ctx, rangeStart)
	if err != nil {
		return domain.AdminMetrics{}, err
	}
	metrics.Funnel = funnel

	if err := s.pool.QueryRow(ctx, `
SELECT
  count(*) FILTER (WHERE r.status = 'succeeded' AND EXISTS (SELECT 1 FROM control_artifacts a WHERE a.run_id = r.run_id))::int,
  count(*)::int
FROM control_runs r WHERE r.created_at >= $1
`, rangeStart).Scan(&metrics.UsefulRuns, &metrics.TotalRuns); err != nil {
		return domain.AdminMetrics{}, err
	}

	byModel, err := s.adminTokensByModel(ctx, rangeStart)
	if err != nil {
		return domain.AdminMetrics{}, err
	}
	metrics.TokensByModel = byModel

	daily, err := s.adminTokensDaily(ctx, timestamptz(p.CostSince))
	if err != nil {
		return domain.AdminMetrics{}, err
	}
	metrics.TokensDaily = daily

	return metrics, nil
}

func (s *PostgresStore) adminNorthStarWeekly(ctx context.Context, rangeStart pgtype.Timestamptz) ([]domain.AdminWeekPoint, error) {
	rows, err := s.pool.Query(ctx, `
SELECT date_trunc('week', r.created_at AT TIME ZONE 'UTC')::date AS wk, count(DISTINCT r.user_id)::int
FROM control_runs r
WHERE r.created_at >= $1
  AND r.status = 'succeeded'
  AND EXISTS (SELECT 1 FROM control_artifacts a WHERE a.run_id = r.run_id)
GROUP BY 1 ORDER BY 1
`, rangeStart)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	points := []domain.AdminWeekPoint{}
	for rows.Next() {
		var pt domain.AdminWeekPoint
		if err := rows.Scan(&pt.WeekStart, &pt.Value); err != nil {
			return nil, err
		}
		points = append(points, pt)
	}
	return points, rows.Err()
}

func (s *PostgresStore) adminRetentionCohorts(ctx context.Context, rangeStart pgtype.Timestamptz, maxPeriods int) ([]domain.AdminRetentionCohort, error) {
	sizeRows, err := s.pool.Query(ctx, `
SELECT date_trunc('week', created_at AT TIME ZONE 'UTC')::date AS cw, count(*)::int
FROM control_users WHERE created_at >= $1 GROUP BY 1 ORDER BY 1
`, rangeStart)
	if err != nil {
		return nil, err
	}
	defer sizeRows.Close()
	order := []time.Time{}
	cohortByWeek := map[time.Time]*domain.AdminRetentionCohort{}
	for sizeRows.Next() {
		var cw time.Time
		var size int
		if err := sizeRows.Scan(&cw, &size); err != nil {
			return nil, err
		}
		cohort := &domain.AdminRetentionCohort{CohortStart: cw, Size: size, Retained: make([]int, maxPeriods)}
		cohortByWeek[cw] = cohort
		order = append(order, cw)
	}
	if err := sizeRows.Err(); err != nil {
		return nil, err
	}

	retRows, err := s.pool.Query(ctx, `
WITH signup AS (
  SELECT user_id, date_trunc('week', created_at AT TIME ZONE 'UTC')::date AS cw
  FROM control_users WHERE created_at >= $1
),
activity AS (
  SELECT user_id, date_trunc('week', created_at AT TIME ZONE 'UTC')::date AS aw
    FROM control_runs WHERE created_at >= $1
  UNION
  SELECT t.user_id, date_trunc('week', m.created_at AT TIME ZONE 'UTC')::date
    FROM control_thread_messages m JOIN control_threads t ON t.thread_id = m.thread_id
   WHERE m.created_at >= $1 AND lower(m.role) = 'user'
)
SELECT s.cw, ((a.aw - s.cw) / 7)::int AS period, count(DISTINCT s.user_id)::int
FROM signup s JOIN activity a ON a.user_id = s.user_id AND a.aw >= s.cw
GROUP BY 1, 2 ORDER BY 1, 2
`, rangeStart)
	if err != nil {
		return nil, err
	}
	defer retRows.Close()
	for retRows.Next() {
		var cw time.Time
		var period, retained int
		if err := retRows.Scan(&cw, &period, &retained); err != nil {
			return nil, err
		}
		cohort, ok := cohortByWeek[cw]
		if !ok || period < 0 || period >= maxPeriods {
			continue
		}
		cohort.Retained[period] = retained
	}
	if err := retRows.Err(); err != nil {
		return nil, err
	}

	cohorts := make([]domain.AdminRetentionCohort, 0, len(order))
	for _, cw := range order {
		cohorts = append(cohorts, *cohortByWeek[cw])
	}
	return cohorts, nil
}

func (s *PostgresStore) adminPowerUserCurve(ctx context.Context, now time.Time, windowDays, threshold int) (domain.AdminPowerUserCurve, error) {
	since := timestamptz(now.Add(-time.Duration(windowDays) * 24 * time.Hour))
	rows, err := s.pool.Query(ctx, `
WITH active_days AS (
  SELECT user_id, count(DISTINCT d)::int AS days FROM (
    SELECT user_id, date_trunc('day', created_at AT TIME ZONE 'UTC')::date AS d
      FROM control_runs WHERE created_at >= $1
    UNION
    SELECT t.user_id, date_trunc('day', m.created_at AT TIME ZONE 'UTC')::date
      FROM control_thread_messages m JOIN control_threads t ON t.thread_id = m.thread_id
     WHERE m.created_at >= $1 AND lower(m.role) = 'user'
  ) x GROUP BY user_id
)
SELECT days, count(*)::int FROM active_days GROUP BY days ORDER BY days
`, since)
	if err != nil {
		return domain.AdminPowerUserCurve{}, err
	}
	defer rows.Close()
	usersByDaysActive := make(map[int]int, windowDays)
	for rows.Next() {
		var days, users int
		if err := rows.Scan(&days, &users); err != nil {
			return domain.AdminPowerUserCurve{}, err
		}
		usersByDaysActive[days] = users
	}
	if err := rows.Err(); err != nil {
		return domain.AdminPowerUserCurve{}, err
	}
	return powerUserCurve(windowDays, threshold, usersByDaysActive), nil
}

func powerUserCurve(windowDays, threshold int, usersByDaysActive map[int]int) domain.AdminPowerUserCurve {
	curve := domain.AdminPowerUserCurve{WindowDays: windowDays, PowerUserThreshold: threshold}
	for days := 1; days <= windowDays; days++ {
		curve.Buckets = append(curve.Buckets, domain.AdminPowerUserBucket{DaysActive: days, Users: usersByDaysActive[days]})
	}
	return curve
}

func (s *PostgresStore) adminActivationFunnel(ctx context.Context, rangeStart pgtype.Timestamptz) ([]domain.AdminFunnelStage, error) {
	var signedUp, startedRun, producedOutput, returned int
	err := s.pool.QueryRow(ctx, `
WITH cohort AS (
  SELECT user_id, date_trunc('week', created_at AT TIME ZONE 'UTC')::date AS cw
  FROM control_users WHERE created_at >= $1
),
runs AS (SELECT DISTINCT user_id FROM control_runs WHERE created_at >= $1),
useful AS (
  SELECT DISTINCT user_id FROM control_runs r
  WHERE r.created_at >= $1 AND r.status = 'succeeded'
    AND EXISTS (SELECT 1 FROM control_artifacts a WHERE a.run_id = r.run_id)
),
activity AS (
  SELECT user_id, date_trunc('week', created_at AT TIME ZONE 'UTC')::date AS aw
    FROM control_runs WHERE created_at >= $1
  UNION
  SELECT t.user_id, date_trunc('week', m.created_at AT TIME ZONE 'UTC')::date
    FROM control_thread_messages m JOIN control_threads t ON t.thread_id = m.thread_id
   WHERE m.created_at >= $1 AND lower(m.role) = 'user'
),
returned AS (
  SELECT DISTINCT s.user_id FROM cohort s
  JOIN activity a ON a.user_id = s.user_id AND a.aw > s.cw
)
SELECT
  (SELECT count(*) FROM cohort)::int,
  (SELECT count(*) FROM cohort c WHERE c.user_id IN (SELECT user_id FROM runs))::int,
  (SELECT count(*) FROM cohort c WHERE c.user_id IN (SELECT user_id FROM useful))::int,
  (SELECT count(*) FROM returned)::int
`, rangeStart).Scan(&signedUp, &startedRun, &producedOutput, &returned)
	if err != nil {
		return nil, err
	}
	return activationFunnel(signedUp, startedRun, producedOutput, returned), nil
}

func activationFunnel(signedUp, startedRun, producedOutput, returned int) []domain.AdminFunnelStage {
	return []domain.AdminFunnelStage{
		{Stage: "Signed up", Users: signedUp},
		{Stage: "Started a run", Users: startedRun},
		{Stage: "Produced an output", Users: producedOutput},
		{Stage: "Returned and ran again", Users: returned},
	}
}

func (s *PostgresStore) adminTokensByModel(ctx context.Context, rangeStart pgtype.Timestamptz) ([]domain.AdminModelTokens, error) {
	rows, err := s.pool.Query(ctx, `
SELECT model,
  COALESCE(sum(input_tokens), 0)::bigint,
  COALESCE(sum(output_tokens), 0)::bigint,
  COALESCE(sum(total_tokens), 0)::bigint,
  count(DISTINCT run_id)::int
FROM control_run_token_usage WHERE occurred_at >= $1 GROUP BY model ORDER BY 4 DESC
`, rangeStart)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []domain.AdminModelTokens{}
	for rows.Next() {
		var m domain.AdminModelTokens
		if err := rows.Scan(&m.Model, &m.InputTokens, &m.OutputTokens, &m.TotalTokens, &m.Runs); err != nil {
			return nil, err
		}
		out = append(out, m)
	}
	return out, rows.Err()
}

func (s *PostgresStore) adminTokensDaily(ctx context.Context, since pgtype.Timestamptz) ([]domain.AdminDayModelTokens, error) {
	rows, err := s.pool.Query(ctx, `
SELECT day, model,
  COALESCE(sum(input_tokens), 0)::bigint,
  COALESCE(sum(output_tokens), 0)::bigint,
  COALESCE(sum(total_tokens), 0)::bigint
FROM control_run_token_usage WHERE day >= $1::date GROUP BY day, model ORDER BY day
`, since)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []domain.AdminDayModelTokens{}
	for rows.Next() {
		var d domain.AdminDayModelTokens
		if err := rows.Scan(&d.Day, &d.Model, &d.InputTokens, &d.OutputTokens, &d.TotalTokens); err != nil {
			return nil, err
		}
		out = append(out, d)
	}
	return out, rows.Err()
}
