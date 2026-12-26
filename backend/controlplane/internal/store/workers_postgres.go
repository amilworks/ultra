package store

import (
	"context"
	"errors"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func (s *PostgresStore) UpsertWorkerHeartbeat(ctx context.Context, input domain.UpsertWorkerHeartbeatInput) (domain.WorkerHeartbeatRecord, error) {
	workerID := strings.TrimSpace(input.WorkerID)
	if workerID == "" {
		return domain.WorkerHeartbeatRecord{}, ErrConflict
	}
	workerKind := strings.TrimSpace(input.WorkerKind)
	if workerKind == "" {
		workerKind = "worker"
	}
	status := strings.TrimSpace(input.Status)
	if status == "" {
		status = "alive"
	}
	// Like the leases, the time is that of the database.
	row := s.pool.QueryRow(ctx, `
INSERT INTO control_worker_heartbeats (
  worker_id, worker_kind, status, current_run_id, hostname, version,
  started_at, last_heartbeat_at, updated_at, metadata
)
VALUES ($1, $2, $3, NULLIF($4, ''), NULLIF($5, ''), NULLIF($6, ''),
        COALESCE($7, $8, clock_timestamp()), COALESCE($8, clock_timestamp()), clock_timestamp(), $9)
ON CONFLICT (worker_id) DO UPDATE
SET worker_kind = EXCLUDED.worker_kind,
    status = EXCLUDED.status,
    current_run_id = EXCLUDED.current_run_id,
    hostname = EXCLUDED.hostname,
    version = EXCLUDED.version,
    started_at = control_worker_heartbeats.started_at,
    last_heartbeat_at = EXCLUDED.last_heartbeat_at,
    updated_at = EXCLUDED.updated_at,
    metadata = EXCLUDED.metadata
RETURNING `+workerHeartbeatColumns,
		workerID,
		workerKind,
		status,
		strings.TrimSpace(input.CurrentRunID),
		strings.TrimSpace(input.Hostname),
		strings.TrimSpace(input.Version),
		nullableTimestamptz(input.StartedAt),
		nullableTimestamptz(input.LastHeartbeatAt),
		jsonBytes(input.Metadata),
	)
	return scanWorkerHeartbeat(row)
}

func (s *PostgresStore) ListWorkerHeartbeats(ctx context.Context, limit int) ([]domain.WorkerHeartbeatRecord, error) {
	return queryRecords(ctx, s.pool, scanWorkerHeartbeat, `
SELECT `+workerHeartbeatColumns+`
FROM control_worker_heartbeats
ORDER BY last_heartbeat_at DESC, worker_id ASC
LIMIT $1`, limit32(limit, accountPageSize))
}

func (s *PostgresStore) GetWorkerHeartbeat(ctx context.Context, workerID string) (domain.WorkerHeartbeatRecord, bool, error) {
	worker, err := scanWorkerHeartbeat(s.pool.QueryRow(ctx, `
SELECT `+workerHeartbeatColumns+`
FROM control_worker_heartbeats
WHERE worker_id = $1`, strings.TrimSpace(workerID)))
	if err == nil {
		return worker, true, nil
	}
	if errors.Is(err, ErrNotFound) {
		return domain.WorkerHeartbeatRecord{}, false, nil
	}
	return domain.WorkerHeartbeatRecord{}, false, err
}

func scanWorkerHeartbeat(row scanner) (domain.WorkerHeartbeatRecord, error) {
	var worker domain.WorkerHeartbeatRecord
	var metadata []byte
	if err := row.Scan(
		&worker.WorkerID,
		&worker.WorkerKind,
		&worker.Status,
		&worker.CurrentRunID,
		&worker.Hostname,
		&worker.Version,
		&worker.StartedAt,
		&worker.LastHeartbeatAt,
		&worker.UpdatedAt,
		&metadata,
		&worker.ReadAt,
	); err != nil {
		return domain.WorkerHeartbeatRecord{}, mapPgError(err)
	}
	worker.StartedAt = worker.StartedAt.UTC()
	worker.LastHeartbeatAt = worker.LastHeartbeatAt.UTC()
	worker.UpdatedAt = worker.UpdatedAt.UTC()
	worker.Metadata = jsonMap(metadata)
	return worker, nil
}
