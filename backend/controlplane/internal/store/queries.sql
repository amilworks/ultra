-- name: CreateThread :one
INSERT INTO control_threads (thread_id, user_id, title, status, created_at, updated_at, latest_run_id, checkpoint_id, summary, metadata)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
RETURNING *;

-- name: GetThread :one
SELECT * FROM control_threads WHERE thread_id = $1;

-- name: GetThreadForUser :one
SELECT * FROM control_threads WHERE thread_id = $1 AND user_id = $2;

-- name: CountThreads :one
SELECT COUNT(*) FROM control_threads
WHERE ($1::text = '' OR status = $1);

-- name: CountThreadsForUser :one
SELECT COUNT(*) FROM control_threads
WHERE user_id = $1
  AND ($2::text = '' OR status = $2);

-- name: ListThreads :many
SELECT * FROM control_threads
WHERE ($1::text = '' OR status = $1)
ORDER BY updated_at DESC, thread_id ASC
LIMIT $2 OFFSET $3;

-- name: ListThreadsForUser :many
SELECT * FROM control_threads
WHERE user_id = $1
  AND ($2::text = '' OR status = $2)
ORDER BY updated_at DESC, thread_id ASC
LIMIT $3 OFFSET $4;

-- name: LockThread :one
SELECT * FROM control_threads WHERE thread_id = $1 FOR UPDATE;

-- name: UpdateThreadForUser :one
UPDATE control_threads
SET title = COALESCE(sqlc.narg(title), title),
    metadata = COALESCE(metadata, '{}'::jsonb) || sqlc.arg(metadata)::jsonb,
    updated_at = sqlc.arg(updated_at)
WHERE thread_id = sqlc.arg(thread_id)
  AND user_id = sqlc.arg(user_id)
  AND status <> 'deleted'
RETURNING *;

-- name: SetThreadTitle :one
UPDATE control_threads
SET title = $2, metadata = $3, updated_at = $4
WHERE thread_id = $1
RETURNING *;

-- name: InsertThreadMessage :one
INSERT INTO control_thread_messages (message_id, thread_id, role, content, created_at, metadata, run_id)
VALUES ($1, $2, $3, $4, $5, $6, $7)
RETURNING *;

-- name: ListThreadMessages :many
SELECT * FROM control_thread_messages WHERE thread_id = $1 ORDER BY created_at ASC;

-- name: ListThreadMessagesForUser :many
SELECT m.*
FROM control_thread_messages m
JOIN control_threads t ON t.thread_id = m.thread_id
WHERE m.thread_id = $1
  AND t.user_id = $2
  AND m.removed_at IS NULL
ORDER BY m.created_at ASC;

-- name: RemoveThreadMessages :exec
UPDATE control_thread_messages
SET removed_at = @removed_at
WHERE thread_id = @thread_id AND message_id = ANY(@message_ids::text[]) AND removed_at IS NULL;

-- name: CreateRun :one
INSERT INTO control_runs (run_id, thread_id, user_id, goal, status, workflow_kind, mode, created_at, updated_at, metadata)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
RETURNING *;

-- name: SetThreadLatestRun :exec
UPDATE control_threads SET latest_run_id = $2, updated_at = $3 WHERE thread_id = $1;

-- name: GetRun :one
SELECT * FROM control_runs WHERE run_id = $1;

-- name: GetRunForUser :one
SELECT * FROM control_runs WHERE run_id = $1 AND user_id = $2;

-- name: FindRunByIdempotencyKey :one
SELECT * FROM control_runs
WHERE thread_id = sqlc.arg(thread_id)
  AND user_id = sqlc.arg(user_id)
  AND metadata->>'idempotency_key' = sqlc.arg(idempotency_key)::text
ORDER BY created_at ASC
LIMIT 1;

-- name: LockRun :one
SELECT * FROM control_runs WHERE run_id = $1 FOR UPDATE;

-- name: CompleteRun :one
UPDATE control_runs
SET status = 'succeeded',
    response_text = $2,
    error = NULL,
    updated_at = $3,
    completed_at = $3
WHERE run_id = $1
  AND status NOT IN ('succeeded', 'failed', 'canceled')
RETURNING *;

-- name: SetMissingRunResponse :one
UPDATE control_runs
SET response_text = $2,
    updated_at = $3
WHERE run_id = $1
  AND status = 'succeeded'
  AND COALESCE(response_text, '') = ''
RETURNING *;

-- name: ListRuns :many
SELECT * FROM control_runs
WHERE (sqlc.arg(user_id)::text = '' OR user_id = sqlc.arg(user_id))
  AND (sqlc.arg(status)::text = '' OR status = sqlc.arg(status))
  AND (sqlc.arg(query)::text = ''
    OR strpos(lower(goal), lower(sqlc.arg(query))) > 0
    OR strpos(lower(run_id), lower(sqlc.arg(query))) > 0)
ORDER BY updated_at DESC, run_id ASC
LIMIT sqlc.arg(page_limit) OFFSET sqlc.arg(page_offset);

-- name: UpdateRunStatus :one
UPDATE control_runs
SET status = $2,
    response_text = NULLIF($3, ''),
    error = NULLIF($4, ''),
    updated_at = $5,
    started_at = CASE WHEN $2 = 'running' AND started_at IS NULL THEN $5 ELSE started_at END,
    completed_at = CASE WHEN $2 IN ('succeeded', 'failed', 'canceled') THEN $5 ELSE completed_at END
WHERE run_id = $1
  AND status NOT IN ('succeeded', 'failed', 'canceled')
RETURNING *;

-- name: GetRunEvent :one
SELECT * FROM control_run_events WHERE event_id = $1;

-- name: CreateArtifact :one
INSERT INTO control_artifacts (
  artifact_id, run_id, thread_id, kind, path, source_path, preview_path, title,
  result_group_id, mime_type, size_bytes, sha256, storage_uri, tool_name, category,
  created_at, updated_at, metadata
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18)
RETURNING *;

-- name: ListRunArtifactsForUser :many
SELECT a.*
FROM control_artifacts a
JOIN control_runs r ON r.run_id = a.run_id
WHERE a.run_id = $1
  AND r.user_id = $2
ORDER BY a.created_at DESC, a.artifact_id ASC
LIMIT $3;

-- name: GetArtifact :one
SELECT * FROM control_artifacts WHERE artifact_id = $1;

-- name: GetArtifactForUser :one
SELECT a.*
FROM control_artifacts a
JOIN control_runs r ON r.run_id = a.run_id
WHERE a.artifact_id = $1
  AND r.user_id = $2;

-- name: UpsertResource :one
INSERT INTO control_resources (
  resource_id, owner_user_id, owner_org_id, owner_role, original_name, content_type,
  size_bytes, sha256, storage_uri, storage_path, source_type, resource_kind,
  source_uri, project_id, status, created_at, updated_at, deleted_at, retention_expires_at, metadata
)
SELECT
  $1, $2, $3, $4, $5, $6,
  $7, $8, $9, $10, $11, $12,
  $13, $14, $15, $16, $17, $18, $19, $20
WHERE NOT EXISTS (
  SELECT 1 FROM control_resource_purge_tombstones WHERE resource_id = $1
)
ON CONFLICT (resource_id) DO UPDATE SET
  owner_user_id = EXCLUDED.owner_user_id,
  owner_org_id = EXCLUDED.owner_org_id,
  owner_role = EXCLUDED.owner_role,
  original_name = EXCLUDED.original_name,
  content_type = EXCLUDED.content_type,
  size_bytes = EXCLUDED.size_bytes,
  sha256 = EXCLUDED.sha256,
  storage_uri = EXCLUDED.storage_uri,
  storage_path = EXCLUDED.storage_path,
  source_type = EXCLUDED.source_type,
  resource_kind = EXCLUDED.resource_kind,
  source_uri = EXCLUDED.source_uri,
  project_id = EXCLUDED.project_id,
  status = EXCLUDED.status,
  updated_at = EXCLUDED.updated_at,
  deleted_at = EXCLUDED.deleted_at,
  retention_expires_at = EXCLUDED.retention_expires_at,
  metadata = EXCLUDED.metadata
WHERE control_resources.status = 'active'
  AND EXCLUDED.status = 'active'
  AND control_resources.owner_user_id = EXCLUDED.owner_user_id
  AND control_resources.owner_org_id IS NOT DISTINCT FROM EXCLUDED.owner_org_id
RETURNING *;

-- name: GetResourceForOwner :one
SELECT *
FROM control_resources
WHERE resource_id = $1
  AND owner_user_id = $2
  AND (COALESCE(owner_org_id, '') = '' OR owner_org_id = $3);

-- name: ListResources :many
SELECT *
FROM control_resources
ORDER BY created_at DESC, resource_id ASC
LIMIT $1 OFFSET $2;

-- name: ListResourceLifecycleFenceCandidates :many
SELECT *
FROM control_resources
WHERE status IN ('deleted', 'purging', 'retention_blocked')
  AND resource_id COLLATE "C" > (sqlc.arg(after_resource_id)::text COLLATE "C")
ORDER BY resource_id COLLATE "C" ASC
LIMIT sqlc.arg(page_limit);

-- name: GetResourceLifecycleStatus :one
SELECT status
FROM control_resources
WHERE resource_id = $1;

-- name: SoftDeleteResourceForUser :one
UPDATE control_resources
SET status = 'deleted',
    deleted_at = $4,
    retention_expires_at = $5,
    updated_at = $4
WHERE resource_id = $1
  AND owner_user_id = $2
  AND (COALESCE(owner_org_id, '') = '' OR owner_org_id = $3)
  AND status = 'active'
RETURNING *;

-- name: RestoreResourceForUser :one
UPDATE control_resources
SET status = 'active',
    deleted_at = NULL,
    retention_expires_at = NULL,
    updated_at = $4
WHERE resource_id = $1
  AND owner_user_id = $2
  AND (COALESCE(owner_org_id, '') = '' OR owner_org_id = $3)
  AND status = 'deleted'
  AND retention_expires_at IS NOT NULL
  AND retention_expires_at > clock_timestamp()
RETURNING *;

-- name: ResourceStorageStats :one
SELECT count(*)::bigint AS total_resources, COALESCE(sum(size_bytes), 0)::bigint AS total_bytes
FROM control_resources
WHERE status = 'active';

-- name: CreateResourceEvent :one
INSERT INTO control_resource_events (
  event_id, resource_id, actor_user_id, actor_org_id, event_type, ts, metadata
)
VALUES ($1, $2, $3, $4, $5, $6, $7)
RETURNING *;

-- name: ListResourceEvents :many
SELECT *
FROM control_resource_events
WHERE resource_id = $1
ORDER BY ts DESC, event_id ASC
LIMIT $2;

-- name: AppendUploadSessionEvent :one
INSERT INTO control_upload_session_events (
  event_id, session_id, actor_user_id, actor_org_id, event_type, ts, metadata
)
VALUES ($1, $2, $3, $4, $5, $6, $7)
RETURNING *;

-- name: ListUploadSessionEvents :many
SELECT *
FROM control_upload_session_events
WHERE session_id = $1
ORDER BY ts DESC, event_id ASC
LIMIT $2;

-- name: CreateUploadSession :one
INSERT INTO control_upload_sessions (
  session_id, owner_user_id, owner_org_id, owner_role, project_id, source_type, status,
  total_bytes, bytes_received, bytes_verified, bytes_committed,
  idempotency_key, browser_fingerprint, error, created_at, updated_at, completed_at, metadata
)
VALUES (
  $1, $2, $3, $4, $5, $6, $7,
  $8, $9, $10, $11,
  $12, $13, $14, $15, $16, $17, $18
)
RETURNING *;

-- name: GetUploadSessionForUser :one
SELECT *
FROM control_upload_sessions
WHERE session_id = $1
  AND owner_user_id = $2
  AND (COALESCE(owner_org_id, '') = '' OR owner_org_id = $3);

-- name: GetUploadSessionByIdempotencyKey :one
SELECT *
FROM control_upload_sessions
WHERE owner_user_id = $1
  AND COALESCE(owner_org_id, '') = COALESCE($2::text, '')
  AND idempotency_key = $3
ORDER BY created_at DESC
LIMIT 1;

-- name: UpdateUploadSession :one
UPDATE control_upload_sessions
SET status = $4,
    error = $5,
    updated_at = $6,
    completed_at = $7,
    metadata = $8
WHERE session_id = $1
  AND owner_user_id = $2
  AND (COALESCE(owner_org_id, '') = '' OR owner_org_id = $3)
RETURNING *;

-- name: UpsertUploadSessionFiles :batchone
INSERT INTO control_upload_session_files (
  session_id, file_token, resource_id, original_name, relative_path, content_type,
  size_bytes, declared_sha256, computed_sha256, status, error, created_at, updated_at, completed_at, metadata
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15)
ON CONFLICT (session_id, file_token) DO UPDATE SET
  resource_id = EXCLUDED.resource_id,
  original_name = EXCLUDED.original_name,
  relative_path = EXCLUDED.relative_path,
  content_type = EXCLUDED.content_type,
  size_bytes = EXCLUDED.size_bytes,
  declared_sha256 = EXCLUDED.declared_sha256,
  computed_sha256 = EXCLUDED.computed_sha256,
  status = EXCLUDED.status,
  error = EXCLUDED.error,
  updated_at = EXCLUDED.updated_at,
  completed_at = EXCLUDED.completed_at,
  metadata = EXCLUDED.metadata
RETURNING *;

-- name: ListUploadSessionFiles :many
SELECT *
FROM control_upload_session_files
WHERE session_id = $1
ORDER BY file_token ASC;

-- name: ListUploadedFiles :many
SELECT sqlc.embed(file),
  COALESCE(resource.status, '')::text AS resource_status,
  COALESCE(resource.storage_uri, '')::text AS storage_uri,
  COALESCE(resource.storage_path, '')::text AS storage_path
FROM control_upload_session_files AS file
LEFT JOIN control_resources AS resource ON resource.resource_id = file.resource_id
WHERE file.session_id = $1
ORDER BY file.file_token ASC;

-- name: GetUploadSessionFile :one
SELECT *
FROM control_upload_session_files
WHERE session_id = $1
  AND file_token = $2;

-- name: UpsertUploadChunk :one
INSERT INTO control_upload_chunks (
  session_id, file_token, chunk_index, byte_offset, size_bytes, sha256, status,
  storage_uri, received_at, verified_at, error, metadata
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
ON CONFLICT (session_id, file_token, chunk_index) DO UPDATE SET
  byte_offset = EXCLUDED.byte_offset,
  size_bytes = EXCLUDED.size_bytes,
  sha256 = EXCLUDED.sha256,
  status = EXCLUDED.status,
  storage_uri = EXCLUDED.storage_uri,
  received_at = EXCLUDED.received_at,
  verified_at = EXCLUDED.verified_at,
  error = EXCLUDED.error,
  metadata = EXCLUDED.metadata
WHERE control_upload_chunks.status <> 'verified'
   OR (
    control_upload_chunks.byte_offset = EXCLUDED.byte_offset
    AND control_upload_chunks.size_bytes = EXCLUDED.size_bytes
    AND lower(control_upload_chunks.sha256) = lower(EXCLUDED.sha256)
  )
RETURNING *;

-- name: ListUploadChunks :many
SELECT *
FROM control_upload_chunks
WHERE session_id = $1
  AND file_token = $2
ORDER BY chunk_index ASC;

-- name: ListUploadSessionChunks :many
SELECT *
FROM control_upload_chunks
WHERE session_id = $1
ORDER BY file_token ASC, chunk_index ASC;

-- name: GetUploadSessionTotals :one
SELECT
  bytes_received,
  bytes_verified,
  bytes_committed,
  COALESCE((
    SELECT bool_and(control_upload_session_files.status = 'completed') FROM control_upload_session_files
    WHERE control_upload_session_files.session_id = s.session_id
  ), false)::boolean AS all_complete
FROM control_upload_sessions AS s
WHERE s.session_id = $1;

-- name: UploadSessionOperationalMetrics :one
SELECT
  COUNT(*)::bigint AS total,
  COUNT(*) FILTER (WHERE status = 'active')::bigint AS active,
  COUNT(*) FILTER (WHERE status = 'paused')::bigint AS paused,
  COUNT(*) FILTER (WHERE status = 'completed')::bigint AS completed,
  COUNT(*) FILTER (WHERE status = 'failed')::bigint AS failed,
  COUNT(*) FILTER (WHERE status IN ('canceled', 'cancelled'))::bigint AS canceled,
  COUNT(*) FILTER (
    WHERE status NOT IN ('active', 'paused', 'completed', 'failed', 'canceled', 'cancelled')
  )::bigint AS other,
  COALESCE(SUM(total_bytes), 0)::bigint AS bytes_total,
  COALESCE(SUM(bytes_received), 0)::bigint AS bytes_received,
  COALESCE(SUM(bytes_verified), 0)::bigint AS bytes_verified,
  COALESCE(SUM(bytes_committed), 0)::bigint AS bytes_committed
FROM control_upload_sessions;

-- name: FindActiveResourceByShaForUser :one
SELECT *
FROM control_resources
WHERE owner_user_id = $1
  AND (COALESCE(owner_org_id, '') = '' OR owner_org_id = $2)
  AND sha256 = $3
  AND size_bytes = $4
  AND status = 'active'
ORDER BY created_at DESC, resource_id ASC
LIMIT 1;
