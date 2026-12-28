package store

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store/sqlc"
	"github.com/jackc/pgx/v5"
)

func (s *PostgresStore) CreateUploadSession(ctx context.Context, input domain.CreateUploadSessionInput) (domain.UploadSessionRecord, error) {
	sessionID := strings.TrimSpace(input.SessionID)
	if sessionID == "" {
		sessionID = domain.NewID("upload_session")
	}
	ownerUserID := strings.TrimSpace(input.OwnerUserID)
	if ownerUserID == "" {
		ownerUserID = "local-user"
	}
	sourceType := strings.TrimSpace(input.SourceType)
	if sourceType == "" {
		sourceType = "upload"
	}
	status := strings.TrimSpace(input.Status)
	if status == "" {
		status = "active"
	}
	now := domain.Now()
	createdAt := input.CreatedAt
	if createdAt.IsZero() {
		createdAt = now
	}
	updatedAt := input.UpdatedAt
	if updatedAt.IsZero() {
		updatedAt = now
	}
	row, err := s.queries.CreateUploadSession(ctx, sqlc.CreateUploadSessionParams{
		SessionID:          sessionID,
		OwnerUserID:        ownerUserID,
		OwnerOrgID:         nullableText(input.OwnerOrgID),
		OwnerRole:          nullableText(input.OwnerRole),
		ProjectID:          nullableText(input.ProjectID),
		SourceType:         sourceType,
		Status:             status,
		TotalBytes:         input.TotalBytes,
		BytesReceived:      input.BytesReceived,
		BytesVerified:      input.BytesVerified,
		BytesCommitted:     input.BytesCommitted,
		IdempotencyKey:     nullableText(input.IdempotencyKey),
		BrowserFingerprint: nullableText(input.BrowserFingerprint),
		Error:              nullableText(input.Error),
		CreatedAt:          timestamptz(createdAt),
		UpdatedAt:          timestamptz(updatedAt),
		CompletedAt:        nullableTimestamptz(input.CompletedAt),
		Metadata:           jsonBytes(input.Metadata),
	})
	if err != nil {
		return domain.UploadSessionRecord{}, mapPgError(err)
	}
	return uploadSessionFromRow(row), nil
}

func (s *PostgresStore) GetUploadSessionForUser(ctx context.Context, sessionID string, userID string, orgID string) (domain.UploadSessionRecord, error) {
	row, err := s.queries.GetUploadSessionForUser(ctx, sqlc.GetUploadSessionForUserParams{
		SessionID:   strings.TrimSpace(sessionID),
		OwnerUserID: strings.TrimSpace(userID),
		OwnerOrgID:  nullableText(orgID),
	})
	if err != nil {
		return domain.UploadSessionRecord{}, mapPgError(err)
	}
	return uploadSessionFromRow(row), nil
}

func (s *PostgresStore) GetUploadSessionByIdempotencyKeyForUser(ctx context.Context, idempotencyKey string, userID string, orgID string) (domain.UploadSessionRecord, error) {
	row, err := s.queries.GetUploadSessionByIdempotencyKey(ctx, sqlc.GetUploadSessionByIdempotencyKeyParams{
		OwnerUserID:    strings.TrimSpace(userID),
		Column2:        strings.TrimSpace(orgID),
		IdempotencyKey: nullableText(idempotencyKey),
	})
	if err != nil {
		return domain.UploadSessionRecord{}, mapPgError(err)
	}
	return uploadSessionFromRow(row), nil
}

// ClearUploadSessionIdempotencyKey nulls a session's idempotency_key so a re-upload of
// the same content can claim a fresh session (the partial unique index excludes empty
// keys). A no-op if the session does not exist.
func (s *PostgresStore) ClearUploadSessionIdempotencyKey(ctx context.Context, sessionID string) error {
	_, err := s.pool.Exec(ctx,
		`UPDATE control_upload_sessions SET idempotency_key = NULL, updated_at = now() WHERE session_id = $1`,
		strings.TrimSpace(sessionID),
	)
	if err != nil {
		return mapPgError(err)
	}
	return nil
}

// UpdateUploadSession changes an upload that is open. One that is over stays as it is, so a cancel and the last file
// cannot undo each other.
func (s *PostgresStore) UpdateUploadSession(ctx context.Context, input domain.UpdateUploadSessionInput) (domain.UploadSessionRecord, error) {
	updatedAt := input.UpdatedAt
	if updatedAt.IsZero() {
		updatedAt = domain.Now()
	}
	row, err := s.queries.UpdateUploadSession(ctx, sqlc.UpdateUploadSessionParams{
		SessionID:   strings.TrimSpace(input.SessionID),
		OwnerUserID: strings.TrimSpace(input.OwnerUserID),
		OwnerOrgID:  nullableText(input.OwnerOrgID),
		Status:      strings.TrimSpace(input.Status),
		Error:       nullableText(input.Error),
		UpdatedAt:   timestamptz(updatedAt),
		CompletedAt: nullableTimestamptz(input.CompletedAt),
		Metadata:    jsonBytes(input.Metadata),
	})
	if errors.Is(err, pgx.ErrNoRows) {
		if _, err = s.GetUploadSessionForUser(ctx, input.SessionID, input.OwnerUserID, input.OwnerOrgID); err == nil {
			err = errUploadOver
		}
		return domain.UploadSessionRecord{}, err
	}
	if err != nil {
		return domain.UploadSessionRecord{}, mapPgError(err)
	}
	return uploadSessionFromRow(row), nil
}

// UpsertUploadSessionFile writes the state of a file. One that is completed stays completed.
func (s *PostgresStore) UpsertUploadSessionFile(ctx context.Context, input domain.UpsertUploadSessionFileInput) (domain.UploadSessionFileRecord, error) {
	var file domain.UploadSessionFileRecord
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		if err := lockUploadTx(ctx, tx, input.SessionID); err != nil {
			return err
		}
		var previousStatus string
		var previousSize int64
		err := tx.QueryRow(ctx, `
SELECT status, size_bytes
FROM control_upload_session_files
WHERE session_id = $1 AND file_token = $2`,
			strings.TrimSpace(input.SessionID),
			strings.TrimSpace(input.FileToken),
		).Scan(&previousStatus, &previousSize)
		if err != nil && !errors.Is(err, pgx.ErrNoRows) {
			return err
		}
		if takesBackUploadFile(previousStatus, input.Status) {
			return errUploadFileCompleted
		}
		files, err := s.upsertUploadFilesTx(ctx, tx, []domain.UpsertUploadSessionFileInput{input})
		if err != nil {
			return err
		}
		file = files[0]
		change := uploadFileProgress(file.Status, file.SizeBytes).minus(uploadFileProgress(previousStatus, previousSize))
		return addUploadProgressTx(ctx, tx, file.SessionID, change, file.UpdatedAt)
	})
	if err != nil {
		return domain.UploadSessionFileRecord{}, err
	}
	return file, nil
}

func (s *PostgresStore) CreateUploadSessionFiles(ctx context.Context, inputs []domain.UpsertUploadSessionFileInput) ([]domain.UploadSessionFileRecord, error) {
	if len(inputs) == 0 {
		return []domain.UploadSessionFileRecord{}, nil
	}
	var files []domain.UploadSessionFileRecord
	err := s.inTx(ctx, func(tx pgx.Tx) (err error) {
		files, err = s.upsertUploadFilesTx(ctx, tx, inputs)
		return err
	})
	if err != nil {
		return nil, err
	}
	return files, nil
}

// upsertUploadFilesTx sends all files at once: an upload can have thousands of them.
func (s *PostgresStore) upsertUploadFilesTx(ctx context.Context, tx pgx.Tx, inputs []domain.UpsertUploadSessionFileInput) ([]domain.UploadSessionFileRecord, error) {
	now := domain.Now()
	params := make([]sqlc.UpsertUploadSessionFilesParams, 0, len(inputs))
	for _, input := range inputs {
		params = append(params, sqlc.UpsertUploadSessionFilesParams{
			SessionID:      strings.TrimSpace(input.SessionID),
			FileToken:      strings.TrimSpace(input.FileToken),
			ResourceID:     nullableText(input.ResourceID),
			OriginalName:   strings.TrimSpace(input.OriginalName),
			RelativePath:   nullableText(input.RelativePath),
			ContentType:    nullableText(input.ContentType),
			SizeBytes:      input.SizeBytes,
			DeclaredSha256: nullableText(input.DeclaredSHA256),
			ComputedSha256: nullableText(input.ComputedSHA256),
			Status:         textOr(input.Status, "active"),
			Error:          nullableText(input.Error),
			CreatedAt:      timestamptz(timeOr(input.CreatedAt, now)),
			UpdatedAt:      timestamptz(timeOr(input.UpdatedAt, now)),
			CompletedAt:    nullableTimestamptz(input.CompletedAt),
			Metadata:       jsonBytes(input.Metadata),
		})
	}
	files := make([]domain.UploadSessionFileRecord, 0, len(inputs))
	var failed error
	s.queries.WithTx(tx).UpsertUploadSessionFiles(ctx, params).QueryRow(func(_ int, row sqlc.ControlUploadSessionFile, err error) {
		if failed == nil {
			failed = err
		}
		files = append(files, uploadSessionFileFromRow(row))
	})
	return files, failed
}

func (s *PostgresStore) ListUploadSessionFiles(ctx context.Context, sessionID string) ([]domain.UploadSessionFileRecord, error) {
	rows, err := s.queries.ListUploadSessionFiles(ctx, strings.TrimSpace(sessionID))
	if err != nil {
		return nil, err
	}
	files := make([]domain.UploadSessionFileRecord, 0, len(rows))
	for _, row := range rows {
		files = append(files, uploadSessionFileFromRow(row))
	}
	return files, nil
}

// ListUploadedFiles returns the files of an upload with what the catalog says about the resources they became.
func (s *PostgresStore) ListUploadedFiles(ctx context.Context, sessionID string) ([]domain.UploadedFile, error) {
	rows, err := s.queries.ListUploadedFiles(ctx, strings.TrimSpace(sessionID))
	if err != nil {
		return nil, mapPgError(err)
	}
	files := make([]domain.UploadedFile, 0, len(rows))
	for _, row := range rows {
		files = append(files, domain.UploadedFile{
			UploadSessionFileRecord: uploadSessionFileFromRow(row.ControlUploadSessionFile),
			ResourceStatus:          row.ResourceStatus,
			StorageURI:              row.StorageUri,
			StoragePath:             row.StoragePath,
		})
	}
	return files, nil
}

func (s *PostgresStore) GetUploadSessionFile(ctx context.Context, sessionID string, fileToken string) (domain.UploadSessionFileRecord, error) {
	row, err := s.queries.GetUploadSessionFile(ctx, sqlc.GetUploadSessionFileParams{
		SessionID: strings.TrimSpace(sessionID),
		FileToken: strings.TrimSpace(fileToken),
	})
	if err != nil {
		return domain.UploadSessionFileRecord{}, mapPgError(err)
	}
	return uploadSessionFileFromRow(row), nil
}

func (s *PostgresStore) UpsertUploadChunk(ctx context.Context, input domain.UpsertUploadChunkInput) (domain.UploadChunkRecord, error) {
	status := strings.TrimSpace(input.Status)
	if status == "" {
		status = "received"
	}
	counterUpdatedAt := input.ReceivedAt
	if counterUpdatedAt.IsZero() {
		counterUpdatedAt = domain.Now()
	}
	var chunk domain.UploadChunkRecord
	err := s.inTx(ctx, func(tx pgx.Tx) error {
		if err := lockUploadTx(ctx, tx, input.SessionID); err != nil {
			return err
		}
		var previousStatus string
		var previousSize int64
		err := tx.QueryRow(ctx, `
SELECT status, size_bytes
FROM control_upload_chunks
WHERE session_id = $1 AND file_token = $2 AND chunk_index = $3`,
			strings.TrimSpace(input.SessionID),
			strings.TrimSpace(input.FileToken),
			int32(input.ChunkIndex),
		).Scan(&previousStatus, &previousSize)
		if err != nil && !errors.Is(err, pgx.ErrNoRows) {
			return err
		}
		row, err := s.queries.WithTx(tx).UpsertUploadChunk(ctx, sqlc.UpsertUploadChunkParams{
			SessionID:  strings.TrimSpace(input.SessionID),
			FileToken:  strings.TrimSpace(input.FileToken),
			ChunkIndex: int32(input.ChunkIndex),
			ByteOffset: input.Offset,
			SizeBytes:  input.SizeBytes,
			Sha256:     strings.TrimSpace(input.SHA256),
			Status:     status,
			StorageUri: nullableText(input.StorageURI),
			ReceivedAt: nullableTimestamptz(input.ReceivedAt),
			VerifiedAt: nullableTimestamptz(input.VerifiedAt),
			Error:      nullableText(input.Error),
			Metadata:   jsonBytes(input.Metadata),
		})
		if errors.Is(err, pgx.ErrNoRows) {
			return errVerifiedChunk
		}
		if err != nil {
			return err
		}
		chunk = uploadChunkFromRow(row)
		change := uploadChunkProgress(chunk.Status, chunk.SizeBytes).minus(uploadChunkProgress(previousStatus, previousSize))
		return addUploadProgressTx(ctx, tx, chunk.SessionID, change, counterUpdatedAt)
	})
	if err != nil {
		return domain.UploadChunkRecord{}, err
	}
	return chunk, nil
}

// lockUploadTx makes the changes of one upload wait for each other. A file or piece that is new has no row to wait for,
// so one that is sent twice at the same moment would count twice. The lock is a statement of its own because only the
// next one sees what the change before has written.
func lockUploadTx(ctx context.Context, tx pgx.Tx, sessionID string) error {
	var locked string
	return tx.QueryRow(ctx, `
SELECT session_id FROM control_upload_sessions WHERE session_id = $1 FOR NO KEY UPDATE`, strings.TrimSpace(sessionID)).Scan(&locked)
}

func addUploadProgressTx(ctx context.Context, tx pgx.Tx, sessionID string, change uploadProgress, updatedAt time.Time) error {
	if change == (uploadProgress{}) {
		return nil
	}
	_, err := tx.Exec(ctx, `
UPDATE control_upload_sessions
SET bytes_received = GREATEST(0, bytes_received + $2),
    bytes_verified = GREATEST(0, bytes_verified + $3),
    bytes_committed = GREATEST(0, bytes_committed + $4),
    updated_at = GREATEST(updated_at, $5)
WHERE session_id = $1`,
		sessionID, change.Received, change.Verified, change.Committed, timestamptz(updatedAt))
	return err
}

func (s *PostgresStore) ListUploadChunks(ctx context.Context, sessionID string, fileToken string) ([]domain.UploadChunkRecord, error) {
	rows, err := s.queries.ListUploadChunks(ctx, sqlc.ListUploadChunksParams{
		SessionID: strings.TrimSpace(sessionID),
		FileToken: strings.TrimSpace(fileToken),
	})
	if err != nil {
		return nil, err
	}
	chunks := make([]domain.UploadChunkRecord, 0, len(rows))
	for _, row := range rows {
		chunks = append(chunks, uploadChunkFromRow(row))
	}
	return chunks, nil
}

func (s *PostgresStore) ListUploadSessionChunks(ctx context.Context, sessionID string) ([]domain.UploadChunkRecord, error) {
	rows, err := s.queries.ListUploadSessionChunks(ctx, strings.TrimSpace(sessionID))
	if err != nil {
		return nil, err
	}
	chunks := make([]domain.UploadChunkRecord, 0, len(rows))
	for _, row := range rows {
		chunks = append(chunks, uploadChunkFromRow(row))
	}
	return chunks, nil
}

func (s *PostgresStore) GetUploadSessionTotals(ctx context.Context, sessionID string) (domain.UploadSessionTotals, error) {
	row, err := s.queries.GetUploadSessionTotals(ctx, strings.TrimSpace(sessionID))
	if err != nil {
		return domain.UploadSessionTotals{}, mapPgError(err)
	}
	return domain.UploadSessionTotals{
		BytesReceived:  row.BytesReceived,
		BytesVerified:  row.BytesVerified,
		BytesCommitted: row.BytesCommitted,
		AllComplete:    row.AllComplete,
	}, nil
}

func (s *PostgresStore) UploadSessionOperationalMetrics(ctx context.Context) (domain.UploadSessionOperationalMetrics, error) {
	row, err := s.queries.UploadSessionOperationalMetrics(ctx)
	if err != nil {
		return domain.UploadSessionOperationalMetrics{}, mapPgError(err)
	}
	return domain.UploadSessionOperationalMetrics{
		Total:          int(row.Total),
		Active:         int(row.Active),
		Paused:         int(row.Paused),
		Completed:      int(row.Completed),
		Failed:         int(row.Failed),
		Canceled:       int(row.Canceled),
		Other:          int(row.Other),
		BytesTotal:     row.BytesTotal,
		BytesReceived:  row.BytesReceived,
		BytesVerified:  row.BytesVerified,
		BytesCommitted: row.BytesCommitted,
	}, nil
}

func (s *PostgresStore) AppendUploadSessionEvent(ctx context.Context, input domain.AppendUploadSessionEventInput) (domain.UploadSessionEventRecord, error) {
	eventID := strings.TrimSpace(input.EventID)
	if eventID == "" {
		eventID = domain.NewID("upload_session_event")
	}
	ts := input.TS
	if ts.IsZero() {
		ts = domain.Now()
	}
	row, err := s.queries.AppendUploadSessionEvent(ctx, sqlc.AppendUploadSessionEventParams{
		EventID:     eventID,
		SessionID:   strings.TrimSpace(input.SessionID),
		ActorUserID: nullableText(input.ActorUserID),
		ActorOrgID:  nullableText(input.ActorOrgID),
		EventType:   strings.TrimSpace(input.EventType),
		Ts:          timestamptz(ts),
		Metadata:    jsonBytes(input.Metadata),
	})
	if err != nil {
		return domain.UploadSessionEventRecord{}, mapPgError(err)
	}
	return uploadSessionEventFromRow(row), nil
}

func (s *PostgresStore) ListUploadSessionEvents(ctx context.Context, sessionID string, limit int) ([]domain.UploadSessionEventRecord, error) {
	rows, err := s.queries.ListUploadSessionEvents(ctx, sqlc.ListUploadSessionEventsParams{
		SessionID: strings.TrimSpace(sessionID),
		Limit:     limit32(limit, resourcePageSize),
	})
	if err != nil {
		return nil, mapPgError(err)
	}
	events := make([]domain.UploadSessionEventRecord, 0, len(rows))
	for _, row := range rows {
		events = append(events, uploadSessionEventFromRow(row))
	}
	return events, nil
}

func uploadSessionFromRow(row sqlc.ControlUploadSession) domain.UploadSessionRecord {
	return domain.UploadSessionRecord{
		SessionID:          row.SessionID,
		OwnerUserID:        row.OwnerUserID,
		OwnerOrgID:         textValue(row.OwnerOrgID),
		OwnerRole:          textValue(row.OwnerRole),
		ProjectID:          textValue(row.ProjectID),
		SourceType:         row.SourceType,
		Status:             row.Status,
		TotalBytes:         row.TotalBytes,
		BytesReceived:      row.BytesReceived,
		BytesVerified:      row.BytesVerified,
		BytesCommitted:     row.BytesCommitted,
		IdempotencyKey:     textValue(row.IdempotencyKey),
		BrowserFingerprint: textValue(row.BrowserFingerprint),
		Error:              textValue(row.Error),
		CreatedAt:          timeValue(row.CreatedAt),
		UpdatedAt:          timeValue(row.UpdatedAt),
		CompletedAt:        timeValue(row.CompletedAt),
		Metadata:           jsonMap(row.Metadata),
	}
}

func uploadSessionFileFromRow(row sqlc.ControlUploadSessionFile) domain.UploadSessionFileRecord {
	return domain.UploadSessionFileRecord{
		SessionID:      row.SessionID,
		FileToken:      row.FileToken,
		ResourceID:     textValue(row.ResourceID),
		OriginalName:   row.OriginalName,
		RelativePath:   textValue(row.RelativePath),
		ContentType:    textValue(row.ContentType),
		SizeBytes:      row.SizeBytes,
		DeclaredSHA256: textValue(row.DeclaredSha256),
		ComputedSHA256: textValue(row.ComputedSha256),
		Status:         row.Status,
		Error:          textValue(row.Error),
		CreatedAt:      timeValue(row.CreatedAt),
		UpdatedAt:      timeValue(row.UpdatedAt),
		CompletedAt:    timeValue(row.CompletedAt),
		Metadata:       jsonMap(row.Metadata),
	}
}

func uploadSessionEventFromRow(row sqlc.ControlUploadSessionEvent) domain.UploadSessionEventRecord {
	return domain.UploadSessionEventRecord{
		EventID:     row.EventID,
		SessionID:   row.SessionID,
		ActorUserID: textValue(row.ActorUserID),
		ActorOrgID:  textValue(row.ActorOrgID),
		EventType:   row.EventType,
		TS:          timeValue(row.Ts),
		Metadata:    jsonMap(row.Metadata),
	}
}

func uploadChunkFromRow(row sqlc.ControlUploadChunk) domain.UploadChunkRecord {
	return domain.UploadChunkRecord{
		SessionID:  row.SessionID,
		FileToken:  row.FileToken,
		ChunkIndex: int(row.ChunkIndex),
		Offset:     row.ByteOffset,
		SizeBytes:  row.SizeBytes,
		SHA256:     row.Sha256,
		Status:     row.Status,
		StorageURI: textValue(row.StorageUri),
		ReceivedAt: timeValue(row.ReceivedAt),
		VerifiedAt: timeValue(row.VerifiedAt),
		Error:      textValue(row.Error),
		Metadata:   jsonMap(row.Metadata),
	}
}
