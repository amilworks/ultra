package store

import (
	"context"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func (s *MemoryStore) CreateUploadSession(ctx context.Context, input domain.CreateUploadSessionInput) (domain.UploadSessionRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	sessionID := strings.TrimSpace(input.SessionID)
	if sessionID == "" {
		sessionID = domain.NewID("upload_session")
	}
	if _, exists := s.uploadSessions[sessionID]; exists {
		return domain.UploadSessionRecord{}, ErrConflict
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
	status := strings.TrimSpace(input.Status)
	if status == "" {
		status = "active"
	}
	sourceType := strings.TrimSpace(input.SourceType)
	if sourceType == "" {
		sourceType = "upload"
	}
	ownerUserID := strings.TrimSpace(input.OwnerUserID)
	if ownerUserID == "" {
		ownerUserID = "local-user"
	}
	session := domain.UploadSessionRecord{
		SessionID:          sessionID,
		OwnerUserID:        ownerUserID,
		OwnerOrgID:         strings.TrimSpace(input.OwnerOrgID),
		OwnerRole:          strings.TrimSpace(input.OwnerRole),
		ProjectID:          strings.TrimSpace(input.ProjectID),
		SourceType:         sourceType,
		Status:             status,
		TotalBytes:         input.TotalBytes,
		BytesReceived:      input.BytesReceived,
		BytesVerified:      input.BytesVerified,
		BytesCommitted:     input.BytesCommitted,
		IdempotencyKey:     strings.TrimSpace(input.IdempotencyKey),
		BrowserFingerprint: strings.TrimSpace(input.BrowserFingerprint),
		Error:              strings.TrimSpace(input.Error),
		CreatedAt:          createdAt.UTC(),
		UpdatedAt:          updatedAt.UTC(),
		CompletedAt:        input.CompletedAt,
		Metadata:           mapOrEmpty(input.Metadata),
	}
	if session.IdempotencyKey != "" {
		if _, taken := s.uploadSessionByIdempotencyKeyLocked(session.IdempotencyKey, session.OwnerUserID, session.OwnerOrgID); taken {
			return domain.UploadSessionRecord{}, ErrConflict
		}
	}
	s.uploadSessions[session.SessionID] = session
	return session, nil
}

func (s *MemoryStore) GetUploadSessionForUser(ctx context.Context, sessionID string, userID string, orgID string) (domain.UploadSessionRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	session, ok := s.uploadSessions[strings.TrimSpace(sessionID)]
	if !ok || !resourceVisibleToOwner(domain.ResourceRecord{OwnerUserID: session.OwnerUserID, OwnerOrgID: session.OwnerOrgID}, userID, orgID) {
		return domain.UploadSessionRecord{}, ErrNotFound
	}
	return session, nil
}

func (s *MemoryStore) GetUploadSessionByIdempotencyKeyForUser(ctx context.Context, idempotencyKey string, userID string, orgID string) (domain.UploadSessionRecord, error) {
	_ = ctx
	idempotencyKey = strings.TrimSpace(idempotencyKey)
	if idempotencyKey == "" {
		return domain.UploadSessionRecord{}, ErrNotFound
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	session, found := s.uploadSessionByIdempotencyKeyLocked(idempotencyKey, strings.TrimSpace(userID), strings.TrimSpace(orgID))
	if !found {
		return domain.UploadSessionRecord{}, ErrNotFound
	}
	return session, nil
}

func (s *MemoryStore) uploadSessionByIdempotencyKeyLocked(idempotencyKey string, userID string, orgID string) (domain.UploadSessionRecord, bool) {
	for _, session := range s.uploadSessions {
		if session.IdempotencyKey == idempotencyKey && session.OwnerUserID == userID && session.OwnerOrgID == orgID {
			return session, true
		}
	}
	return domain.UploadSessionRecord{}, false
}

func (s *MemoryStore) UpdateUploadSession(ctx context.Context, input domain.UpdateUploadSessionInput) (domain.UploadSessionRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	session, ok := s.uploadSessions[strings.TrimSpace(input.SessionID)]
	if !ok || !resourceVisibleToOwner(domain.ResourceRecord{OwnerUserID: session.OwnerUserID, OwnerOrgID: session.OwnerOrgID}, input.OwnerUserID, input.OwnerOrgID) {
		return domain.UploadSessionRecord{}, ErrNotFound
	}
	if uploadOver(session.Status) {
		return domain.UploadSessionRecord{}, errUploadOver
	}
	session.Status = strings.TrimSpace(input.Status)
	session.Error = strings.TrimSpace(input.Error)
	session.UpdatedAt = input.UpdatedAt
	if session.UpdatedAt.IsZero() {
		session.UpdatedAt = domain.Now()
	}
	session.CompletedAt = input.CompletedAt
	session.Metadata = mapOrEmpty(input.Metadata)
	s.uploadSessions[session.SessionID] = session
	return session, nil
}

// ClearUploadSessionIdempotencyKey frees a session's idempotency-key slot so a re-upload
// of the same content can claim a fresh session. A no-op if the session does not exist.
func (s *MemoryStore) ClearUploadSessionIdempotencyKey(ctx context.Context, sessionID string) error {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	if session, ok := s.uploadSessions[strings.TrimSpace(sessionID)]; ok {
		session.IdempotencyKey = ""
		session.UpdatedAt = domain.Now()
		s.uploadSessions[session.SessionID] = session
	}
	return nil
}

func (s *MemoryStore) UpsertUploadSessionFile(ctx context.Context, input domain.UpsertUploadSessionFileInput) (domain.UploadSessionFileRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.upsertUploadSessionFileLocked(input)
}

func (s *MemoryStore) CreateUploadSessionFiles(ctx context.Context, inputs []domain.UpsertUploadSessionFileInput) ([]domain.UploadSessionFileRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	files := make([]domain.UploadSessionFileRecord, 0, len(inputs))
	for _, input := range inputs {
		file, err := s.upsertUploadSessionFileLocked(input)
		if err != nil {
			return nil, err
		}
		files = append(files, file)
	}
	return files, nil
}

func (s *MemoryStore) upsertUploadSessionFileLocked(input domain.UpsertUploadSessionFileInput) (domain.UploadSessionFileRecord, error) {
	if _, ok := s.uploadSessions[strings.TrimSpace(input.SessionID)]; !ok {
		return domain.UploadSessionFileRecord{}, ErrNotFound
	}
	fileKey := uploadFileKey(input.SessionID, input.FileToken)
	existing, exists := s.uploadFiles[fileKey]
	if takesBackUploadFile(existing.Status, input.Status) {
		return domain.UploadSessionFileRecord{}, errUploadFileCompleted
	}
	now := domain.Now()
	createdAt := input.CreatedAt
	if createdAt.IsZero() {
		createdAt = now
	}
	if exists {
		createdAt = existing.CreatedAt
	}
	updatedAt := input.UpdatedAt
	if updatedAt.IsZero() {
		updatedAt = now
	}
	status := strings.TrimSpace(input.Status)
	if status == "" {
		status = "active"
	}
	file := domain.UploadSessionFileRecord{
		SessionID:      strings.TrimSpace(input.SessionID),
		FileToken:      strings.TrimSpace(input.FileToken),
		ResourceID:     strings.TrimSpace(input.ResourceID),
		OriginalName:   strings.TrimSpace(input.OriginalName),
		RelativePath:   strings.TrimSpace(input.RelativePath),
		ContentType:    strings.TrimSpace(input.ContentType),
		SizeBytes:      input.SizeBytes,
		DeclaredSHA256: strings.TrimSpace(input.DeclaredSHA256),
		ComputedSHA256: strings.TrimSpace(input.ComputedSHA256),
		Status:         status,
		Error:          strings.TrimSpace(input.Error),
		CreatedAt:      createdAt.UTC(),
		UpdatedAt:      updatedAt.UTC(),
		CompletedAt:    input.CompletedAt,
		Metadata:       mapOrEmpty(input.Metadata),
	}
	if s.uploadFilesBySession[file.SessionID] == nil {
		s.uploadFilesBySession[file.SessionID] = map[string]struct{}{}
	}
	s.uploadFilesBySession[file.SessionID][fileKey] = struct{}{}
	s.uploadFiles[fileKey] = file
	s.addUploadProgressLocked(file.SessionID, uploadFileProgress(file.Status, file.SizeBytes).minus(uploadFileProgress(existing.Status, existing.SizeBytes)), file.UpdatedAt)
	return file, nil
}

func (s *MemoryStore) ListUploadSessionFiles(ctx context.Context, sessionID string) ([]domain.UploadSessionFileRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	sessionID = strings.TrimSpace(sessionID)
	keys := s.uploadFilesBySession[sessionID]
	files := make([]domain.UploadSessionFileRecord, 0, len(keys))
	for key := range keys {
		if file, ok := s.uploadFiles[key]; ok {
			files = append(files, file)
		}
	}
	sort.Slice(files, func(i, j int) bool {
		return files[i].FileToken < files[j].FileToken
	})
	return files, nil
}

func (s *MemoryStore) ListUploadedFiles(ctx context.Context, sessionID string) ([]domain.UploadedFile, error) {
	records, err := s.ListUploadSessionFiles(ctx, sessionID)
	s.mu.RLock()
	defer s.mu.RUnlock()
	files := make([]domain.UploadedFile, 0, len(records))
	for _, record := range records {
		resource := s.resources[record.ResourceID]
		files = append(files, domain.UploadedFile{
			UploadSessionFileRecord: record,
			ResourceStatus:          resource.Status,
			StorageURI:              resource.StorageURI,
			StoragePath:             resource.StoragePath,
		})
	}
	return files, err
}

func (s *MemoryStore) GetUploadSessionFile(ctx context.Context, sessionID string, fileToken string) (domain.UploadSessionFileRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	file, ok := s.uploadFiles[uploadFileKey(sessionID, fileToken)]
	if !ok {
		return domain.UploadSessionFileRecord{}, ErrNotFound
	}
	return file, nil
}

func (s *MemoryStore) UpsertUploadChunk(ctx context.Context, input domain.UpsertUploadChunkInput) (domain.UploadChunkRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.uploadFiles[uploadFileKey(input.SessionID, input.FileToken)]; !ok {
		return domain.UploadChunkRecord{}, ErrNotFound
	}
	chunkKey := uploadChunkKey(input.SessionID, input.FileToken, input.ChunkIndex)
	status := strings.TrimSpace(input.Status)
	if status == "" {
		status = "received"
	}
	chunk := domain.UploadChunkRecord{
		SessionID:  strings.TrimSpace(input.SessionID),
		FileToken:  strings.TrimSpace(input.FileToken),
		ChunkIndex: input.ChunkIndex,
		Offset:     input.Offset,
		SizeBytes:  input.SizeBytes,
		SHA256:     strings.TrimSpace(input.SHA256),
		Status:     status,
		StorageURI: strings.TrimSpace(input.StorageURI),
		ReceivedAt: input.ReceivedAt,
		VerifiedAt: input.VerifiedAt,
		Error:      strings.TrimSpace(input.Error),
		Metadata:   mapOrEmpty(input.Metadata),
	}
	existing := s.uploadChunks[chunkKey]
	if existing.Status == "verified" && !sameVerifiedUploadChunk(existing, chunk) {
		return domain.UploadChunkRecord{}, errVerifiedChunk
	}
	fileKey := uploadFileKey(chunk.SessionID, chunk.FileToken)
	if s.uploadChunksByFile[fileKey] == nil {
		s.uploadChunksByFile[fileKey] = map[string]struct{}{}
	}
	s.uploadChunksByFile[fileKey][chunkKey] = struct{}{}
	if s.uploadChunksBySession[chunk.SessionID] == nil {
		s.uploadChunksBySession[chunk.SessionID] = map[string]struct{}{}
	}
	s.uploadChunksBySession[chunk.SessionID][chunkKey] = struct{}{}
	s.uploadChunks[chunkKey] = chunk
	s.addUploadProgressLocked(chunk.SessionID, uploadChunkProgress(chunk.Status, chunk.SizeBytes).minus(uploadChunkProgress(existing.Status, existing.SizeBytes)), chunk.ReceivedAt)
	return chunk, nil
}

func (s *MemoryStore) addUploadProgressLocked(sessionID string, change uploadProgress, updatedAt time.Time) {
	if change == (uploadProgress{}) {
		return
	}
	session := s.uploadSessions[sessionID]
	session.BytesReceived = max(0, session.BytesReceived+change.Received)
	session.BytesVerified = max(0, session.BytesVerified+change.Verified)
	session.BytesCommitted = max(0, session.BytesCommitted+change.Committed)
	if updatedAt.IsZero() {
		updatedAt = domain.Now()
	}
	if updatedAt.After(session.UpdatedAt) {
		session.UpdatedAt = updatedAt.UTC()
	}
	s.uploadSessions[sessionID] = session
}

func sameVerifiedUploadChunk(existing domain.UploadChunkRecord, next domain.UploadChunkRecord) bool {
	return existing.Offset == next.Offset &&
		existing.SizeBytes == next.SizeBytes &&
		strings.EqualFold(strings.TrimSpace(existing.SHA256), strings.TrimSpace(next.SHA256))
}

func (s *MemoryStore) ListUploadChunks(ctx context.Context, sessionID string, fileToken string) ([]domain.UploadChunkRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	sessionID = strings.TrimSpace(sessionID)
	fileToken = strings.TrimSpace(fileToken)
	keys := s.uploadChunksByFile[uploadFileKey(sessionID, fileToken)]
	chunks := make([]domain.UploadChunkRecord, 0, len(keys))
	for key := range keys {
		if chunk, ok := s.uploadChunks[key]; ok {
			chunks = append(chunks, chunk)
		}
	}
	sort.Slice(chunks, func(i, j int) bool {
		return chunks[i].ChunkIndex < chunks[j].ChunkIndex
	})
	return chunks, nil
}

func (s *MemoryStore) ListUploadSessionChunks(ctx context.Context, sessionID string) ([]domain.UploadChunkRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	sessionID = strings.TrimSpace(sessionID)
	keys := s.uploadChunksBySession[sessionID]
	chunks := make([]domain.UploadChunkRecord, 0, len(keys))
	for key := range keys {
		if chunk, ok := s.uploadChunks[key]; ok {
			chunks = append(chunks, chunk)
		}
	}
	sort.Slice(chunks, func(i, j int) bool {
		if chunks[i].FileToken == chunks[j].FileToken {
			return chunks[i].ChunkIndex < chunks[j].ChunkIndex
		}
		return chunks[i].FileToken < chunks[j].FileToken
	})
	return chunks, nil
}

func (s *MemoryStore) GetUploadSessionTotals(ctx context.Context, sessionID string) (domain.UploadSessionTotals, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	session, ok := s.uploadSessions[strings.TrimSpace(sessionID)]
	if !ok {
		return domain.UploadSessionTotals{}, ErrNotFound
	}
	files := s.uploadFilesBySession[session.SessionID]
	complete := len(files) > 0
	for key := range files {
		complete = complete && s.uploadFiles[key].Status == "completed"
	}
	return domain.UploadSessionTotals{
		BytesReceived:  session.BytesReceived,
		BytesVerified:  session.BytesVerified,
		BytesCommitted: session.BytesCommitted,
		AllComplete:    complete,
	}, nil
}

func (s *MemoryStore) UploadSessionOperationalMetrics(ctx context.Context) (domain.UploadSessionOperationalMetrics, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	var metrics domain.UploadSessionOperationalMetrics
	for _, session := range s.uploadSessions {
		metrics.AddSession(session)
	}
	return metrics, nil
}

func (s *MemoryStore) AppendUploadSessionEvent(ctx context.Context, input domain.AppendUploadSessionEventInput) (domain.UploadSessionEventRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	sessionID := strings.TrimSpace(input.SessionID)
	if _, ok := s.uploadSessions[sessionID]; !ok {
		return domain.UploadSessionEventRecord{}, ErrNotFound
	}
	eventID := strings.TrimSpace(input.EventID)
	if eventID == "" {
		eventID = domain.NewID("upload_session_event")
	}
	ts := input.TS
	if ts.IsZero() {
		ts = domain.Now()
	}
	record := domain.UploadSessionEventRecord{
		EventID:     eventID,
		SessionID:   sessionID,
		ActorUserID: strings.TrimSpace(input.ActorUserID),
		ActorOrgID:  strings.TrimSpace(input.ActorOrgID),
		EventType:   strings.TrimSpace(input.EventType),
		TS:          ts.UTC(),
		Metadata:    mapOrEmpty(input.Metadata),
	}
	s.uploadEvents = append(s.uploadEvents, record)
	return record, nil
}

func (s *MemoryStore) ListUploadSessionEvents(ctx context.Context, sessionID string, limit int) ([]domain.UploadSessionEventRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	sessionID = strings.TrimSpace(sessionID)
	events := make([]domain.UploadSessionEventRecord, 0, len(s.uploadEvents))
	for _, event := range s.uploadEvents {
		if event.SessionID == sessionID {
			events = append(events, event)
		}
	}
	sortNewestFirst(events, func(event domain.UploadSessionEventRecord) (time.Time, string) { return event.TS, event.EventID })
	return pageOf(events, limit, 0, resourcePageSize), nil
}

func uploadFileKey(sessionID string, fileToken string) string {
	return strings.TrimSpace(sessionID) + "\x00" + strings.TrimSpace(fileToken)
}

func uploadChunkKey(sessionID string, fileToken string, chunkIndex int) string {
	return uploadFileKey(sessionID, fileToken) + "\x00" + strconv.Itoa(chunkIndex)
}
