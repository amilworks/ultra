package httpapi

import (
	"context"
	"errors"
	"fmt"
	"mime/multipart"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/go-chi/chi/v5"
)

const uploadSessionMaxParallelFiles = 4

const uploadSessionMaxParallelChunks = 8 // more in-flight chunks better saturate the link for large files

const uploadSessionMaxFilesPerBatch = resources.MaxFiles

const directUploadMaxBodyBytes = int64(5) << 30

type uploadedFileRecord struct {
	FileID       string          `json:"file_id"`
	OriginalName string          `json:"original_name"`
	ContentType  string          `json:"content_type,omitempty"`
	SizeBytes    int64           `json:"size_bytes"`
	SHA256       string          `json:"sha256"`
	CreatedAt    string          `json:"created_at"`
	SourceURI    string          `json:"source_uri,omitempty"`
	ProjectID    string          `json:"project_id,omitempty"`
	PreviewURL   string          `json:"preview_url,omitempty"`
	Principal    principalRecord `json:"principal,omitempty"`
}

type uploadFilesResponse struct {
	FileCount int                  `json:"file_count"`
	Uploaded  []uploadedFileRecord `json:"uploaded"`
}

type createUploadSessionRequest struct {
	IdempotencyKey     string                           `json:"idempotency_key"`
	BrowserFingerprint string                           `json:"browser_fingerprint"`
	ProjectID          string                           `json:"project_id"`
	TotalBytes         int64                            `json:"total_bytes"`
	Files              []createUploadSessionFileRequest `json:"files"`
}

type createUploadSessionFileRequest struct {
	FileToken      string `json:"file_token"`
	OriginalName   string `json:"original_name"`
	RelativePath   string `json:"relative_path"`
	ContentType    string `json:"content_type"`
	SizeBytes      int64  `json:"size_bytes"`
	DeclaredSHA256 string `json:"declared_sha256"`
}

type uploadSessionResponse struct {
	Session domain.UploadSessionRecord        `json:"session"`
	Files   []domain.UploadSessionFileRecord  `json:"files"`
	Chunks  []domain.UploadChunkRecord        `json:"chunks,omitempty"`
	Events  []domain.UploadSessionEventRecord `json:"events"`
	Limits  uploadSessionLimits               `json:"limits"`
}

type uploadSessionLimits struct {
	MaxParallelFiles   int `json:"max_parallel_files"`
	MaxParallelChunks  int `json:"max_parallel_chunks"`
	MaxFilesPerSession int `json:"max_files_per_session"`
}

func (deps ServerDeps) handleUploadFiles(w http.ResponseWriter, r *http.Request) {
	authority, authorized := deps.authorizeBisqueRequest(w, r, domain.RemoteMutationIntentBisqueUpload)
	if !authorized {
		return
	}
	if r.ContentLength > directUploadMaxBodyBytes {
		writeDirectUploadTooLarge(w)
		return
	}
	r.Body = http.MaxBytesReader(w, r.Body, directUploadMaxBodyBytes)
	// Large files of a form wait in temporary files. The server removes those of the request that it made itself, not
	// those of the copy that a middleware passes on.
	defer func() {
		if r.MultipartForm != nil {
			_ = r.MultipartForm.RemoveAll()
		}
	}()
	if err := r.ParseMultipartForm(64 << 20); err != nil {
		var maxBytesErr *http.MaxBytesError
		if errors.As(err, &maxBytesErr) {
			writeDirectUploadTooLarge(w)
			return
		}
		writeError(w, http.StatusBadRequest, err)
		return
	}
	if len(r.MultipartForm.File["files"]) == 0 {
		writeError(w, http.StatusBadRequest, errors.New("multipart upload must include at least one files entry"))
		return
	}

	upload := resources.Upload{
		Owner:      resources.Owner(authority.Principal),
		ProjectID:  strings.TrimSpace(r.FormValue("project_id")),
		SourceType: "upload",
		Event:      "resource.uploaded",
	}
	if authority.Worker {
		upload.RunID = authority.Run.RunID
	}
	uploaded := make([]uploadedFileRecord, 0, len(r.MultipartForm.File["files"]))
	for _, header := range r.MultipartForm.File["files"] {
		resource, err := ingestFormFile(r.Context(), deps.resources, upload, header)
		if err != nil {
			writeStoreError(w, err)
			return
		}
		uploaded = append(uploaded, uploadedFileRecordFromCatalog(resource))
	}
	writeJSON(w, http.StatusOK, uploadFilesResponse{FileCount: len(uploaded), Uploaded: uploaded})
}

func ingestFormFile(ctx context.Context, files *resources.Service, upload resources.Upload, header *multipart.FileHeader) (domain.ResourceRecord, error) {
	body, err := header.Open()
	if err != nil {
		return domain.ResourceRecord{}, err
	}
	defer body.Close()
	upload.Name, upload.ContentType = header.Filename, header.Header.Get("Content-Type")
	return files.Ingest(ctx, upload, body)
}

func (deps ServerDeps) handleCreateUploadSession(w http.ResponseWriter, r *http.Request) {
	var req createUploadSessionRequest
	if !decodeJSON(w, r, &req) {
		return
	}
	if len(req.Files) == 0 {
		writeError(w, http.StatusBadRequest, errors.New("upload session must include at least one file"))
		return
	}
	limits := defaultUploadSessionLimits()
	if len(req.Files) > limits.MaxFilesPerSession {
		writeError(w, http.StatusBadRequest, fmt.Errorf("upload session cannot include more than %d files", limits.MaxFilesPerSession))
		return
	}
	if req.TotalBytes < 0 {
		writeError(w, http.StatusBadRequest, errors.New("total_bytes cannot be negative"))
		return
	}
	principal := principalFromRequest(r)
	now := domain.Now()
	totalBytes := req.TotalBytes
	computedTotal := int64(0)
	seenTokens := map[string]bool{}
	fileInputs := make([]domain.UpsertUploadSessionFileInput, 0, len(req.Files))
	for _, fileReq := range req.Files {
		fileToken := resources.SafePathToken(fileReq.FileToken)
		if fileToken == "" {
			writeError(w, http.StatusBadRequest, errors.New("file_token is required"))
			return
		}
		if seenTokens[fileToken] {
			writeError(w, http.StatusBadRequest, fmt.Errorf("duplicate file_token %q", fileToken))
			return
		}
		seenTokens[fileToken] = true
		if fileReq.SizeBytes < 0 {
			writeError(w, http.StatusBadRequest, errors.New("file size cannot be negative"))
			return
		}
		declaredSHA := strings.ToLower(strings.TrimSpace(fileReq.DeclaredSHA256))
		if declaredSHA != "" && !isSHA256Hex(declaredSHA) {
			writeError(w, http.StatusBadRequest, errors.New("declared_sha256 must be a sha256 hex digest"))
			return
		}
		originalName := resources.SafeFilename(fileReq.OriginalName)
		computedTotal += fileReq.SizeBytes
		fileInputs = append(fileInputs, domain.UpsertUploadSessionFileInput{
			FileToken:      fileToken,
			OriginalName:   originalName,
			RelativePath:   strings.TrimSpace(fileReq.RelativePath),
			ContentType:    contentTypeForUpload(originalName, fileReq.ContentType),
			SizeBytes:      fileReq.SizeBytes,
			DeclaredSHA256: declaredSHA,
			Status:         "pending",
			CreatedAt:      now,
			UpdatedAt:      now,
			Metadata: domain.JSONMap{
				"source": "resumable_upload_v2",
			},
		})
	}
	if totalBytes == 0 {
		totalBytes = computedTotal
	}
	if computedTotal > 0 && totalBytes < computedTotal {
		writeError(w, http.StatusBadRequest, errors.New("total_bytes cannot be smaller than declared file sizes"))
		return
	}
	// Detect directory-format bundles (OME-Zarr) from the file relative paths: a group of
	// files sharing a special-format top segment (scan.ome.zarr/...) is committed as ONE
	// resource by finalize-bundle, not one per member file.
	sessionMetadata := domain.JSONMap{
		"source":     "resumable_upload_v2",
		"file_count": len(fileInputs),
	}
	bundles := detectSessionBundles(fileInputs, func() string { return domain.NewID("file") })
	if len(bundles) > 0 {
		sessionMetadata["bundles"] = bundleMetadataValue(bundles)
	}
	idempotencyKey := idempotencyKeyFromRequest(r, req.IdempotencyKey)
	if idempotencyKey != "" {
		existing, err := deps.Store.GetUploadSessionByIdempotencyKeyForUser(r.Context(), idempotencyKey, principal.UserID, principal.OrgID)
		if err == nil {
			// A still-in-flight session (active/paused) replays so the client resumes it.
			// A TERMINAL session (completed/canceled) replays ONLY if its committed result
			// is still live; otherwise the user is re-uploading a file they finished and
			// then deleted (or a canceled attempt), which must start a FRESH upload — not
			// 409 against the dead session (the reported "upload session is completed" bug).
			if !uploadSessionTerminal(existing.Status) || deps.terminalUploadSessionReplayable(r.Context(), existing) {
				existingFiles, err := deps.Store.ListUploadSessionFiles(r.Context(), existing.SessionID)
				if err != nil {
					writeStoreError(w, err)
					return
				}
				if !uploadSessionManifestMatches(existing, existingFiles, fileInputs, totalBytes, strings.TrimSpace(req.ProjectID)) {
					writeStoreError(w, fmt.Errorf("%w: upload session idempotency replay does not match original manifest", store.ErrConflict))
					return
				}
				response, err := deps.uploadSessionState(r.Context(), existing)
				if err != nil {
					writeStoreError(w, err)
					return
				}
				writeJSON(w, http.StatusOK, response)
				return
			}
			// Supersede the dead terminal session: free its idempotency-key slot so the
			// fresh session below can claim it (the partial unique index ignores empty keys).
			if err := deps.Store.ClearUploadSessionIdempotencyKey(r.Context(), existing.SessionID); err != nil {
				writeStoreError(w, err)
				return
			}
		} else if !errors.Is(err, store.ErrNotFound) {
			writeStoreError(w, err)
			return
		}
	}
	if err := deps.resources.CheckRoom(r.Context(), resources.Owner(principal), domain.ResourceRequest{
		ProjectID: strings.TrimSpace(req.ProjectID), Resources: uploadResourceCount(fileInputs, bundles), Bytes: totalBytes,
	}); err != nil {
		writeStoreError(w, err)
		return
	}
	session, err := deps.Store.CreateUploadSession(r.Context(), domain.CreateUploadSessionInput{
		OwnerUserID:        principal.UserID,
		OwnerOrgID:         principal.OrgID,
		OwnerRole:          principal.Role,
		ProjectID:          strings.TrimSpace(req.ProjectID),
		SourceType:         "upload",
		Status:             "active",
		TotalBytes:         totalBytes,
		IdempotencyKey:     idempotencyKey,
		BrowserFingerprint: strings.TrimSpace(req.BrowserFingerprint),
		CreatedAt:          now,
		UpdatedAt:          now,
		Metadata:           sessionMetadata,
	})
	if err != nil {
		// Collision-tolerant: a concurrent create with the same idempotency key (two
		// tabs, a double-submit, a retry after a lost response) may have won the partial
		// unique-index race. Resolve to that winner and replay it instead of failing the
		// loser with a 409 — re-uploading a file must succeed, not error.
		if idempotencyKey != "" && errors.Is(err, store.ErrConflict) {
			if winner, lookupErr := deps.Store.GetUploadSessionByIdempotencyKeyForUser(r.Context(), idempotencyKey, principal.UserID, principal.OrgID); lookupErr == nil {
				response, stateErr := deps.uploadSessionState(r.Context(), winner)
				if stateErr != nil {
					writeStoreError(w, stateErr)
					return
				}
				writeJSON(w, http.StatusOK, response)
				return
			}
		}
		writeStoreError(w, err)
		return
	}
	for index := range fileInputs {
		fileInputs[index].SessionID = session.SessionID
	}
	created, err := deps.Store.CreateUploadSessionFiles(r.Context(), fileInputs)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	deps.recordUploadSessionEvent(r.Context(), session, principal, "upload_session.created", domain.JSONMap{
		"file_count": len(created),
	})
	writeJSON(w, http.StatusCreated, uploadSessionResponse{
		Session: session,
		Files:   created,
		Chunks:  []domain.UploadChunkRecord{},
		Events:  []domain.UploadSessionEventRecord{},
		Limits:  defaultUploadSessionLimits(),
	})
}

func (deps ServerDeps) handleGetUploadSession(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	session, err := deps.uploadSessionForRequest(r)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	response, err := deps.uploadSessionState(r.Context(), session)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, response)
}

func (deps ServerDeps) handleCancelUploadSession(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	session, err := deps.uploadSessionForRequest(r)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	if session.Status == "canceled" || session.Status == "completed" {
		writeError(w, http.StatusConflict, fmt.Errorf("upload session is %s", session.Status))
		return
	}
	session, err = deps.Store.UpdateUploadSession(r.Context(), domain.UpdateUploadSessionInput{
		SessionID:   session.SessionID,
		OwnerUserID: session.OwnerUserID,
		OwnerOrgID:  session.OwnerOrgID,
		Status:      "canceled",
		Error:       "canceled by user",
		UpdatedAt:   domain.Now(),
		Metadata:    session.Metadata,
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	deps.recordUploadSessionEvent(r.Context(), session, principalFromRequest(r), "upload_session.canceled", nil)
	deps.resources.RemoveUploadPieces(r.Context(), session.SessionID)
	response, err := deps.uploadSessionState(r.Context(), session)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, response)
}

func (deps ServerDeps) handlePauseUploadSession(w http.ResponseWriter, r *http.Request) {
	deps.handleUploadSessionLifecycle(w, r, "paused", "paused by user", "upload_session.paused")
}

func (deps ServerDeps) handleResumeUploadSession(w http.ResponseWriter, r *http.Request) {
	deps.handleUploadSessionLifecycle(w, r, "active", "", "upload_session.resumed")
}

func (deps ServerDeps) handleUploadSessionLifecycle(w http.ResponseWriter, r *http.Request, status string, errorText string, eventType string) {
	if !deps.ready(w) {
		return
	}
	session, err := deps.uploadSessionForRequest(r)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	if session.Status == "canceled" || session.Status == "completed" {
		writeError(w, http.StatusConflict, fmt.Errorf("upload session is %s", session.Status))
		return
	}
	session, err = deps.Store.UpdateUploadSession(r.Context(), domain.UpdateUploadSessionInput{
		SessionID:   session.SessionID,
		OwnerUserID: session.OwnerUserID,
		OwnerOrgID:  session.OwnerOrgID,
		Status:      status,
		Error:       errorText,
		UpdatedAt:   domain.Now(),
		Metadata:    session.Metadata,
	})
	if err != nil {
		writeStoreError(w, err)
		return
	}
	deps.recordUploadSessionEvent(r.Context(), session, principalFromRequest(r), eventType, nil)
	response, err := deps.uploadSessionState(r.Context(), session)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, response)
}

func uploadSessionWriteBlocked(status string) bool {
	switch status {
	case "paused", "canceled", "completed":
		return true
	default:
		return false
	}
}

// uploadSessionTerminal reports whether a session has reached a final state. Paused is
// NOT terminal — it is resumable, so its idempotency key must stay findable for resume.
func uploadSessionTerminal(status string) bool {
	switch status {
	case "completed", "canceled":
		return true
	default:
		return false
	}
}

// terminalUploadSessionReplayable reports whether a terminal session's committed result
// is still live, so an idempotency-key replay should return it (idempotent retry / dedup)
// rather than start a fresh upload. True only for a fully-completed session whose every
// committed file still resolves to an active resource; a canceled session, or one whose
// resource was soft-deleted, is NOT replayable and must be superseded by a fresh upload.
func (deps ServerDeps) terminalUploadSessionReplayable(ctx context.Context, session domain.UploadSessionRecord) bool {
	if session.Status != "completed" {
		return false // canceled has no committed result to replay
	}
	files, err := deps.Store.ListUploadSessionFiles(ctx, session.SessionID)
	if err != nil || len(files) == 0 {
		return false
	}
	for _, file := range files {
		if file.Status != "completed" || strings.TrimSpace(file.ResourceID) == "" {
			return false
		}
		if _, err := deps.Store.GetResourceForUser(ctx, file.ResourceID, session.OwnerUserID, session.OwnerOrgID); err != nil {
			return false // the committed resource is gone / soft-deleted -> supersede
		}
	}
	return true
}

func (deps ServerDeps) uploadSessionForRequest(r *http.Request) (domain.UploadSessionRecord, error) {
	principal := principalFromRequest(r)
	return deps.Store.GetUploadSessionForUser(r.Context(), chi.URLParam(r, "session_id"), principal.UserID, principal.OrgID)
}

func (deps ServerDeps) uploadSessionState(ctx context.Context, session domain.UploadSessionRecord) (uploadSessionResponse, error) {
	files, err := deps.Store.ListUploadSessionFiles(ctx, session.SessionID)
	if err != nil {
		return uploadSessionResponse{}, err
	}
	chunks, err := deps.Store.ListUploadSessionChunks(ctx, session.SessionID)
	if err != nil {
		return uploadSessionResponse{}, err
	}
	events, err := deps.Store.ListUploadSessionEvents(ctx, session.SessionID, 200)
	if err != nil {
		return uploadSessionResponse{}, err
	}
	return uploadSessionResponse{Session: session, Files: files, Chunks: chunks, Events: events, Limits: defaultUploadSessionLimits()}, nil
}

func defaultUploadSessionLimits() uploadSessionLimits {
	return uploadSessionLimits{
		MaxParallelFiles:   uploadSessionMaxParallelFiles,
		MaxParallelChunks:  uploadSessionMaxParallelChunks,
		MaxFilesPerSession: uploadSessionMaxFilesPerBatch,
	}
}

func uploadSessionManifestMatches(session domain.UploadSessionRecord, existingFiles []domain.UploadSessionFileRecord, requestedFiles []domain.UpsertUploadSessionFileInput, totalBytes int64, projectID string) bool {
	if session.TotalBytes != totalBytes || strings.TrimSpace(session.ProjectID) != strings.TrimSpace(projectID) {
		return false
	}
	if len(existingFiles) != len(requestedFiles) {
		return false
	}
	existingByToken := make(map[string]domain.UploadSessionFileRecord, len(existingFiles))
	for _, file := range existingFiles {
		existingByToken[file.FileToken] = file
	}
	for _, requested := range requestedFiles {
		existing, ok := existingByToken[requested.FileToken]
		if !ok {
			return false
		}
		if strings.TrimSpace(existing.OriginalName) != strings.TrimSpace(requested.OriginalName) ||
			strings.TrimSpace(existing.RelativePath) != strings.TrimSpace(requested.RelativePath) ||
			strings.TrimSpace(existing.ContentType) != strings.TrimSpace(requested.ContentType) ||
			existing.SizeBytes != requested.SizeBytes ||
			!strings.EqualFold(strings.TrimSpace(existing.DeclaredSHA256), strings.TrimSpace(requested.DeclaredSHA256)) {
			return false
		}
	}
	return true
}

func writeDirectUploadTooLarge(w http.ResponseWriter) {
	writeError(w, http.StatusRequestEntityTooLarge, fmt.Errorf("direct upload body exceeds %d bytes; use resumable upload sessions for larger files", directUploadMaxBodyBytes))
}

func uploadSessionFileInput(file domain.UploadSessionFileRecord) domain.UpsertUploadSessionFileInput {
	return domain.UpsertUploadSessionFileInput{
		SessionID:      file.SessionID,
		FileToken:      file.FileToken,
		ResourceID:     file.ResourceID,
		OriginalName:   file.OriginalName,
		RelativePath:   file.RelativePath,
		ContentType:    file.ContentType,
		SizeBytes:      file.SizeBytes,
		DeclaredSHA256: file.DeclaredSHA256,
		ComputedSHA256: file.ComputedSHA256,
		Status:         file.Status,
		Error:          file.Error,
		CreatedAt:      file.CreatedAt,
		UpdatedAt:      file.UpdatedAt,
		CompletedAt:    file.CompletedAt,
		Metadata:       file.Metadata,
	}
}

func uploadSessionSourceURI(sessionID string, fileToken string) string {
	return "upload-session://" + url.PathEscape(sessionID) + "/" + url.PathEscape(fileToken)
}

func (deps ServerDeps) recordUploadSessionEvent(ctx context.Context, session domain.UploadSessionRecord, principal requestPrincipal, eventType string, metadata domain.JSONMap) {
	if strings.TrimSpace(session.SessionID) == "" || strings.TrimSpace(eventType) == "" {
		return
	}
	eventMetadata := uploadSessionEventMetadata(session)
	for key, value := range metadata {
		eventMetadata[key] = value
	}
	_, _ = deps.Store.AppendUploadSessionEvent(ctx, domain.AppendUploadSessionEventInput{
		SessionID:   session.SessionID,
		ActorUserID: principal.UserID,
		ActorOrgID:  principal.OrgID,
		EventType:   eventType,
		Metadata:    eventMetadata,
	})
}

func (deps ServerDeps) recordUploadSessionFileCompleted(ctx context.Context, session domain.UploadSessionRecord, file domain.UploadSessionFileRecord, principal requestPrincipal) {
	metadata := domain.JSONMap{
		"file_token":      file.FileToken,
		"resource_id":     file.ResourceID,
		"original_name":   file.OriginalName,
		"relative_path":   file.RelativePath,
		"size_bytes":      file.SizeBytes,
		"computed_sha256": file.ComputedSHA256,
		"file_status":     file.Status,
	}
	deps.recordUploadSessionEvent(ctx, session, principal, "upload_session.file_completed", metadata)
	if session.Status == "completed" {
		deps.recordUploadSessionEvent(ctx, session, principal, "upload_session.completed", domain.JSONMap{
			"completed_at": session.CompletedAt.UTC().Format(time.RFC3339Nano),
		})
	}
}

func uploadSessionEventMetadata(session domain.UploadSessionRecord) domain.JSONMap {
	metadata := domain.JSONMap{
		"status":          session.Status,
		"source_type":     session.SourceType,
		"total_bytes":     session.TotalBytes,
		"bytes_received":  session.BytesReceived,
		"bytes_verified":  session.BytesVerified,
		"bytes_committed": session.BytesCommitted,
	}
	if strings.TrimSpace(session.ProjectID) != "" {
		metadata["project_id"] = session.ProjectID
	}
	if strings.TrimSpace(session.Error) != "" {
		metadata["error"] = session.Error
	}
	return metadata
}

// uploadContent says what kind of resource a file is, by its name and media type. known is false when neither tells,
// as for most microscope formats.
func uploadContent(originalName string, contentType string) (kind string, known bool) {
	switch {
	case detectSpecialFormatByName(originalName) != nil:
		// OME-Zarr (and other registry special formats) render as images.
		if sf := detectSpecialFormatByName(originalName); sf.ResourceKind != "" {
			return sf.ResourceKind, true
		}
		return "image", true
	case isTIFFUpload(originalName, contentType):
		return "image", true
	case strings.HasPrefix(contentType, "image/"):
		return "image", true
	case strings.HasPrefix(contentType, "video/"):
		return "video", true
	case isTabularUpload(originalName, contentType):
		return "table", true
	case isBinaryDocumentUpload(originalName, contentType):
		return "document", true
	case isTextDocumentUpload(originalName, contentType):
		return "document", true
	default:
		return "file", isVideoUpload(originalName, contentType) || isPlainFileUpload(originalName, contentType)
	}
}
