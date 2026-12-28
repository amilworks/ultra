package httpapi

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/go-chi/chi/v5"
)

type uploadChunkResponse struct {
	Session domain.UploadSessionRecord     `json:"session"`
	File    domain.UploadSessionFileRecord `json:"file"`
	Chunk   domain.UploadChunkRecord       `json:"chunk"`
}

type uploadSessionFileCompleteResponse struct {
	Session  domain.UploadSessionRecord     `json:"session"`
	File     domain.UploadSessionFileRecord `json:"file"`
	Resource uploadedFileRecord             `json:"resource"`
}

func (deps ServerDeps) handleUploadSessionChunk(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	root, err := deps.resolvedUploadRoot()
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	if err := os.MkdirAll(root, 0o755); err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	session, err := deps.uploadSessionForRequest(r)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	if uploadSessionWriteBlocked(session.Status) {
		writeError(w, http.StatusConflict, fmt.Errorf("upload session is %s", session.Status))
		return
	}
	fileToken := resources.SafePathToken(chi.URLParam(r, "file_token"))
	chunkIndex, err := parseUploadChunkIndex(chi.URLParam(r, "chunk_index"))
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	offset, err := parseUploadOffsetHeader(r)
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	declaredChunkSHA := strings.ToLower(strings.TrimSpace(r.Header.Get("X-Upload-Chunk-Sha256")))
	if !isSHA256Hex(declaredChunkSHA) {
		writeError(w, http.StatusBadRequest, errors.New("X-Upload-Chunk-Sha256 must be a sha256 hex digest"))
		return
	}
	file, err := deps.Store.GetUploadSessionFile(r.Context(), session.SessionID, fileToken)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	if file.Status == "completed" {
		writeError(w, http.StatusConflict, errUploadFileCompleted)
		return
	}
	remainingBytes, err := uploadSessionRemainingChunkBytes(file, offset)
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	if r.ContentLength > remainingBytes {
		writeUploadChunkTooLarge(w, remainingBytes)
		return
	}

	if err := os.MkdirAll(deps.resources.FilePieces(session.SessionID, fileToken), 0o755); err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	target := deps.resources.PiecePath(session.SessionID, fileToken, chunkIndex)
	tmp := target + ".tmp-" + resources.SafePathToken(domain.NewID("chunk"))
	destination, err := os.Create(tmp)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	hasher := sha256.New()
	chunkBody := http.MaxBytesReader(w, r.Body, remainingBytes)
	defer chunkBody.Close()
	size, copyErr := resources.Copy(io.MultiWriter(destination, hasher), chunkBody)
	closeErr := destination.Close()
	if copyErr != nil {
		_ = os.Remove(tmp)
		var maxBytesErr *http.MaxBytesError
		if errors.As(copyErr, &maxBytesErr) {
			writeUploadChunkTooLarge(w, remainingBytes)
			return
		}
		writeError(w, http.StatusInternalServerError, copyErr)
		return
	}
	if closeErr != nil {
		_ = os.Remove(tmp)
		writeError(w, http.StatusInternalServerError, closeErr)
		return
	}
	actualSHA := hex.EncodeToString(hasher.Sum(nil))
	if actualSHA != declaredChunkSHA {
		_ = os.Remove(tmp)
		if err := deps.recordFailedUploadChunk(r.Context(), session, file, chunkIndex, offset, size, actualSHA, "chunk checksum mismatch"); err != nil {
			writeStoreError(w, err)
			return
		}
		writeError(w, http.StatusBadRequest, errors.New("chunk checksum mismatch"))
		return
	}
	if file.SizeBytes > 0 && offset+size > file.SizeBytes {
		_ = os.Remove(tmp)
		if err := deps.recordFailedUploadChunk(r.Context(), session, file, chunkIndex, offset, size, actualSHA, "chunk exceeds declared file size"); err != nil {
			writeStoreError(w, err)
			return
		}
		writeError(w, http.StatusBadRequest, errors.New("chunk exceeds declared file size"))
		return
	}
	createdTarget, err := installUploadChunkTemp(tmp, target, actualSHA, size)
	if err != nil {
		_ = os.Remove(tmp)
		if errors.Is(err, store.ErrConflict) {
			writeStoreError(w, err)
			return
		}
		writeError(w, http.StatusInternalServerError, err)
		return
	}

	now := domain.Now()
	chunk, err := deps.Store.UpsertUploadChunk(r.Context(), domain.UpsertUploadChunkInput{
		SessionID:  session.SessionID,
		FileToken:  file.FileToken,
		ChunkIndex: chunkIndex,
		Offset:     offset,
		SizeBytes:  size,
		SHA256:     actualSHA,
		Status:     "verified",
		StorageURI: resources.StorageURI(target),
		ReceivedAt: now,
		VerifiedAt: now,
		Metadata: domain.JSONMap{
			"source": "resumable_upload_v2",
		},
	})
	if err != nil {
		if createdTarget && errors.Is(err, store.ErrConflict) {
			_ = os.Remove(target)
		}
		writeStoreError(w, err)
		return
	}
	if file.Status == "pending" {
		file.Status = "uploading"
		file.UpdatedAt = now
		updated, err := deps.Store.UpsertUploadSessionFile(r.Context(), uploadSessionFileInput(file))
		if errors.Is(err, store.ErrConflict) { // a repeat of this chunk was faster, and the file is completed since
			writeError(w, http.StatusConflict, errUploadFileCompleted)
			return
		}
		if err != nil {
			writeStoreError(w, err)
			return
		}
		file = updated
	}
	session, err = deps.Store.GetUploadSessionForUser(r.Context(), session.SessionID, session.OwnerUserID, session.OwnerOrgID)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, uploadChunkResponse{Session: session, File: file, Chunk: chunk})
}

var errUploadFileCompleted = errors.New("upload session file is already completed")

func (deps ServerDeps) handleCompleteUploadSessionFile(w http.ResponseWriter, r *http.Request) {
	root, err := deps.resolvedUploadRoot()
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	session, file, open := deps.uploadFileToComplete(w, r, root)
	if !open {
		return
	}
	// A second request for the same file waits here and then finds it completed. Without this it would read pieces
	// that the first request removes.
	unlock := uploadCompletionLocks.Lock(session.SessionID + "\x00" + file.FileToken)
	defer unlock()
	if session, file, open = deps.uploadFileToComplete(w, r, root); !open {
		return
	}
	principal := principalFromRequest(r)
	chunks, err := deps.Store.ListUploadChunks(r.Context(), session.SessionID, file.FileToken)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	staged, err := deps.resources.Assemble(file, chunks)
	if err != nil {
		// The pieces also go when the upload is canceled, or when another server completes the file.
		if _, _, open := deps.uploadFileToComplete(w, r, root); open {
			writeStoreError(w, err)
		}
		return
	}
	// Bundle member (a file inside an OME-Zarr folder upload): move it into the bundle tree
	// at {root}/bundles/{bundleID}/{relative_path} and DO NOT catalog/dedup it — the whole
	// bundle is committed as one resource by finalize-bundle. The session file is marked
	// completed against the shared bundle id so finalize knows its members are in.
	if dest, bundle, isBundle := bundleMemberTarget(root, session, file); isBundle {
		// Finalization snapshots the complete member set and authors one tree
		// identity. Serialize the move + durable completed state with that
		// snapshot so a late member can never mutate an already-cataloged tree.
		bundleUnlock := uploadBundleLocks.Lock(session.SessionID + "\x00" + bundle.ID)
		defer bundleUnlock()
		err := os.MkdirAll(filepath.Dir(dest), 0o755)
		if err == nil {
			err = os.Rename(staged.Path, dest)
		}
		if err != nil {
			deps.resources.Discard(staged)
			writeError(w, http.StatusInternalServerError, err)
			return
		}
		session, completedFile, err := deps.finishUploadSessionFile(r.Context(), session, file, bundle.ID, staged.SHA256, principal)
		if err != nil {
			writeStoreError(w, err)
			return
		}
		writeJSON(w, http.StatusOK, uploadSessionFileCompleteResponse{
			Session:  session,
			File:     completedFile,
			Resource: bundleMemberRecord(session, completedFile, bundle, principal),
		})
		return
	}
	adopted, err := deps.resources.Adopt(r.Context(), resources.Upload{
		Owner:       resources.Owner(principal),
		Name:        file.OriginalName,
		ContentType: file.ContentType,
		ProjectID:   session.ProjectID,
		SourceType:  "upload",
		SourceURI:   uploadSessionSourceURI(session.SessionID, file.FileToken),
		Event:       "resource.uploaded",
		EventData:   domain.JSONMap{"upload_session_id": session.SessionID, "file_token": file.FileToken},
		Dedupe:      true,
	}, staged)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	session, file, err = deps.finishUploadSessionFile(r.Context(), session, file, adopted.Resource.ResourceID, staged.SHA256, principal)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, uploadSessionFileCompleteResponse{Session: session, File: file, Resource: uploadedFileRecordFromCatalog(adopted.Resource)})
}

// uploadFileToComplete returns the file that the request names and its upload, as long as the file can be completed. If it
// cannot, the answer is given already. A completed file is answered with its resource, whatever the state of the upload:
// completing it again is harmless.
func (deps ServerDeps) uploadFileToComplete(w http.ResponseWriter, r *http.Request, root string) (domain.UploadSessionRecord, domain.UploadSessionFileRecord, bool) {
	session, err := deps.uploadSessionForRequest(r)
	if err != nil {
		writeStoreError(w, err)
		return session, domain.UploadSessionFileRecord{}, false
	}
	file, err := deps.Store.GetUploadSessionFile(r.Context(), session.SessionID, resources.SafePathToken(chi.URLParam(r, "file_token")))
	if err != nil {
		writeStoreError(w, err)
		return session, file, false
	}
	if deps.respondUploadFileAlreadyCompleted(w, r, root, session, file, principalFromRequest(r)) {
		return session, file, false
	}
	if uploadSessionWriteBlocked(session.Status) {
		writeError(w, http.StatusConflict, fmt.Errorf("upload session is %s", session.Status))
		return session, file, false
	}
	return session, file, true
}

// keyedMutex is a set of mutexes addressed by string key, used to serialize work on
// the same logical resource without serializing unrelated resources. Map entries are
// reference-counted and removed when idle, so a high-cardinality key space (one per
// upload file) does not leak memory.
type keyedMutex struct {
	mu sync.Mutex
	m  map[string]*keyedMutexEntry
}

type keyedMutexEntry struct {
	mu   sync.Mutex
	refs int
}

// Lock blocks until the mutex for key is held and returns the unlock function. The
// returned func must be called exactly once (typically via defer).
func (k *keyedMutex) Lock(key string) func() {
	k.mu.Lock()
	if k.m == nil {
		k.m = make(map[string]*keyedMutexEntry)
	}
	e := k.m[key]
	if e == nil {
		e = &keyedMutexEntry{}
		k.m[key] = e
	}
	e.refs++
	k.mu.Unlock()

	e.mu.Lock()
	return func() {
		e.mu.Unlock()
		k.mu.Lock()
		e.refs--
		if e.refs == 0 {
			delete(k.m, key)
		}
		k.mu.Unlock()
	}
}

// uploadCompletionLocks lets one request at a time complete a file of an upload.
var uploadCompletionLocks keyedMutex

// respondUploadFileAlreadyCompleted answers for a completed file with its resource, and reports whether it did. Pieces
// that are left of it go with the sweep.
func (deps ServerDeps) respondUploadFileAlreadyCompleted(w http.ResponseWriter, r *http.Request, root string, session domain.UploadSessionRecord, file domain.UploadSessionFileRecord, principal requestPrincipal) bool {
	if file.Status != "completed" {
		return false
	}
	if strings.TrimSpace(file.ResourceID) == "" {
		writeError(w, http.StatusConflict, errors.New("upload session file is already completed without a committed resource"))
		return true
	}
	var record uploadedFileRecord
	resource, err := deps.Store.GetResourceForUser(r.Context(), file.ResourceID, principal.UserID, principal.OrgID)
	if err == nil {
		record = uploadedFileRecordFromCatalog(resource)
	} else if _, bundle, isMember := bundleMemberTarget(root, session, file); isMember && errors.Is(err, store.ErrNotFound) {
		// The folder this file belongs to becomes a resource only when it is finalized.
		record = bundleMemberRecord(session, file, bundle, principal)
	} else {
		writeStoreError(w, err)
		return true
	}
	writeJSON(w, http.StatusOK, uploadSessionFileCompleteResponse{Session: session, File: file, Resource: record})
	return true
}

func uploadSessionRemainingChunkBytes(file domain.UploadSessionFileRecord, offset int64) (int64, error) {
	if offset > file.SizeBytes {
		return 0, errors.New("chunk offset exceeds declared file size")
	}
	return file.SizeBytes - offset, nil
}

func writeUploadChunkTooLarge(w http.ResponseWriter, remainingBytes int64) {
	writeError(w, http.StatusRequestEntityTooLarge, fmt.Errorf("upload chunk exceeds remaining declared file size of %d bytes", remainingBytes))
}

func (deps ServerDeps) recordFailedUploadChunk(ctx context.Context, session domain.UploadSessionRecord, file domain.UploadSessionFileRecord, chunkIndex int, offset int64, size int64, actualSHA string, message string) error {
	existingChunks, err := deps.Store.ListUploadChunks(ctx, session.SessionID, file.FileToken)
	if err != nil {
		return err
	}
	for _, existing := range existingChunks {
		if existing.ChunkIndex != chunkIndex {
			continue
		}
		if existing.Status == "verified" || existing.Status == "received" {
			return nil
		}
	}
	now := domain.Now()
	_, err = deps.Store.UpsertUploadChunk(ctx, domain.UpsertUploadChunkInput{
		SessionID:  session.SessionID,
		FileToken:  file.FileToken,
		ChunkIndex: chunkIndex,
		Offset:     offset,
		SizeBytes:  size,
		SHA256:     strings.TrimSpace(actualSHA),
		Status:     "failed",
		ReceivedAt: now,
		Error:      message,
		Metadata: domain.JSONMap{
			"source":        "resumable_upload_v2",
			"failure_stage": "chunk_validation",
		},
	})
	return err
}

func installUploadChunkTemp(tmp string, target string, actualSHA string, size int64) (bool, error) {
	if err := os.Link(tmp, target); err == nil {
		_ = os.Remove(tmp)
		return true, nil
	} else if !errors.Is(err, os.ErrExist) {
		return false, err
	}
	existing, err := os.Stat(target)
	if err != nil {
		return false, err
	}
	existingSHA, err := sha256File(target)
	if err != nil {
		return false, err
	}
	_ = os.Remove(tmp)
	if existing.Size() == size && strings.EqualFold(existingSHA, actualSHA) {
		return false, nil
	}
	return false, fmt.Errorf("%w: verified upload chunk cannot be replaced with different bytes", store.ErrConflict)
}

// finishUploadSessionFile records that a file of the upload is stored as resourceID, and removes its pieces. It does so
// also when the browser has left.
func (deps ServerDeps) finishUploadSessionFile(ctx context.Context, session domain.UploadSessionRecord, file domain.UploadSessionFileRecord, resourceID string, computedSHA string, principal requestPrincipal) (domain.UploadSessionRecord, domain.UploadSessionFileRecord, error) {
	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), finishUploadTime)
	defer cancel()
	now := domain.Now()
	file.ResourceID = resourceID
	file.ComputedSHA256 = computedSHA
	file.Status = "completed"
	file.Error = ""
	file.UpdatedAt = now
	file.CompletedAt = now
	file, err := deps.Store.UpsertUploadSessionFile(ctx, uploadSessionFileInput(file))
	if err != nil {
		return session, file, err
	}
	session, ended, err := deps.endUploadSession(ctx, session, now)
	if err != nil {
		return session, file, err
	}
	deps.recordUploadSessionFileCompleted(ctx, session, file, principal, ended)
	deps.resources.RemoveFilePieces(ctx, session.SessionID, file.FileToken)
	if ended {
		deps.resources.RemoveUploadPieces(ctx, session.SessionID)
	}
	return session, file, nil
}

const finishUploadTime = 20 * time.Second

// endUploadSession completes an upload when all of its files are completed. It returns the upload as it is now, and
// whether this call has ended it.
func (deps ServerDeps) endUploadSession(ctx context.Context, session domain.UploadSessionRecord, now time.Time) (domain.UploadSessionRecord, bool, error) {
	current, err := deps.Store.GetUploadSessionForUser(ctx, session.SessionID, session.OwnerUserID, session.OwnerOrgID)
	// Bytes that are missing say cheaply that the upload goes on. Empty files add none, so only the files say that it is over.
	if err != nil || current.BytesCommitted < current.TotalBytes {
		return current, false, err
	}
	totals, err := deps.Store.GetUploadSessionTotals(ctx, session.SessionID)
	if err != nil || !totals.AllComplete {
		return current, false, err
	}
	ended, err := deps.Store.UpdateUploadSession(ctx, domain.UpdateUploadSessionInput{
		SessionID:   session.SessionID,
		OwnerUserID: session.OwnerUserID,
		OwnerOrgID:  session.OwnerOrgID,
		Status:      "completed",
		UpdatedAt:   now,
		CompletedAt: now,
		Metadata:    current.Metadata,
	})
	if errors.Is(err, store.ErrConflict) { // another request has ended it, or canceled it
		current, err = deps.Store.GetUploadSessionForUser(ctx, session.SessionID, session.OwnerUserID, session.OwnerOrgID)
		return current, false, err
	}
	return ended, err == nil, err
}

func parseUploadChunkIndex(value string) (int, error) {
	index, err := strconv.Atoi(strings.TrimSpace(value))
	if err != nil || index < 0 {
		return 0, errors.New("chunk_index must be a non-negative integer")
	}
	return index, nil
}

func parseUploadOffsetHeader(r *http.Request) (int64, error) {
	value := strings.TrimSpace(r.Header.Get("X-Upload-Offset"))
	if value == "" {
		value = strings.TrimSpace(r.URL.Query().Get("offset"))
	}
	if value == "" {
		return 0, errors.New("X-Upload-Offset is required")
	}
	offset, err := strconv.ParseInt(value, 10, 64)
	if err != nil || offset < 0 {
		return 0, errors.New("X-Upload-Offset must be a non-negative integer")
	}
	return offset, nil
}

func isSHA256Hex(value string) bool {
	value = strings.TrimSpace(value)
	if len(value) != 64 {
		return false
	}
	_, err := hex.DecodeString(value)
	return err == nil
}
