package httpapi

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/testdb"
)

func TestV2UploadSessionResumesChunkAndCommitsResource(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	payload := []byte("field science pdf bytes")
	payloadSHA := sha256.Sum256(payload)
	firstChunk := payload[:6]
	secondChunk := payload[6:]
	firstSHA := sha256.Sum256(firstChunk)
	secondSHA := sha256.Sum256(secondChunk)

	createBody := fmt.Sprintf(`{
		"idempotency_key":"field-session-1",
		"project_id":"field-project",
		"total_bytes":%d,
		"files":[{
			"file_token":"paper-1",
			"original_name":"field-paper.pdf",
			"relative_path":"papers/field-paper.pdf",
			"content_type":"application/pdf",
			"size_bytes":%d,
			"declared_sha256":"%s"
		}]
	}`, len(payload), len(payload), hex.EncodeToString(payloadSHA[:]))
	createReq := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions", strings.NewReader(createBody))
	createReq.Header.Set("Content-Type", "application/json")
	createReq.Header.Set("X-Ultra-User-Id", "field-user")
	createReq.Header.Set("X-Ultra-Org-Id", "field-org")
	createRec := httptest.NewRecorder()
	router.ServeHTTP(createRec, createReq)
	if createRec.Code != http.StatusCreated {
		t.Fatalf("create upload session status = %d body=%s", createRec.Code, createRec.Body.String())
	}
	var created struct {
		Session domain.UploadSessionRecord       `json:"session"`
		Files   []domain.UploadSessionFileRecord `json:"files"`
		Chunks  []domain.UploadChunkRecord       `json:"chunks"`
	}
	if err := json.Unmarshal(createRec.Body.Bytes(), &created); err != nil {
		t.Fatalf("decode created upload session: %v", err)
	}
	if created.Session.SessionID == "" || created.Session.Status != "active" {
		t.Fatalf("created session = %+v, want active session with id", created.Session)
	}
	if len(created.Files) != 1 || created.Files[0].Status != "pending" {
		t.Fatalf("created files = %+v, want one pending file", created.Files)
	}

	chunkURL := "/v2/upload-sessions/" + created.Session.SessionID + "/files/paper-1/chunks/"
	secondReq := httptest.NewRequest(http.MethodPut, chunkURL+"1", bytes.NewReader(secondChunk))
	secondReq.Header.Set("X-Ultra-User-Id", "field-user")
	secondReq.Header.Set("X-Ultra-Org-Id", "field-org")
	secondReq.Header.Set("X-Upload-Offset", strconv.Itoa(len(firstChunk)))
	secondReq.Header.Set("X-Upload-Chunk-Sha256", hex.EncodeToString(secondSHA[:]))
	secondRec := httptest.NewRecorder()
	router.ServeHTTP(secondRec, secondReq)
	if secondRec.Code != http.StatusOK {
		t.Fatalf("second chunk status = %d body=%s", secondRec.Code, secondRec.Body.String())
	}

	statusReq := httptest.NewRequest(http.MethodGet, "/v2/upload-sessions/"+created.Session.SessionID, nil)
	statusReq.Header.Set("X-Ultra-User-Id", "field-user")
	statusReq.Header.Set("X-Ultra-Org-Id", "field-org")
	statusRec := httptest.NewRecorder()
	router.ServeHTTP(statusRec, statusReq)
	if statusRec.Code != http.StatusOK {
		t.Fatalf("status after partial upload = %d body=%s", statusRec.Code, statusRec.Body.String())
	}
	var partial struct {
		Session domain.UploadSessionRecord `json:"session"`
		Chunks  []domain.UploadChunkRecord `json:"chunks"`
	}
	if err := json.Unmarshal(statusRec.Body.Bytes(), &partial); err != nil {
		t.Fatalf("decode partial upload session: %v", err)
	}
	if partial.Session.BytesVerified != int64(len(secondChunk)) || len(partial.Chunks) != 1 {
		t.Fatalf("partial session = %+v chunks=%+v, want one verified resumed chunk", partial.Session, partial.Chunks)
	}

	resumeReq := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions", strings.NewReader(createBody))
	resumeReq.Header.Set("Content-Type", "application/json")
	resumeReq.Header.Set("X-Ultra-User-Id", "field-user")
	resumeReq.Header.Set("X-Ultra-Org-Id", "field-org")
	resumeRec := httptest.NewRecorder()
	router.ServeHTTP(resumeRec, resumeReq)
	if resumeRec.Code != http.StatusOK {
		t.Fatalf("resume create status = %d body=%s, want existing session", resumeRec.Code, resumeRec.Body.String())
	}
	var resumed struct {
		Session domain.UploadSessionRecord `json:"session"`
		Chunks  []domain.UploadChunkRecord `json:"chunks"`
	}
	if err := json.Unmarshal(resumeRec.Body.Bytes(), &resumed); err != nil {
		t.Fatalf("decode resumed upload session: %v", err)
	}
	if resumed.Session.SessionID != created.Session.SessionID || resumed.Session.BytesVerified != int64(len(secondChunk)) || len(resumed.Chunks) != 1 {
		t.Fatalf("resumed session = %+v chunks=%+v, want same partial session and chunk", resumed.Session, resumed.Chunks)
	}

	firstReq := httptest.NewRequest(http.MethodPut, chunkURL+"0", bytes.NewReader(firstChunk))
	firstReq.Header.Set("X-Ultra-User-Id", "field-user")
	firstReq.Header.Set("X-Ultra-Org-Id", "field-org")
	firstReq.Header.Set("X-Upload-Offset", "0")
	firstReq.Header.Set("X-Upload-Chunk-Sha256", hex.EncodeToString(firstSHA[:]))
	firstRec := httptest.NewRecorder()
	router.ServeHTTP(firstRec, firstReq)
	if firstRec.Code != http.StatusOK {
		t.Fatalf("first chunk status = %d body=%s", firstRec.Code, firstRec.Body.String())
	}

	completeReq := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions/"+created.Session.SessionID+"/files/paper-1/complete", nil)
	completeReq.Header.Set("X-Ultra-User-Id", "field-user")
	completeReq.Header.Set("X-Ultra-Org-Id", "field-org")
	completeRec := httptest.NewRecorder()
	router.ServeHTTP(completeRec, completeReq)
	if completeRec.Code != http.StatusOK {
		t.Fatalf("complete session file status = %d body=%s", completeRec.Code, completeRec.Body.String())
	}
	var completed struct {
		Session  domain.UploadSessionRecord     `json:"session"`
		File     domain.UploadSessionFileRecord `json:"file"`
		Resource uploadedFileRecord             `json:"resource"`
	}
	if err := json.Unmarshal(completeRec.Body.Bytes(), &completed); err != nil {
		t.Fatalf("decode completed upload session file: %v", err)
	}
	if completed.Session.Status != "completed" || completed.Session.BytesCommitted != int64(len(payload)) {
		t.Fatalf("completed session = %+v, want committed bytes and completed status", completed.Session)
	}
	if completed.File.ComputedSHA256 != hex.EncodeToString(payloadSHA[:]) || completed.File.Status != "completed" {
		t.Fatalf("completed file = %+v, want computed sha and completed status", completed.File)
	}
	if completed.Resource.FileID == "" || completed.Resource.SHA256 != hex.EncodeToString(payloadSHA[:]) {
		t.Fatalf("completed resource = %+v, want cataloged upload resource", completed.Resource)
	}
	committedPath := filepath.Join(uploadRoot, completed.Resource.FileID+"__field-paper.pdf")
	committedBytes, err := os.ReadFile(committedPath)
	if err != nil {
		t.Fatalf("read committed upload: %v", err)
	}
	if !bytes.Equal(committedBytes, payload) {
		t.Fatalf("committed payload = %q, want %q", committedBytes, payload)
	}

	listReq := httptest.NewRequest(http.MethodGet, "/v2/resources?q=field-paper.pdf&limit=20", nil)
	listReq.Header.Set("X-Ultra-User-Id", "field-user")
	listReq.Header.Set("X-Ultra-Org-Id", "field-org")
	listRec := httptest.NewRecorder()
	router.ServeHTTP(listRec, listReq)
	if listRec.Code != http.StatusOK {
		t.Fatalf("list resources status = %d body=%s", listRec.Code, listRec.Body.String())
	}
	var listed resourcesResponse
	if err := json.Unmarshal(listRec.Body.Bytes(), &listed); err != nil {
		t.Fatalf("decode listed resources: %v", err)
	}
	if listed.Count != 1 || len(listed.Resources) != 1 || listed.Resources[0].FileID != completed.Resource.FileID {
		t.Fatalf("listed resources = %+v, want committed session resource", listed)
	}

	eventsReq := httptest.NewRequest(http.MethodGet, "/v2/upload-sessions/"+created.Session.SessionID, nil)
	eventsReq.Header.Set("X-Ultra-User-Id", "field-user")
	eventsReq.Header.Set("X-Ultra-Org-Id", "field-org")
	eventsRec := httptest.NewRecorder()
	router.ServeHTTP(eventsRec, eventsReq)
	if eventsRec.Code != http.StatusOK {
		t.Fatalf("status with upload session events = %d body=%s", eventsRec.Code, eventsRec.Body.String())
	}
	var audited struct {
		Events []uploadSessionEventPayload `json:"events"`
	}
	if err := json.Unmarshal(eventsRec.Body.Bytes(), &audited); err != nil {
		t.Fatalf("decode upload session events: %v", err)
	}
	for _, want := range []string{"upload_session.created", "upload_session.file_completed", "upload_session.completed"} {
		if !uploadSessionEventsContain(audited.Events, want) {
			t.Fatalf("upload session events = %+v, want %s", audited.Events, want)
		}
	}
	foundFileCompleted := false
	for _, event := range audited.Events {
		if event.EventType == "upload_session.file_completed" &&
			event.ActorUserID == "field-user" &&
			event.ActorOrgID == "field-org" &&
			event.Metadata["file_token"] == "paper-1" &&
			event.Metadata["resource_id"] == completed.Resource.FileID {
			foundFileCompleted = true
			break
		}
	}
	if !foundFileCompleted {
		t.Fatalf("upload session events = %+v, want file_completed metadata with file token/resource/actor", audited.Events)
	}
}

func TestV2UploadSessionCommittedResourceSupportsCoreFileManagerActions(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	payload := []byte("nifti volume bytes for nph cohort")
	payloadSHA := sha256.Sum256(payload)
	chunkSHA := sha256.Sum256(payload)
	declaredSHA := hex.EncodeToString(payloadSHA[:])

	createBody := fmt.Sprintf(`{
		"idempotency_key":"core-file-manager-session",
		"project_id":"nph-study",
		"total_bytes":%d,
		"files":[{
			"file_token":"nph-volume-a",
			"original_name":"subject-a-nph.nii.gz",
			"relative_path":"nph/subject-a-nph.nii.gz",
			"content_type":"application/gzip",
			"size_bytes":%d,
			"declared_sha256":"%s"
		}]
	}`, len(payload), len(payload), declaredSHA)
	created := createUploadSessionForTest(t, router, createBody, "alice", "org-a", http.StatusCreated)
	uploadChunkForTest(t, router, created.Session.SessionID, "nph-volume-a", 0, 0, payload, hex.EncodeToString(chunkSHA[:]), "alice", "org-a")
	completed := completeUploadSessionFileForTest(t, router, created.Session.SessionID, "nph-volume-a", "alice", "org-a", http.StatusOK)
	resourceID := completed.Resource.FileID
	if resourceID == "" || completed.Resource.SHA256 != declaredSHA || completed.Resource.ProjectID != "nph-study" {
		t.Fatalf("completed resource = %+v, want cataloged nph-study upload with checksum", completed.Resource)
	}

	ownerDownloadReq := httptest.NewRequest(http.MethodGet, "/v2/resources/"+resourceID+"/download", nil)
	ownerDownloadReq.Header.Set("X-Ultra-User-Id", "alice")
	ownerDownloadReq.Header.Set("X-Ultra-Org-Id", "org-a")
	ownerDownloadRec := httptest.NewRecorder()
	router.ServeHTTP(ownerDownloadRec, ownerDownloadReq)
	if ownerDownloadRec.Code != http.StatusOK {
		t.Fatalf("owner download status = %d body=%s, want 200", ownerDownloadRec.Code, ownerDownloadRec.Body.String())
	}
	if !bytes.Equal(ownerDownloadRec.Body.Bytes(), payload) {
		t.Fatalf("owner download body = %q, want committed payload", ownerDownloadRec.Body.String())
	}

	createFolderReq := httptest.NewRequest(http.MethodPost, "/v2/resource-collections", strings.NewReader(`{
		"name":"NPH review folder",
		"description":"Shared cohort files for review",
		"collection_type":"folder",
		"project_id":"nph-study",
		"metadata":{"label":"NPH"}
	}`))
	createFolderReq.Header.Set("Content-Type", "application/json")
	createFolderReq.Header.Set("X-Ultra-User-Id", "alice")
	createFolderReq.Header.Set("X-Ultra-Org-Id", "org-a")
	createFolderRec := httptest.NewRecorder()
	router.ServeHTTP(createFolderRec, createFolderReq)
	if createFolderRec.Code != http.StatusCreated {
		t.Fatalf("create folder status = %d body=%s, want 201", createFolderRec.Code, createFolderRec.Body.String())
	}
	var createdFolder resourceCollectionResponse
	if err := json.Unmarshal(createFolderRec.Body.Bytes(), &createdFolder); err != nil {
		t.Fatalf("decode created folder: %v", err)
	}
	if createdFolder.Collection.CollectionID == "" || createdFolder.Collection.Name != "NPH review folder" {
		t.Fatalf("created folder = %+v, want named folder", createdFolder.Collection)
	}

	addReq := httptest.NewRequest(
		http.MethodPost,
		"/v2/resource-collections/"+createdFolder.Collection.CollectionID+"/resources",
		strings.NewReader(fmt.Sprintf(`{"resource_ids":[%q]}`, resourceID)),
	)
	addReq.Header.Set("Content-Type", "application/json")
	addReq.Header.Set("X-Ultra-User-Id", "alice")
	addReq.Header.Set("X-Ultra-Org-Id", "org-a")
	addRec := httptest.NewRecorder()
	router.ServeHTTP(addRec, addReq)
	if addRec.Code != http.StatusOK {
		t.Fatalf("add resource to folder status = %d body=%s, want 200", addRec.Code, addRec.Body.String())
	}

	ownerFolderReq := httptest.NewRequest(http.MethodGet, "/v2/resource-collections/"+createdFolder.Collection.CollectionID+"/resources?q=subject-a&limit=10", nil)
	ownerFolderReq.Header.Set("X-Ultra-User-Id", "alice")
	ownerFolderReq.Header.Set("X-Ultra-Org-Id", "org-a")
	ownerFolderRec := httptest.NewRecorder()
	router.ServeHTTP(ownerFolderRec, ownerFolderReq)
	if ownerFolderRec.Code != http.StatusOK {
		t.Fatalf("owner folder resources status = %d body=%s, want 200", ownerFolderRec.Code, ownerFolderRec.Body.String())
	}
	var ownerFolder resourcesResponse
	if err := json.Unmarshal(ownerFolderRec.Body.Bytes(), &ownerFolder); err != nil {
		t.Fatalf("decode owner folder resources: %v", err)
	}
	if ownerFolder.Count != 1 || len(ownerFolder.Resources) != 1 || ownerFolder.Resources[0].FileID != resourceID {
		t.Fatalf("owner folder resources = %+v, want committed upload resource", ownerFolder)
	}
	if ownerFolder.Resources[0].Principal.UserID != "alice" || ownerFolder.Resources[0].SHA256 != declaredSHA || ownerFolder.Resources[0].Status != "active" {
		t.Fatalf("owner folder resource = %+v, want provenance, checksum, active state", ownerFolder.Resources[0])
	}

	shareReq := httptest.NewRequest(http.MethodPost, "/v2/resource-collections/"+createdFolder.Collection.CollectionID+"/shares", strings.NewReader(`{
		"grantee_user_id":"bob",
		"grantee_org_id":"org-b",
		"role":"read",
		"metadata":{"reason":"collaborative NPH review"}
	}`))
	shareReq.Header.Set("Content-Type", "application/json")
	shareReq.Header.Set("X-Ultra-User-Id", "alice")
	shareReq.Header.Set("X-Ultra-Org-Id", "org-a")
	shareRec := httptest.NewRecorder()
	router.ServeHTTP(shareRec, shareReq)
	if shareRec.Code != http.StatusCreated {
		t.Fatalf("share folder status = %d body=%s, want 201", shareRec.Code, shareRec.Body.String())
	}
	var shareResponse resourceCollectionShareGrantsCreateResponse
	if err := json.Unmarshal(shareRec.Body.Bytes(), &shareResponse); err != nil {
		t.Fatalf("decode folder share response: %v", err)
	}
	if shareResponse.Count != 1 || len(shareResponse.Grants) != 1 || shareResponse.Grants[0].ResourceID != resourceID {
		t.Fatalf("folder share response = %+v, want one inherited resource grant", shareResponse)
	}

	bobCollectionsReq := httptest.NewRequest(http.MethodGet, "/v2/resource-collections?collection_type=folder&q=NPH%20review&limit=10", nil)
	bobCollectionsReq.Header.Set("X-Ultra-User-Id", "bob")
	bobCollectionsReq.Header.Set("X-Ultra-Org-Id", "org-b")
	bobCollectionsRec := httptest.NewRecorder()
	router.ServeHTTP(bobCollectionsRec, bobCollectionsReq)
	if bobCollectionsRec.Code != http.StatusOK {
		t.Fatalf("bob folder list status = %d body=%s, want 200", bobCollectionsRec.Code, bobCollectionsRec.Body.String())
	}
	var bobCollections resourceCollectionsResponse
	if err := json.Unmarshal(bobCollectionsRec.Body.Bytes(), &bobCollections); err != nil {
		t.Fatalf("decode bob folder list: %v", err)
	}
	if bobCollections.Count != 1 || len(bobCollections.Collections) != 1 || bobCollections.Collections[0].CollectionID != createdFolder.Collection.CollectionID {
		t.Fatalf("bob folder list = %+v, want shared NPH folder", bobCollections)
	}

	bobFolderReq := httptest.NewRequest(http.MethodGet, "/v2/resource-collections/"+createdFolder.Collection.CollectionID+"/resources?q=subject-a&limit=10", nil)
	bobFolderReq.Header.Set("X-Ultra-User-Id", "bob")
	bobFolderReq.Header.Set("X-Ultra-Org-Id", "org-b")
	bobFolderRec := httptest.NewRecorder()
	router.ServeHTTP(bobFolderRec, bobFolderReq)
	if bobFolderRec.Code != http.StatusOK {
		t.Fatalf("bob folder resources status = %d body=%s, want 200", bobFolderRec.Code, bobFolderRec.Body.String())
	}
	var bobFolder resourcesResponse
	if err := json.Unmarshal(bobFolderRec.Body.Bytes(), &bobFolder); err != nil {
		t.Fatalf("decode bob folder resources: %v", err)
	}
	if bobFolder.Count != 1 || len(bobFolder.Resources) != 1 || bobFolder.Resources[0].FileID != resourceID {
		t.Fatalf("bob folder resources = %+v, want shared committed upload resource", bobFolder)
	}
	if !bobFolder.Resources[0].ShareSummary.SharedWithMe {
		t.Fatalf("bob shared resource summary = %+v, want shared_with_me", bobFolder.Resources[0].ShareSummary)
	}

	bobDownloadReq := httptest.NewRequest(http.MethodGet, "/v2/resources/"+resourceID+"/download", nil)
	bobDownloadReq.Header.Set("X-Ultra-User-Id", "bob")
	bobDownloadReq.Header.Set("X-Ultra-Org-Id", "org-b")
	bobDownloadRec := httptest.NewRecorder()
	router.ServeHTTP(bobDownloadRec, bobDownloadReq)
	if bobDownloadRec.Code != http.StatusOK {
		t.Fatalf("bob download status = %d body=%s, want 200", bobDownloadRec.Code, bobDownloadRec.Body.String())
	}
	if !bytes.Equal(bobDownloadRec.Body.Bytes(), payload) {
		t.Fatalf("bob download body = %q, want original payload", bobDownloadRec.Body.String())
	}

	bobRenameReq := httptest.NewRequest(http.MethodPatch, "/v2/resource-collections/"+createdFolder.Collection.CollectionID, strings.NewReader(`{"name":"Bob rename attempt"}`))
	bobRenameReq.Header.Set("Content-Type", "application/json")
	bobRenameReq.Header.Set("X-Ultra-User-Id", "bob")
	bobRenameReq.Header.Set("X-Ultra-Org-Id", "org-b")
	bobRenameRec := httptest.NewRecorder()
	router.ServeHTTP(bobRenameRec, bobRenameReq)
	if bobRenameRec.Code != http.StatusNotFound {
		t.Fatalf("bob rename shared folder status = %d body=%s, want owner-only 404", bobRenameRec.Code, bobRenameRec.Body.String())
	}

	charlieFolderReq := httptest.NewRequest(http.MethodGet, "/v2/resource-collections/"+createdFolder.Collection.CollectionID+"/resources?limit=10", nil)
	charlieFolderReq.Header.Set("X-Ultra-User-Id", "charlie")
	charlieFolderReq.Header.Set("X-Ultra-Org-Id", "org-c")
	charlieFolderRec := httptest.NewRecorder()
	router.ServeHTTP(charlieFolderRec, charlieFolderReq)
	if charlieFolderRec.Code != http.StatusNotFound {
		t.Fatalf("charlie folder resources status = %d body=%s, want 404", charlieFolderRec.Code, charlieFolderRec.Body.String())
	}

	events := recordedResourceEvents(t, mem, resourceID)
	for _, want := range []string{"resource.uploaded", "resource.collection_added", "resource.shared"} {
		if !resourceEventsContain(events, want) {
			t.Fatalf("resource events = %+v, want %s audit event", events, want)
		}
	}
}

func TestV2UploadSessionPauseResumeBlocksWrites(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	payload := []byte("pause resume field upload")
	payloadSHA := sha256.Sum256(payload)
	chunkSHA := sha256.Sum256(payload)
	createBody := uploadSessionCreateBody("pause-session-1", "pause-file", "pause-paper.pdf", "application/pdf", payload, hex.EncodeToString(payloadSHA[:]))

	created := createUploadSessionForTest(t, router, createBody, "pause-user", "pause-org", http.StatusCreated)
	pauseReq := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions/"+created.Session.SessionID+"/pause", nil)
	pauseReq.Header.Set("X-Ultra-User-Id", "pause-user")
	pauseReq.Header.Set("X-Ultra-Org-Id", "pause-org")
	pauseRec := httptest.NewRecorder()
	router.ServeHTTP(pauseRec, pauseReq)
	if pauseRec.Code != http.StatusOK {
		t.Fatalf("pause upload session status = %d body=%s, want 200", pauseRec.Code, pauseRec.Body.String())
	}
	var paused uploadSessionResponse
	if err := json.Unmarshal(pauseRec.Body.Bytes(), &paused); err != nil {
		t.Fatalf("decode paused upload session: %v", err)
	}
	if paused.Session.SessionID != created.Session.SessionID || paused.Session.Status != "paused" {
		t.Fatalf("paused session = %+v, want same paused session", paused.Session)
	}

	chunkReq := httptest.NewRequest(http.MethodPut, "/v2/upload-sessions/"+created.Session.SessionID+"/files/pause-file/chunks/0", bytes.NewReader(payload))
	chunkReq.Header.Set("X-Ultra-User-Id", "pause-user")
	chunkReq.Header.Set("X-Ultra-Org-Id", "pause-org")
	chunkReq.Header.Set("X-Upload-Offset", "0")
	chunkReq.Header.Set("X-Upload-Chunk-Sha256", hex.EncodeToString(chunkSHA[:]))
	chunkRec := httptest.NewRecorder()
	router.ServeHTTP(chunkRec, chunkReq)
	if chunkRec.Code != http.StatusConflict {
		t.Fatalf("chunk while paused status = %d body=%s, want 409", chunkRec.Code, chunkRec.Body.String())
	}
	if !strings.Contains(chunkRec.Body.String(), "paused") {
		t.Fatalf("chunk while paused body = %s, want paused conflict", chunkRec.Body.String())
	}

	completeRec := completeUploadSessionFileRaw(t, router, created.Session.SessionID, "pause-file", "pause-user", "pause-org")
	if completeRec.Code != http.StatusConflict {
		t.Fatalf("complete while paused status = %d body=%s, want 409", completeRec.Code, completeRec.Body.String())
	}
	if !strings.Contains(completeRec.Body.String(), "paused") {
		t.Fatalf("complete while paused body = %s, want paused conflict", completeRec.Body.String())
	}

	resumeReq := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions/"+created.Session.SessionID+"/resume", nil)
	resumeReq.Header.Set("X-Ultra-User-Id", "pause-user")
	resumeReq.Header.Set("X-Ultra-Org-Id", "pause-org")
	resumeRec := httptest.NewRecorder()
	router.ServeHTTP(resumeRec, resumeReq)
	if resumeRec.Code != http.StatusOK {
		t.Fatalf("resume upload session status = %d body=%s, want 200", resumeRec.Code, resumeRec.Body.String())
	}
	var resumed uploadSessionResponse
	if err := json.Unmarshal(resumeRec.Body.Bytes(), &resumed); err != nil {
		t.Fatalf("decode resumed upload session: %v", err)
	}
	if resumed.Session.SessionID != created.Session.SessionID || resumed.Session.Status != "active" {
		t.Fatalf("resumed session = %+v, want same active session", resumed.Session)
	}

	uploadChunkForTest(t, router, created.Session.SessionID, "pause-file", 0, 0, payload, hex.EncodeToString(chunkSHA[:]), "pause-user", "pause-org")
	completed := completeUploadSessionFileForTest(t, router, created.Session.SessionID, "pause-file", "pause-user", "pause-org", http.StatusOK)
	if completed.Session.Status != "completed" || completed.Resource.SHA256 != hex.EncodeToString(payloadSHA[:]) {
		t.Fatalf("completed after resume = %+v resource=%+v, want committed resource", completed.Session, completed.Resource)
	}

	statusReq := httptest.NewRequest(http.MethodGet, "/v2/upload-sessions/"+created.Session.SessionID, nil)
	statusReq.Header.Set("X-Ultra-User-Id", "pause-user")
	statusReq.Header.Set("X-Ultra-Org-Id", "pause-org")
	statusRec := httptest.NewRecorder()
	router.ServeHTTP(statusRec, statusReq)
	if statusRec.Code != http.StatusOK {
		t.Fatalf("status after pause/resume/complete = %d body=%s", statusRec.Code, statusRec.Body.String())
	}
	var audited struct {
		Events []uploadSessionEventPayload `json:"events"`
	}
	if err := json.Unmarshal(statusRec.Body.Bytes(), &audited); err != nil {
		t.Fatalf("decode upload session event stream: %v", err)
	}
	for _, want := range []string{"upload_session.paused", "upload_session.resumed", "upload_session.completed"} {
		if !uploadSessionEventsContain(audited.Events, want) {
			t.Fatalf("upload session events = %+v, want %s", audited.Events, want)
		}
	}
}

func TestV2UploadSessionCancelIsAudited(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	payload := []byte("cancel session audit")
	payloadSHA := sha256.Sum256(payload)
	createBody := uploadSessionCreateBody("cancel-audit-session", "cancel-file", "cancel-paper.pdf", "application/pdf", payload, hex.EncodeToString(payloadSHA[:]))
	created := createUploadSessionForTest(t, router, createBody, "cancel-user", "cancel-org", http.StatusCreated)

	cancelReq := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions/"+created.Session.SessionID+"/cancel", nil)
	cancelReq.Header.Set("X-Ultra-User-Id", "cancel-user")
	cancelReq.Header.Set("X-Ultra-Org-Id", "cancel-org")
	cancelRec := httptest.NewRecorder()
	router.ServeHTTP(cancelRec, cancelReq)
	if cancelRec.Code != http.StatusOK {
		t.Fatalf("cancel upload session status = %d body=%s, want 200", cancelRec.Code, cancelRec.Body.String())
	}
	var canceled struct {
		Session domain.UploadSessionRecord  `json:"session"`
		Events  []uploadSessionEventPayload `json:"events"`
	}
	if err := json.Unmarshal(cancelRec.Body.Bytes(), &canceled); err != nil {
		t.Fatalf("decode canceled upload session: %v", err)
	}
	if canceled.Session.Status != "canceled" {
		t.Fatalf("canceled session = %+v, want canceled status", canceled.Session)
	}
	if !uploadSessionEventsContain(canceled.Events, "upload_session.created") || !uploadSessionEventsContain(canceled.Events, "upload_session.canceled") {
		t.Fatalf("upload session events = %+v, want created and canceled audit events", canceled.Events)
	}
	foundCancel := false
	for _, event := range canceled.Events {
		if event.EventType == "upload_session.canceled" &&
			event.ActorUserID == "cancel-user" &&
			event.ActorOrgID == "cancel-org" &&
			event.Metadata["status"] == "canceled" {
			foundCancel = true
			break
		}
	}
	if !foundCancel {
		t.Fatalf("upload session events = %+v, want canceled metadata with actor and status", canceled.Events)
	}
}

func TestV2UploadSessionCancelRejectsCompletedSession(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	payload := []byte("completed upload sessions are terminal")
	payloadSHA := sha256.Sum256(payload)
	chunkSHA := sha256.Sum256(payload)
	createBody := uploadSessionCreateBody("terminal-cancel-session", "terminal-cancel-file", "terminal-paper.pdf", "application/pdf", payload, hex.EncodeToString(payloadSHA[:]))
	created := createUploadSessionForTest(t, router, createBody, "terminal-user", "terminal-org", http.StatusCreated)

	uploadChunkForTest(t, router, created.Session.SessionID, "terminal-cancel-file", 0, 0, payload, hex.EncodeToString(chunkSHA[:]), "terminal-user", "terminal-org")
	completed := completeUploadSessionFileForTest(t, router, created.Session.SessionID, "terminal-cancel-file", "terminal-user", "terminal-org", http.StatusOK)
	if completed.Session.Status != "completed" {
		t.Fatalf("completed session = %+v, want completed before cancel", completed.Session)
	}

	cancelReq := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions/"+created.Session.SessionID+"/cancel", nil)
	cancelReq.Header.Set("X-Ultra-User-Id", "terminal-user")
	cancelReq.Header.Set("X-Ultra-Org-Id", "terminal-org")
	cancelRec := httptest.NewRecorder()
	router.ServeHTTP(cancelRec, cancelReq)
	if cancelRec.Code != http.StatusConflict {
		t.Fatalf("cancel completed upload session status = %d body=%s, want 409", cancelRec.Code, cancelRec.Body.String())
	}
	if !strings.Contains(cancelRec.Body.String(), "completed") {
		t.Fatalf("cancel completed upload session body = %s, want completed conflict", cancelRec.Body.String())
	}

	statusReq := httptest.NewRequest(http.MethodGet, "/v2/upload-sessions/"+created.Session.SessionID, nil)
	statusReq.Header.Set("X-Ultra-User-Id", "terminal-user")
	statusReq.Header.Set("X-Ultra-Org-Id", "terminal-org")
	statusRec := httptest.NewRecorder()
	router.ServeHTTP(statusRec, statusReq)
	if statusRec.Code != http.StatusOK {
		t.Fatalf("status after rejected terminal cancel = %d body=%s", statusRec.Code, statusRec.Body.String())
	}
	var current struct {
		Session domain.UploadSessionRecord  `json:"session"`
		Events  []uploadSessionEventPayload `json:"events"`
	}
	if err := json.Unmarshal(statusRec.Body.Bytes(), &current); err != nil {
		t.Fatalf("decode terminal upload session status: %v", err)
	}
	if current.Session.Status != "completed" || current.Session.BytesCommitted != int64(len(payload)) {
		t.Fatalf("session after rejected terminal cancel = %+v, want completed with committed bytes", current.Session)
	}
	if uploadSessionEventsContain(current.Events, "upload_session.canceled") {
		t.Fatalf("upload session events = %+v, want no canceled event after rejected terminal cancel", current.Events)
	}
	if !uploadSessionEventsContain(current.Events, "upload_session.completed") {
		t.Fatalf("upload session events = %+v, want completed event preserved", current.Events)
	}
}

func TestV2UploadSessionCancelRejectsCanceledSession(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	payload := []byte("already canceled upload sessions stay terminal")
	payloadSHA := sha256.Sum256(payload)
	createBody := uploadSessionCreateBody("repeated-cancel-session", "repeated-cancel-file", "repeated-cancel.pdf", "application/pdf", payload, hex.EncodeToString(payloadSHA[:]))
	created := createUploadSessionForTest(t, router, createBody, "repeated-cancel-user", "repeated-cancel-org", http.StatusCreated)

	firstCancelReq := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions/"+created.Session.SessionID+"/cancel", nil)
	firstCancelReq.Header.Set("X-Ultra-User-Id", "repeated-cancel-user")
	firstCancelReq.Header.Set("X-Ultra-Org-Id", "repeated-cancel-org")
	firstCancelRec := httptest.NewRecorder()
	router.ServeHTTP(firstCancelRec, firstCancelReq)
	if firstCancelRec.Code != http.StatusOK {
		t.Fatalf("initial cancel upload session status = %d body=%s, want 200", firstCancelRec.Code, firstCancelRec.Body.String())
	}

	secondCancelReq := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions/"+created.Session.SessionID+"/cancel", nil)
	secondCancelReq.Header.Set("X-Ultra-User-Id", "repeated-cancel-user")
	secondCancelReq.Header.Set("X-Ultra-Org-Id", "repeated-cancel-org")
	secondCancelRec := httptest.NewRecorder()
	router.ServeHTTP(secondCancelRec, secondCancelReq)
	if secondCancelRec.Code != http.StatusConflict {
		t.Fatalf("repeated cancel upload session status = %d body=%s, want 409", secondCancelRec.Code, secondCancelRec.Body.String())
	}
	if !strings.Contains(secondCancelRec.Body.String(), "canceled") {
		t.Fatalf("repeated cancel upload session body = %s, want canceled conflict", secondCancelRec.Body.String())
	}

	statusReq := httptest.NewRequest(http.MethodGet, "/v2/upload-sessions/"+created.Session.SessionID, nil)
	statusReq.Header.Set("X-Ultra-User-Id", "repeated-cancel-user")
	statusReq.Header.Set("X-Ultra-Org-Id", "repeated-cancel-org")
	statusRec := httptest.NewRecorder()
	router.ServeHTTP(statusRec, statusReq)
	if statusRec.Code != http.StatusOK {
		t.Fatalf("status after repeated cancel = %d body=%s", statusRec.Code, statusRec.Body.String())
	}
	var current struct {
		Session domain.UploadSessionRecord  `json:"session"`
		Events  []uploadSessionEventPayload `json:"events"`
	}
	if err := json.Unmarshal(statusRec.Body.Bytes(), &current); err != nil {
		t.Fatalf("decode repeated-cancel upload session status: %v", err)
	}
	if current.Session.Status != "canceled" {
		t.Fatalf("session after repeated cancel = %+v, want canceled terminal state", current.Session)
	}
	cancelEvents := 0
	for _, event := range current.Events {
		if event.EventType == "upload_session.canceled" {
			cancelEvents++
		}
	}
	if cancelEvents != 1 {
		t.Fatalf("upload session events = %+v, want exactly one canceled event", current.Events)
	}
}

func TestV2UploadSessionRejectsChecksumMismatch(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	payload := []byte("valid chunk bytes")
	payloadSHA := sha256.Sum256(payload)
	createBody := fmt.Sprintf(`{
		"total_bytes":%d,
		"files":[{
			"file_token":"nii-1",
			"original_name":"brain.nii",
			"content_type":"application/x-nifti",
			"size_bytes":%d,
			"declared_sha256":"%s"
		}]
	}`, len(payload), len(payload), hex.EncodeToString(payloadSHA[:]))
	createReq := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions", strings.NewReader(createBody))
	createReq.Header.Set("Content-Type", "application/json")
	createReq.Header.Set("X-Ultra-User-Id", "field-user")
	createRec := httptest.NewRecorder()
	router.ServeHTTP(createRec, createReq)
	if createRec.Code != http.StatusCreated {
		t.Fatalf("create upload session status = %d body=%s", createRec.Code, createRec.Body.String())
	}
	var created struct {
		Session domain.UploadSessionRecord `json:"session"`
	}
	if err := json.Unmarshal(createRec.Body.Bytes(), &created); err != nil {
		t.Fatalf("decode created upload session: %v", err)
	}

	chunkReq := httptest.NewRequest(http.MethodPut, "/v2/upload-sessions/"+created.Session.SessionID+"/files/nii-1/chunks/0", bytes.NewReader(payload))
	chunkReq.Header.Set("X-Ultra-User-Id", "field-user")
	chunkReq.Header.Set("X-Upload-Offset", "0")
	chunkReq.Header.Set("X-Upload-Chunk-Sha256", strings.Repeat("0", 64))
	chunkRec := httptest.NewRecorder()
	router.ServeHTTP(chunkRec, chunkReq)
	if chunkRec.Code != http.StatusBadRequest {
		t.Fatalf("mismatched chunk status = %d body=%s, want 400", chunkRec.Code, chunkRec.Body.String())
	}
	if !strings.Contains(chunkRec.Body.String(), "chunk checksum mismatch") {
		t.Fatalf("mismatch body = %s, want checksum mismatch", chunkRec.Body.String())
	}

	statusReq := httptest.NewRequest(http.MethodGet, "/v2/upload-sessions/"+created.Session.SessionID, nil)
	statusReq.Header.Set("X-Ultra-User-Id", "field-user")
	statusRec := httptest.NewRecorder()
	router.ServeHTTP(statusRec, statusReq)
	if statusRec.Code != http.StatusOK {
		t.Fatalf("status after mismatch = %d body=%s", statusRec.Code, statusRec.Body.String())
	}
	var status struct {
		Session domain.UploadSessionRecord `json:"session"`
		Chunks  []domain.UploadChunkRecord `json:"chunks"`
	}
	if err := json.Unmarshal(statusRec.Body.Bytes(), &status); err != nil {
		t.Fatalf("decode status after mismatch: %v", err)
	}
	if status.Session.BytesReceived != 0 || status.Session.BytesVerified != 0 {
		t.Fatalf("status after mismatch = %+v, want no durable received or verified bytes", status.Session)
	}
	if len(status.Chunks) != 1 {
		t.Fatalf("chunks after mismatch = %+v, want one durable failed chunk attempt", status.Chunks)
	}
	failedChunk := status.Chunks[0]
	if failedChunk.Status != "failed" || failedChunk.Error != "chunk checksum mismatch" || failedChunk.SizeBytes != int64(len(payload)) {
		t.Fatalf("failed chunk after mismatch = %+v, want failed checksum record with attempted size", failedChunk)
	}
}

func TestV2UploadSessionRetriesFailedChecksumChunkAndCommits(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	payload := []byte("retry after failed checksum chunk")
	payloadSHA := sha256.Sum256(payload)
	createBody := uploadSessionCreateBody("retry-failed-chunk-session", "retry-failed-chunk-file", "retry-failed.nii.gz", "application/x-nifti", payload, hex.EncodeToString(payloadSHA[:]))
	created := createUploadSessionForTest(t, router, createBody, "retry-chunk-user", "retry-chunk-org", http.StatusCreated)

	badReq := httptest.NewRequest(http.MethodPut, "/v2/upload-sessions/"+created.Session.SessionID+"/files/retry-failed-chunk-file/chunks/0", bytes.NewReader(payload))
	badReq.Header.Set("X-Ultra-User-Id", "retry-chunk-user")
	badReq.Header.Set("X-Ultra-Org-Id", "retry-chunk-org")
	badReq.Header.Set("X-Upload-Offset", "0")
	badReq.Header.Set("X-Upload-Chunk-Sha256", strings.Repeat("0", 64))
	badRec := httptest.NewRecorder()
	router.ServeHTTP(badRec, badReq)
	if badRec.Code != http.StatusBadRequest {
		t.Fatalf("failed chunk attempt status = %d body=%s, want 400", badRec.Code, badRec.Body.String())
	}

	statusAfterFailureReq := httptest.NewRequest(http.MethodGet, "/v2/upload-sessions/"+created.Session.SessionID, nil)
	statusAfterFailureReq.Header.Set("X-Ultra-User-Id", "retry-chunk-user")
	statusAfterFailureReq.Header.Set("X-Ultra-Org-Id", "retry-chunk-org")
	statusAfterFailureRec := httptest.NewRecorder()
	router.ServeHTTP(statusAfterFailureRec, statusAfterFailureReq)
	if statusAfterFailureRec.Code != http.StatusOK {
		t.Fatalf("status after failed chunk attempt = %d body=%s", statusAfterFailureRec.Code, statusAfterFailureRec.Body.String())
	}
	var failedStatus struct {
		Session domain.UploadSessionRecord `json:"session"`
		Chunks  []domain.UploadChunkRecord `json:"chunks"`
	}
	if err := json.Unmarshal(statusAfterFailureRec.Body.Bytes(), &failedStatus); err != nil {
		t.Fatalf("decode status after failed chunk attempt: %v", err)
	}
	if failedStatus.Session.BytesReceived != 0 || failedStatus.Session.BytesVerified != 0 || len(failedStatus.Chunks) != 1 || failedStatus.Chunks[0].Status != "failed" {
		t.Fatalf("status after failed chunk attempt = session %+v chunks %+v, want one uncounted failed chunk", failedStatus.Session, failedStatus.Chunks)
	}

	uploadChunkForTest(t, router, created.Session.SessionID, "retry-failed-chunk-file", 0, 0, payload, hex.EncodeToString(payloadSHA[:]), "retry-chunk-user", "retry-chunk-org")

	statusAfterRetryReq := httptest.NewRequest(http.MethodGet, "/v2/upload-sessions/"+created.Session.SessionID, nil)
	statusAfterRetryReq.Header.Set("X-Ultra-User-Id", "retry-chunk-user")
	statusAfterRetryReq.Header.Set("X-Ultra-Org-Id", "retry-chunk-org")
	statusAfterRetryRec := httptest.NewRecorder()
	router.ServeHTTP(statusAfterRetryRec, statusAfterRetryReq)
	if statusAfterRetryRec.Code != http.StatusOK {
		t.Fatalf("status after chunk retry = %d body=%s", statusAfterRetryRec.Code, statusAfterRetryRec.Body.String())
	}
	var retriedStatus struct {
		Session domain.UploadSessionRecord `json:"session"`
		Chunks  []domain.UploadChunkRecord `json:"chunks"`
	}
	if err := json.Unmarshal(statusAfterRetryRec.Body.Bytes(), &retriedStatus); err != nil {
		t.Fatalf("decode status after chunk retry: %v", err)
	}
	if retriedStatus.Session.BytesReceived != int64(len(payload)) || retriedStatus.Session.BytesVerified != int64(len(payload)) {
		t.Fatalf("status after chunk retry = %+v, want only retried bytes counted", retriedStatus.Session)
	}
	if len(retriedStatus.Chunks) != 1 || retriedStatus.Chunks[0].Status != "verified" || retriedStatus.Chunks[0].Error != "" {
		t.Fatalf("chunks after retry = %+v, want failed manifest replaced by verified chunk", retriedStatus.Chunks)
	}

	completed := completeUploadSessionFileForTest(t, router, created.Session.SessionID, "retry-failed-chunk-file", "retry-chunk-user", "retry-chunk-org", http.StatusOK)
	if completed.Session.Status != "completed" || completed.Session.BytesCommitted != int64(len(payload)) || completed.Resource.SHA256 != hex.EncodeToString(payloadSHA[:]) {
		t.Fatalf("completed after failed chunk retry = session %+v resource %+v, want committed retried payload", completed.Session, completed.Resource)
	}
}

func TestV2UploadSessionCompleteFileRetryIsIdempotent(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	files, body, totalBytes := largeFolderUploadFixture(t, 2, "idempotent-complete-session")
	created := createUploadSessionForTest(t, router, string(body), "complete-retry-user", "complete-retry-org", http.StatusCreated)

	firstFile := files[0]
	uploadChunkForTest(t, router, created.Session.SessionID, firstFile.token, 0, 0, firstFile.payload, firstFile.sha, "complete-retry-user", "complete-retry-org")
	firstComplete := completeUploadSessionFileForTest(t, router, created.Session.SessionID, firstFile.token, "complete-retry-user", "complete-retry-org", http.StatusOK)
	if firstComplete.Session.Status != "active" || firstComplete.File.Status != "completed" || firstComplete.Resource.FileID == "" {
		t.Fatalf("first complete = session %+v file %+v resource %+v, want active session with completed file", firstComplete.Session, firstComplete.File, firstComplete.Resource)
	}

	retriedComplete := completeUploadSessionFileForTest(t, router, created.Session.SessionID, firstFile.token, "complete-retry-user", "complete-retry-org", http.StatusOK)
	if retriedComplete.Session.Status != "active" || retriedComplete.File.Status != "completed" || retriedComplete.Resource.FileID != firstComplete.Resource.FileID {
		t.Fatalf("retried complete = session %+v file %+v resource %+v, want same completed file/resource on active session", retriedComplete.Session, retriedComplete.File, retriedComplete.Resource)
	}

	secondFile := files[1]
	uploadChunkForTest(t, router, created.Session.SessionID, secondFile.token, 0, 0, secondFile.payload, secondFile.sha, "complete-retry-user", "complete-retry-org")
	secondComplete := completeUploadSessionFileForTest(t, router, created.Session.SessionID, secondFile.token, "complete-retry-user", "complete-retry-org", http.StatusOK)
	if secondComplete.Session.Status != "completed" || secondComplete.Session.BytesCommitted != totalBytes {
		t.Fatalf("second complete = %+v, want completed session with %d committed bytes", secondComplete.Session, totalBytes)
	}

	statusReq := httptest.NewRequest(http.MethodGet, "/v2/upload-sessions/"+created.Session.SessionID, nil)
	statusReq.Header.Set("X-Ultra-User-Id", "complete-retry-user")
	statusReq.Header.Set("X-Ultra-Org-Id", "complete-retry-org")
	statusRec := httptest.NewRecorder()
	router.ServeHTTP(statusRec, statusReq)
	if statusRec.Code != http.StatusOK {
		t.Fatalf("status after idempotent complete retry = %d body=%s", statusRec.Code, statusRec.Body.String())
	}
	var current struct {
		Events []uploadSessionEventPayload `json:"events"`
	}
	if err := json.Unmarshal(statusRec.Body.Bytes(), &current); err != nil {
		t.Fatalf("decode upload session events after idempotent complete retry: %v", err)
	}
	firstFileCompletedEvents := 0
	for _, event := range current.Events {
		if event.EventType == "upload_session.file_completed" && event.Metadata["file_token"] == firstFile.token {
			firstFileCompletedEvents++
		}
	}
	if firstFileCompletedEvents != 1 {
		t.Fatalf("upload session events = %+v, want one file_completed event for retried file", current.Events)
	}
}

// TestV2UploadSessionCompleteFileConcurrentDoesNotDuplicate fires many simultaneous
// /complete calls for the SAME file (a client retry / double-submit / network replay).
// Without serialization each would mint a distinct resourceID and catalog a separate
// resource for one upload — duplicate entry, leaked bytes on disk, double-charged quota.
// The completion lock must make exactly one resource win and the rest observe it.
func TestV2UploadSessionCompleteFileConcurrentDoesNotDuplicate(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	const userID, orgID = "concurrent-complete-user", "concurrent-complete-org"
	files, body, _ := largeFolderUploadFixture(t, 1, "concurrent-complete-session")
	created := createUploadSessionForTest(t, router, string(body), userID, orgID, http.StatusCreated)
	f := files[0]
	uploadChunkForTest(t, router, created.Session.SessionID, f.token, 0, 0, f.payload, f.sha, userID, orgID)

	const racers = 8
	recs := make([]*httptest.ResponseRecorder, racers)
	start := make(chan struct{})
	var wg sync.WaitGroup
	url := fmt.Sprintf("/v2/upload-sessions/%s/files/%s/complete", created.Session.SessionID, f.token)
	for i := 0; i < racers; i++ {
		wg.Add(1)
		go func(i int) { // no t.* calls in goroutines: build + serve inline
			defer wg.Done()
			req := httptest.NewRequest(http.MethodPost, url, nil)
			req.Header.Set("X-Ultra-User-Id", userID)
			req.Header.Set("X-Ultra-Org-Id", orgID)
			rec := httptest.NewRecorder()
			<-start // line everyone up to maximize contention
			router.ServeHTTP(rec, req)
			recs[i] = rec
		}(i)
	}
	close(start)
	wg.Wait()

	resourceIDs := map[string]struct{}{}
	okCount := 0
	for i, rec := range recs {
		switch rec.Code {
		case http.StatusOK:
			okCount++
			var resp uploadSessionFileCompleteResponse
			if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
				t.Fatalf("racer %d decode: %v", i, err)
			}
			if resp.Resource.FileID == "" {
				t.Fatalf("racer %d completed with empty resource id: %s", i, rec.Body.String())
			}
			resourceIDs[resp.Resource.FileID] = struct{}{}
		case http.StatusConflict:
			// acceptable: a loser may legitimately 409 if it observes an in-progress commit
		default:
			t.Fatalf("racer %d status = %d body=%s, want 200 or 409", i, rec.Code, rec.Body.String())
		}
	}
	if okCount == 0 {
		t.Fatalf("no racer completed the file successfully")
	}
	if len(resourceIDs) != 1 {
		t.Fatalf("concurrent completion produced %d distinct resources %v, want exactly 1", len(resourceIDs), resourceIDs)
	}

	// The catalog must hold exactly one resource — no duplicate / orphaned entry.
	records, err := mem.ListResources(context.Background(), "", 100)
	if err != nil {
		t.Fatalf("ListResources: %v", err)
	}
	if len(records) != 1 {
		t.Fatalf("catalog has %d resources after concurrent completion, want exactly 1", len(records))
	}

	// And exactly one file_completed event was recorded.
	statusReq := httptest.NewRequest(http.MethodGet, "/v2/upload-sessions/"+created.Session.SessionID, nil)
	statusReq.Header.Set("X-Ultra-User-Id", userID)
	statusReq.Header.Set("X-Ultra-Org-Id", orgID)
	statusRec := httptest.NewRecorder()
	router.ServeHTTP(statusRec, statusReq)
	var current struct {
		Events []uploadSessionEventPayload `json:"events"`
	}
	if err := json.Unmarshal(statusRec.Body.Bytes(), &current); err != nil {
		t.Fatalf("decode upload session events: %v", err)
	}
	completedEvents := 0
	for _, event := range current.Events {
		if event.EventType == "upload_session.file_completed" && event.Metadata["file_token"] == f.token {
			completedEvents++
		}
	}
	if completedEvents != 1 {
		t.Fatalf("file_completed events = %d, want exactly 1", completedEvents)
	}
}

func TestV2UploadSessionResumesAfterHandlerRestart(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	payload := []byte("restart durable upload bytes")
	firstChunk := payload[:8]
	secondChunk := payload[8:]
	payloadSHA := sha256.Sum256(payload)
	firstSHA := sha256.Sum256(firstChunk)
	secondSHA := sha256.Sum256(secondChunk)
	createBody := uploadSessionCreateBody("restart-session-1", "restart-file", "restart-paper.pdf", "application/pdf", payload, hex.EncodeToString(payloadSHA[:]))

	created := createUploadSessionForTest(t, router, createBody, "restart-user", "restart-org", http.StatusCreated)
	if created.Limits.MaxParallelChunks != 8 || created.Limits.MaxParallelFiles != 4 || created.Limits.MaxFilesPerSession < 1000 {
		t.Fatalf("upload session limits = %+v, want default backpressure hints", created.Limits)
	}
	uploadChunkForTest(t, router, created.Session.SessionID, "restart-file", 0, 0, firstChunk, hex.EncodeToString(firstSHA[:]), "restart-user", "restart-org")

	restartedRouter := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	resumed := createUploadSessionForTest(t, restartedRouter, createBody, "restart-user", "restart-org", http.StatusOK)
	if resumed.Session.SessionID != created.Session.SessionID || resumed.Session.BytesVerified != int64(len(firstChunk)) || len(resumed.Chunks) != 1 {
		t.Fatalf("resumed after restart = %+v chunks=%+v, want same verified partial session", resumed.Session, resumed.Chunks)
	}

	uploadChunkForTest(t, restartedRouter, resumed.Session.SessionID, "restart-file", 1, int64(len(firstChunk)), secondChunk, hex.EncodeToString(secondSHA[:]), "restart-user", "restart-org")
	completed := completeUploadSessionFileForTest(t, restartedRouter, resumed.Session.SessionID, "restart-file", "restart-user", "restart-org", http.StatusOK)
	if completed.Session.Status != "completed" || completed.Resource.SHA256 != hex.EncodeToString(payloadSHA[:]) {
		t.Fatalf("completed after restart = %+v resource=%+v, want completed expected sha", completed.Session, completed.Resource)
	}
}

func TestV2UploadSessionRejectsIdempotencyReplayWithDifferentManifest(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: t.TempDir(),
	})
	firstPayload := []byte("first folder manifest")
	firstSHA := sha256.Sum256(firstPayload)
	firstBody := uploadSessionCreateBody("field-folder-idem", "scan-a", "scan-a.nii.gz", "application/gzip", firstPayload, hex.EncodeToString(firstSHA[:]))

	created := createUploadSessionForTest(t, router, firstBody, "idem-user", "idem-org", http.StatusCreated)
	replayed := createUploadSessionForTest(t, router, firstBody, "idem-user", "idem-org", http.StatusOK)
	if replayed.Session.SessionID != created.Session.SessionID {
		t.Fatalf("exact idempotency replay returned session %q, want original %q", replayed.Session.SessionID, created.Session.SessionID)
	}

	secondPayload := []byte("different folder manifest")
	secondSHA := sha256.Sum256(secondPayload)
	secondBody := uploadSessionCreateBody("field-folder-idem", "scan-b", "scan-b.nii.gz", "application/gzip", secondPayload, hex.EncodeToString(secondSHA[:]))
	req := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions", strings.NewReader(secondBody))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Ultra-User-Id", "idem-user")
	req.Header.Set("X-Ultra-Org-Id", "idem-org")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusConflict {
		t.Fatalf("changed idempotency replay status = %d body=%s, want 409", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), "idempotency") {
		t.Fatalf("changed idempotency replay body = %s, want idempotency conflict", rec.Body.String())
	}
}

func TestV2UploadSessionResumesAfterPostgresBackedHandlerRestart(t *testing.T) {
	ctx := context.Background()
	firstPool := testdb.Pool(t)
	if err := store.ApplyPostgresSchema(ctx, firstPool); err != nil {
		t.Fatalf("ApplyPostgresSchema: %v", err)
	}

	uploadRoot := t.TempDir()
	firstStore := store.NewPostgresStore(firstPool)
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(firstStore, eventbus.NewMemoryBus()),
		Store:      firstStore,
		UploadRoot: uploadRoot,
	})
	payload := []byte("postgres durable restart upload bytes")
	firstChunk := payload[:17]
	secondChunk := payload[17:]
	payloadSHA := sha256.Sum256(payload)
	firstSHA := sha256.Sum256(firstChunk)
	secondSHA := sha256.Sum256(secondChunk)
	suffix := strings.ReplaceAll(domain.NewID("pg_restart"), "-", "_")
	userID := "pg-restart-user-" + suffix
	orgID := "pg-restart-org-" + suffix
	fileToken := "pg-restart-file-" + suffix
	createBody := uploadSessionCreateBody("pg-restart-session-"+suffix, fileToken, "postgres-restart-paper.pdf", "application/pdf", payload, hex.EncodeToString(payloadSHA[:]))

	created := createUploadSessionForTest(t, router, createBody, userID, orgID, http.StatusCreated)
	uploadChunkForTest(t, router, created.Session.SessionID, fileToken, 0, 0, firstChunk, hex.EncodeToString(firstSHA[:]), userID, orgID)
	firstPool.Close()

	secondStore := store.NewPostgresStore(testdb.Pool(t))
	restartedRouter := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(secondStore, eventbus.NewMemoryBus()),
		Store:      secondStore,
		UploadRoot: uploadRoot,
	})

	resumed := createUploadSessionForTest(t, restartedRouter, createBody, userID, orgID, http.StatusOK)
	if resumed.Session.SessionID != created.Session.SessionID || resumed.Session.BytesVerified != int64(len(firstChunk)) || len(resumed.Chunks) != 1 {
		t.Fatalf("postgres resumed session = %+v chunks=%+v, want same verified partial session", resumed.Session, resumed.Chunks)
	}
	statusReq := httptest.NewRequest(http.MethodGet, "/v2/upload-sessions/"+created.Session.SessionID, nil)
	statusReq.Header.Set("X-Ultra-User-Id", userID)
	statusReq.Header.Set("X-Ultra-Org-Id", orgID)
	statusRec := httptest.NewRecorder()
	restartedRouter.ServeHTTP(statusRec, statusReq)
	if statusRec.Code != http.StatusOK {
		t.Fatalf("postgres status after restart = %d body=%s", statusRec.Code, statusRec.Body.String())
	}
	var status uploadSessionResponse
	if err := json.Unmarshal(statusRec.Body.Bytes(), &status); err != nil {
		t.Fatalf("decode postgres status after restart: %v", err)
	}
	if status.Session.BytesVerified != int64(len(firstChunk)) || len(status.Chunks) != 1 || status.Chunks[0].Status != "verified" {
		t.Fatalf("postgres status after restart = %+v chunks=%+v, want persisted verified chunk", status.Session, status.Chunks)
	}

	uploadChunkForTest(t, restartedRouter, resumed.Session.SessionID, fileToken, 1, int64(len(firstChunk)), secondChunk, hex.EncodeToString(secondSHA[:]), userID, orgID)
	completed := completeUploadSessionFileForTest(t, restartedRouter, resumed.Session.SessionID, fileToken, userID, orgID, http.StatusOK)
	if completed.Session.Status != "completed" || completed.Session.BytesCommitted != int64(len(payload)) || completed.Resource.SHA256 != hex.EncodeToString(payloadSHA[:]) {
		t.Fatalf("postgres completed after restart = %+v resource=%+v, want committed expected sha", completed.Session, completed.Resource)
	}

	listReq := httptest.NewRequest(http.MethodGet, "/v2/resources?q=postgres-restart-paper.pdf&limit=20", nil)
	listReq.Header.Set("X-Ultra-User-Id", userID)
	listReq.Header.Set("X-Ultra-Org-Id", orgID)
	listRec := httptest.NewRecorder()
	restartedRouter.ServeHTTP(listRec, listReq)
	if listRec.Code != http.StatusOK {
		t.Fatalf("postgres list resources after restart = %d body=%s", listRec.Code, listRec.Body.String())
	}
	var listed resourcesResponse
	if err := json.Unmarshal(listRec.Body.Bytes(), &listed); err != nil {
		t.Fatalf("decode postgres listed resources: %v", err)
	}
	if listed.Count != 1 || len(listed.Resources) != 1 || listed.Resources[0].FileID != completed.Resource.FileID {
		t.Fatalf("postgres listed resources = %+v, want committed upload resource", listed)
	}
}

func TestV2UploadSessionRejectsTooManyFilesForBackpressure(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: t.TempDir(),
	})
	createReq := createUploadSessionRequest{
		IdempotencyKey: "too-many-files-session",
		TotalBytes:     int64(uploadSessionMaxFilesPerBatch + 1),
		Files:          make([]createUploadSessionFileRequest, 0, uploadSessionMaxFilesPerBatch+1),
	}
	for i := 0; i <= uploadSessionMaxFilesPerBatch; i++ {
		createReq.Files = append(createReq.Files, createUploadSessionFileRequest{
			FileToken:    fmt.Sprintf("tile-%05d", i),
			OriginalName: fmt.Sprintf("tile_%05d.ome.tiff", i),
			ContentType:  "image/tiff",
			SizeBytes:    1,
		})
	}
	body, err := json.Marshal(createReq)
	if err != nil {
		t.Fatalf("marshal oversized upload-session manifest: %v", err)
	}
	req := httptest.NewRequest(http.MethodPost, "/v2/upload-sessions", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Ultra-User-Id", "too-many-user")
	req.Header.Set("X-Ultra-Org-Id", "too-many-org")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusBadRequest {
		t.Fatalf("oversized upload-session manifest status = %d body=%s, want 400", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), "cannot include more than 10000 files") {
		t.Fatalf("oversized upload-session body = %s, want file-count limit", rec.Body.String())
	}
}

func TestV2UploadSessionDeduplicatesExistingResourceByChecksum(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	payload := []byte("duplicate scientific payload")
	payloadSHA := sha256.Sum256(payload)
	chunkSHA := sha256.Sum256(payload)

	firstBody := uploadSessionCreateBody("dedupe-session-1", "dedupe-a", "same-paper.pdf", "application/pdf", payload, hex.EncodeToString(payloadSHA[:]))
	first := createUploadSessionForTest(t, router, firstBody, "dedupe-user", "dedupe-org", http.StatusCreated)
	uploadChunkForTest(t, router, first.Session.SessionID, "dedupe-a", 0, 0, payload, hex.EncodeToString(chunkSHA[:]), "dedupe-user", "dedupe-org")
	firstComplete := completeUploadSessionFileForTest(t, router, first.Session.SessionID, "dedupe-a", "dedupe-user", "dedupe-org", http.StatusOK)

	secondBody := uploadSessionCreateBody("dedupe-session-2", "dedupe-b", "same-paper.pdf", "application/pdf", payload, hex.EncodeToString(payloadSHA[:]))
	second := createUploadSessionForTest(t, router, secondBody, "dedupe-user", "dedupe-org", http.StatusCreated)
	uploadChunkForTest(t, router, second.Session.SessionID, "dedupe-b", 0, 0, payload, hex.EncodeToString(chunkSHA[:]), "dedupe-user", "dedupe-org")
	secondComplete := completeUploadSessionFileForTest(t, router, second.Session.SessionID, "dedupe-b", "dedupe-user", "dedupe-org", http.StatusOK)

	if secondComplete.Resource.FileID != firstComplete.Resource.FileID {
		t.Fatalf("duplicate upload returned file_id %q, want existing %q", secondComplete.Resource.FileID, firstComplete.Resource.FileID)
	}
	if files := filesInFolder(t, uploadRoot); len(files) != 1 {
		t.Fatalf("upload root files = %v, want one committed blob after dedupe", files)
	}
}

func TestV2UploadSessionChunkRejectsBodyBeyondDeclaredFileSize(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	declaredPayload := []byte("tiny")
	declaredSHA := sha256.Sum256(declaredPayload)
	created := createUploadSessionForTest(
		t,
		router,
		uploadSessionCreateBody("oversize-chunk-session", "oversize-file", "oversize.bin", "application/octet-stream", declaredPayload, hex.EncodeToString(declaredSHA[:])),
		"oversize-user",
		"oversize-org",
		http.StatusCreated,
	)

	oversizedPayload := []byte("this payload is larger than declared")
	chunkSHA := sha256.Sum256(oversizedPayload)
	req := httptest.NewRequest(
		http.MethodPut,
		"/v2/upload-sessions/"+created.Session.SessionID+"/files/oversize-file/chunks/0",
		bytes.NewReader(oversizedPayload),
	)
	req.Header.Set("X-Ultra-User-Id", "oversize-user")
	req.Header.Set("X-Ultra-Org-Id", "oversize-org")
	req.Header.Set("X-Upload-Offset", "0")
	req.Header.Set("X-Upload-Chunk-Sha256", hex.EncodeToString(chunkSHA[:]))
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversized chunk status = %d body=%s, want 413", rec.Code, rec.Body.String())
	}
}

func TestV2UploadSessionCompletesZeroByteFileWithoutChunks(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	emptySHA := sha256.Sum256(nil)
	createBody := uploadSessionCreateBody("empty-file-session-1", "empty-file", "empty-marker.txt", "text/plain", nil, hex.EncodeToString(emptySHA[:]))
	created := createUploadSessionForTest(t, router, createBody, "empty-user", "empty-org", http.StatusCreated)
	if created.Session.TotalBytes != 0 || len(created.Chunks) != 0 {
		t.Fatalf("created empty file session = %+v chunks=%+v, want zero-byte session with no chunks", created.Session, created.Chunks)
	}

	completed := completeUploadSessionFileForTest(t, router, created.Session.SessionID, "empty-file", "empty-user", "empty-org", http.StatusOK)
	if completed.Session.Status != "completed" || completed.Session.BytesCommitted != 0 {
		t.Fatalf("completed empty file session = %+v, want completed with zero committed bytes", completed.Session)
	}
	if completed.File.Status != "completed" || completed.File.SizeBytes != 0 {
		t.Fatalf("completed empty file record = %+v, want completed zero-byte file", completed.File)
	}
	if completed.Resource.OriginalName != "empty-marker.txt" || completed.Resource.SizeBytes != 0 || completed.Resource.SHA256 != hex.EncodeToString(emptySHA[:]) {
		t.Fatalf("completed empty resource = %+v, want empty file catalog record", completed.Resource)
	}
	committedPath := filepath.Join(uploadRoot, completed.Resource.FileID+"__empty-marker.txt")
	committedBytes, err := os.ReadFile(committedPath)
	if err != nil {
		t.Fatalf("read committed empty upload: %v", err)
	}
	if len(committedBytes) != 0 {
		t.Fatalf("committed empty file length = %d, want 0", len(committedBytes))
	}

	listReq := httptest.NewRequest(http.MethodGet, "/v2/resources?q=empty-marker.txt&limit=20", nil)
	listReq.Header.Set("X-Ultra-User-Id", "empty-user")
	listReq.Header.Set("X-Ultra-Org-Id", "empty-org")
	listRec := httptest.NewRecorder()
	router.ServeHTTP(listRec, listReq)
	if listRec.Code != http.StatusOK {
		t.Fatalf("list resources after empty upload = %d body=%s", listRec.Code, listRec.Body.String())
	}
	var listed resourcesResponse
	if err := json.Unmarshal(listRec.Body.Bytes(), &listed); err != nil {
		t.Fatalf("decode empty upload resources: %v", err)
	}
	if listed.Count != 1 || len(listed.Resources) != 1 || listed.Resources[0].FileID != completed.Resource.FileID {
		t.Fatalf("listed empty upload resources = %+v, want committed empty resource", listed)
	}
}

func TestV2UploadSessionRejectsTamperedVerifiedChunkBeforeCommit(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	payload := []byte("science-data")
	chunkSHA := sha256.Sum256(payload)
	createBody := uploadSessionCreateBody("tamper-session-1", "tamper-file", "tamper.bin", "application/octet-stream", payload, "")

	created := createUploadSessionForTest(t, router, createBody, "tamper-user", "tamper-org", http.StatusCreated)
	uploadChunkForTest(t, router, created.Session.SessionID, "tamper-file", 0, 0, payload, hex.EncodeToString(chunkSHA[:]), "tamper-user", "tamper-org")
	chunkPath := resources.New(uploadRoot, mem, nil).PiecePath(created.Session.SessionID, "tamper-file", 0)
	if err := os.WriteFile(chunkPath, []byte("changed-data"), 0o644); err != nil {
		t.Fatalf("tamper staged chunk: %v", err)
	}

	rec := completeUploadSessionFileRaw(t, router, created.Session.SessionID, "tamper-file", "tamper-user", "tamper-org")
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("tampered complete status = %d body=%s, want 400", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), "chunk checksum mismatch") {
		t.Fatalf("tampered complete body = %s, want chunk checksum mismatch", rec.Body.String())
	}
	if files := filesInFolder(t, uploadRoot); len(files) != 0 {
		t.Fatalf("files after tampered commit = %v, want none", files)
	}
}

func TestV2UploadSessionRejectsConflictingVerifiedChunkReplay(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Runs:       runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:      mem,
		UploadRoot: uploadRoot,
	})
	original := []byte("chunk-v1")
	conflicting := []byte("chunk-v2")
	originalSHA := sha256.Sum256(original)
	conflictingSHA := sha256.Sum256(conflicting)
	createBody := uploadSessionCreateBody("verified-conflict-session-1", "verified-conflict-file", "field-scan.bin", "application/octet-stream", original, "")

	created := createUploadSessionForTest(t, router, createBody, "verified-conflict-user", "verified-conflict-org", http.StatusCreated)
	uploadChunkForTest(t, router, created.Session.SessionID, "verified-conflict-file", 0, 0, original, hex.EncodeToString(originalSHA[:]), "verified-conflict-user", "verified-conflict-org")

	conflictReq := httptest.NewRequest(
		http.MethodPut,
		"/v2/upload-sessions/"+created.Session.SessionID+"/files/verified-conflict-file/chunks/0",
		bytes.NewReader(conflicting),
	)
	conflictReq.Header.Set("X-Ultra-User-Id", "verified-conflict-user")
	conflictReq.Header.Set("X-Ultra-Org-Id", "verified-conflict-org")
	conflictReq.Header.Set("X-Upload-Offset", "0")
	conflictReq.Header.Set("X-Upload-Chunk-Sha256", hex.EncodeToString(conflictingSHA[:]))
	conflictRec := httptest.NewRecorder()
	router.ServeHTTP(conflictRec, conflictReq)
	if conflictRec.Code != http.StatusConflict {
		t.Fatalf("conflicting verified chunk replay status = %d body=%s, want 409", conflictRec.Code, conflictRec.Body.String())
	}

	completed := completeUploadSessionFileForTest(t, router, created.Session.SessionID, "verified-conflict-file", "verified-conflict-user", "verified-conflict-org", http.StatusOK)
	committedPath := filepath.Join(uploadRoot, completed.Resource.FileID+"__field-scan.bin")
	committedBytes, err := os.ReadFile(committedPath)
	if err != nil {
		t.Fatalf("read committed upload: %v", err)
	}
	if !bytes.Equal(committedBytes, original) {
		t.Fatalf("committed bytes = %q, want original verified chunk %q", committedBytes, original)
	}
	if completed.Resource.SHA256 != hex.EncodeToString(originalSHA[:]) {
		t.Fatalf("completed resource sha = %q, want original verified digest", completed.Resource.SHA256)
	}
}
