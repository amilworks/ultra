package store

import (
	"context"
	"errors"
	"slices"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// TestStoreContract runs every case against both stores: what one of them
// answers, the other has to answer too. The cases share a database with each
// other and with the rest of this package, so they use names of their own and,
// in a list of everybody's records, look only for these.
func TestStoreContract(t *testing.T) {
	for _, kind := range []struct {
		name string
		open func(*testing.T) contractStore
	}{
		{"memory", func(*testing.T) contractStore { return NewMemoryStore() }},
		{"postgres", func(t *testing.T) contractStore { return newPostgresTestStore(t) }},
	} {
		t.Run(kind.name, func(t *testing.T) {
			store := kind.open(t)
			for _, cases := range [][]contractCase{
				accountContract, threadContract, runContract, leaseContract, eventContract, noteContract, fileContract, filterContract, folderContract,
				shareContract, uploadContract,
			} {
				for _, test := range cases {
					t.Run(test.name, func(t *testing.T) { test.run(contract{T: t, store: store}) })
				}
			}
		})
	}
}

type contractCase struct {
	name string
	run  func(contract)
}

// contract is one case, running against one of the stores.
type contract struct {
	*testing.T
	store contractStore
}

// contractStore is what the cases ask of a store.
type contractStore interface {
	trainingJobStore
	AbandonedFolders(context.Context, []string, time.Duration) ([]string, error)
	AcquireRunLease(context.Context, domain.AcquireRunLeaseInput) (domain.RunLeaseRecord, error)
	AddResourcesToCollection(context.Context, domain.AddResourcesToCollectionInput) (domain.AddResourcesToCollectionResult, error)
	AdoptResource(context.Context, domain.AdoptResourceInput) (domain.AdoptResourceResult, error)
	AppendRunEvent(context.Context, domain.AppendRunEventInput) (domain.RunEventRecord, error)
	AppendRunEventIfRunActive(context.Context, domain.AppendRunEventInput) (domain.RunEventRecord, RunEventAppendOutcome, error)
	AppendUploadSessionEvent(context.Context, domain.AppendUploadSessionEventInput) (domain.UploadSessionEventRecord, error)
	BlockResourceRetentionClaim(context.Context, string, time.Time) (bool, error)
	ClaimResourcesPastRetention(context.Context, time.Duration, int) ([]domain.ResourceRecord, error)
	ClearRunLease(context.Context, string) (domain.RunLeaseRecord, bool, error)
	ClearUploadSessionIdempotencyKey(context.Context, string) error
	CloseRunSteerBarrier(context.Context, string, time.Time) ([]domain.RunSteerMessageRecord, error)
	CommitNoteAppendProposalForUser(context.Context, domain.CommitNoteAppendProposalInput) (domain.NoteAppendOperationRecord, error)
	CompleteRun(context.Context, domain.CompleteRunInput) (domain.RunRecord, error)
	CreateArtifact(context.Context, domain.CreateArtifactInput) (domain.ArtifactRecord, error)
	CreateNote(context.Context, domain.NoteRecord) (domain.NoteRecord, error)
	CreateNoteAppendProposal(context.Context, domain.CreateNoteAppendProposalInput) (domain.NoteAppendProposalRecord, error)
	CreateNoteReadGrant(context.Context, domain.NoteReadGrantRecord) error
	CreateOrganization(context.Context, domain.CreateOrganizationInput) (domain.Organization, error)
	CreateResourceCollection(context.Context, domain.CreateResourceCollectionInput) (domain.ResourceCollectionRecord, error)
	CreateResourceCollectionShareGrant(context.Context, domain.CreateResourceCollectionShareGrantInput) (domain.CreateResourceCollectionShareGrantResult, error)
	CreateResourceShareGrant(context.Context, domain.CreateResourceShareGrantInput) (domain.ResourceShareGrantRecord, error)
	CreateRun(context.Context, domain.CreateRunInput) (domain.RunRecord, error)
	CreateRunSteerMessage(context.Context, domain.CreateRunSteerMessageInput) (domain.RunSteerMessageRecord, error)
	CreateThread(context.Context, domain.CreateThreadInput) (domain.ThreadRecord, error)
	CreateUploadSession(context.Context, domain.CreateUploadSessionInput) (domain.UploadSessionRecord, error)
	CreateUploadSessionFiles(context.Context, []domain.UpsertUploadSessionFileInput) ([]domain.UploadSessionFileRecord, error)
	CreateUser(context.Context, domain.CreateUserInput) (domain.UserAccount, error)
	DeleteBisqueCredentialBySessionID(context.Context, string) error
	FinalizeRunTokenUsage(context.Context, domain.FinalizeRunTokenUsageInput) (domain.RunTokenUsageSummary, bool, error)
	FindRunByIdempotencyKey(context.Context, string, string, string) (domain.RunRecord, bool, error)
	GetActiveBisqueCredentialForUser(context.Context, string, string) (domain.BisqueCredentialRecord, bool, error)
	GetArtifactForUser(context.Context, string, string) (domain.ArtifactRecord, error)
	GetNoteForUser(context.Context, string, string) (domain.NoteRecord, error)
	GetOrganization(context.Context, string) (domain.Organization, bool, error)
	GetResourceCollectionForUser(context.Context, string, string, string) (domain.ResourceCollectionRecord, error)
	GetResourceForUser(context.Context, string, string, string) (domain.ResourceRecord, error)
	GetResourceLifecycleStatus(context.Context, string) (string, bool, error)
	GetRun(context.Context, string) (domain.RunRecord, error)
	GetRunEvent(context.Context, string) (domain.RunEventRecord, bool, error)
	GetRunEventBySourceSequence(context.Context, string, int64) (domain.RunEventRecord, bool, error)
	GetRunForUser(context.Context, string, string) (domain.RunRecord, error)
	GetRunLease(context.Context, string) (domain.RunLeaseRecord, bool, error)
	GetThread(context.Context, string) (domain.ThreadRecord, error)
	GetThreadForUser(context.Context, string, string) (domain.ThreadRecord, error)
	GetUploadSessionByIdempotencyKeyForUser(context.Context, string, string, string) (domain.UploadSessionRecord, error)
	GetUploadSessionForUser(context.Context, string, string, string) (domain.UploadSessionRecord, error)
	GetUploadSessionTotals(context.Context, string) (domain.UploadSessionTotals, error)
	GetUserByID(context.Context, string) (domain.UserAccount, bool, error)
	GetUserTokenUsageStats(context.Context, string) (domain.UserTokenUsageStats, error)
	GetWorkerHeartbeat(context.Context, string) (domain.WorkerHeartbeatRecord, bool, error)
	HardDeleteThreadForUser(context.Context, string, string) (domain.ErasedThread, error)
	ListOrganizations(context.Context, int, string) ([]domain.Organization, error)
	ListResourceCollectionShareGrantsForCollection(context.Context, string, string, string) ([]domain.ResourceCollectionShareGrantRecord, error)
	ListResourceCollectionsForUser(context.Context, domain.ResourceCollectionListInput) (domain.ResourceCollectionListPage, error)
	ListResourceEvents(context.Context, string, int) ([]domain.ResourceEventRecord, error)
	ListResourceLifecycleFenceCandidates(context.Context, string, int) ([]domain.ResourceRecord, error)
	ListResourceShareGrantsForResource(context.Context, domain.ListResourceShareGrantsInput) ([]domain.ResourceShareGrantRecord, error)
	ListResources(context.Context, string, int) ([]domain.ResourceRecord, error)
	ListResourcesForCollectionForUser(context.Context, domain.ResourceCollectionResourceListInput) (domain.ResourceListPage, error)
	ListResourcesForUser(context.Context, domain.ResourceListInput) (domain.ResourceListPage, error)
	ListRunArtifactsForUser(context.Context, string, string, int) ([]domain.ArtifactRecord, error)
	ListRunEvents(context.Context, string, int) ([]domain.RunEventRecord, error)
	ListRunEventsAfter(context.Context, string, int64, int) ([]domain.RunEventRecord, error)
	ListRunEventsAfterForUser(context.Context, string, string, int64, int) ([]domain.RunEventRecord, error)
	ListRunEventsForUser(context.Context, string, string, int) ([]domain.RunEventRecord, error)
	ListRunSteerMessages(context.Context, string) ([]domain.RunSteerMessageRecord, error)
	ListRuns(context.Context, domain.RunListInput) ([]domain.RunRecord, error)
	ListThreadMessagePageForUser(context.Context, string, string, string, int) ([]domain.ThreadMessage, bool, error)
	ListThreadMessages(context.Context, string) ([]domain.ThreadMessage, error)
	ListThreadMessagesForUser(context.Context, string, string) ([]domain.ThreadMessage, error)
	ListThreadsForUser(context.Context, string, int, int, string) (domain.ThreadListPage, error)
	ListUploadChunks(context.Context, string, string) ([]domain.UploadChunkRecord, error)
	ListUploadSessionChunks(context.Context, string) ([]domain.UploadChunkRecord, error)
	ListUploadSessionEvents(context.Context, string, int) ([]domain.UploadSessionEventRecord, error)
	ListUploadSessionFiles(context.Context, string) ([]domain.UploadSessionFileRecord, error)
	ListUploadedFiles(context.Context, string) ([]domain.UploadedFile, error)
	ListUserTokenUsageDaily(context.Context, string, time.Time) ([]domain.UserTokenUsageDaily, error)
	ListUsers(context.Context, int, string) ([]domain.UserAccount, error)
	ListWorkerHeartbeats(context.Context, int) ([]domain.WorkerHeartbeatRecord, error)
	MarkPendingRunSteerMessagesMissed(context.Context, string, time.Time) ([]domain.RunSteerMessageRecord, error)
	MarkRunDispatched(context.Context, string, time.Time) (domain.RunRecord, error)
	MarkRunSteerMessageApplied(context.Context, string, string, time.Time) (domain.RunSteerMessageRecord, bool, error)
	OpenRunSteerBarrier(context.Context, string) error
	PruneRunEventDeltas(context.Context, time.Time, []string, int) (int64, error)
	PurgeClaimedResource(context.Context, string, time.Time) (bool, error)
	RecordRunTokenUsage(context.Context, domain.RecordRunTokenUsageInput) (domain.RunTokenUsageRecord, bool, error)
	ReleaseResourceRetentionClaim(context.Context, string, time.Time) (bool, error)
	ReleaseRunLease(context.Context, domain.ReleaseRunLeaseInput) error
	RemoveResourcesFromCollection(context.Context, domain.RemoveResourcesFromCollectionInput) (domain.RemoveResourcesFromCollectionResult, error)
	RenewResourceRetentionClaim(context.Context, string, time.Time) (time.Time, bool, error)
	RenewRunLease(context.Context, domain.RenewRunLeaseInput) (domain.RunLeaseRecord, error)
	RenameResourceCollectionForUser(context.Context, domain.RenameResourceCollectionInput) (domain.ResourceCollectionRecord, error)
	ResourceStorageStats(context.Context) (domain.ResourceStorageStats, error)
	RestoreResourceCollectionForUser(context.Context, string, string, string, time.Time) (domain.ResourceCollectionRecord, error)
	RestoreResourceForUser(context.Context, domain.ResourceLifecycleMutationInput) (domain.ResourceLifecycleMutationResult, error)
	RetentionBacklog(context.Context, time.Time) (domain.ResourceRetentionBacklog, error)
	RevokeResourceCollectionShareGrant(context.Context, string, string, string, string, time.Time) (domain.ResourceCollectionShareGrantRecord, error)
	RevokeResourceShareGrant(context.Context, domain.RevokeResourceShareGrantInput) (domain.ResourceShareGrantRecord, error)
	SearchRunHistoryForUser(context.Context, string, domain.RunHistorySearchOptions) ([]domain.RunHistoryHit, error)
	SoftDeleteResourceCollectionForUser(context.Context, string, string, string, time.Time) (domain.ResourceCollectionRecord, error)
	SoftDeleteResourceForUser(context.Context, domain.ResourceLifecycleMutationInput) (domain.ResourceLifecycleMutationResult, error)
	UpdateResourceForUser(context.Context, domain.UpdateResourceInput) (domain.ResourceRecord, error)
	UpdateRunStatus(context.Context, string, domain.RunStatus, string, string) (domain.RunRecord, error)
	UpdateUploadSession(context.Context, domain.UpdateUploadSessionInput) (domain.UploadSessionRecord, error)
	UpdateUserProfile(context.Context, domain.UpdateUserProfileInput) (domain.UserAccount, error)
	UpdateUserStatus(context.Context, string, string) (domain.UserAccount, error)
	UpsertBisqueCredential(context.Context, domain.UpsertBisqueCredentialInput) (domain.BisqueCredentialRecord, error)
	UpsertResource(context.Context, domain.UpsertResourceInput) (domain.ResourceRecord, error)
	UpsertUploadChunk(context.Context, domain.UpsertUploadChunkInput) (domain.UploadChunkRecord, error)
	UpsertUploadSessionFile(context.Context, domain.UpsertUploadSessionFileInput) (domain.UploadSessionFileRecord, error)
	UpsertWorkerHeartbeat(context.Context, domain.UpsertWorkerHeartbeatInput) (domain.WorkerHeartbeatRecord, error)
}

func (c contract) must(err error) {
	c.Helper()
	if err != nil {
		c.Fatal(err)
	}
}

func (c contract) refuses(err error, want error) {
	c.Helper()
	if !errors.Is(err, want) {
		c.Fatalf("error = %v, want %v", err, want)
	}
}

// lists checks which records a list returned, and in which order.
func (c contract) lists(got []string, want ...string) {
	c.Helper()
	if !slices.Equal(got, want) {
		c.Fatalf("listed %v, want %v", got, want)
	}
}

// listsByID checks the order of records that all carry the same time.
func (c contract) listsByID(got []string, want []string) {
	c.Helper()
	c.lists(got, slices.Sorted(slices.Values(want))...)
}

// idsOf returns the ids of the records in the order of the list.
func idsOf[T any](records []T, id func(T) string) []string {
	ids := make([]string, 0, len(records))
	for _, record := range records {
		ids = append(ids, id(record))
	}
	return ids
}

// only leaves out what other tests put into a list of everybody's records.
func only(listed []string, own []string) []string {
	return slices.DeleteFunc(slices.Clone(listed), func(id string) bool { return !slices.Contains(own, id) })
}

// someone is a new user in a new organization.
type someone struct{ userID, orgID string }

func newSomeone() someone {
	return someone{userID: domain.NewID("user"), orgID: domain.NewID("org")}
}

func (c contract) newThread(userID string, messages ...string) domain.ThreadRecord {
	c.Helper()
	thread, err := c.store.CreateThread(c.Context(), domain.CreateThreadInput{
		UserID: userID, Title: "Cells", InitialMessages: userMessages(messages...),
	})
	c.must(err)
	return thread
}

func userMessages(contents ...string) []domain.ThreadMessage {
	messages := make([]domain.ThreadMessage, 0, len(contents))
	for _, content := range contents {
		messages = append(messages, domain.ThreadMessage{Role: "user", Content: content})
	}
	return messages
}

func (c contract) newRun(thread domain.ThreadRecord) domain.RunRecord {
	c.Helper()
	run, err := c.store.CreateRun(c.Context(), domain.CreateRunInput{
		ThreadID: thread.ThreadID, UserID: thread.UserID, Goal: "Count the cells.", Messages: userMessages("Count the cells."),
	})
	c.must(err)
	return run
}

// finishedRun is a run with an answer, the only kind the history search finds.
func (c contract) finishedRun(thread domain.ThreadRecord, answer string) domain.RunRecord {
	c.Helper()
	run, err := c.store.CompleteRun(c.Context(), domain.CompleteRunInput{RunID: c.newRun(thread).RunID, ResponseText: answer})
	c.must(err)
	return run
}

func (c contract) newEvent(run domain.RunRecord, kind string) domain.RunEventRecord {
	c.Helper()
	event, err := c.store.AppendRunEvent(c.Context(), domain.AppendRunEventInput{
		RunID: run.RunID, ThreadID: run.ThreadID, EventKind: kind,
	})
	c.must(err)
	return event
}

func (c contract) newArtifact(run domain.RunRecord, path string) domain.ArtifactRecord {
	c.Helper()
	artifact, err := c.store.CreateArtifact(c.Context(), domain.CreateArtifactInput{
		RunID: run.RunID, ThreadID: run.ThreadID, Kind: "report", Path: path, StorageURI: "file:///artifacts/" + run.RunID + "/" + path,
	})
	c.must(err)
	return artifact
}

// newFile stores a file. The input needs only what the case is about.
func (c contract) newFile(owner someone, input domain.UpsertResourceInput) domain.ResourceRecord {
	c.Helper()
	if input.ResourceID == "" {
		input.ResourceID = domain.NewID("file")
	}
	if input.OriginalName == "" {
		input.OriginalName = "cells.ome.tiff"
	}
	input.OwnerUserID, input.OwnerOrgID, input.Status = owner.userID, owner.orgID, domain.ResourceStatusActive
	file, err := c.store.UpsertResource(c.Context(), input)
	c.must(err)
	return file
}

func (c contract) deleteFile(file domain.ResourceRecord, at time.Time) domain.ResourceRecord {
	c.Helper()
	result, err := c.store.SoftDeleteResourceForUser(c.Context(), lifecycleChange(file, at))
	c.must(err)
	return result.Resource
}

func lifecycleChange(file domain.ResourceRecord, at time.Time) domain.ResourceLifecycleMutationInput {
	return domain.ResourceLifecycleMutationInput{
		ResourceID: file.ResourceID, OwnerUserID: file.OwnerUserID, OwnerOrgID: file.OwnerOrgID,
		ActorUserID: file.OwnerUserID, ActorOrgID: file.OwnerOrgID, TS: at,
	}
}

func (c contract) shareFile(file domain.ResourceRecord, with someone) domain.ResourceShareGrantRecord {
	c.Helper()
	grant, err := c.store.CreateResourceShareGrant(c.Context(), domain.CreateResourceShareGrantInput{
		ResourceID: file.ResourceID, OwnerUserID: file.OwnerUserID, OwnerOrgID: file.OwnerOrgID,
		GranteeUserID: with.userID, GranteeOrgID: with.orgID,
	})
	c.must(err)
	return grant
}

// newFolder creates a folder. The input needs only what the case is about.
func (c contract) newFolder(owner someone, input domain.CreateResourceCollectionInput) domain.ResourceCollectionRecord {
	c.Helper()
	if input.Name == "" {
		input.Name = "Slides"
	}
	input.OwnerUserID, input.OwnerOrgID = owner.userID, owner.orgID
	folder, err := c.store.CreateResourceCollection(c.Context(), input)
	c.must(err)
	return folder
}

// newSubfolder and deleteFolder return the error: whether they succeed is what the cases are about.
func (c contract) newSubfolder(owner someone, parentID string) (domain.ResourceCollectionRecord, error) {
	return c.store.CreateResourceCollection(c.Context(), domain.CreateResourceCollectionInput{
		OwnerUserID: owner.userID, OwnerOrgID: owner.orgID, Name: "Slides", ParentCollectionID: parentID,
	})
}

func (c contract) deleteFolder(folder domain.ResourceCollectionRecord) error {
	_, err := c.store.SoftDeleteResourceCollectionForUser(c.Context(), folder.CollectionID, folder.OwnerUserID, folder.OwnerOrgID, time.Time{})
	return err
}

func (c contract) addFiles(folder domain.ResourceCollectionRecord, files ...string) domain.AddResourcesToCollectionResult {
	c.Helper()
	result, err := c.store.AddResourcesToCollection(c.Context(), domain.AddResourcesToCollectionInput{
		CollectionID: folder.CollectionID, OwnerUserID: folder.OwnerUserID, OwnerOrgID: folder.OwnerOrgID, ResourceIDs: files,
	})
	c.must(err)
	return result
}

func (c contract) shareFolder(folder domain.ResourceCollectionRecord, with someone) domain.CreateResourceCollectionShareGrantResult {
	c.Helper()
	result, err := c.store.CreateResourceCollectionShareGrant(c.Context(), domain.CreateResourceCollectionShareGrantInput{
		CollectionID: folder.CollectionID, OwnerUserID: folder.OwnerUserID, OwnerOrgID: folder.OwnerOrgID,
		GranteeUserID: with.userID, GranteeOrgID: with.orgID,
	})
	c.must(err)
	return result
}

// sameMoment gives existing records the same time where no method takes one, so
// that a case sees what decides their order then.
func (c contract) sameMoment(records string, ids []string) {
	c.Helper()
	at := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	switch store := c.store.(type) {
	case *MemoryStore:
		store.mu.Lock()
		defer store.mu.Unlock()
		for _, id := range ids {
			switch records {
			case "organizations":
				record := store.orgs[id]
				record.CreatedAt = at
				store.orgs[id] = record
			case "users":
				record := store.users[id]
				record.CreatedAt = at
				store.users[id] = record
			case "threads":
				record := store.threads[id]
				record.UpdatedAt = at
				store.threads[id] = record
			case "runs":
				record := store.runs[id]
				record.UpdatedAt, record.CompletedAt = at, &at
				store.runs[id] = record
			case "artifacts":
				record := store.artifacts[id]
				record.CreatedAt = at
				store.artifacts[id] = record
			}
		}
	case *PostgresStore:
		statement := map[string]string{
			"organizations": `UPDATE control_organizations SET created_at = $1 WHERE org_id = ANY($2)`,
			"users":         `UPDATE control_users SET created_at = $1 WHERE user_id = ANY($2)`,
			"threads":       `UPDATE control_threads SET updated_at = $1 WHERE thread_id = ANY($2)`,
			"runs":          `UPDATE control_runs SET updated_at = $1, completed_at = $1 WHERE run_id = ANY($2)`,
			"artifacts":     `UPDATE control_artifacts SET created_at = $1 WHERE artifact_id = ANY($2)`,
		}[records]
		_, err := store.pool.Exec(context.Background(), statement, at, ids)
		c.must(err)
	}
}
