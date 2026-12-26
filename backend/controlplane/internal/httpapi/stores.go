package httpapi

import (
	"context"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// Store is what the HTTP API needs from the database. Both stores have all of it, so no
// route depends on which one is in use.
type Store interface {
	runcontrol.Store
	resources.Store
	accountStore
	fileStore
	folderStore
	uploadSessionStore
	noteStore
	trainingStore
	adminStore
}

var (
	_ Store = (*store.PostgresStore)(nil)
	_ Store = (*store.MemoryStore)(nil)
)

// accountStore keeps people, their organizations and what they used.
type accountStore interface {
	CreateUser(context.Context, domain.CreateUserInput) (domain.UserAccount, error)
	GetUserByID(context.Context, string) (domain.UserAccount, bool, error)
	GetUserByEmail(context.Context, string) (domain.UserAccount, bool, error)
	ListUsers(context.Context, int, string) ([]domain.UserAccount, error)
	UpdateUserStatus(context.Context, string, string) (domain.UserAccount, error)
	UpdateUserProfile(context.Context, domain.UpdateUserProfileInput) (domain.UserAccount, error)
	CreateOrganization(context.Context, domain.CreateOrganizationInput) (domain.Organization, error)
	ListOrganizations(context.Context, int, string) ([]domain.Organization, error)
	GetUserTokenUsageStats(context.Context, string) (domain.UserTokenUsageStats, error)
	ListUserTokenUsageDaily(context.Context, string, time.Time) ([]domain.UserTokenUsageDaily, error)
	GetUserLongestRunSeconds(context.Context, string) (int64, error)
	SearchRunHistoryForUser(context.Context, string, domain.RunHistorySearchOptions) ([]domain.RunHistoryHit, error)
}

// fileStore is the catalog of people's files.
type fileStore interface {
	UpsertResource(context.Context, domain.UpsertResourceInput) (domain.ResourceRecord, error)
	GetResourceForUser(ctx context.Context, resourceID, userID, orgID string) (domain.ResourceRecord, error)
	GetResourceForOwner(ctx context.Context, resourceID, userID, orgID string) (domain.ResourceRecord, error)
	ListResources(ctx context.Context, limit, offset int) ([]domain.ResourceRecord, error)
	ListResourcesForUser(context.Context, domain.ResourceListInput) (domain.ResourceListPage, error)
	ListResourceIDsForOwner(ctx context.Context, userID, orgID string, resourceIDs []string) (map[string]bool, error)
	MergeResourceMetadataForUser(context.Context, domain.MergeResourceMetadataInput) (domain.ResourceRecord, error)
	RenameResourceForUser(context.Context, domain.RenameResourceInput) (domain.ResourceRecord, error)
	CreateResourceEvent(context.Context, domain.AppendResourceEventInput) (domain.ResourceEventRecord, error)
	ListResourceShareGrantsForResource(context.Context, domain.ListResourceShareGrantsInput) ([]domain.ResourceShareGrantRecord, error)
	RetentionBacklog(context.Context, time.Time) (domain.ResourceRetentionBacklog, error)
}

// folderStore keeps the folders that people put their files in.
type folderStore interface {
	CreateResourceCollection(context.Context, domain.CreateResourceCollectionInput) (domain.ResourceCollectionRecord, error)
	GetResourceCollectionForUser(ctx context.Context, collectionID, userID, orgID string) (domain.ResourceCollectionRecord, error)
	RenameResourceCollectionForUser(context.Context, domain.RenameResourceCollectionInput) (domain.ResourceCollectionRecord, error)
	ListResourceCollectionsForUser(context.Context, domain.ResourceCollectionListInput) (domain.ResourceCollectionListPage, error)
	SoftDeleteResourceCollectionForUser(ctx context.Context, collectionID, userID, orgID string, deletedAt time.Time) (domain.ResourceCollectionRecord, error)
	RestoreResourceCollectionForUser(ctx context.Context, collectionID, userID, orgID string, restoredAt time.Time) (domain.ResourceCollectionRecord, error)
	AddResourcesToCollection(context.Context, domain.AddResourcesToCollectionInput) (domain.AddResourcesToCollectionResult, error)
	RemoveResourcesFromCollection(context.Context, domain.RemoveResourcesFromCollectionInput) (domain.RemoveResourcesFromCollectionResult, error)
	ListResourcesForCollectionForUser(context.Context, domain.ResourceCollectionResourceListInput) (domain.ResourceListPage, error)
	ListResourceCollectionShareGrantsForCollection(ctx context.Context, collectionID, ownerUserID, ownerOrgID string) ([]domain.ResourceCollectionShareGrantRecord, error)
}

// uploadSessionStore keeps the uploads that arrive in pieces.
type uploadSessionStore interface {
	CreateUploadSession(context.Context, domain.CreateUploadSessionInput) (domain.UploadSessionRecord, error)
	GetUploadSessionForUser(ctx context.Context, sessionID, userID, orgID string) (domain.UploadSessionRecord, error)
	GetUploadSessionByIdempotencyKeyForUser(ctx context.Context, idempotencyKey, userID, orgID string) (domain.UploadSessionRecord, error)
	// ClearUploadSessionIdempotencyKey frees a session's idempotency-key slot (set to
	// NULL/empty) so a re-upload of the same content can take a fresh session. Used to
	// supersede a terminal session whose committed result is no longer live.
	ClearUploadSessionIdempotencyKey(ctx context.Context, sessionID string) error
	UpdateUploadSession(context.Context, domain.UpdateUploadSessionInput) (domain.UploadSessionRecord, error)
	GetUploadSessionTotals(ctx context.Context, sessionID string) (domain.UploadSessionTotals, error)
	CreateUploadSessionFiles(context.Context, []domain.UpsertUploadSessionFileInput) ([]domain.UploadSessionFileRecord, error)
	UpsertUploadSessionFile(context.Context, domain.UpsertUploadSessionFileInput) (domain.UploadSessionFileRecord, error)
	GetUploadSessionFile(ctx context.Context, sessionID, fileToken string) (domain.UploadSessionFileRecord, error)
	ListUploadSessionFiles(ctx context.Context, sessionID string) ([]domain.UploadSessionFileRecord, error)
	UpsertUploadChunk(context.Context, domain.UpsertUploadChunkInput) (domain.UploadChunkRecord, error)
	ListUploadChunks(ctx context.Context, sessionID, fileToken string) ([]domain.UploadChunkRecord, error)
	ListUploadSessionChunks(ctx context.Context, sessionID string) ([]domain.UploadChunkRecord, error)
	AppendUploadSessionEvent(context.Context, domain.AppendUploadSessionEventInput) (domain.UploadSessionEventRecord, error)
	ListUploadSessionEvents(ctx context.Context, sessionID string, limit int) ([]domain.UploadSessionEventRecord, error)
}

// noteStore keeps people's notes, and what the agent may do with them.
type noteStore interface {
	CreateNote(ctx context.Context, record domain.NoteRecord) (domain.NoteRecord, error)
	CreateNoteForUserIdempotent(ctx context.Context, input domain.CreateNoteIdempotentInput) (domain.NoteRecord, bool, error)
	FindNoteCreateReplayForUser(ctx context.Context, userID string, idempotencyKey string, requestDigest string) (domain.NoteRecord, bool, error)
	GetNoteForUser(ctx context.Context, noteID string, userID string) (domain.NoteRecord, error)
	UpdateNoteForUser(ctx context.Context, noteID string, userID string, input domain.NoteUpdateInput) (domain.NoteRecord, error)
	DeleteNoteForUser(ctx context.Context, noteID string, userID string) error
	ListNotesForUser(ctx context.Context, input domain.NoteListInput) (domain.NoteListPage, error)
	SearchNotesForUser(ctx context.Context, input domain.NoteSearchInput) (domain.NoteSearchPage, error)
	ConsumeNoteSearchBudget(ctx context.Context, runID string, userID string) error
	ConsumeNoteReadBudget(ctx context.Context, runID string, userID string, returnedBytes int) error
	CreateNoteReadGrant(ctx context.Context, grant domain.NoteReadGrantRecord) error
	CreateNoteAppendProposal(ctx context.Context, input domain.CreateNoteAppendProposalInput) (domain.NoteAppendProposalRecord, error)
	GetNoteAppendProposalForUser(ctx context.Context, proposalID string, userID string) (domain.NoteAppendProposalRecord, error)
	GetNoteAppendOperationForUser(ctx context.Context, operationID string, userID string) (domain.NoteAppendOperationRecord, error)
	CommitNoteAppendProposalForUser(ctx context.Context, input domain.CommitNoteAppendProposalInput) (domain.NoteAppendOperationRecord, error)
	UndoNoteAppendOperationForUser(ctx context.Context, input domain.UndoNoteAppendOperationInput) (domain.NoteAppendOperationRecord, error)
	DirectAppendNoteForUser(ctx context.Context, input domain.DirectNoteAppendInput) (domain.NoteDirectAppendOperationRecord, bool, error)
	FindNoteDirectAppendReplayForUser(ctx context.Context, userID string, idempotencyKey string, requestDigest string) (domain.NoteDirectAppendOperationRecord, bool, error)
	UndoDirectNoteAppendForUser(ctx context.Context, input domain.UndoDirectNoteAppendInput) (domain.NoteDirectAppendOperationRecord, error)
}

// trainingStore keeps the models, their versions and jobs, and the reviews they learn from.
type trainingStore interface {
	ListTrainingModels(ctx context.Context) ([]domain.TrainingModelRecord, error)
	GetTrainingModel(ctx context.Context, modelKey string) (domain.TrainingModelRecord, error)
	GetTrainingModelStatus(ctx context.Context, modelKey string) (domain.TrainingModelStatusRecord, error)
	UpsertTrainingModelStatus(ctx context.Context, record domain.TrainingModelStatusRecord) (domain.TrainingModelStatusRecord, error)
	ListTrainingDomains(ctx context.Context, limit int, offset int) ([]domain.TrainingDomainRecord, error)
	ListTrainingLineages(ctx context.Context, domainID string, limit int, offset int) ([]domain.TrainingLineageRecord, error)

	ListTrainingModelVersions(ctx context.Context, lineageID string, limit int, offset int) ([]domain.TrainingModelVersionRecord, error)
	GetTrainingModelVersion(ctx context.Context, versionID string) (domain.TrainingModelVersionRecord, error)
	CreateTrainingModelVersion(ctx context.Context, input domain.CreateTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error)
	UpdateTrainingModelVersion(ctx context.Context, input domain.UpdateTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error)
	AppendTrainingModelVersionEvent(ctx context.Context, input domain.AppendTrainingModelVersionEventInput) (domain.TrainingModelVersionEventRecord, error)
	PromoteTrainingModelVersion(ctx context.Context, input domain.PromoteTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error)
	RollbackTrainingModelVersion(ctx context.Context, input domain.RollbackTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error)
	ListTrainingGuardrailClauses(ctx context.Context, modelKey string) ([]domain.TrainingGuardrailClauseRecord, error)
	GetTrainingGatePolicy(ctx context.Context, modelKey string) (domain.TrainingGatePolicyRecord, error)

	CreateTrainingJob(ctx context.Context, input domain.CreateTrainingJobInput) (domain.TrainingJobRecord, error)
	GetTrainingJob(ctx context.Context, jobID string) (domain.TrainingJobRecord, error)
	GetHeldTrainingJob(ctx context.Context, jobID string, leaseToken string) (domain.TrainingJobRecord, error)
	ListTrainingJobs(ctx context.Context, modelKey string, status string, limit int) ([]domain.TrainingJobRecord, error)
	UpdateTrainingJobStatus(ctx context.Context, input domain.UpdateTrainingJobStatusInput) (domain.TrainingJobRecord, error)
	AppendTrainingJobEvent(ctx context.Context, input domain.AppendTrainingJobEventInput) (domain.TrainingJobEventRecord, error)
	ListTrainingJobEvents(ctx context.Context, jobID string, limit int) ([]domain.TrainingJobEventRecord, error)
	AcquireTrainingJobLease(ctx context.Context, input domain.AcquireTrainingJobLeaseInput) (domain.TrainingJobLeaseRecord, domain.TrainingJobRecord, error)
	RenewTrainingJobLease(ctx context.Context, input domain.RenewTrainingJobLeaseInput) (domain.TrainingJobLeaseRecord, error)
	ReleaseTrainingJobLease(ctx context.Context, input domain.ReleaseTrainingJobLeaseInput) error
	ListTrainingRetrainRequests(ctx context.Context, modelKey string, limit int) ([]domain.TrainingRetrainRequestRecord, error)

	CreateTrainingGoldSetDraft(ctx context.Context, input domain.CreateTrainingGoldSetInput) (domain.TrainingGoldSetRecord, error)
	GetTrainingGoldSet(ctx context.Context, goldSetID string) (domain.TrainingGoldSetRecord, error)
	GetCurrentTrainingGoldSet(ctx context.Context, modelKey string) (domain.TrainingGoldSetRecord, error)
	ListTrainingGoldSets(ctx context.Context, modelKey string, limit int) ([]domain.TrainingGoldSetRecord, error)
	UpdateTrainingGoldSetState(ctx context.Context, input domain.UpdateTrainingGoldSetStateInput) (domain.TrainingGoldSetRecord, error)
	InsertTrainingGoldItems(ctx context.Context, goldSetID string, items []domain.TrainingGoldItemInput) (int, error)
	ListTrainingGoldItems(ctx context.Context, goldSetID string, limit int, offset int) ([]domain.TrainingGoldItemRecord, error)
	InsertTrainingBenchmarkRun(ctx context.Context, input domain.InsertTrainingBenchmarkRunInput) (domain.TrainingBenchmarkRunRecord, error)
	GetLatestTrainingBenchmarkRun(ctx context.Context, modelVersionID string, goldSetContentHash string) (domain.TrainingBenchmarkRunRecord, error)
	InsertTrainingCanaryObservation(ctx context.Context, input domain.InsertTrainingCanaryObservationInput) (domain.TrainingCanaryObservationRecord, error)
	ListTrainingCanaryObservations(ctx context.Context, modelKey string, canaryVersionID string, limit int) ([]domain.TrainingCanaryObservationRecord, error)

	ReviewActivity(ctx context.Context, modelKey string, ownerUserID string) (domain.ReviewActivity, error)
	CreateTrainingReviewFrame(context.Context, domain.TrainingReviewFrame) (domain.TrainingReviewFrame, error)
	ListTrainingReviewFrames(ctx context.Context, modelKey string, ownerUserID string, limit int, offset int) ([]domain.TrainingReviewFrame, error)
	GetTrainingReviewFrame(ctx context.Context, frameID string, modelKey string, ownerUserID string) (domain.TrainingReviewFrame, error)
	UpdateTrainingReviewFrame(context.Context, domain.UpdateTrainingReviewInput) (domain.TrainingReviewReceipt, error)
}

// adminStore counts for the admin screens, and knows the workers.
type adminStore interface {
	AdminUserMessageStats(ctx context.Context, since24h, since7d, since30d time.Time) ([]domain.AdminUserMessageStats, error)
	AdminUserEventStats(ctx context.Context, since24h, since7d, since30d time.Time) ([]domain.AdminUserEventStats, error)
	AdminResourceStats(ctx context.Context) (domain.AdminResourceStats, error)
	AdminUploadsByHour(ctx context.Context, since time.Time) ([]domain.AdminHourCount, error)
	AdminToolUsage(ctx context.Context, since time.Time) ([]domain.AdminToolUsage, error)
	AdminMetrics(ctx context.Context, params domain.AdminMetricsParams) (domain.AdminMetrics, error)
	UploadSessionOperationalMetrics(context.Context) (domain.UploadSessionOperationalMetrics, error)
	UpsertWorkerHeartbeat(context.Context, domain.UpsertWorkerHeartbeatInput) (domain.WorkerHeartbeatRecord, error)
	ListWorkerHeartbeats(ctx context.Context, limit int) ([]domain.WorkerHeartbeatRecord, error)
}
