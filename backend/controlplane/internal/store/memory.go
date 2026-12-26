package store

import (
	"sync"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

type MemoryStore struct {
	mu                      sync.RWMutex
	threads                 map[string]domain.ThreadRecord
	messages                map[string][]domain.ThreadMessage
	runs                    map[string]domain.RunRecord
	events                  map[string][]domain.RunEventRecord
	lastEventSequences      map[string]int64  // by run; survives the pruning of events
	runsOfEvents            map[string]string // run id by event id
	artifacts               map[string]domain.ArtifactRecord
	resources               map[string]domain.ResourceRecord
	resourcePurgeTombstones map[string]time.Time
	resourceEvents          []domain.ResourceEventRecord
	resourceGrants          map[string]domain.ResourceShareGrantRecord
	collections             map[string]domain.ResourceCollectionRecord
	collectionMembers       map[string]domain.ResourceCollectionMembershipRecord
	collectionGrants        map[string]domain.ResourceCollectionShareGrantRecord
	uploadSessions          map[string]domain.UploadSessionRecord
	uploadFiles             map[string]domain.UploadSessionFileRecord
	uploadChunks            map[string]domain.UploadChunkRecord
	uploadFilesBySession    map[string]map[string]struct{}
	uploadChunksByFile      map[string]map[string]struct{}
	uploadChunksBySession   map[string]map[string]struct{}
	uploadEvents            []domain.UploadSessionEventRecord
	users                   map[string]domain.UserAccount
	runTokenUsage           map[string]domain.RunTokenUsageRecord
	runTokenUsageFinalized  map[string]bool
	tokenUsageDaily         map[string]map[string]*domain.UserTokenUsageDaily
	tokenUsageLifetime      map[string]domain.UserTokenUsageStats
	orgs                    map[string]domain.Organization
	bisque                  map[string]domain.BisqueCredentialRecord
	leases                  memoryLeases
	notes                   map[string]domain.NoteRecord
	noteCreateReceipts      map[string]memoryNoteCreateReceipt
	noteReadGrants          map[string]domain.NoteReadGrantRecord
	noteAppendProposals     map[string]domain.NoteAppendProposalRecord
	noteAppendOperations    map[string]memoryNoteAppendOperation
	noteDirectAppendOps     map[string]memoryNoteDirectAppendOperation
	noteRunUsage            map[string]memoryNoteRunUsage
	steerMessages           map[string][]domain.RunSteerMessageRecord
	steerBarriers           map[string]time.Time
	workers                 map[string]domain.WorkerHeartbeatRecord
	training                *memoryTrainingState
}

func NewMemoryStore() *MemoryStore {
	store := &MemoryStore{
		threads:                 map[string]domain.ThreadRecord{},
		messages:                map[string][]domain.ThreadMessage{},
		runs:                    map[string]domain.RunRecord{},
		events:                  map[string][]domain.RunEventRecord{},
		lastEventSequences:      map[string]int64{},
		runsOfEvents:            map[string]string{},
		artifacts:               map[string]domain.ArtifactRecord{},
		resources:               map[string]domain.ResourceRecord{},
		resourcePurgeTombstones: map[string]time.Time{},
		resourceEvents:          []domain.ResourceEventRecord{},
		resourceGrants:          map[string]domain.ResourceShareGrantRecord{},
		collections:             map[string]domain.ResourceCollectionRecord{},
		collectionMembers:       map[string]domain.ResourceCollectionMembershipRecord{},
		collectionGrants:        map[string]domain.ResourceCollectionShareGrantRecord{},
		uploadSessions:          map[string]domain.UploadSessionRecord{},
		uploadFiles:             map[string]domain.UploadSessionFileRecord{},
		uploadChunks:            map[string]domain.UploadChunkRecord{},
		uploadFilesBySession:    map[string]map[string]struct{}{},
		uploadChunksByFile:      map[string]map[string]struct{}{},
		uploadChunksBySession:   map[string]map[string]struct{}{},
		uploadEvents:            []domain.UploadSessionEventRecord{},
		users:                   map[string]domain.UserAccount{},
		runTokenUsage:           map[string]domain.RunTokenUsageRecord{},
		runTokenUsageFinalized:  map[string]bool{},
		tokenUsageDaily:         map[string]map[string]*domain.UserTokenUsageDaily{},
		tokenUsageLifetime:      map[string]domain.UserTokenUsageStats{},
		orgs:                    map[string]domain.Organization{},
		bisque:                  map[string]domain.BisqueCredentialRecord{},
		leases:                  memoryLeases{},
		notes:                   map[string]domain.NoteRecord{},
		noteCreateReceipts:      map[string]memoryNoteCreateReceipt{},
		noteReadGrants:          map[string]domain.NoteReadGrantRecord{},
		noteAppendProposals:     map[string]domain.NoteAppendProposalRecord{},
		noteAppendOperations:    map[string]memoryNoteAppendOperation{},
		noteDirectAppendOps:     map[string]memoryNoteDirectAppendOperation{},
		noteRunUsage:            map[string]memoryNoteRunUsage{},
		steerMessages:           map[string][]domain.RunSteerMessageRecord{},
		steerBarriers:           map[string]time.Time{},
		workers:                 map[string]domain.WorkerHeartbeatRecord{},
		training:                newMemoryTrainingState(),
	}
	store.orgs["local-org"] = defaultLocalOrganization(domain.Now())
	return store
}

func take[T any](values []T, limit int) []T {
	if limit <= 0 || len(values) <= limit {
		return values
	}
	return values[:limit]
}
