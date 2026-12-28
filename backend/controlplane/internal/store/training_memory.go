package store

import (
	"cmp"
	"context"
	"encoding/json"
	"slices"
	"sort"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// In-memory mirror of the GoldGate training reads, seeded with the same rows
// as the schema.sql seed so dev-without-Postgres and handler tests see the
// truthful M0 state (registry + version 0 + lineage + status).

type memoryTrainingState struct {
	reviewFrames       map[string]domain.TrainingReviewFrame
	reviewReceipts     map[string]memoryReviewReceipt
	reviewReceiptOrder map[string][]string // frame_id -> receipt keys, oldest first
	models             map[string]domain.TrainingModelRecord
	domains            map[string]domain.TrainingDomainRecord
	lineages           map[string]domain.TrainingLineageRecord
	versions           map[string]domain.TrainingModelVersionRecord
	statuses           map[string]domain.TrainingModelStatusRecord
	retrainRequests    map[string][]domain.TrainingRetrainRequestRecord
	jobs               map[string]domain.TrainingJobRecord
	jobEvents          map[string][]domain.TrainingJobEventRecord
	jobLeases          memoryLeases
	jobReceipts        map[string]json.RawMessage
	goldSets           map[string]domain.TrainingGoldSetRecord
	goldItems          map[string][]domain.TrainingGoldItemRecord
	versionEvents      map[string][]domain.TrainingModelVersionEventRecord
	benchmarkRuns      map[string][]domain.TrainingBenchmarkRunRecord
	gatePolicies       map[string]domain.TrainingGatePolicyRecord
	guardrailClauses   map[string][]domain.TrainingGuardrailClauseRecord
	canaryObservations []domain.TrainingCanaryObservationRecord
}

func newMemoryTrainingState() *memoryTrainingState {
	now := domain.Now()
	model := trainingSeedModel(now)
	trainingDomain := trainingSeedDomain(now)
	lineage := trainingSeedLineage(now)
	version := trainingSeedVersion(now)
	status := trainingSeedStatus()
	gatePolicy := trainingSeedGatePolicy()
	return &memoryTrainingState{
		reviewFrames:       map[string]domain.TrainingReviewFrame{},
		reviewReceipts:     map[string]memoryReviewReceipt{},
		reviewReceiptOrder: map[string][]string{},
		models:             map[string]domain.TrainingModelRecord{model.ModelKey: model},
		domains:            map[string]domain.TrainingDomainRecord{trainingDomain.DomainID: trainingDomain},
		lineages:           map[string]domain.TrainingLineageRecord{lineage.LineageID: lineage},
		versions:           map[string]domain.TrainingModelVersionRecord{version.VersionID: version},
		statuses:           map[string]domain.TrainingModelStatusRecord{status.ModelKey: status},
		retrainRequests:    map[string][]domain.TrainingRetrainRequestRecord{},
		jobs:               map[string]domain.TrainingJobRecord{},
		jobEvents:          map[string][]domain.TrainingJobEventRecord{},
		jobLeases:          memoryLeases{},
		jobReceipts:        map[string]json.RawMessage{},
		goldSets:           map[string]domain.TrainingGoldSetRecord{},
		goldItems:          map[string][]domain.TrainingGoldItemRecord{},
		versionEvents:      map[string][]domain.TrainingModelVersionEventRecord{},
		benchmarkRuns:      map[string][]domain.TrainingBenchmarkRunRecord{},
		gatePolicies:       map[string]domain.TrainingGatePolicyRecord{gatePolicy.ModelKey: gatePolicy},
		guardrailClauses:   map[string][]domain.TrainingGuardrailClauseRecord{model.ModelKey: trainingSeedGuardrailClauses()},
		canaryObservations: []domain.TrainingCanaryObservationRecord{},
	}
}

func (s *MemoryStore) ListTrainingModels(ctx context.Context) ([]domain.TrainingModelRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	records := make([]domain.TrainingModelRecord, 0, len(s.training.models))
	for _, record := range s.training.models {
		records = append(records, cloneTrainingModel(record))
	}
	sort.Slice(records, func(i, j int) bool { return records[i].ModelKey < records[j].ModelKey })
	return records, nil
}

func (s *MemoryStore) GetTrainingModel(ctx context.Context, modelKey string) (domain.TrainingModelRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	record, ok := s.training.models[strings.TrimSpace(modelKey)]
	if !ok {
		return domain.TrainingModelRecord{}, ErrNotFound
	}
	return cloneTrainingModel(record), nil
}

func (s *MemoryStore) GetTrainingModelStatus(ctx context.Context, modelKey string) (domain.TrainingModelStatusRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	record, ok := s.training.statuses[strings.TrimSpace(modelKey)]
	if !ok {
		return domain.TrainingModelStatusRecord{}, ErrNotFound
	}
	record = cloneTrainingStatus(record)
	record.LastRetrainAt = nil
	for _, job := range s.training.jobs {
		if job.ModelKey == record.ModelKey && job.JobType == "training.assemble" && job.Status == "succeeded" && job.Params["review_pool_digest"] == nil &&
			(record.LastRetrainAt == nil || job.CompletedAt.After(*record.LastRetrainAt)) {
			record.LastRetrainAt = &job.CompletedAt
		}
	}
	return record, nil
}

func (s *MemoryStore) ListTrainingDomains(ctx context.Context, limit int, offset int) ([]domain.TrainingDomainRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	records := make([]domain.TrainingDomainRecord, 0, len(s.training.domains))
	for _, record := range s.training.domains {
		record.Metadata = cloneJSONMap(record.Metadata)
		records = append(records, record)
	}
	sort.Slice(records, func(i, j int) bool { return records[i].DomainID < records[j].DomainID })
	return paginateTraining(records, limit, offset), nil
}

func (s *MemoryStore) ListTrainingLineages(ctx context.Context, domainID string, limit int, offset int) ([]domain.TrainingLineageRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	records := []domain.TrainingLineageRecord{}
	for _, record := range s.training.lineages {
		if record.DomainID == strings.TrimSpace(domainID) {
			record.Metadata = cloneJSONMap(record.Metadata)
			records = append(records, record)
		}
	}
	sort.Slice(records, func(i, j int) bool { return records[i].LineageID < records[j].LineageID })
	return paginateTraining(records, limit, offset), nil
}

func (s *MemoryStore) ListTrainingRetrainRequests(ctx context.Context, modelKey string, limit int) ([]domain.TrainingRetrainRequestRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	requests := s.training.retrainRequests[strings.TrimSpace(modelKey)]
	records := make([]domain.TrainingRetrainRequestRecord, 0, len(requests))
	for _, request := range requests {
		records = append(records, cloneTrainingRetrainRequest(request))
	}
	sort.Slice(records, func(i, j int) bool { return records[i].CreatedAt.After(records[j].CreatedAt) })
	return take(records, limit), nil
}

func paginateTraining[T any](records []T, limit int, offset int) []T {
	if offset < 0 {
		offset = 0
	}
	if offset >= len(records) {
		return []T{}
	}
	return take(records[offset:], limit)
}

// Records leave the store as copies: struct copy + cloned maps/slices, the
// same defensive boundary every other MemoryStore record type maintains via
// cloneJSONMap — a caller mutation must never write through to the seed.
func cloneTrainingModel(record domain.TrainingModelRecord) domain.TrainingModelRecord {
	record.Capabilities = append([]string(nil), record.Capabilities...)
	record.LeakageDefensesExtra = append([]string(nil), record.LeakageDefensesExtra...)
	record.Executor = cloneJSONMap(record.Executor)
	record.Classes = cloneJSONMap(record.Classes)
	record.Metadata = cloneJSONMap(record.Metadata)
	return record
}

func cloneTrainingStatus(record domain.TrainingModelStatusRecord) domain.TrainingModelStatusRecord {
	record.ClassCounts = cloneJSONMap(record.ClassCounts)
	record.PerClassNewObjects = cloneJSONMap(record.PerClassNewObjects)
	record.UnsupportedClassCounts = cloneJSONMap(record.UnsupportedClassCounts)
	record.RetrainGateCounts = cloneJSONMap(record.RetrainGateCounts)
	record.RetrainGateThresholds = cloneJSONMap(record.RetrainGateThresholds)
	record.RetrainGateReasons = append([]string(nil), record.RetrainGateReasons...)
	record.LastSyncAt = utcTimePtr(record.LastSyncAt)
	return record
}

// trainingVersionNews are the version events that a model's history tells. The
// version that another one replaces has an event too, which would say it twice.
var trainingVersionNews = []string{"promoted_canary", "promoted_active", "promote_with_pending_held_out", "restored_active", "rejected"}

// ListTrainingModelEvents returns the newest things that happened to a model:
// "added", "benchmark_passed" and "benchmark_failed", trainingVersionNews, and
// "<job type>.failed". A job with people's own reviews is theirs, and not in it.
func (s *MemoryStore) ListTrainingModelEvents(_ context.Context, modelKey string, limit int) ([]domain.TrainingModelEvent, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	events := []domain.TrainingModelEvent{}
	for id, version := range s.training.versions {
		if version.ModelKey != modelKey {
			continue
		}
		events = append(events, domain.TrainingModelEvent{At: version.CreatedAt, Kind: "added", VersionID: id})
		for _, event := range s.training.versionEvents[id] {
			if slices.Contains(trainingVersionNews, event.EventType) {
				events = append(events, domain.TrainingModelEvent{At: event.CreatedAt, Kind: event.EventType, VersionID: id})
			}
		}
		for _, run := range s.training.benchmarkRuns[id] {
			kind := "benchmark_failed"
			if run.GuardrailsPassed {
				kind = "benchmark_passed"
			}
			events = append(events, domain.TrainingModelEvent{At: run.CreatedAt, Kind: kind, VersionID: id, GoldSetContentHash: run.GoldSetContentHash, ReportURI: run.ReportURI})
		}
	}
	for _, job := range s.training.jobs {
		if job.ModelKey == modelKey && job.Status == "failed" && job.Params["review_pool_digest"] == nil {
			versionID, _ := job.Params["model_version_id"].(string)
			events = append(events, domain.TrainingModelEvent{At: job.CompletedAt, Kind: job.JobType + ".failed", VersionID: versionID})
		}
	}
	slices.SortFunc(events, func(a, b domain.TrainingModelEvent) int {
		return cmp.Or(b.At.Compare(a.At), strings.Compare(a.Kind, b.Kind), strings.Compare(a.VersionID, b.VersionID))
	})
	return take(events, limit), nil
}

func (s *MemoryStore) upsertTrainingModelStatusLocked(record domain.TrainingModelStatusRecord) (domain.TrainingModelStatusRecord, error) {
	if _, ok := s.training.models[record.ModelKey]; !ok {
		return domain.TrainingModelStatusRecord{}, ErrNotFound
	}
	if current, ok := s.training.statuses[record.ModelKey]; ok && current.ActiveModelVersion != record.ActiveModelVersion {
		return domain.TrainingModelStatusRecord{}, ErrActiveVersionChanged
	}
	record = cloneTrainingStatus(record)
	s.training.statuses[record.ModelKey] = record
	return record, nil
}

func (s *MemoryStore) ListTrainingGuardrailClauses(ctx context.Context, modelKey string) ([]domain.TrainingGuardrailClauseRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	clauses := s.training.guardrailClauses[strings.TrimSpace(modelKey)]
	records := make([]domain.TrainingGuardrailClauseRecord, 0, len(clauses))
	for _, clause := range clauses {
		clause.Params = cloneJSONMap(clause.Params)
		records = append(records, clause)
	}
	sort.Slice(records, func(i, j int) bool { return records[i].ClauseKey < records[j].ClauseKey })
	return records, nil
}

func (s *MemoryStore) GetTrainingGatePolicy(ctx context.Context, modelKey string) (domain.TrainingGatePolicyRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	policy, ok := s.training.gatePolicies[strings.TrimSpace(modelKey)]
	if !ok {
		return domain.TrainingGatePolicyRecord{}, ErrNotFound
	}
	policy.MinPerClassObjects = cloneJSONMap(policy.MinPerClassObjects)
	return policy, nil
}

func cloneTrainingRetrainRequest(record domain.TrainingRetrainRequestRecord) domain.TrainingRetrainRequestRecord {
	record.GatingSummary = cloneJSONMap(record.GatingSummary)
	record.StartedAt = utcTimePtr(record.StartedAt)
	record.FinishedAt = utcTimePtr(record.FinishedAt)
	return record
}

func cloneStringPtr(value *string) *string {
	if value == nil {
		return nil
	}
	out := *value
	return &out
}

func cloneInt64Ptr(value *int64) *int64 {
	if value == nil {
		return nil
	}
	out := *value
	return &out
}
