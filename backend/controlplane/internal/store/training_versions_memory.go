package store

import (
	"context"
	"errors"
	"sort"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func (s *MemoryStore) ListTrainingModelVersions(ctx context.Context, lineageID string, limit int, offset int) ([]domain.TrainingModelVersionRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	records := []domain.TrainingModelVersionRecord{}
	for _, record := range s.training.versions {
		if record.LineageID == strings.TrimSpace(lineageID) {
			records = append(records, cloneTrainingVersion(record))
		}
	}
	sort.Slice(records, func(i, j int) bool {
		if records[i].CreatedAt.Equal(records[j].CreatedAt) {
			return records[i].VersionID > records[j].VersionID
		}
		return records[i].CreatedAt.After(records[j].CreatedAt)
	})
	return paginateTraining(records, limit, offset), nil
}

func (s *MemoryStore) GetTrainingModelVersion(ctx context.Context, versionID string) (domain.TrainingModelVersionRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	record, ok := s.training.versions[strings.TrimSpace(versionID)]
	if !ok {
		return domain.TrainingModelVersionRecord{}, ErrNotFound
	}
	return cloneTrainingVersion(record), nil
}

func cloneTrainingVersion(record domain.TrainingModelVersionRecord) domain.TrainingModelVersionRecord {
	record.Metrics = cloneJSONMap(record.Metrics)
	record.Metadata = cloneJSONMap(record.Metadata)
	record.ActivatedAt = utcTimePtr(record.ActivatedAt)
	return record
}

func (s *MemoryStore) CreateTrainingModelVersion(ctx context.Context, input domain.CreateTrainingModelVersionInput) (domain.TrainingModelVersionRecord, error) {
	_ = ctx
	lineageID := strings.TrimSpace(input.LineageID)
	modelKey := strings.TrimSpace(input.ModelKey)
	if lineageID == "" {
		return domain.TrainingModelVersionRecord{}, errors.New("model version lineage id is required")
	}
	if modelKey == "" {
		return domain.TrainingModelVersionRecord{}, errors.New("model version model key is required")
	}
	status := strings.ToLower(strings.TrimSpace(input.Status))
	if status == "" {
		status = "candidate"
	}
	if !validTrainingModelVersionStatus(status) {
		return domain.TrainingModelVersionRecord{}, errors.New("invalid training model version status")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.training.lineages[lineageID]; !ok {
		return domain.TrainingModelVersionRecord{}, ErrNotFound
	}
	if _, ok := s.training.models[modelKey]; !ok {
		return domain.TrainingModelVersionRecord{}, ErrNotFound
	}
	versionID := strings.TrimSpace(input.VersionID)
	if versionID == "" {
		versionID = domain.NewID("version")
	}
	if _, exists := s.training.versions[versionID]; exists {
		return domain.TrainingModelVersionRecord{}, ErrConflict
	}
	now := domain.Now()
	record := domain.TrainingModelVersionRecord{
		VersionID:   versionID,
		LineageID:   lineageID,
		ModelKey:    modelKey,
		Status:      status,
		WeightsURI:  strings.TrimSpace(input.WeightsURI),
		SourceJobID: strings.TrimSpace(input.SourceJobID),
		Metrics:     cloneJSONMap(input.Metrics),
		Metadata:    cloneJSONMap(input.Metadata),
		CreatedAt:   now,
		UpdatedAt:   now,
	}
	s.training.versions[record.VersionID] = record
	return cloneTrainingVersion(record), nil
}

func (s *MemoryStore) AppendTrainingModelVersionEvent(ctx context.Context, input domain.AppendTrainingModelVersionEventInput) (domain.TrainingModelVersionEventRecord, error) {
	_ = ctx
	versionID := strings.TrimSpace(input.VersionID)
	if versionID == "" {
		return domain.TrainingModelVersionEventRecord{}, errors.New("version event version id is required")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	eventID := strings.TrimSpace(input.EventID)
	if eventID == "" {
		eventID = domain.NewID("version_event")
	}
	for _, events := range s.training.versionEvents {
		for _, existing := range events {
			if existing.EventID == eventID {
				return domain.TrainingModelVersionEventRecord{}, ErrConflict
			}
		}
	}
	record := domain.TrainingModelVersionEventRecord{
		EventID:            eventID,
		VersionID:          versionID,
		EventType:          strings.TrimSpace(input.EventType),
		ActorUserID:        strings.TrimSpace(input.ActorUserID),
		FromStatus:         strings.TrimSpace(input.FromStatus),
		ToStatus:           strings.TrimSpace(input.ToStatus),
		BenchmarkRunID:     strings.TrimSpace(input.BenchmarkRunID),
		GoldSetContentHash: strings.TrimSpace(input.GoldSetContentHash),
		Reason:             strings.TrimSpace(input.Reason),
		CreatedAt:          domain.Now(),
	}
	s.training.versionEvents[versionID] = append(s.training.versionEvents[versionID], record)
	return record, nil
}

func (s *MemoryStore) ListTrainingModelVersionEvents(ctx context.Context, versionID string, limit int) ([]domain.TrainingModelVersionEventRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	events := s.training.versionEvents[strings.TrimSpace(versionID)]
	// Reverse insertion order first so the stable sort keeps newest-first
	// within identical timestamps.
	records := make([]domain.TrainingModelVersionEventRecord, 0, len(events))
	for i := len(events) - 1; i >= 0; i-- {
		records = append(records, events[i])
	}
	sort.SliceStable(records, func(i, j int) bool { return records[i].CreatedAt.After(records[j].CreatedAt) })
	return take(records, limit), nil
}

func (s *MemoryStore) storeTrainingBenchmarkLocked(input domain.TrainingBenchmarkResult) (domain.TrainingBenchmarkVerdict, error) {
	version, ok := s.training.versions[strings.TrimSpace(input.Run.ModelVersionID)]
	if !ok {
		return domain.TrainingBenchmarkVerdict{}, ErrNotFound
	}
	run, verdict := input.Run, newTrainingBenchmarkVerdict(input)
	version.Metrics, version.Metadata = cloneJSONMap(input.VersionMetrics), cloneJSONMap(version.Metadata)
	version.Metadata["guardrails"] = map[string]any(input.Guardrails)
	s.training.versions[version.VersionID] = version
	s.training.benchmarkRuns[version.VersionID] = append(s.training.benchmarkRuns[version.VersionID], domain.TrainingBenchmarkRunRecord{
		RunID:              verdict.RunID,
		ModelVersionID:     version.VersionID,
		GoldSetID:          run.GoldSetID,
		GoldSetContentHash: run.GoldSetContentHash,
		MetricSchema:       strings.TrimSpace(run.MetricSchema),
		KernelVersion:      strings.TrimSpace(run.KernelVersion),
		Metrics:            cloneJSONMap(run.Metrics),
		GuardrailsPassed:   run.GuardrailsPassed,
		GuardrailsReasons:  append([]string{}, run.GuardrailsReasons...),
		ReportURI:          strings.TrimSpace(run.ReportURI),
		CreatedAt:          domain.Now(),
	})
	return verdict, nil
}

func newTrainingBenchmarkVerdict(result domain.TrainingBenchmarkResult) domain.TrainingBenchmarkVerdict {
	return domain.TrainingBenchmarkVerdict{
		RunID:            domain.NewID("benchmark_run"),
		GuardrailsPassed: result.Run.GuardrailsPassed,
		Reasons:          result.Run.GuardrailsReasons,
		BaselineRun:      result.BaselineRun,
	}
}

func (s *MemoryStore) GetLatestTrainingBenchmarkRun(ctx context.Context, modelVersionID string, goldSetContentHash string) (domain.TrainingBenchmarkRunRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	goldSetContentHash = strings.TrimSpace(goldSetContentHash)
	var latest domain.TrainingBenchmarkRunRecord
	found := false
	for _, run := range s.training.benchmarkRuns[strings.TrimSpace(modelVersionID)] {
		if goldSetContentHash != "" && run.GoldSetContentHash != goldSetContentHash {
			continue
		}
		// >= so later insertions win created_at ties.
		if !found || !run.CreatedAt.Before(latest.CreatedAt) {
			latest = run
			found = true
		}
	}
	if !found {
		return domain.TrainingBenchmarkRunRecord{}, ErrNotFound
	}
	return cloneTrainingBenchmarkRun(latest), nil
}

func (s *MemoryStore) InsertTrainingCanaryObservation(ctx context.Context, input domain.InsertTrainingCanaryObservationInput) (domain.TrainingCanaryObservationRecord, error) {
	_ = ctx
	modelKey := strings.TrimSpace(input.ModelKey)
	if modelKey == "" {
		return domain.TrainingCanaryObservationRecord{}, errors.New("canary observation model key is required")
	}
	canaryVersionID := strings.TrimSpace(input.CanaryVersionID)
	if canaryVersionID == "" {
		return domain.TrainingCanaryObservationRecord{}, errors.New("canary observation canary version id is required")
	}
	runID := strings.TrimSpace(input.RunID)
	if runID == "" {
		return domain.TrainingCanaryObservationRecord{}, errors.New("canary observation run id is required")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	observationID := strings.TrimSpace(input.ObservationID)
	if observationID == "" {
		observationID = domain.NewID("canary_observation")
	}
	for _, existing := range s.training.canaryObservations {
		if existing.ObservationID == observationID {
			return domain.TrainingCanaryObservationRecord{}, ErrConflict
		}
	}
	record := domain.TrainingCanaryObservationRecord{
		ObservationID:   observationID,
		ModelKey:        modelKey,
		CanaryVersionID: canaryVersionID,
		ActiveVersionID: strings.TrimSpace(input.ActiveVersionID),
		RunID:           runID,
		CanaryMetrics:   cloneJSONMap(input.CanaryMetrics),
		ActiveMetrics:   cloneJSONMap(input.ActiveMetrics),
		CreatedAt:       domain.Now(),
	}
	s.training.canaryObservations = append(s.training.canaryObservations, record)
	return cloneTrainingCanaryObservation(record), nil
}

func (s *MemoryStore) ListTrainingCanaryObservations(ctx context.Context, modelKey string, canaryVersionID string, limit int) ([]domain.TrainingCanaryObservationRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	modelKey = strings.TrimSpace(modelKey)
	canaryVersionID = strings.TrimSpace(canaryVersionID)
	// Reverse insertion order first so the stable sort keeps newest-first
	// within identical timestamps.
	records := []domain.TrainingCanaryObservationRecord{}
	for i := len(s.training.canaryObservations) - 1; i >= 0; i-- {
		observation := s.training.canaryObservations[i]
		if modelKey != "" && observation.ModelKey != modelKey {
			continue
		}
		if canaryVersionID != "" && observation.CanaryVersionID != canaryVersionID {
			continue
		}
		records = append(records, cloneTrainingCanaryObservation(observation))
	}
	sort.SliceStable(records, func(i, j int) bool { return records[i].CreatedAt.After(records[j].CreatedAt) })
	return take(records, limit), nil
}

func (s *MemoryStore) CountTrainingTrialRuns(_ context.Context, versionID string) (int, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.countTrainingTrialRunsLocked(strings.TrimSpace(versionID)), nil
}

func (s *MemoryStore) countTrainingTrialRunsLocked(versionID string) int {
	runs := map[string]bool{}
	for _, observation := range s.training.canaryObservations {
		if observation.CanaryVersionID == versionID {
			runs[observation.RunID] = true
		}
	}
	return len(runs)
}

func validTrainingModelVersionStatus(status string) bool {
	switch strings.ToLower(strings.TrimSpace(status)) {
	case "candidate", "canary", "active", "retired", "rejected":
		return true
	default:
		return false
	}
}

func cloneTrainingBenchmarkRun(record domain.TrainingBenchmarkRunRecord) domain.TrainingBenchmarkRunRecord {
	record.Metrics = cloneJSONMap(record.Metrics)
	record.GuardrailsReasons = append([]string{}, record.GuardrailsReasons...)
	return record
}

func cloneTrainingCanaryObservation(record domain.TrainingCanaryObservationRecord) domain.TrainingCanaryObservationRecord {
	record.CanaryMetrics = cloneJSONMap(record.CanaryMetrics)
	record.ActiveMetrics = cloneJSONMap(record.ActiveMetrics)
	return record
}
