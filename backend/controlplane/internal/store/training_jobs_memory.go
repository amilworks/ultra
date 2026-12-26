package store

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// ---------------------------------------------------------------------------
// GoldGate training writes (M1) — in-memory mirror of the Postgres methods.
// ---------------------------------------------------------------------------

func (s *MemoryStore) CreateTrainingJob(ctx context.Context, input domain.CreateTrainingJobInput) (domain.TrainingJobRecord, error) {
	_ = ctx
	modelKey := strings.TrimSpace(input.ModelKey)
	if modelKey == "" {
		return domain.TrainingJobRecord{}, errors.New("training job model key is required")
	}
	jobType := strings.ToLower(strings.TrimSpace(input.JobType))
	if jobType == "" {
		return domain.TrainingJobRecord{}, errors.New("training job type is required")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.training.models[modelKey]; !ok {
		return domain.TrainingJobRecord{}, ErrNotFound
	}
	jobID := strings.TrimSpace(input.JobID)
	if jobID == "" {
		jobID = domain.NewID("training_job")
	}
	if _, exists := s.training.jobs[jobID]; exists {
		return domain.TrainingJobRecord{}, ErrConflict
	}
	ownerUserID := strings.TrimSpace(input.OwnerUserID)
	if ownerUserID == "" {
		ownerUserID = "local-user"
	}
	createdByUserID := strings.TrimSpace(input.CreatedByUserID)
	if createdByUserID == "" {
		createdByUserID = ownerUserID
	}
	now := domain.Now()
	if input.Params["review_pool_digest"] != nil {
		for _, other := range s.training.jobs {
			if other.ModelKey == modelKey && other.OwnerUserID == ownerUserID && other.Params["review_pool_digest"] != nil && !trainingJobStatusIsTerminal(other.Status) && (other.Params["purpose"] == "review_score") == (input.Params["purpose"] == "review_score") {
				return domain.TrainingJobRecord{}, errReviewJobBusy
			}
		}
	}
	if jobType == "training.gold_freeze" {
		// The set is being frozen for as long as the job is open.
		goldSetID, _ := input.Params["gold_set_id"].(string)
		set, err := s.nextTrainingGoldSetLocked(domain.UpdateTrainingGoldSetStateInput{GoldSetID: goldSetID, Status: "freezing"})
		if err != nil {
			return domain.TrainingJobRecord{}, err
		}
		s.training.goldSets[set.GoldSetID] = set
	}
	job := domain.TrainingJobRecord{
		JobID:           jobID,
		ModelKey:        modelKey,
		JobType:         jobType,
		Status:          "queued",
		GPUPool:         strings.TrimSpace(input.GPUPool),
		Params:          cloneJSONMap(input.Params),
		OwnerUserID:     ownerUserID,
		OwnerOrgID:      strings.TrimSpace(input.OwnerOrgID),
		CreatedByUserID: createdByUserID,
		CreatedAt:       now,
		UpdatedAt:       now,
		OutputSummary:   domain.JSONMap{},
		Metadata:        cloneJSONMap(input.Metadata),
	}
	s.training.jobs[job.JobID] = job
	if _, err := s.appendTrainingJobEventLocked(domain.AppendTrainingJobEventInput{
		JobID:       job.JobID,
		EventType:   "training.job.created",
		ActorUserID: createdByUserID,
		ActorOrgID:  job.OwnerOrgID,
		TS:          job.CreatedAt,
		Message:     "Training job queued.",
		Metadata: domain.JSONMap{
			"model_key": job.ModelKey,
			"job_type":  job.JobType,
		},
	}); err != nil {
		return domain.TrainingJobRecord{}, err
	}
	if request := input.RetrainRequest; request != nil {
		s.training.retrainRequests[modelKey] = append(s.training.retrainRequests[modelKey], domain.TrainingRetrainRequestRecord{
			RequestID:         domain.NewID("retrain_request"),
			ModelKey:          modelKey,
			TrainingJobID:     jobID,
			Status:            "queued",
			Note:              strings.TrimSpace(request.Note),
			GatingSummary:     cloneJSONMap(request.GatingSummary),
			RequestedByUserID: createdByUserID,
			CreatedAt:         now,
		})
	}
	return cloneTrainingJob(job), nil
}

func (s *MemoryStore) GetTrainingJob(ctx context.Context, jobID string) (domain.TrainingJobRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	job, ok := s.training.jobs[strings.TrimSpace(jobID)]
	if !ok {
		return domain.TrainingJobRecord{}, ErrNotFound
	}
	return cloneTrainingJob(job), nil
}

func (s *MemoryStore) StoreTrainingResult(_ context.Context, input domain.StoreTrainingResultInput) (json.RawMessage, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	job, ok := s.training.jobs[strings.TrimSpace(input.JobID)]
	if !ok {
		return nil, ErrNotFound
	}
	if receipt, ok := s.training.jobReceipts[job.JobID]; ok {
		return receipt, nil
	}
	if err := checkTrainingJobHeld(job, s.training.jobLeases[job.JobID], input.LeaseToken); err != nil {
		return nil, err
	}
	var stored any
	var err error
	switch {
	case input.Benchmark != nil:
		stored, err = s.storeTrainingBenchmarkLocked(*input.Benchmark)
	case input.GoldFreeze != nil:
		stored, err = s.finishTrainingGoldFreezeLocked(*input.GoldFreeze)
	case input.ModelStatus != nil:
		stored, err = s.upsertTrainingModelStatusLocked(*input.ModelStatus)
	}
	if err != nil {
		return nil, err
	}
	receipt, err := json.Marshal(stored)
	if err != nil {
		return nil, err
	}
	s.training.jobReceipts[job.JobID] = receipt
	return receipt, nil
}

func (s *MemoryStore) ListTrainingJobs(ctx context.Context, modelKey string, status string, limit int) ([]domain.TrainingJobRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	modelKey = strings.TrimSpace(modelKey)
	status = strings.ToLower(strings.TrimSpace(status))
	records := []domain.TrainingJobRecord{}
	for _, job := range s.training.jobs {
		if modelKey != "" && job.ModelKey != modelKey {
			continue
		}
		if status != "" && job.Status != status {
			continue
		}
		records = append(records, cloneTrainingJob(job))
	}
	sort.Slice(records, func(i, j int) bool {
		if records[i].CreatedAt.Equal(records[j].CreatedAt) {
			return records[i].JobID < records[j].JobID
		}
		return records[i].CreatedAt.After(records[j].CreatedAt)
	})
	return take(records, limit), nil
}

func (s *MemoryStore) UpdateTrainingJobStatus(ctx context.Context, input domain.UpdateTrainingJobStatusInput) (domain.TrainingJobRecord, error) {
	_ = ctx
	status := strings.ToLower(strings.TrimSpace(input.Status))
	if !validTrainingJobStatus(status) {
		return domain.TrainingJobRecord{}, ErrInvalidTrainingJobStatus
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	job, ok := s.training.jobs[strings.TrimSpace(input.JobID)]
	if !ok {
		return domain.TrainingJobRecord{}, ErrNotFound
	}
	input.Status = status
	repeated, err := checkTrainingJobUpdate(job, s.training.jobLeases[job.JobID], input)
	if err != nil {
		return domain.TrainingJobRecord{}, err
	}
	if repeated {
		return cloneTrainingJob(job), nil
	}
	return s.setTrainingJobStatusLocked(job, input, domain.Now())
}

// setTrainingJobStatusLocked stores a status that the caller has checked, with
// everything that follows from it.
func (s *MemoryStore) setTrainingJobStatusLocked(job domain.TrainingJobRecord, input domain.UpdateTrainingJobStatusInput, now time.Time) (domain.TrainingJobRecord, error) {
	status := input.Status
	if err := s.applyTrainingResultLocked(job, &input, now); err != nil {
		return domain.TrainingJobRecord{}, err
	}
	job.Status = status
	job.ProgressCompleted = clampTrainingJobProgress(input.ProgressCompleted, input.ProgressTotal)
	if input.ProgressTotal > 0 {
		job.ProgressTotal = input.ProgressTotal
	}
	if job.ProgressTotal < job.ProgressCompleted {
		job.ProgressTotal = job.ProgressCompleted
	}
	job.Error = strings.TrimSpace(input.Error)
	job.UpdatedAt = now
	if status == "running" && job.StartedAt.IsZero() {
		job.StartedAt = now
	}
	if trainingJobStatusIsTerminal(status) {
		job.CompletedAt = now
	} else {
		job.CompletedAt = time.Time{}
	}
	if input.OutputSummary != nil {
		job.OutputSummary = cloneJSONMap(input.OutputSummary)
	}
	s.training.jobs[job.JobID] = job
	return cloneTrainingJob(job), nil
}

func (s *MemoryStore) AppendTrainingJobEvent(ctx context.Context, input domain.AppendTrainingJobEventInput) (domain.TrainingJobEventRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	job, ok := s.training.jobs[strings.TrimSpace(input.JobID)]
	if !ok {
		return domain.TrainingJobEventRecord{}, ErrNotFound
	}
	if err := checkTrainingLease(s.training.jobLeases[job.JobID], input.LeaseToken); err != nil {
		return domain.TrainingJobEventRecord{}, err
	}
	return s.appendTrainingJobEventLocked(input)
}

// ListTrainingJobEvents returns the events of a job, the newest first.
func (s *MemoryStore) ListTrainingJobEvents(ctx context.Context, jobID string, limit int) ([]domain.TrainingJobEventRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	events := s.training.jobEvents[strings.TrimSpace(jobID)]
	records := make([]domain.TrainingJobEventRecord, 0, len(events))
	for _, event := range slices.Backward(events) {
		records = append(records, cloneTrainingJobEvent(event))
	}
	return take(records, limit), nil
}

func (s *MemoryStore) appendTrainingJobEventLocked(input domain.AppendTrainingJobEventInput) (domain.TrainingJobEventRecord, error) {
	jobID := strings.TrimSpace(input.JobID)
	eventID := strings.TrimSpace(input.EventID)
	if eventID == "" {
		eventID = domain.NewID("training_job_event")
	}
	for _, existing := range s.training.jobEvents[jobID] {
		if strings.TrimSpace(existing.EventID) == eventID {
			return domain.TrainingJobEventRecord{}, ErrConflict
		}
	}
	ts := input.TS
	if ts.IsZero() {
		ts = domain.Now()
	}
	record := domain.TrainingJobEventRecord{
		EventID:     eventID,
		JobID:       jobID,
		Sequence:    int64(len(s.training.jobEvents[jobID]) + 1),
		EventType:   strings.TrimSpace(input.EventType),
		ActorUserID: strings.TrimSpace(input.ActorUserID),
		ActorOrgID:  strings.TrimSpace(input.ActorOrgID),
		TS:          ts.UTC(),
		Message:     strings.TrimSpace(input.Message),
		Metadata:    cloneJSONMap(input.Metadata),
	}
	s.training.jobEvents[jobID] = append(s.training.jobEvents[jobID], record)
	return cloneTrainingJobEvent(record), nil
}

// ErrInvalidTrainingJobStatus rejects a status update that names none of the
// training job statuses. Both stores return it before reading the job.
var ErrInvalidTrainingJobStatus = errors.New("invalid training job status")

func validTrainingJobStatus(status string) bool {
	switch strings.ToLower(strings.TrimSpace(status)) {
	case "queued", "running", "succeeded", "failed", "canceled":
		return true
	default:
		return false
	}
}

func trainingJobStatusIsTerminal(status string) bool {
	switch strings.ToLower(strings.TrimSpace(status)) {
	case "succeeded", "failed", "canceled":
		return true
	default:
		return false
	}
}

func clampTrainingJobProgress(completed int64, total int64) int64 {
	if completed < 0 {
		return 0
	}
	if total > 0 && completed > total {
		return total
	}
	return completed
}

func cloneTrainingJob(record domain.TrainingJobRecord) domain.TrainingJobRecord {
	record.Params = cloneJSONMap(record.Params)
	record.OutputSummary = cloneJSONMap(record.OutputSummary)
	record.Metadata = cloneJSONMap(record.Metadata)
	return record
}

func cloneTrainingJobEvent(record domain.TrainingJobEventRecord) domain.TrainingJobEventRecord {
	record.Metadata = cloneJSONMap(record.Metadata)
	return record
}
