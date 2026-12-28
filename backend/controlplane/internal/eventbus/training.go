package eventbus

import (
	"context"
	"errors"
	"strings"

	"github.com/nats-io/nats.go"
)

// TrainingJob is the wire envelope for the five generic GoldGate job phases
// (training.{sync,assemble,finetune,benchmark,gold_freeze}). The subject is
// model-neutral; model_key travels as a validated attribute and the worker
// resolves the adapter from it. NATS stays dumb delivery: params reference
// rows/storage paths, never payloads.
type TrainingJob struct {
	JobID       string         `json:"job_id"`
	DispatchID  string         `json:"dispatch_id,omitempty"`
	ModelKey    string         `json:"model_key"`
	JobType     string         `json:"job_type"`
	GPUPool     string         `json:"gpu_pool,omitempty"`
	OwnerUserID string         `json:"owner_user_id"`
	OwnerOrgID  string         `json:"owner_org_id,omitempty"`
	Params      map[string]any `json:"params,omitempty"`
	Metadata    map[string]any `json:"metadata,omitempty"`
}

type TrainingJobPublisher interface {
	PublishTrainingJob(ctx context.Context, job TrainingJob) error
}

// TrainingJobQueue can also tell whether jobs wait in it that no worker has
// fetched yet.
type TrainingJobQueue interface {
	TrainingJobPublisher
	TrainingJobsWaiting(ctx context.Context) (bool, error)
}

func (b *NATSBus) PublishTrainingJob(ctx context.Context, job TrainingJob) error {
	subject := strings.TrimSpace(b.cfg.TrainingJobsSubject)
	if subject == "" {
		return errors.New("nats training jobs subject is not configured")
	}
	return b.publish(ctx, subject, job, natsMessageIDForTrainingJob(job))
}

func natsMessageIDForTrainingJob(job TrainingJob) string {
	jobID := strings.TrimSpace(job.JobID)
	if jobID == "" {
		return ""
	}
	dispatchID := strings.TrimSpace(job.DispatchID)
	if dispatchID != "" {
		return "training-job:" + jobID + ":" + dispatchID
	}
	return "training-job:" + jobID
}

func (b *NATSBus) TrainingJobsWaiting(ctx context.Context) (bool, error) {
	ctx, cancel := context.WithTimeout(ctx, natsAnswerTimeout)
	defer cancel()
	info, err := b.js.ConsumerInfo(b.cfg.Stream, b.cfg.TrainingWorkerDurable, nats.Context(ctx))
	if errors.Is(err, nats.ErrConsumerNotFound) {
		// The first worker ever will find every job in the stream.
		return true, nil
	}
	if err != nil {
		return false, err
	}
	return info.NumPending > 0, nil
}

func (b *MemoryBus) PublishTrainingJob(ctx context.Context, job TrainingJob) error {
	_ = ctx
	b.mu.Lock()
	defer b.mu.Unlock()
	b.trainingJobs = append(b.trainingJobs, job)
	return nil
}

// TrainingJobsWaiting is never true: no worker fetches from the in-memory bus.
func (b *MemoryBus) TrainingJobsWaiting(context.Context) (bool, error) {
	return false, nil
}

// TrainingJobs returns the jobs published to the in-memory bus (tests/dev).
func (b *MemoryBus) TrainingJobs() []TrainingJob {
	b.mu.Lock()
	defer b.mu.Unlock()
	jobs := make([]TrainingJob, len(b.trainingJobs))
	copy(jobs, b.trainingJobs)
	return jobs
}
