package store

import (
	"context"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func (s *MemoryStore) UpsertWorkerHeartbeat(ctx context.Context, input domain.UpsertWorkerHeartbeatInput) (domain.WorkerHeartbeatRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	now := domain.Now()
	workerID := strings.TrimSpace(input.WorkerID)
	if workerID == "" {
		return domain.WorkerHeartbeatRecord{}, ErrConflict
	}
	workerKind := strings.TrimSpace(input.WorkerKind)
	if workerKind == "" {
		workerKind = "worker"
	}
	status := strings.TrimSpace(input.Status)
	if status == "" {
		status = "alive"
	}
	heartbeatAt := input.LastHeartbeatAt
	if heartbeatAt.IsZero() {
		heartbeatAt = now
	}
	heartbeatAt = heartbeatAt.UTC()
	startedAt := input.StartedAt
	if startedAt.IsZero() {
		startedAt = heartbeatAt
	}
	if existing, ok := s.workers[workerID]; ok {
		startedAt = existing.StartedAt
	}
	startedAt = startedAt.UTC()
	worker := domain.WorkerHeartbeatRecord{
		WorkerID:        workerID,
		WorkerKind:      workerKind,
		Status:          status,
		CurrentRunID:    strings.TrimSpace(input.CurrentRunID),
		Hostname:        strings.TrimSpace(input.Hostname),
		Version:         strings.TrimSpace(input.Version),
		StartedAt:       startedAt,
		LastHeartbeatAt: heartbeatAt,
		UpdatedAt:       now,
		Metadata:        mapOrEmpty(input.Metadata),
		ReadAt:          now,
	}
	s.workers[worker.WorkerID] = worker
	return worker, nil
}

func (s *MemoryStore) ListWorkerHeartbeats(ctx context.Context, limit int) ([]domain.WorkerHeartbeatRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	workers := make([]domain.WorkerHeartbeatRecord, 0, len(s.workers))
	for _, worker := range s.workers {
		worker.ReadAt = domain.Now()
		workers = append(workers, worker)
	}
	sortNewestFirst(workers, func(worker domain.WorkerHeartbeatRecord) (time.Time, string) {
		return worker.LastHeartbeatAt, worker.WorkerID
	})
	return pageOf(workers, limit, 0, accountPageSize), nil
}

func (s *MemoryStore) GetWorkerHeartbeat(ctx context.Context, workerID string) (domain.WorkerHeartbeatRecord, bool, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	worker, ok := s.workers[strings.TrimSpace(workerID)]
	if !ok {
		return domain.WorkerHeartbeatRecord{}, false, nil
	}
	worker.ReadAt = domain.Now()
	return worker, true, nil
}
