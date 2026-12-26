package runcontrol

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

type RequeueRunRequest struct {
	RunID    string
	Reason   string
	Metadata domain.JSONMap
}

type RecoverExpiredRunLeasesRequest struct {
	// Now is the time of the pass. Zero takes the clock of this host, and for a
	// lease the clock that it was written with.
	Now    time.Time
	Reason string
	Limit  int
	// RedispatchQueuedAfter bounds how long a queued run may sit without any
	// lease before its job is considered lost and re-dispatched. Zero applies
	// the default.
	RedispatchQueuedAfter time.Duration
	// WorkerHeartbeatStaleAfter bounds how long an unexpired run lease may go
	// without both lease renewal and owner heartbeat before recovery treats the
	// owner as gone. Zero applies the default.
	WorkerHeartbeatStaleAfter time.Duration
}

// defaultRedispatchQueuedAfter is how long a queued run may wait for a worker
// claim before recovery re-publishes its job. It must comfortably exceed the
// worst-case queue wait of a healthy worker pool to avoid duplicate dispatch.
const defaultRedispatchQueuedAfter = 2 * time.Minute

// defaultWorkerHeartbeatStaleAfter is intentionally longer than the Deep
// Agents busy heartbeat/lease-renewal cadence, but much shorter than the
// control-plane lease TTL so crashed workers do not pin runs for ten minutes.
const defaultWorkerHeartbeatStaleAfter = 2 * time.Minute

// zombieRunRequeueAfter is how long a running/waiting run may exist WITHOUT a
// lease before recovery reclaims it. Generous on purpose: it must exceed the
// job redelivery horizon (worker ack_wait 300s plus several delayed naks), and
// the recent-progress guard already vetoes any run whose worker is emitting.
// Too-short a grace double-executes expensive GPU runs.
const zombieRunRequeueAfter = 15 * time.Minute

type RecoverExpiredRunLeasesResult struct {
	Checked      int
	RequeuedRuns []domain.RunRecord
}

func (s *Service) recoverQueuedRunDispatch(ctx context.Context, run domain.RunRecord) (domain.RunRecord, error) {
	if runJobDispatched(run) {
		return run, nil
	}
	acceptedEvent, found, err := s.store.GetRunEvent(ctx, acceptedRunEventID(run.RunID))
	if err != nil {
		return domain.RunRecord{}, err
	}
	if !found {
		events, err := s.store.ListRunEvents(ctx, run.RunID, 1000)
		if err != nil {
			return domain.RunRecord{}, err
		}
		for _, event := range events {
			if event.EventKind == domain.EventRunAccepted {
				acceptedEvent = event
				found = true
				break
			}
		}
	}
	if !found {
		acceptedEvent, err = s.appendAcceptedRunEvent(ctx, run, true)
		if err != nil {
			return domain.RunRecord{}, err
		}
	}
	messages, err := s.conversation(ctx, run)
	if err != nil {
		return domain.RunRecord{}, err
	}
	return s.sendNewRun(ctx, run, jobForRun(run, messages, "", nil), acceptedEvent)
}

func (s *Service) RequeueRun(ctx context.Context, req RequeueRunRequest) (domain.RunRecord, error) {
	run, err := s.store.GetRun(ctx, strings.TrimSpace(req.RunID))
	if err != nil {
		return domain.RunRecord{}, err
	}
	if run.Status.Finished() {
		return domain.RunRecord{}, store.ErrConflict
	}
	messages, err := s.conversation(ctx, run)
	if err != nil {
		return domain.RunRecord{}, err
	}
	dispatchID := domain.NewID("dispatch")
	reason := strings.TrimSpace(req.Reason)
	if reason == "" {
		reason = "operator requeue"
	}
	additions := withoutReservedMetadata(req.Metadata)
	additions["requeue_reason"] = reason
	additions["requeue_dispatch_id"] = dispatchID
	job := jobForRun(run, messages, dispatchID, additions)
	// A fresh attempt accepts steers again: the previous attempt may have
	// closed the finalization barrier moments before it died.
	if err := s.store.OpenRunSteerBarrier(ctx, run.RunID); err != nil {
		return run, fmt.Errorf("reopen steer barrier for requeue: %w", err)
	}
	if err := s.publishRunJob(ctx, run, job); err != nil {
		return run, fmt.Errorf("publish requeued run job: %w", err)
	}
	evictedLease, leaseEvicted, err := s.store.ClearRunLease(ctx, run.RunID)
	if err != nil {
		return run, fmt.Errorf("clear requeued run lease: %w", err)
	}
	run = s.markRunJobDispatched(ctx, run)
	payload := withoutReservedMetadata(req.Metadata)
	payload["reason"] = reason
	payload["dispatch_id"] = dispatchID
	if leaseEvicted {
		payload["evicted_lease_worker_id"] = evictedLease.WorkerID
		payload["evicted_lease_expires_at"] = evictedLease.LeaseExpiresAt.Format(time.RFC3339Nano)
	}
	event, err := s.store.AppendRunEvent(ctx, domain.AppendRunEventInput{
		RunID:     run.RunID,
		ThreadID:  run.ThreadID,
		EventKind: domain.EventRunRequeued,
		EventType: "run",
		Level:     "info",
		Message:   "Run requeued.",
		Payload:   payload,
	})
	if err != nil {
		return run, err
	}
	_ = s.bus.PublishRunEvent(ctx, event)
	return run, nil
}

// requeueLostRun sends a run whose worker is gone again. A job that is too large stays
// too large, so such a run fails now instead of on every later pass.
func (s *Service) requeueLostRun(ctx context.Context, req RequeueRunRequest) (domain.RunRecord, error) {
	run, err := s.RequeueRun(ctx, req)
	if errors.Is(err, ErrJobTooLarge) {
		return s.failTooLargeRun(ctx, run)
	}
	return run, err
}

func (s *Service) RecoverExpiredRunLeases(ctx context.Context, req RecoverExpiredRunLeasesRequest) (RecoverExpiredRunLeasesResult, error) {
	now := req.Now
	if now.IsZero() {
		now = domain.Now()
	}
	limit := req.Limit
	if limit <= 0 {
		limit = 1000
	}
	reason := strings.TrimSpace(req.Reason)
	if reason == "" {
		reason = "automatic expired run lease recovery"
	}
	runs, err := s.listRecoverableRuns(ctx, limit)
	if err != nil {
		return RecoverExpiredRunLeasesResult{}, err
	}
	redispatchQueuedAfter := req.RedispatchQueuedAfter
	if redispatchQueuedAfter <= 0 {
		redispatchQueuedAfter = defaultRedispatchQueuedAfter
	}
	workerHeartbeatStaleAfter := req.WorkerHeartbeatStaleAfter
	if workerHeartbeatStaleAfter <= 0 {
		workerHeartbeatStaleAfter = defaultWorkerHeartbeatStaleAfter
	}
	result := RecoverExpiredRunLeasesResult{Checked: len(runs)}
	// A run that fails here must not hold up the runs behind it.
	var failures []error
	failed := func(run domain.RunRecord, err error) {
		failures = append(failures, fmt.Errorf("run %s: %w", run.RunID, err))
	}
	// A run whose events cannot be read may still have its worker, so it is left alone.
	mayBeAtWork := func(run domain.RunRecord, heartbeat domain.WorkerHeartbeatRecord) bool {
		atWork, err := s.runHasRecentWorkerProgress(ctx, run.RunID, heartbeat, now, workerHeartbeatStaleAfter)
		if err != nil {
			failed(run, err)
			return true
		}
		return atWork
	}
	for _, run := range runs {
		if !isRecoverableRunStatus(run.Status) {
			continue
		}
		lease, found, err := s.store.GetRunLease(ctx, run.RunID)
		if err != nil {
			failed(run, err)
			continue
		}
		if !req.Now.IsZero() {
			lease.ReadAt = now
		}
		if !found {
			if run.Status != domain.RunStatusQueued {
				// Zombie check: a running/waiting run with NO lease is
				// invisible to the other recovery branches (they all require
				// a lease row), so a worker that died after releasing or
				// never re-acquiring its lease would leave the run stuck
				// forever. Reclaim it only after a generous grace since
				// dispatch AND with no recent worker-progress events —
				// long silent GPU phases keep emitting heartbeat events, so
				// live runs are vetoed by the progress guard.
				dispatchedAt := runJobDispatchedAt(run)
				if dispatchedAt.IsZero() || now.Sub(dispatchedAt) < zombieRunRequeueAfter {
					continue
				}
				if mayBeAtWork(run, domain.WorkerHeartbeatRecord{}) {
					continue
				}
				requeued, err := s.requeueLostRun(ctx, RequeueRunRequest{
					RunID:  run.RunID,
					Reason: reason,
					Metadata: domain.JSONMap{
						"recovery":           "leaseless_run_without_progress",
						"last_dispatched_at": dispatchedAt.UTC().Format(time.RFC3339Nano),
						"run_status":         string(run.Status),
					},
				})
				if err != nil {
					failed(run, err)
					continue
				}
				result.RequeuedRuns = append(result.RequeuedRuns, requeued)
				continue
			}
			// A queued run with no lease and a stale dispatch means its job
			// was lost (consumed and dropped, or never delivered). Without
			// re-dispatch the run would stay queued forever.
			dispatchedAt := runJobDispatchedAt(run)
			if dispatchedAt.IsZero() || now.Sub(dispatchedAt) < redispatchQueuedAfter {
				continue
			}
			requeued, err := s.requeueLostRun(ctx, RequeueRunRequest{
				RunID:  run.RunID,
				Reason: reason,
				Metadata: domain.JSONMap{
					"recovery":           "stale_queued_run_without_lease",
					"last_dispatched_at": dispatchedAt.UTC().Format(time.RFC3339Nano),
				},
			})
			if err != nil {
				failed(run, err)
				continue
			}
			result.RequeuedRuns = append(result.RequeuedRuns, requeued)
			continue
		}
		if lease.Live() {
			heartbeat, stale, err := s.staleRunLeaseOwnerHeartbeat(ctx, lease, workerHeartbeatStaleAfter)
			if err != nil {
				failed(run, err)
				continue
			}
			if !stale {
				continue
			}
			if mayBeAtWork(run, heartbeat) {
				continue
			}
			metadata := domain.JSONMap{
				"recovery":         "stale_run_lease_worker_heartbeat",
				"lease_worker_id":  lease.WorkerID,
				"lease_expires_at": lease.LeaseExpiresAt.UTC().Format(time.RFC3339Nano),
				"lease_updated_at": lease.UpdatedAt.UTC().Format(time.RFC3339Nano),
			}
			if heartbeat.LastHeartbeatAt.IsZero() {
				metadata["worker_heartbeat_missing"] = true
			} else {
				metadata["worker_last_heartbeat_at"] = heartbeat.LastHeartbeatAt.UTC().Format(time.RFC3339Nano)
				metadata["worker_status"] = heartbeat.Status
				metadata["worker_current_run_id"] = heartbeat.CurrentRunID
			}
			requeued, err := s.requeueLostRun(ctx, RequeueRunRequest{
				RunID:    run.RunID,
				Reason:   reason,
				Metadata: metadata,
			})
			if err != nil {
				failed(run, err)
				continue
			}
			result.RequeuedRuns = append(result.RequeuedRuns, requeued)
			continue
		}
		// An expired lease alone does not prove the worker is dead: it may be
		// mid-renewal against a briefly unreachable control plane while its
		// events still flow. Fresh worker-progress events veto the requeue;
		// a truly dead worker stops emitting and is requeued next pass.
		if mayBeAtWork(run, domain.WorkerHeartbeatRecord{}) {
			continue
		}
		requeued, err := s.requeueLostRun(ctx, RequeueRunRequest{
			RunID:  run.RunID,
			Reason: reason,
			Metadata: domain.JSONMap{
				"recovery":         "expired_run_lease",
				"lease_worker_id":  lease.WorkerID,
				"lease_expires_at": lease.LeaseExpiresAt.UTC().Format(time.RFC3339Nano),
			},
		})
		if err != nil {
			failed(run, err)
			continue
		}
		result.RequeuedRuns = append(result.RequeuedRuns, requeued)
	}
	return result, errors.Join(failures...)
}

func (s *Service) listRecoverableRuns(ctx context.Context, limit int) ([]domain.RunRecord, error) {
	statuses := []domain.RunStatus{
		domain.RunStatusQueued,
		domain.RunStatusRunning,
		domain.RunStatusWaitingForTask,
	}
	runs := make([]domain.RunRecord, 0, len(statuses)*limit)
	for _, status := range statuses {
		batch, err := s.store.ListRuns(ctx, domain.RunListInput{Status: string(status), Limit: limit})
		if err != nil {
			return nil, err
		}
		runs = append(runs, batch...)
	}
	return runs, nil
}

func (s *Service) runHasRecentWorkerProgress(ctx context.Context, runID string, heartbeat domain.WorkerHeartbeatRecord, now time.Time, staleAfter time.Duration) (bool, error) {
	if staleAfter <= 0 {
		return false, nil
	}
	events, err := s.store.ListRunEvents(ctx, runID, 32)
	if err != nil {
		return false, err
	}
	for index := len(events) - 1; index >= 0; index-- {
		event := events[index]
		if !domain.IsSignOfLife(event.EventKind) {
			continue
		}
		if event.TS.IsZero() {
			continue
		}
		eventTS := event.TS.UTC()
		if !heartbeat.LastHeartbeatAt.IsZero() && !eventTS.After(heartbeat.LastHeartbeatAt.UTC()) {
			continue
		}
		if now.Sub(eventTS) <= staleAfter {
			return true, nil
		}
	}
	return false, nil
}

func isRecoverableRunStatus(status domain.RunStatus) bool {
	switch status {
	case domain.RunStatusQueued, domain.RunStatusRunning, domain.RunStatusWaitingForTask:
		return true
	default:
		return false
	}
}
