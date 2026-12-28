package store

import (
	"context"
	"slices"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func (s *MemoryStore) CreateRun(ctx context.Context, input domain.CreateRunInput) (domain.RunRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.threads[input.ThreadID]; !ok {
		return domain.RunRecord{}, ErrNotFound
	}
	if key, _ := input.Metadata["idempotency_key"].(string); key != "" {
		if _, taken := s.runByIdempotencyKeyLocked(input.ThreadID, input.UserID, key); taken {
			return domain.RunRecord{}, ErrConflict
		}
	}
	now := domain.Now()
	workflowKind := input.WorkflowKind
	if workflowKind == "" {
		workflowKind = "deep_agents"
	}
	mode := input.Mode
	if mode == "" {
		mode = "durable"
	}
	inheritedNotePrivacy := false
	for _, existing := range s.runs {
		if existing.ThreadID == input.ThreadID && domain.RunHasNotePrivacyLineage(existing) {
			inheritedNotePrivacy = true
			break
		}
	}
	run := domain.RunRecord{
		RunID:        domain.NewID("run"),
		ThreadID:     input.ThreadID,
		UserID:       input.UserID,
		Goal:         input.Goal,
		Status:       domain.RunStatusQueued,
		WorkflowKind: workflowKind,
		Mode:         mode,
		CreatedAt:    now,
		UpdatedAt:    now,
		Metadata:     serverAuthoredNotePrivacyMetadata(input.Metadata, inheritedNotePrivacy),
	}
	s.runs[run.RunID] = run
	if !input.Internal {
		thread := s.threads[input.ThreadID]
		thread.LatestRunID = run.RunID
		thread.UpdatedAt = now
		s.threads[input.ThreadID] = thread
		messages := s.messages[input.ThreadID]
		for index := range messages {
			if message := &messages[index]; message.RemovedAt.IsZero() && slices.Contains(input.RemovedMessageIDs, message.MessageID) {
				message.RemovedAt = now
			}
		}
		s.messages[input.ThreadID] = append(messages, newThreadMessages(input.ThreadID, run.RunID, input.Messages, now)...)
	}
	return run, nil
}

func (s *MemoryStore) FindRunByIdempotencyKey(ctx context.Context, threadID string, userID string, idempotencyKey string) (domain.RunRecord, bool, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	run, found := s.runByIdempotencyKeyLocked(threadID, userID, idempotencyKey)
	return run, found, nil
}

func (s *MemoryStore) runByIdempotencyKeyLocked(threadID string, userID string, idempotencyKey string) (domain.RunRecord, bool) {
	for _, run := range s.runs {
		if run.ThreadID != threadID || run.UserID != userID {
			continue
		}
		if key, ok := run.Metadata["idempotency_key"].(string); ok && key == idempotencyKey {
			return run, true
		}
	}
	return domain.RunRecord{}, false
}

func (s *MemoryStore) MarkRunDispatched(ctx context.Context, runID string, dispatchedAt time.Time) (domain.RunRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	run, ok := s.runs[runID]
	if !ok {
		return domain.RunRecord{}, ErrNotFound
	}
	if dispatchedAt.IsZero() {
		dispatchedAt = domain.Now()
	}
	run.Metadata = cloneJSONMap(run.Metadata)
	run.Metadata["job_dispatched_at"] = dispatchedAt.UTC().Format(time.RFC3339Nano)
	run.UpdatedAt = domain.Now()
	s.runs[runID] = run
	return run, nil
}

func (s *MemoryStore) GetRun(ctx context.Context, runID string) (domain.RunRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	run, ok := s.runs[runID]
	if !ok {
		return domain.RunRecord{}, ErrNotFound
	}
	return run, nil
}

func (s *MemoryStore) GetRunForUser(ctx context.Context, runID string, userID string) (domain.RunRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	run, ok := s.runs[runID]
	if !ok || run.UserID != userID {
		return domain.RunRecord{}, ErrNotFound
	}
	return run, nil
}

func (s *MemoryStore) ListRuns(ctx context.Context, input domain.RunListInput) ([]domain.RunRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	privateThreadIDs := notePrivacyThreadIDsFromMemoryRuns(s.runs)
	query := strings.ToLower(input.Query)
	runs := make([]domain.RunRecord, 0, len(s.runs))
	for _, run := range s.runs {
		if input.UserID != "" && run.UserID != input.UserID {
			continue
		}
		if input.Status != "" && string(run.Status) != input.Status {
			continue
		}
		if input.Unfinished && run.Status.Finished() {
			continue
		}
		if !strings.Contains(strings.ToLower(run.Goal), query) && !strings.Contains(strings.ToLower(run.RunID), query) {
			continue
		}
		if _, private := privateThreadIDs[run.ThreadID]; private {
			run.ResponseText = ""
		}
		runs = append(runs, run)
	}
	sortNewestFirst(runs, func(run domain.RunRecord) (time.Time, string) { return run.UpdatedAt, run.RunID })
	return pageOf(runs, input.Limit, input.Offset, threadPageSize), nil
}

// SearchRunHistoryForUser mirrors the Postgres episodic search for tests/dev:
// the user's own succeeded runs matching an optional keyword, most recent first.
func (s *MemoryStore) SearchRunHistoryForUser(ctx context.Context, userID string, opts domain.RunHistorySearchOptions) ([]domain.RunHistoryHit, error) {
	_ = ctx
	userID = strings.TrimSpace(userID)
	if userID == "" {
		return []domain.RunHistoryHit{}, nil
	}
	terms := runHistorySearchTerms(opts.Query)
	exclude := strings.TrimSpace(opts.ExcludeRunID)
	limit := opts.Limit
	if limit > runHistoryPageSize {
		limit = runHistoryPageSize
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	privateThreadIDs := notePrivacyThreadIDsFromMemoryRuns(s.runs)
	hits := make([]domain.RunHistoryHit, 0)
	for _, run := range s.runs {
		if run.UserID != userID || string(run.Status) != string(domain.RunStatusSucceeded) {
			continue
		}
		// Every answer in a Note-bearing thread remains part of its source
		// conversation, but may not become an unscoped episodic-memory copy.
		// Thread-wide classification also covers unmarked descendants written by
		// an older replica during a rolling upgrade.
		if _, private := privateThreadIDs[run.ThreadID]; private {
			continue
		}
		if exclude != "" && run.RunID == exclude {
			continue
		}
		if opts.Since != nil && !opts.Since.IsZero() {
			if run.CompletedAt == nil || run.CompletedAt.Before(*opts.Since) {
				continue
			}
		}
		thread, ok := s.threads[run.ThreadID]
		if ok && !threadVisibleForUserRead(thread) {
			continue
		}
		if len(terms) > 0 {
			haystack := strings.ToLower(run.Goal + "\n" + run.ResponseText + "\n" + thread.Title)
			missing := false
			for _, term := range terms {
				if !strings.Contains(haystack, term) {
					missing = true
					break
				}
			}
			if missing {
				continue
			}
		}
		hits = append(hits, domain.RunHistoryHit{
			RunID:           run.RunID,
			ThreadID:        run.ThreadID,
			Title:           thread.Title,
			Goal:            run.Goal,
			ResponseSnippet: firstRunes(run.ResponseText, runHistorySnippetChars),
			CompletedAt:     run.CompletedAt,
		})
	}
	sortNewestFirst(hits, func(hit domain.RunHistoryHit) (time.Time, string) {
		if hit.CompletedAt == nil {
			return time.Time{}, hit.RunID
		}
		return *hit.CompletedAt, hit.RunID
	})
	return pageOf(hits, limit, 0, runHistoryPageSize), nil
}

func (s *MemoryStore) UpdateRunStatus(ctx context.Context, runID string, status domain.RunStatus, responseText string, errorText string) (domain.RunRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	run, ok := s.runs[runID]
	if !ok {
		return domain.RunRecord{}, ErrNotFound
	}
	if run.Status.Finished() {
		return run, nil
	}
	now := domain.Now()
	run.Status = status
	run.ResponseText = responseText
	run.Error = errorText
	run.UpdatedAt = now
	if status == domain.RunStatusRunning && run.StartedAt == nil {
		run.StartedAt = &now
	}
	if status.Finished() {
		run.CompletedAt = &now
	}
	s.runs[runID] = run
	return run, nil
}

func (s *MemoryStore) CompleteRun(ctx context.Context, input domain.CompleteRunInput) (domain.RunRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	run, ok := s.runs[input.RunID]
	if !ok {
		return domain.RunRecord{}, ErrNotFound
	}
	responseText := strings.TrimSpace(input.ResponseText)
	if run.Status == domain.RunStatusSucceeded {
		if strings.TrimSpace(run.ResponseText) == "" && responseText != "" {
			run.ResponseText = responseText
			run.UpdatedAt = domain.Now()
			s.runs[input.RunID] = run
		}
		s.appendCompletedAssistantMessageLocked(run, responseText)
		return s.runs[input.RunID], nil
	}
	if run.Status.Finished() {
		return run, nil
	}
	now := domain.Now()
	run.Status = domain.RunStatusSucceeded
	run.ResponseText = responseText
	run.Error = ""
	run.UpdatedAt = now
	run.CompletedAt = &now
	s.runs[input.RunID] = run
	s.appendCompletedAssistantMessageLocked(run, responseText)
	return s.runs[input.RunID], nil
}

func (s *MemoryStore) appendCompletedAssistantMessageLocked(run domain.RunRecord, responseText string) {
	if responseText == "" || isInternalRunMetadata(run.Metadata) {
		return
	}
	for _, message := range s.messages[run.ThreadID] {
		if !strings.EqualFold(strings.TrimSpace(message.Role), "assistant") {
			continue
		}
		if strings.TrimSpace(message.RunID) == run.RunID && message.Content == responseText {
			return
		}
	}
	now := domain.Now()
	s.messages[run.ThreadID] = append(s.messages[run.ThreadID], domain.ThreadMessage{
		MessageID: domain.NewID("msg"),
		ThreadID:  run.ThreadID,
		Role:      "assistant",
		Content:   responseText,
		CreatedAt: now,
		Metadata:  domain.JSONMap{},
		RunID:     run.RunID,
	})
}
