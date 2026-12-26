package store

import (
	"context"
	"maps"
	"slices"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func (s *MemoryStore) CreateThread(ctx context.Context, input domain.CreateThreadInput) (domain.ThreadRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()

	now := domain.Now()
	thread := domain.ThreadRecord{
		ThreadID:  domain.NewID("thread"),
		UserID:    input.UserID,
		Title:     input.Title,
		Status:    domain.ThreadStatusActive,
		CreatedAt: now,
		UpdatedAt: now,
		Metadata:  mapOrEmpty(input.Metadata),
	}
	s.threads[thread.ThreadID] = thread
	s.messages[thread.ThreadID] = newThreadMessages(thread.ThreadID, "", input.InitialMessages, now)
	return thread, nil
}

func (s *MemoryStore) GetThread(ctx context.Context, threadID string) (domain.ThreadRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	thread, ok := s.threads[threadID]
	if !ok {
		return domain.ThreadRecord{}, ErrNotFound
	}
	return thread, nil
}

func (s *MemoryStore) GetThreadForUser(ctx context.Context, threadID string, userID string) (domain.ThreadRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	thread, ok := s.threads[threadID]
	if !ok || thread.UserID != userID || !threadVisibleForUserRead(thread) {
		return domain.ThreadRecord{}, ErrNotFound
	}
	return thread, nil
}

func (s *MemoryStore) UpdateThreadForUser(ctx context.Context, input domain.UpdateThreadInput) (domain.ThreadRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	thread, ok := s.threads[input.ThreadID]
	if !ok || thread.UserID != input.UserID || !threadVisibleForUserRead(thread) {
		return domain.ThreadRecord{}, ErrNotFound
	}
	if title := normalizedThreadTitle(input.Title); title != "" {
		thread.Title = title
	}
	thread.Metadata = mergeThreadMetadata(thread.Metadata, mapOrEmpty(input.Metadata))
	thread.UpdatedAt = domain.Now()
	s.threads[input.ThreadID] = thread
	return thread, nil
}

// HardDeleteThreadForUser mirrors the Postgres hard delete for the in-memory
// store. Postgres gets its cascade from the schema; here every derived map has
// to be swept by hand, which is exactly why this is worth a test — a map missed
// here is an orphan that the Postgres path would never produce.
//
// Names the files that are left on disk, like the Postgres implementation.
func (s *MemoryStore) HardDeleteThreadForUser(ctx context.Context, threadID string, userID string) (domain.ErasedThread, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	thread, ok := s.threads[threadID]
	if !ok || thread.UserID != userID {
		return domain.ErasedThread{}, ErrNotFound
	}

	runIDs := make(map[string]struct{})
	for runID, run := range s.runs {
		if run.ThreadID == threadID {
			runIDs[runID] = struct{}{}
		}
	}

	erased := domain.ErasedThread{RunIDs: slices.Sorted(maps.Keys(runIDs))}
	for artifactID, artifact := range s.artifacts {
		_, viaRun := runIDs[artifact.RunID]
		if artifact.ThreadID != threadID && !viaRun {
			continue
		}
		if uri := strings.TrimSpace(artifact.StorageURI); uri != "" {
			erased.ArtifactURIs = append(erased.ArtifactURIs, uri)
		}
		delete(s.artifacts, artifactID)
	}

	for runID := range runIDs {
		for _, event := range s.events[runID] {
			delete(s.runsOfEvents, event.EventID)
		}
		delete(s.runs, runID)
		delete(s.events, runID)
		delete(s.lastEventSequences, runID)
		delete(s.leases, runID)
		delete(s.runTokenUsageFinalized, runID)
		delete(s.noteRunUsage, runID)
		delete(s.steerMessages, runID)
		delete(s.steerBarriers, runID)
	}
	for key, usage := range s.runTokenUsage {
		if _, ofDeletedRun := runIDs[usage.RunID]; ofDeletedRun {
			delete(s.runTokenUsage, key)
		}
	}
	for tokenHash, grant := range s.noteReadGrants {
		if _, derivedFromDeletedRun := runIDs[grant.RunID]; derivedFromDeletedRun {
			delete(s.noteReadGrants, tokenHash)
		}
	}
	for proposalID, proposal := range s.noteAppendProposals {
		if _, derivedFromDeletedRun := runIDs[proposal.RunID]; derivedFromDeletedRun {
			delete(s.noteAppendProposals, proposalID)
		}
	}
	for operationID, operation := range s.noteAppendOperations {
		if _, derivedFromDeletedRun := runIDs[operation.RunID]; derivedFromDeletedRun {
			delete(s.noteAppendOperations, operationID)
		}
	}
	delete(s.messages, threadID)
	delete(s.threads, threadID)

	// Uploaded files are deliberately untouched: control_resources has no thread
	// FK and deleting a conversation must not delete the user's data.
	return erased, nil
}

func (s *MemoryStore) ApplyGeneratedThreadTitle(ctx context.Context, input domain.ApplyGeneratedThreadTitleInput) (domain.ThreadRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	thread, ok := s.threads[input.ThreadID]
	if !ok {
		return domain.ThreadRecord{}, ErrNotFound
	}
	title := normalizedThreadTitle(input.Title)
	if title == "" || !generatedThreadTitleEligible(thread) {
		return thread, nil
	}
	now := domain.Now()
	previousTitle := thread.Title
	thread.Title = title
	thread.Metadata = generatedThreadTitleMetadata(thread.Metadata, input, previousTitle, now)
	thread.UpdatedAt = now
	s.threads[input.ThreadID] = thread
	return thread, nil
}

func (s *MemoryStore) ListThreadsForUser(ctx context.Context, userID string, limit int, offset int, status string) (domain.ThreadListPage, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	status = strings.TrimSpace(status)
	threads := make([]domain.ThreadRecord, 0, len(s.threads))
	for _, thread := range s.threads {
		if thread.UserID == userID && (status == "" || string(thread.Status) == status) {
			threads = append(threads, thread)
		}
	}
	sortNewestFirst(threads, func(thread domain.ThreadRecord) (time.Time, string) { return thread.UpdatedAt, thread.ThreadID })
	return domain.ThreadListPage{
		Threads:    pageOf(threads, limit, offset, threadPageSize),
		TotalCount: len(threads),
		Limit:      int(limit32(limit, threadPageSize)),
		Offset:     max(offset, 0),
	}, nil
}

func (s *MemoryStore) ListThreadMessages(ctx context.Context, threadID string) ([]domain.ThreadMessage, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	return append([]domain.ThreadMessage{}, s.messages[threadID]...), nil
}

func (s *MemoryStore) ListThreadMessagesForUser(ctx context.Context, threadID string, userID string) ([]domain.ThreadMessage, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	thread, ok := s.threads[threadID]
	if !ok || thread.UserID != userID || !threadVisibleForUserRead(thread) {
		return nil, ErrNotFound
	}
	messages := []domain.ThreadMessage{}
	for _, message := range s.messages[threadID] {
		if message.RemovedAt.IsZero() {
			messages = append(messages, message)
		}
	}
	return messages, nil
}

// ListThreadMessagePageForUser returns a "load earlier" page of a thread's messages (most-recent
// `limit` ending before beforeMessageID), ascending, plus whether older messages remain.
func (s *MemoryStore) ListThreadMessagePageForUser(
	ctx context.Context,
	threadID string,
	userID string,
	beforeMessageID string,
	limit int,
) ([]domain.ThreadMessage, bool, error) {
	all, err := s.ListThreadMessagesForUser(ctx, threadID, userID)
	if err != nil {
		return nil, false, err
	}
	page, hasMore := pageThreadMessagesTail(all, beforeMessageID, limit)
	return page, hasMore, nil
}

func (s *MemoryStore) AppendThreadMessage(ctx context.Context, message domain.ThreadMessage) (domain.ThreadMessage, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.threads[message.ThreadID]; !ok {
		return domain.ThreadMessage{}, ErrNotFound
	}
	now := domain.Now()
	if message.MessageID == "" {
		message.MessageID = domain.NewID("msg")
	}
	if message.CreatedAt.IsZero() {
		message.CreatedAt = now
	}
	message.Metadata = mapOrEmpty(message.Metadata)
	s.messages[message.ThreadID] = append(s.messages[message.ThreadID], message)
	return message, nil
}
