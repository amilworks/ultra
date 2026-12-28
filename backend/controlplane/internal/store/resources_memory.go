package store

import (
	"context"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

const idleUploadSessionError = "canceled after a long time without activity"

func (s *MemoryStore) CloseIdleUploadSessions(_ context.Context, sessionIDs []string, idle time.Duration) (map[string]string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := domain.Now()
	statuses := make(map[string]string, len(sessionIDs))
	for _, sessionID := range sessionIDs {
		session, ok := s.uploadSessions[sessionID]
		if !ok {
			continue
		}
		open := session.Status != "completed" && session.Status != "canceled"
		if open && session.UpdatedAt.Before(now.Add(-idle)) {
			session.Status = "canceled"
			session.Error = idleUploadSessionError
			session.UpdatedAt = now
			s.uploadSessions[sessionID] = session
		}
		statuses[sessionID] = session.Status
	}
	return statuses, nil
}
