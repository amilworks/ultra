package store

import (
	"context"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func (s *MemoryStore) UpsertBisqueCredential(ctx context.Context, input domain.UpsertBisqueCredentialInput) (domain.BisqueCredentialRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	now := domain.Now()
	sessionID := strings.TrimSpace(input.SessionID)
	if sessionID == "" {
		sessionID = domain.NewID("bisque_session")
	}
	userID := strings.TrimSpace(input.UserID)
	if userID == "" {
		userID = "local-user"
	}
	orgID := strings.TrimSpace(input.OrgID)
	if orgID == "" {
		orgID = "local-org"
	}
	rootURL := strings.TrimRight(strings.TrimSpace(input.RootURL), "/")
	username := strings.TrimSpace(input.Username)
	status := strings.TrimSpace(input.Status)
	if status == "" {
		status = "active"
	}
	if existingSessionID := s.bisqueSessionIDForOwnerLocked(userID, orgID, rootURL); existingSessionID != "" {
		sessionID = existingSessionID
	}
	existing := s.bisque[sessionID]
	createdAt := existing.CreatedAt
	if createdAt.IsZero() {
		createdAt = now
	}
	record := domain.BisqueCredentialRecord{
		SessionID:          sessionID,
		UserID:             userID,
		OrgID:              orgID,
		RootURL:            rootURL,
		Username:           username,
		PasswordCiphertext: strings.TrimSpace(input.PasswordCiphertext),
		PasswordNonce:      strings.TrimSpace(input.PasswordNonce),
		PasswordKeyID:      strings.TrimSpace(input.PasswordKeyID),
		PasswordAlgorithm:  strings.TrimSpace(input.PasswordAlgorithm),
		Status:             status,
		LastVerifiedAt:     input.LastVerifiedAt,
		CreatedAt:          createdAt,
		UpdatedAt:          now,
		Metadata:           mapOrEmpty(input.Metadata),
	}
	s.bisque[sessionID] = record
	return record, nil
}

func (s *MemoryStore) GetBisqueCredentialBySessionID(ctx context.Context, sessionID string) (domain.BisqueCredentialRecord, bool, error) {
	_ = ctx
	sessionID = strings.TrimSpace(sessionID)
	if sessionID == "" {
		return domain.BisqueCredentialRecord{}, false, nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	record, ok := s.bisque[sessionID]
	if !ok || record.Status == "deleted" {
		return domain.BisqueCredentialRecord{}, false, nil
	}
	return record, true, nil
}

// GetActiveBisqueCredentialForUser resolves a user's linked BisQue credential by
// account identity rather than session cookie, so linked-account detection
// survives cookie expiry and works across browsers.
func (s *MemoryStore) GetActiveBisqueCredentialForUser(ctx context.Context, userID string, orgID string) (domain.BisqueCredentialRecord, bool, error) {
	_ = ctx
	userID = strings.TrimSpace(userID)
	if userID == "" {
		return domain.BisqueCredentialRecord{}, false, nil
	}
	orgID = strings.TrimSpace(orgID)
	s.mu.RLock()
	defer s.mu.RUnlock()
	active := []domain.BisqueCredentialRecord{}
	for _, record := range s.bisque {
		if record.UserID != userID || record.Status != "active" {
			continue
		}
		if orgID != "" && record.OrgID != "" && record.OrgID != orgID {
			continue
		}
		active = append(active, record)
	}
	if len(active) == 0 {
		return domain.BisqueCredentialRecord{}, false, nil
	}
	sortNewestFirst(active, func(record domain.BisqueCredentialRecord) (time.Time, string) {
		return record.UpdatedAt, record.SessionID
	})
	return active[0], true, nil
}

func (s *MemoryStore) DeleteBisqueCredentialBySessionID(ctx context.Context, sessionID string) error {
	_ = ctx
	sessionID = strings.TrimSpace(sessionID)
	if sessionID == "" {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if record, ok := s.bisque[sessionID]; ok {
		record.Status = "deleted"
		record.UpdatedAt = domain.Now()
		s.bisque[sessionID] = record
	}
	return nil
}

// bisqueSessionIDForOwnerLocked finds the one record of an owner and a server,
// a deleted one too: linking the server again brings it back.
func (s *MemoryStore) bisqueSessionIDForOwnerLocked(userID string, orgID string, rootURL string) string {
	for sessionID, record := range s.bisque {
		if record.UserID == userID && record.OrgID == orgID && record.RootURL == rootURL {
			return sessionID
		}
	}
	return ""
}
