package store

import (
	"context"
	"encoding/json"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func defaultLocalOrganization(now time.Time) domain.Organization {
	return domain.Organization{
		OrgID:     "local-org",
		Name:      "Local Organization",
		Status:    "active",
		CreatedAt: now,
		UpdatedAt: now,
		Metadata:  domain.JSONMap{"source": "dev_default"},
	}
}

func userMatchesQuery(user domain.UserAccount, query string) bool {
	return strings.Contains(strings.ToLower(user.UserID), query) ||
		strings.Contains(strings.ToLower(user.Email), query) ||
		strings.Contains(strings.ToLower(user.DisplayName), query) ||
		strings.Contains(strings.ToLower(user.Role), query) ||
		strings.Contains(strings.ToLower(user.OrgID), query)
}

func (s *MemoryStore) CreateUser(ctx context.Context, input domain.CreateUserInput) (domain.UserAccount, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	now := domain.Now()
	userID := strings.TrimSpace(input.UserID)
	if userID == "" {
		userID = domain.NewID("user")
	}
	if _, exists := s.users[userID]; exists {
		return domain.UserAccount{}, ErrConflict
	}
	email := normalizeEmail(input.Email)
	if email != "" {
		for _, existing := range s.users {
			if normalizeEmail(existing.Email) == email {
				return domain.UserAccount{}, ErrConflict
			}
		}
	}
	role := strings.TrimSpace(input.Role)
	if role == "" {
		role = "researcher"
	}
	status := strings.TrimSpace(input.Status)
	if status == "" {
		status = "active"
	}
	user := domain.UserAccount{
		UserID:      userID,
		Email:       email,
		DisplayName: strings.TrimSpace(input.DisplayName),
		Role:        role,
		Status:      status,
		OrgID:       strings.TrimSpace(input.OrgID),
		CreatedAt:   now,
		UpdatedAt:   now,
		Metadata:    mapOrEmpty(input.Metadata),
	}
	s.users[user.UserID] = user
	return user, nil
}

func orgMatchesQuery(org domain.Organization, query string) bool {
	return strings.Contains(strings.ToLower(org.OrgID), query) ||
		strings.Contains(strings.ToLower(org.Name), query) ||
		strings.Contains(strings.ToLower(org.Status), query)
}

func (s *MemoryStore) CreateOrganization(ctx context.Context, input domain.CreateOrganizationInput) (domain.Organization, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	now := domain.Now()
	orgID := normalizeOrgID(input.OrgID)
	if orgID == "" {
		orgID = domain.NewID("org")
	}
	if _, exists := s.orgs[orgID]; exists {
		return domain.Organization{}, ErrConflict
	}
	status := strings.TrimSpace(input.Status)
	if status == "" {
		status = "active"
	}
	name := strings.TrimSpace(input.Name)
	if name == "" {
		name = orgID
	}
	org := domain.Organization{
		OrgID:     orgID,
		Name:      name,
		Status:    status,
		CreatedAt: now,
		UpdatedAt: now,
		Metadata:  mapOrEmpty(input.Metadata),
	}
	s.orgs[org.OrgID] = org
	return org, nil
}

func (s *MemoryStore) GetOrganization(ctx context.Context, orgID string) (domain.Organization, bool, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	org, ok := s.orgs[normalizeOrgID(orgID)]
	if !ok {
		return domain.Organization{}, false, nil
	}
	return org, true, nil
}

func (s *MemoryStore) ListOrganizations(ctx context.Context, limit int, query string) ([]domain.Organization, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	query = strings.ToLower(strings.TrimSpace(query))
	orgs := make([]domain.Organization, 0, len(s.orgs))
	for _, org := range s.orgs {
		if query != "" && !orgMatchesQuery(org, query) {
			continue
		}
		orgs = append(orgs, org)
	}
	sortNewestFirst(orgs, func(org domain.Organization) (time.Time, string) { return org.CreatedAt, org.OrgID })
	return pageOf(orgs, limit, 0, accountPageSize), nil
}

func (s *MemoryStore) ListUsers(ctx context.Context, limit int, query string) ([]domain.UserAccount, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	query = strings.ToLower(strings.TrimSpace(query))
	users := make([]domain.UserAccount, 0, len(s.users))
	for _, user := range s.users {
		if query != "" && !userMatchesQuery(user, query) {
			continue
		}
		users = append(users, user)
	}
	sortNewestFirst(users, func(user domain.UserAccount) (time.Time, string) { return user.CreatedAt, user.UserID })
	return pageOf(users, limit, 0, accountPageSize), nil
}

func (s *MemoryStore) GetUserByID(ctx context.Context, userID string) (domain.UserAccount, bool, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	userID = strings.TrimSpace(userID)
	if userID == "" {
		return domain.UserAccount{}, false, nil
	}
	user, ok := s.users[userID]
	return user, ok, nil
}

func (s *MemoryStore) GetUserByEmail(ctx context.Context, email string) (domain.UserAccount, bool, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	email = normalizeEmail(email)
	if email == "" {
		return domain.UserAccount{}, false, nil
	}
	for _, user := range s.users {
		if normalizeEmail(user.Email) == email {
			return user, true, nil
		}
	}
	return domain.UserAccount{}, false, nil
}

func (s *MemoryStore) UpdateUserStatus(ctx context.Context, userID string, status string) (domain.UserAccount, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	userID = strings.TrimSpace(userID)
	status = strings.TrimSpace(status)
	if status == "" {
		status = "disabled"
	}
	user, ok := s.users[userID]
	if !ok {
		return domain.UserAccount{}, ErrNotFound
	}
	now := domain.Now()
	if !now.After(user.UpdatedAt) {
		now = user.UpdatedAt.Add(time.Nanosecond)
	}
	user.Status = status
	user.UpdatedAt = now
	s.users[user.UserID] = user
	return user, nil
}

func (s *MemoryStore) UpdateUserProfile(ctx context.Context, input domain.UpdateUserProfileInput) (domain.UserAccount, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	userID := strings.TrimSpace(input.UserID)
	user, ok := s.users[userID]
	if !ok {
		return domain.UserAccount{}, ErrNotFound
	}
	now := domain.Now()
	if !now.After(user.UpdatedAt) {
		now = user.UpdatedAt.Add(time.Nanosecond)
	}
	metadata := domain.JSONMap{}
	for key, value := range user.Metadata {
		metadata[key] = value
	}
	metadata["profile"] = profileToJSONMap(input.Profile)
	user.Metadata = metadata
	if displayName := strings.TrimSpace(input.Profile.DisplayName); displayName != "" {
		user.DisplayName = displayName
	}
	user.UpdatedAt = now
	s.users[user.UserID] = user
	return user, nil
}

func profileToJSONMap(profile domain.UserProfile) domain.JSONMap {
	data, err := json.Marshal(profile)
	if err != nil {
		return domain.JSONMap{}
	}
	out := domain.JSONMap{}
	if err := json.Unmarshal(data, &out); err != nil {
		return domain.JSONMap{}
	}
	return out
}
