package resources

import (
	"context"
	"encoding/json"
	"strconv"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// CheckRoom refuses new files that would pass a limit of their owner, organization or project. It answers early, before
// anything is stored; the check that counts is part of Adopt.
func (s *Service) CheckRoom(ctx context.Context, owner Owner, request domain.ResourceRequest) error {
	limits, err := s.limits(ctx, owner.normalized(), request.ProjectID)
	if err != nil {
		return err
	}
	return s.store.CheckResourceLimits(ctx, limits, request)
}

// limits are what an administrator wrote into the metadata of the person's account and of their organization.
func (s *Service) limits(ctx context.Context, owner Owner, projectID string) ([]domain.ResourceLimit, error) {
	var limits []domain.ResourceLimit
	add := func(scopeType, scopeID string, metadata domain.JSONMap) {
		limit := domain.ResourceLimit{
			ScopeType:    scopeType,
			ScopeID:      scopeID,
			MaxResources: int(metadataNumber(metadata, "resource_quota_count", "resource_max_count", "max_resources")),
			MaxBytes:     metadataNumber(metadata, "resource_quota_bytes", "resource_max_bytes", "max_resource_bytes"),
		}
		if limit.MaxResources > 0 || limit.MaxBytes > 0 {
			limits = append(limits, limit)
		}
	}
	account, found, err := s.store.GetUserByID(ctx, owner.UserID)
	if err != nil {
		return nil, err
	}
	if found {
		add("user", owner.UserID, account.Metadata)
		add("project", projectID, projectMetadata(account.Metadata, projectID))
	}
	organization, found, err := s.store.GetOrganization(ctx, owner.OrgID)
	if err != nil {
		return nil, err
	}
	if found {
		add("org", owner.OrgID, organization.Metadata)
		add("project", projectID, projectMetadata(organization.Metadata, projectID))
	}
	return limits, nil
}

// projectMetadata is the part of an account's or organization's metadata that is about one project.
func projectMetadata(metadata domain.JSONMap, projectID string) domain.JSONMap {
	if projectID == "" {
		return nil
	}
	for _, key := range []string{"resource_project_quotas", "project_resource_quotas"} {
		if project := jsonObject(jsonObject(metadata[key])[projectID]); project != nil {
			return project
		}
	}
	return nil
}

func jsonObject(value any) domain.JSONMap {
	switch typed := value.(type) {
	case map[string]any:
		return typed
	case domain.JSONMap:
		return typed
	default:
		return nil
	}
}

// metadataNumber returns the first of the keys that holds a number.
func metadataNumber(metadata domain.JSONMap, keys ...string) int64 {
	for _, key := range keys {
		switch value := metadata[key].(type) {
		case int:
			return int64(value)
		case int64:
			return value
		case float64:
			return int64(value)
		case json.Number:
			number, _ := value.Int64()
			return number
		case string:
			if number, err := strconv.ParseInt(strings.TrimSpace(value), 10, 64); err == nil {
				return number
			}
		}
	}
	return 0
}
