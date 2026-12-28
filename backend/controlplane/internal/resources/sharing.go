package resources

import (
	"context"
	"fmt"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// Grant lets one person, an organization or, when it is public, everybody who is signed in read files.
type Grant struct {
	UserID, OrgID string
	Public        bool
	Role          string // only "read", which is also what no role means
	Metadata      domain.JSONMap
}

func (grant Grant) checked() (Grant, error) {
	if grant.Role = strings.TrimSpace(grant.Role); grant.Role == "" {
		grant.Role = "read"
	} else if grant.Role != "read" {
		return Grant{}, InvalidError(fmt.Sprintf("unsupported resource share role %q", grant.Role))
	}
	grant.UserID, grant.OrgID = strings.TrimSpace(grant.UserID), strings.TrimSpace(grant.OrgID)
	if grant.UserID == "" && grant.OrgID == "" && !grant.Public {
		return Grant{}, InvalidError("grantee_user_id or grantee_org_id is required")
	}
	return grant, nil
}

// Share lets others read a person's files. All of them are the person's and not deleted, or none is shared.
func (s *Service) Share(ctx context.Context, owner Owner, resourceIDs []string, grant Grant) ([]domain.ResourceShareGrantRecord, error) {
	grant, err := grant.checked()
	if err != nil {
		return nil, err
	}
	files, err := s.own(ctx, owner, resourceIDs)
	if err != nil {
		return nil, err
	}
	for _, file := range files {
		if file.Status != domain.ResourceStatusActive {
			return nil, store.ErrNotFound
		}
	}
	grants := make([]domain.ResourceShareGrantRecord, 0, len(files))
	for _, file := range files {
		record, err := s.store.CreateResourceShareGrant(ctx, domain.CreateResourceShareGrantInput{
			ResourceID:  file.ResourceID,
			OwnerUserID: owner.UserID, OwnerOrgID: owner.OrgID, OwnerRole: owner.Role, CreatedByUserID: owner.UserID,
			GranteeUserID: grant.UserID, GranteeOrgID: grant.OrgID, Public: grant.Public,
			Role: grant.Role, Metadata: grant.Metadata,
		})
		if err != nil {
			return nil, err
		}
		grants = append(grants, record)
	}
	return grants, nil
}

// ShareFolder lets others read a folder: the files that are in it, and those that come later.
func (s *Service) ShareFolder(ctx context.Context, owner Owner, folderID string, grant Grant) (domain.ResourceCollectionRecord, []domain.ResourceShareGrantRecord, error) {
	grant, err := grant.checked()
	if err != nil {
		return domain.ResourceCollectionRecord{}, nil, err
	}
	folder, err := s.store.GetResourceCollectionForUser(ctx, folderID, owner.UserID, owner.OrgID)
	if err != nil {
		return domain.ResourceCollectionRecord{}, nil, err
	}
	shared, err := s.store.CreateResourceCollectionShareGrant(ctx, domain.CreateResourceCollectionShareGrantInput{
		CollectionID: folder.CollectionID,
		OwnerUserID:  owner.UserID, OwnerOrgID: owner.OrgID, OwnerRole: owner.Role, CreatedByUserID: owner.UserID,
		GranteeUserID: grant.UserID, GranteeOrgID: grant.OrgID, Public: grant.Public,
		Role: grant.Role, Metadata: grant.Metadata,
	})
	return folder, shared.ResourceGrants, err
}

// Revoke takes one grant for a file back.
func (s *Service) Revoke(ctx context.Context, owner Owner, resourceID, grantID string) (domain.ResourceShareGrantRecord, error) {
	return s.store.RevokeResourceShareGrant(ctx, domain.RevokeResourceShareGrantInput{
		ResourceID: resourceID, GrantID: grantID, OwnerUserID: owner.UserID, OwnerOrgID: owner.OrgID, RevokedAt: domain.Now(),
	})
}

// RevokeFolder takes one grant for a folder back, and what the files in it got from it.
func (s *Service) RevokeFolder(ctx context.Context, owner Owner, folderID, grantID string) (domain.ResourceCollectionShareGrantRecord, error) {
	return s.store.RevokeResourceCollectionShareGrant(ctx, folderID, grantID, owner.UserID, owner.OrgID, domain.Now())
}
