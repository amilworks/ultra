package store

import (
	"cmp"
	"slices"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// Whoever reads a shared folder has one grant for each of its files. The grant names the folder's share under this key,
// and it ends with it. What is shared on its own names none.
const sourceGrantKey = "collection_share_grant_id"

func sourceGrantID(grant domain.ResourceShareGrantRecord) string {
	source, _ := grant.Metadata[sourceGrantKey].(string)
	return source
}

// newResourceGrant completes the request to share a file on its own. Whose file it is, the store has to look up.
func newResourceGrant(input domain.CreateResourceShareGrantInput) (domain.ResourceShareGrantRecord, error) {
	userID, orgID, err := shareWith(input.GranteeUserID, input.GranteeOrgID, input.Public)
	if err != nil {
		return domain.ResourceShareGrantRecord{}, err
	}
	createdAt := timeOr(input.CreatedAt, domain.Now())
	metadata := cloneJSONMap(input.Metadata)
	delete(metadata, sourceGrantKey)
	return domain.ResourceShareGrantRecord{
		GrantID:         textOr(input.GrantID, domain.NewID("resource_grant")),
		ResourceID:      strings.TrimSpace(input.ResourceID),
		GranteeUserID:   userID,
		GranteeOrgID:    orgID,
		Role:            textOr(input.Role, "read"),
		Status:          textOr(input.Status, "active"),
		CreatedByUserID: textOr(input.CreatedByUserID, input.OwnerUserID),
		CreatedAt:       createdAt,
		UpdatedAt:       timeOr(input.UpdatedAt, createdAt),
		Metadata:        metadata,
	}, nil
}

// newCollectionGrant completes the request to share a folder. Whose folder it is, the store has to look up.
func newCollectionGrant(input domain.CreateResourceCollectionShareGrantInput) (domain.ResourceCollectionShareGrantRecord, error) {
	userID, orgID, err := shareWith(input.GranteeUserID, input.GranteeOrgID, input.Public)
	if err != nil {
		return domain.ResourceCollectionShareGrantRecord{}, err
	}
	createdAt := timeOr(input.CreatedAt, domain.Now())
	return domain.ResourceCollectionShareGrantRecord{
		GrantID:         textOr(input.GrantID, domain.NewID("collection_grant")),
		CollectionID:    strings.TrimSpace(input.CollectionID),
		GranteeUserID:   userID,
		GranteeOrgID:    orgID,
		Role:            textOr(input.Role, "read"),
		Status:          textOr(input.Status, "active"),
		CreatedByUserID: textOr(input.CreatedByUserID, input.OwnerUserID),
		CreatedAt:       createdAt,
		UpdatedAt:       timeOr(input.UpdatedAt, createdAt),
		Metadata:        mapOrEmpty(input.Metadata),
	}, nil
}

func shareWith(userID string, orgID string, public bool) (string, string, error) {
	userID, orgID = strings.TrimSpace(userID), strings.TrimSpace(orgID)
	if public {
		userID, orgID = domain.PublicResourceGranteeUserID, ""
	}
	if userID == "" && orgID == "" {
		return "", "", ErrNotFound
	}
	return userID, orgID, nil
}

// onePerPerson leaves one grant of a file for each person: the one that is active, else the one that ended last. Of
// several active ones it is the file's own, else the oldest.
func onePerPerson(grants []domain.ResourceShareGrantRecord) []domain.ResourceShareGrantRecord {
	slices.SortFunc(grants, func(a, b domain.ResourceShareGrantRecord) int {
		return cmp.Or(
			strings.Compare(a.GranteeUserID, b.GranteeUserID),
			strings.Compare(a.GranteeOrgID, b.GranteeOrgID),
			strings.Compare(a.Status, b.Status),
			b.RevokedAt.Compare(a.RevokedAt),
			cmp.Compare(min(len(sourceGrantID(a)), 1), min(len(sourceGrantID(b)), 1)),
			a.CreatedAt.Compare(b.CreatedAt),
			strings.Compare(a.GrantID, b.GrantID),
		)
	})
	return slices.CompactFunc(grants, samePerson)
}

func samePerson(a, b domain.ResourceShareGrantRecord) bool {
	return a.GranteeUserID == b.GranteeUserID && a.GranteeOrgID == b.GranteeOrgID
}
