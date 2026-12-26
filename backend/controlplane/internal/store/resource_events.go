package store

import (
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// viaFolder says that files are shared, or no longer shared, because of the folder they are in.
type viaFolder struct {
	folder domain.ResourceCollectionRecord
	source string // what happened to the folder
}

// shareEvents tell the history of the files that somebody can, or can no longer, read them: one event for each grant.
func shareEvents(eventType, actorUserID, actorOrgID string, at time.Time, via *viaFolder, grants ...domain.ResourceShareGrantRecord) []domain.AppendResourceEventInput {
	events := make([]domain.AppendResourceEventInput, 0, len(grants))
	for _, grant := range grants {
		data := domain.JSONMap{
			"grant_id":        grant.GrantID,
			"grantee_user_id": grant.GranteeUserID,
			"grantee_org_id":  grant.GranteeOrgID,
			"public":          grant.GranteeUserID == domain.PublicResourceGranteeUserID,
			"role":            grant.Role,
		}
		if via != nil {
			data["collection_share_grant_id"] = grant.Metadata["collection_share_grant_id"]
			data["collection_id"] = via.folder.CollectionID
			data["collection_name"] = via.folder.Name
			data["collection_type"] = via.folder.CollectionType
			data["source"] = via.source
		}
		events = append(events, domain.AppendResourceEventInput{
			EventID: domain.NewID("resource_event"), ResourceID: grant.ResourceID,
			ActorUserID: actorUserID, ActorOrgID: actorOrgID, EventType: eventType, TS: at, Metadata: data,
		})
	}
	return events
}
