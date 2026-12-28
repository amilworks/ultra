package store

import (
	"maps"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// folderEvents tell the history of files what happened to the folder they are in. The change says what, by whom and when.
func folderEvents(change domain.AppendResourceEventInput, folder domain.ResourceCollectionRecord, resourceIDs []string) []domain.AppendResourceEventInput {
	data := domain.JSONMap{"collection_id": folder.CollectionID, "collection_name": folder.Name, "collection_type": folder.CollectionType}
	maps.Copy(data, change.Metadata)
	change.Metadata = data
	events := make([]domain.AppendResourceEventInput, len(resourceIDs))
	for index, resourceID := range resourceIDs {
		events[index] = change
		events[index].EventID, events[index].ResourceID = domain.NewID("resource_event"), resourceID
	}
	return events
}

func filesOf(members []domain.ResourceCollectionMembershipRecord) []string {
	resourceIDs := make([]string, len(members))
	for index, member := range members {
		resourceIDs[index] = member.ResourceID
	}
	return resourceIDs
}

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

// lifecycleEvent is the entry in the history of a file for its deletion or its return.
func lifecycleEvent(input domain.ResourceLifecycleMutationInput, eventType string, ts time.Time) domain.AppendResourceEventInput {
	return domain.AppendResourceEventInput{
		EventID: input.EventID, ResourceID: input.ResourceID, ActorUserID: input.ActorUserID, ActorOrgID: input.ActorOrgID,
		EventType: eventType, TS: ts, Metadata: input.Metadata,
	}
}
