package store

import (
	"fmt"
	"maps"
	"slices"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func fileID(file domain.ResourceRecord) string { return file.ResourceID }

func grantID(grant domain.ResourceShareGrantRecord) string { return grant.GrantID }

// library returns the ids of the files that somebody finds in the library, in
// the order of the list.
func (c contract) library(reader someone, input domain.ResourceListInput) []string {
	c.Helper()
	input.UserID, input.OrgID = reader.userID, reader.orgID
	page, err := c.store.ListResourcesForUser(c.Context(), input)
	c.must(err)
	return idsOf(page.Resources, fileID)
}

// claim takes the file for removal and gives back every other file that was due.
func (c contract) claim(file domain.ResourceRecord, lease time.Duration) (domain.ResourceRecord, bool) {
	c.Helper()
	claimed, err := c.store.ClaimResourcesPastRetention(c.Context(), lease, 10_000)
	c.must(err)
	var own domain.ResourceRecord
	for _, candidate := range claimed {
		if candidate.ResourceID == file.ResourceID {
			own = candidate
			continue
		}
		_, err := c.store.ReleaseResourceRetentionClaim(c.Context(), candidate.ResourceID, candidate.UpdatedAt)
		c.must(err)
	}
	return own, own.ResourceID != ""
}

// pastRetention is longer than a deleted file can be restored.
const pastRetention = defaultResourceRetention + 24*time.Hour

var fileContract = []contractCase{
	{"a deleted file leaves the library until it is restored", func(c contract) {
		alice, bob := newSomeone(), newSomeone()
		file := c.newFile(alice, domain.UpsertResourceInput{
			OriginalName: "cells.ome.tiff", SizeBytes: 128, SHA256: "abc123", ResourceKind: "image", ProjectID: "project-ct",
			StorageURI: "file:///uploads/cells.ome.tiff", StoragePath: "cells.ome.tiff",
		})
		c.newFile(bob, domain.UpsertResourceInput{OriginalName: "other.csv", ResourceKind: "table"})
		if file.Status != domain.ResourceStatusActive || file.SourceType != "upload" || file.ProjectID != "project-ct" {
			c.Fatalf("file = %+v", file)
		}
		c.lists(c.library(alice, domain.ResourceListInput{}), file.ResourceID)
		_, err := c.store.GetResourceForUser(c.Context(), file.ResourceID, bob.userID, bob.orgID)
		c.refuses(err, ErrNotFound)

		before, err := c.store.ResourceStorageStats(c.Context())
		c.must(err)
		now := time.Now().UTC().Truncate(time.Microsecond)
		deleted := c.deleteFile(file, now)
		if deleted.Status != domain.ResourceStatusDeleted || !deleted.DeletedAt.Equal(now) || !deleted.RetentionExpiresAt.Equal(now.Add(defaultResourceRetention)) {
			c.Fatalf("deleted file = %+v", deleted)
		}
		c.lists(c.library(alice, domain.ResourceListInput{}))
		c.lists(c.library(alice, domain.ResourceListInput{Status: domain.ResourceStatusDeleted}), file.ResourceID)
		after, err := c.store.ResourceStorageStats(c.Context())
		c.must(err)
		if after.TotalResources != before.TotalResources-1 || after.TotalBytes != before.TotalBytes-file.SizeBytes {
			c.Fatalf("storage in use = %+v, before %+v", after, before)
		}
		_, err = c.store.GetResourceForUser(c.Context(), file.ResourceID, alice.userID, alice.orgID)
		c.refuses(err, ErrNotFound)

		restored, err := c.store.RestoreResourceForUserWithEvent(c.Context(), lifecycleChange(file, now))
		c.must(err)
		if restored.Resource.Status != domain.ResourceStatusActive || !restored.Resource.DeletedAt.IsZero() || !restored.Resource.RetentionExpiresAt.IsZero() {
			c.Fatalf("restored file = %+v", restored.Resource)
		}
		c.lists(c.library(alice, domain.ResourceListInput{}), file.ResourceID)
	}},

	{"storing a file again changes neither its owner nor a deletion", func(c contract) {
		alice, bob := newSomeone(), newSomeone()
		file := c.newFile(alice, domain.UpsertResourceInput{OriginalName: "before.tif"})
		store := func(id string, owner someone, name string) error {
			_, err := c.store.UpsertResource(c.Context(), domain.UpsertResourceInput{
				ResourceID: id, OwnerUserID: owner.userID, OwnerOrgID: owner.orgID, OriginalName: name, Status: domain.ResourceStatusActive,
			})
			return err
		}
		c.refuses(store(file.ResourceID, bob, "stolen.tif"), ErrConflict)
		c.must(store(file.ResourceID, alice, "after.tif"))
		c.deleteFile(file, time.Now())
		c.refuses(store(file.ResourceID, alice, "resurrected.tif"), ErrConflict)
		restored, err := c.store.RestoreResourceForUserWithEvent(c.Context(), lifecycleChange(file, time.Now()))
		c.must(err)
		if restored.Resource.OriginalName != "after.tif" {
			c.Fatalf("restored file = %+v", restored.Resource)
		}
		c.refuses(store(".", alice, "dot.tif"), ErrConflict)
		c.refuses(store(" "+file.ResourceID, alice, "alias.tif"), ErrConflict)
	}},

	{"one collector removes a file whose time is over", func(c contract) {
		owner, reader := newSomeone(), newSomeone()
		file := c.newFile(owner, domain.UpsertResourceInput{})
		other := c.newFile(owner, domain.UpsertResourceInput{})
		c.shareFile(file, reader)
		folder := c.newFolder(owner, domain.CreateResourceCollectionInput{})
		c.addFiles(folder, file.ResourceID, other.ResourceID)
		c.deleteFile(file, time.Now().Add(-pastRetention))
		_, err := c.store.RestoreResourceForUserWithEvent(c.Context(), lifecycleChange(file, time.Now()))
		c.refuses(err, ErrNotFound)

		claimed := make(chan bool, 2)
		claims := make(chan domain.ResourceRecord, 2)
		for range cap(claimed) {
			go func() {
				claim, ok := c.claim(file, time.Minute)
				claims <- claim
				claimed <- ok
			}()
		}
		if first, second := <-claimed, <-claimed; first == second {
			c.Fatalf("two collectors claimed the file: %v, %v", first, second)
		}
		claim := <-claims
		if claim.ResourceID == "" {
			claim = <-claims
		}
		if claim.Status != domain.ResourceStatusPurging || claim.OwnerUserID != owner.userID || claim.OriginalName != file.OriginalName {
			c.Fatalf("claimed file = %+v", claim)
		}

		renewedAt, renewed, err := c.store.RenewResourceRetentionClaim(c.Context(), file.ResourceID, claim.UpdatedAt)
		c.must(err)
		if !renewed || !renewedAt.After(claim.UpdatedAt) {
			c.Fatalf("renewed = %v at %s, claimed at %s", renewed, renewedAt, claim.UpdatedAt)
		}
		for what, late := range map[string]func(time.Time) (bool, error){
			"renews": func(at time.Time) (bool, error) {
				_, ok, err := c.store.RenewResourceRetentionClaim(c.Context(), file.ResourceID, at)
				return ok, err
			},
			"releases": func(at time.Time) (bool, error) {
				return c.store.ReleaseResourceRetentionClaim(c.Context(), file.ResourceID, at)
			},
			"blocks": func(at time.Time) (bool, error) {
				return c.store.BlockResourceRetentionClaim(c.Context(), file.ResourceID, at)
			},
			"purges": func(at time.Time) (bool, error) {
				return c.store.PurgeClaimedResource(c.Context(), file.ResourceID, at)
			},
		} {
			if ok, err := late(claim.UpdatedAt); err != nil || ok {
				c.Fatalf("an old claim %s the file: %v, %v", what, ok, err)
			}
		}
		_, err = c.store.SoftDeleteResourceForUserWithEvent(c.Context(), lifecycleChange(file, time.Now()))
		c.refuses(err, ErrNotFound)

		// Storing the file again fails before, during and after its removal.
		storeAgain := func() error {
			_, err := c.store.UpsertResource(c.Context(), domain.UpsertResourceInput{
				ResourceID: file.ResourceID, OwnerUserID: owner.userID, OwnerOrgID: owner.orgID, Status: domain.ResourceStatusActive,
			})
			return err
		}
		c.refuses(storeAgain(), ErrConflict)
		stored := make(chan error, 1)
		go func() { stored <- storeAgain() }()
		if purged, err := c.store.PurgeClaimedResource(c.Context(), file.ResourceID, renewedAt); err != nil || !purged {
			c.Fatalf("purged = %v, %v", purged, err)
		}
		c.refuses(<-stored, ErrConflict)
		c.refuses(storeAgain(), ErrConflict)
		_, err = c.store.GetResourceForUser(c.Context(), file.ResourceID, reader.userID, reader.orgID)
		c.refuses(err, ErrNotFound)
		left, err := c.store.GetResourceCollectionForUser(c.Context(), folder.CollectionID, owner.userID, owner.orgID)
		c.must(err)
		if left.ResourceCount != 1 {
			c.Fatalf("folder = %+v", left)
		}
	}},

	{"a released claim can be taken again and never revives the file", func(c contract) {
		owner := newSomeone()
		file := c.newFile(owner, domain.UpsertResourceInput{SizeBytes: 321})
		c.deleteFile(file, time.Now().Add(-pastRetention))
		first, ok := c.claim(file, time.Minute)
		if !ok {
			c.Fatal("the file was not claimed")
		}
		if _, ok := c.claim(file, time.Minute); ok {
			c.Fatal("a file was claimed twice")
		}
		// The claim of a collector that went away expires.
		time.Sleep(2 * time.Millisecond)
		second, ok := c.claim(file, time.Millisecond)
		if !ok || !second.UpdatedAt.After(first.UpdatedAt) {
			c.Fatalf("second claim = %+v, %v", second, ok)
		}
		if released, err := c.store.ReleaseResourceRetentionClaim(c.Context(), file.ResourceID, second.UpdatedAt); err != nil || !released {
			c.Fatalf("released = %v, %v", released, err)
		}
		if status, found, err := c.store.GetResourceLifecycleStatus(c.Context(), file.ResourceID); err != nil || !found || status != domain.ResourceStatusPurging {
			c.Fatalf("status = %q, %v, %v", status, found, err)
		}
		third, ok := c.claim(file, time.Minute)
		if !ok {
			c.Fatal("the released file was not claimed")
		}
		if blocked, err := c.store.BlockResourceRetentionClaim(c.Context(), file.ResourceID, third.UpdatedAt); err != nil || !blocked {
			c.Fatalf("blocked = %v, %v", blocked, err)
		}
		if _, ok := c.claim(file, time.Nanosecond); ok {
			c.Fatal("a blocked file was claimed")
		}
		_, err := c.store.UpsertResource(c.Context(), domain.UpsertResourceInput{
			ResourceID: file.ResourceID, OwnerUserID: owner.userID, OwnerOrgID: owner.orgID, Status: domain.ResourceStatusActive,
		})
		c.refuses(err, ErrConflict)
		backlog, err := c.store.RetentionBacklog(c.Context(), time.Now())
		c.must(err)
		if backlog.BlockedCount < 1 || backlog.BlockedBytes < file.SizeBytes {
			c.Fatalf("backlog = %+v", backlog)
		}
	}},

	{"files of the same moment are listed by id", func(c contract) {
		owner := newSomeone()
		at := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
		ids := make([]string, 0, resourcePageSize+1)
		for range cap(ids) {
			ids = append(ids, c.newFile(owner, domain.UpsertResourceInput{SHA256: "abc123", SizeBytes: 5, CreatedAt: at}).ResourceID)
		}
		c.newFile(owner, domain.UpsertResourceInput{SHA256: "abc123", SizeBytes: 5, CreatedAt: at.Add(-time.Hour)})
		slices.Sort(ids)
		page, err := c.store.ListResourcesForUser(c.Context(), domain.ResourceListInput{UserID: owner.userID, OrgID: owner.orgID, Offset: -1})
		c.must(err)
		c.lists(idsOf(page.Resources, fileID), ids[:resourcePageSize]...)
		if page.TotalCount != len(ids)+1 || page.Limit != resourcePageSize || page.Offset != 0 {
			c.Fatalf("page = %d files, limit %d, offset %d", page.TotalCount, page.Limit, page.Offset)
		}
		c.lists(c.library(owner, domain.ResourceListInput{Limit: 2, Offset: 1}), ids[1:3]...)

		// Of several files with the same bytes, the newest one stands for them.
		again := newFile(owner.userID, "")
		again.Resource.OwnerOrgID, again.Resource.SHA256, again.Resource.SizeBytes = owner.orgID, "abc123", 5
		again.DuplicateEvent = &domain.AppendResourceEventInput{EventType: "resource.upload_deduplicated"}
		same, err := c.store.AdoptResource(c.Context(), again)
		c.must(err)
		if !same.Existing || same.Resource.ResourceID != ids[0] {
			c.Fatalf("file with the same bytes = %+v, want %s", same, ids[0])
		}
	}},

	{"a file without an organization belongs to its owner in every organization", func(c contract) {
		owner, stranger := newSomeone(), newSomeone()
		file := c.newFile(someone{userID: owner.userID}, domain.UpsertResourceInput{})
		inOrg := c.newFile(owner, domain.UpsertResourceInput{})
		for _, orgID := range []string{owner.orgID, ""} {
			updated, err := c.store.UpdateResourceForUser(c.Context(), domain.UpdateResourceInput{
				ResourceID: file.ResourceID, UserID: owner.userID, OrgID: orgID, OriginalName: "renamed.tif", Patch: domain.JSONMap{"label": "NPH"},
			})
			c.must(err)
			if updated.OriginalName != "renamed.tif" || updated.Metadata["label"] != "NPH" {
				c.Fatalf("file = %+v", updated)
			}
		}
		_, err := c.store.UpdateResourceForUser(c.Context(), domain.UpdateResourceInput{
			ResourceID: inOrg.ResourceID, UserID: owner.userID, OrgID: stranger.orgID, OriginalName: "renamed.tif",
		})
		c.refuses(err, ErrNotFound)
	}},

	{"tagging files adds to the tags they have", func(c contract) {
		owner, stranger := newSomeone(), newSomeone()
		raw := c.newFile(owner, domain.UpsertResourceInput{Tags: []string{"raw"}})
		withoutOrg := c.newFile(someone{userID: owner.userID}, domain.UpsertResourceInput{})
		tag := func(tags []string, files ...string) (domain.BulkTagResourcesResult, error) {
			return c.store.BulkTagResourcesForUser(c.Context(), domain.BulkTagResourcesInput{
				OwnerUserID: owner.userID, OwnerOrgID: owner.orgID, ResourceIDs: files, Tags: tags,
			})
		}
		result, err := tag([]string{"NPH", "MRI", "nph"}, raw.ResourceID, withoutOrg.ResourceID)
		c.must(err)
		if result.UpdatedCount != 2 || len(result.Resources) != 2 || len(result.Events) != 2 {
			c.Fatalf("tagged = %+v", result)
		}
		for index, want := range []string{"[raw NPH MRI]", "[NPH MRI]"} {
			file, event := result.Resources[index], result.Events[index]
			if fmt.Sprint(file.Tags) != want || event.ResourceID != file.ResourceID || event.EventType != "resource.tagged" ||
				event.ActorUserID != owner.userID || fmt.Sprint(event.Metadata["tags_added"]) != "[NPH MRI]" {
				c.Fatalf("tagged %+v with %+v, want %s", file, event, want)
			}
		}
		foreign := c.newFile(stranger, domain.UpsertResourceInput{})
		_, err = tag([]string{"late"}, raw.ResourceID, foreign.ResourceID)
		c.refuses(err, ErrNotFound)
		c.lists(c.library(owner, domain.ResourceListInput{Tags: []string{"late"}}))
		c.lists(c.library(owner, domain.ResourceListInput{Tags: []string{"nph", "raw"}}), raw.ResourceID)
	}},

	{"a shared file can be read until the share is revoked", func(c contract) {
		alice, bob := newSomeone(), newSomeone()
		file := c.newFile(alice, domain.UpsertResourceInput{OriginalName: "study.nii.gz"})
		reads := func(reader someone) error {
			found, err := c.store.GetResourceForUser(c.Context(), file.ResourceID, reader.userID, reader.orgID)
			// Only a list says how its files are shared.
			if err == nil && (found.OwnerUserID != alice.userID || found.ShareSummary != domain.ResourceShareSummary{}) {
				c.Fatalf("shared file = %+v", found)
			}
			return err
		}
		c.lists(c.library(bob, domain.ResourceListInput{}))
		c.refuses(reads(bob), ErrNotFound)

		grant := c.shareFile(file, bob)
		if grant.Status != "active" || grant.Role != "read" || grant.ResourceID != file.ResourceID || grant.GranteeUserID != bob.userID {
			c.Fatalf("grant = %+v", grant)
		}
		if again := c.shareFile(file, bob); again.GrantID != grant.GrantID {
			c.Fatalf("shared again as %+v, first %+v", again, grant)
		}
		c.lists(c.library(bob, domain.ResourceListInput{}), file.ResourceID)
		c.must(reads(bob))
		c.refuses(reads(someone{userID: bob.userID, orgID: domain.NewID("org")}), ErrNotFound)

		revokedAt := time.Date(2026, 6, 8, 17, 0, 0, 0, time.UTC)
		revoke := domain.RevokeResourceShareGrantInput{
			ResourceID: file.ResourceID, GrantID: grant.GrantID, OwnerUserID: alice.userID, OwnerOrgID: alice.orgID, RevokedAt: revokedAt,
		}
		revoked, err := c.store.RevokeResourceShareGrant(c.Context(), revoke)
		c.must(err)
		if revoked.Status != "revoked" || !revoked.RevokedAt.Equal(revokedAt) {
			c.Fatalf("revoked grant = %+v", revoked)
		}
		_, err = c.store.RevokeResourceShareGrant(c.Context(), revoke)
		c.refuses(err, ErrNotFound)
		c.lists(c.library(bob, domain.ResourceListInput{}))
		c.refuses(reads(bob), ErrNotFound)

		grants := func(status string) []string {
			listed, err := c.store.ListResourceShareGrantsForResource(c.Context(), domain.ListResourceShareGrantsInput{
				ResourceID: file.ResourceID, OwnerUserID: alice.userID, OwnerOrgID: alice.orgID, Status: status,
			})
			c.must(err)
			return idsOf(listed, grantID)
		}
		c.lists(grants(""), grant.GrantID)
		c.lists(grants("active"))
	}},

	{"a share is for a person, an organization or everybody", func(c contract) {
		owner, member, stranger := newSomeone(), newSomeone(), newSomeone()
		people := []struct {
			name string
			someone
		}{
			{"member", member},
			{"colleague", someone{userID: domain.NewID("user"), orgID: member.orgID}},
			{"member elsewhere", someone{userID: member.userID, orgID: stranger.orgID}},
			{"member alone", someone{userID: member.userID}},
			{"owner elsewhere", someone{userID: owner.userID, orgID: stranger.orgID}},
			{"stranger", stranger},
		}
		file, inFolder := c.newFile(owner, domain.UpsertResourceInput{}), c.newFile(owner, domain.UpsertResourceInput{})
		folder := c.addFiles(c.newFolder(owner, domain.CreateResourceCollectionInput{}), inFolder.ResourceID).Collection
		read := func(file domain.ResourceRecord) []string {
			var readers []string
			for _, person := range people {
				_, err := c.store.GetResourceForUser(c.Context(), file.ResourceID, person.userID, person.orgID)
				if err != nil {
					c.refuses(err, ErrNotFound)
				} else {
					readers = append(readers, person.name)
				}
				if listed := c.library(person.someone, domain.ResourceListInput{}); slices.Contains(listed, file.ResourceID) != (err == nil) {
					c.Fatalf("library of the %s = %v, opening %s: %v", person.name, listed, file.ResourceID, err)
				}
			}
			return readers
		}
		open := func() []string {
			var readers []string
			for _, person := range people {
				_, err := c.store.ListResourcesForCollectionForUser(c.Context(), domain.ResourceCollectionResourceListInput{
					CollectionID: folder.CollectionID, UserID: person.userID, OrgID: person.orgID,
				})
				if err != nil {
					c.refuses(err, ErrNotFound)
				} else {
					readers = append(readers, person.name)
				}
				if listed := c.folders(person.someone, domain.ResourceCollectionListInput{}); slices.Contains(listed, folder.CollectionID) != (err == nil) {
					c.Fatalf("folders of the %s = %v, opening %s: %v", person.name, listed, folder.CollectionID, err)
				}
			}
			return readers
		}
		for _, share := range []struct {
			userID, orgID string
			public        bool
			readers       []string
		}{
			{userID: member.userID, readers: []string{"member", "member elsewhere", "member alone"}},
			{userID: member.userID, orgID: member.orgID, readers: []string{"member"}},
			{orgID: member.orgID, readers: []string{"member", "colleague"}},
			{public: true, orgID: member.orgID, readers: []string{"member", "colleague", "member elsewhere", "member alone", "owner elsewhere", "stranger"}},
		} {
			grant, err := c.store.CreateResourceShareGrant(c.Context(), domain.CreateResourceShareGrantInput{
				ResourceID: file.ResourceID, OwnerUserID: owner.userID, OwnerOrgID: owner.orgID,
				GranteeUserID: share.userID, GranteeOrgID: share.orgID, Public: share.public,
			})
			c.must(err)
			if share.public && (grant.GranteeUserID != domain.PublicResourceGranteeUserID || grant.GranteeOrgID != "") {
				c.Fatalf("public grant = %+v", grant)
			}
			c.lists(read(file), share.readers...)
			c.lists(read(inFolder))
			_, err = c.store.RevokeResourceShareGrant(c.Context(), domain.RevokeResourceShareGrantInput{
				ResourceID: file.ResourceID, GrantID: grant.GrantID, OwnerUserID: owner.userID, OwnerOrgID: owner.orgID,
			})
			c.must(err)
			c.lists(read(file))

			shared, err := c.store.CreateResourceCollectionShareGrant(c.Context(), domain.CreateResourceCollectionShareGrantInput{
				CollectionID: folder.CollectionID, OwnerUserID: owner.userID, OwnerOrgID: owner.orgID,
				GranteeUserID: share.userID, GranteeOrgID: share.orgID, Public: share.public,
			})
			c.must(err)
			c.lists(open(), share.readers...)
			c.lists(read(inFolder), share.readers...)
			c.lists(read(file))
			_, err = c.store.RevokeResourceCollectionShareGrant(c.Context(), folder.CollectionID, shared.Grant.GrantID, owner.userID, owner.orgID, time.Now())
			c.must(err)
			c.lists(open())
			c.lists(read(inFolder))
		}
	}},

	{"shares of the same moment are listed by id", func(c contract) {
		owner := newSomeone()
		file := c.newFile(owner, domain.UpsertResourceInput{})
		at := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
		ids := make([]string, 0, resourcePageSize+1)
		for range cap(ids) {
			grant, err := c.store.CreateResourceShareGrant(c.Context(), domain.CreateResourceShareGrantInput{
				ResourceID: file.ResourceID, OwnerUserID: owner.userID, OwnerOrgID: owner.orgID, GranteeUserID: domain.NewID("user"), CreatedAt: at,
			})
			c.must(err)
			ids = append(ids, grant.GrantID)
		}
		listed, err := c.store.ListResourceShareGrantsForResource(c.Context(), domain.ListResourceShareGrantsInput{
			ResourceID: file.ResourceID, OwnerUserID: owner.userID, OwnerOrgID: owner.orgID,
		})
		c.must(err)
		slices.Sort(ids)
		c.lists(idsOf(listed, grantID), ids[:resourcePageSize]...)
	}},

	{"files that are gone or going are paged by id", func(c contract) {
		owner := newSomeone()
		prefix := domain.NewID("zzzz_file")
		// The order of the bytes, whatever the language of the database.
		ids := []string{prefix + "-dash", prefix + ".dot", prefix + ":colon", prefix + "A", prefix + "a"}
		for index, id := range ids {
			_, err := c.store.UpsertResource(c.Context(), domain.UpsertResourceInput{
				ResourceID: id, OwnerUserID: owner.userID, OwnerOrgID: owner.orgID,
				Status: []string{domain.ResourceStatusDeleted, domain.ResourceStatusPurging, domain.ResourceStatusRetentionBlocked}[index%3],
			})
			c.must(err)
		}
		c.newFile(owner, domain.UpsertResourceInput{ResourceID: prefix + "z"})
		var paged []string
		for after := prefix; ; after = paged[len(paged)-1] {
			page, err := c.store.ListResourceLifecycleFenceCandidates(c.Context(), after, 1)
			c.must(err)
			if len(page) == 0 {
				break
			}
			paged = append(paged, page[0].ResourceID)
		}
		c.lists(only(paged, ids), ids...)
		if status, found, err := c.store.GetResourceLifecycleStatus(c.Context(), prefix+"missing"); err != nil || found || status != "" {
			c.Fatalf("status of an unknown file = %q, %v, %v", status, found, err)
		}
	}},
}

func collectionID(folder domain.ResourceCollectionRecord) string { return folder.CollectionID }

// folderChange is something that the files of a folder remember.
type folderChange struct {
	event string
	do    func(at time.Time) error
}

// folderChanges are all changes of a folder and of a file in it, in an order that works.
func (c contract) folderChanges(folder domain.ResourceCollectionRecord, file domain.ResourceRecord) []folderChange {
	id, userID, orgID, files := folder.CollectionID, folder.OwnerUserID, folder.OwnerOrgID, []string{file.ResourceID}
	return []folderChange{
		{"resource.collection_added", func(at time.Time) error {
			_, err := c.store.AddResourcesToCollection(c.Context(), domain.AddResourcesToCollectionInput{
				CollectionID: id, OwnerUserID: userID, OwnerOrgID: orgID, ResourceIDs: files, AddedAt: at,
			})
			return err
		}},
		{"resource.collection_renamed", func(at time.Time) error {
			_, err := c.store.RenameResourceCollectionForUser(c.Context(), domain.RenameResourceCollectionInput{
				CollectionID: id, UserID: userID, OrgID: orgID, Name: "Atlas", UpdatedAt: at,
			})
			return err
		}},
		{"resource.collection_deleted", func(at time.Time) error {
			_, err := c.store.SoftDeleteResourceCollectionForUser(c.Context(), id, userID, orgID, at)
			return err
		}},
		{"resource.collection_restored", func(at time.Time) error {
			_, err := c.store.RestoreResourceCollectionForUser(c.Context(), id, userID, orgID, at)
			return err
		}},
		{"resource.collection_removed", func(at time.Time) error {
			_, err := c.store.RemoveResourcesFromCollection(c.Context(), domain.RemoveResourcesFromCollectionInput{
				CollectionID: id, OwnerUserID: userID, OwnerOrgID: orgID, ResourceIDs: files, RemovedAt: at,
			})
			return err
		}},
	}
}

// history returns what a file remembers, from the newest.
func (c contract) history(file domain.ResourceRecord) []domain.ResourceEventRecord {
	c.Helper()
	events, err := c.store.ListResourceEvents(c.Context(), file.ResourceID, 100)
	c.must(err)
	return events
}

// inFolder returns the ids of the files that somebody sees in a folder, in the order of the list.
func (c contract) inFolder(folder domain.ResourceCollectionRecord, reader someone, input domain.ResourceCollectionResourceListInput) []string {
	c.Helper()
	input.CollectionID, input.UserID, input.OrgID = folder.CollectionID, reader.userID, reader.orgID
	page, err := c.store.ListResourcesForCollectionForUser(c.Context(), input)
	c.must(err)
	return idsOf(page.Resources, fileID)
}

func (c contract) folders(reader someone, input domain.ResourceCollectionListInput) []string {
	c.Helper()
	input.UserID, input.OrgID = reader.userID, reader.orgID
	page, err := c.store.ListResourceCollectionsForUser(c.Context(), input)
	c.must(err)
	return idsOf(page.Collections, collectionID)
}

var folderContract = []contractCase{
	{"a folder lists its files in the order in which they were added", func(c contract) {
		owner := newSomeone()
		folder := c.newFolder(owner, domain.CreateResourceCollectionInput{ProjectID: "nph-study"})
		if folder.Status != "active" || folder.CollectionType != "collection" || folder.ResourceCount != 0 {
			c.Fatalf("folder = %+v", folder)
		}
		ids := make([]string, 0, 3)
		for range cap(ids) {
			ids = append(ids, c.newFile(owner, domain.UpsertResourceInput{}).ResourceID)
		}
		added := c.addFiles(folder, ids[0], ids[2])
		if added.AddedCount != 2 || len(added.Memberships) != 2 || added.Collection.ResourceCount != 2 {
			c.Fatalf("added = %+v", added)
		}
		again := c.addFiles(folder, ids[2], ids[1])
		if again.AddedCount != 1 || again.Collection.ResourceCount != 3 {
			c.Fatalf("added again = %+v", again)
		}
		member := func(record domain.ResourceCollectionMembershipRecord) string { return record.ResourceID }
		c.lists(idsOf(again.Memberships, member), ids[2], ids[1])
		c.lists(c.inFolder(folder, owner, domain.ResourceCollectionResourceListInput{}), ids[0], ids[2], ids[1])
		c.lists(c.inFolder(folder, owner, domain.ResourceCollectionResourceListInput{Limit: 1, Offset: 1}), ids[2])

		stranger := newSomeone()
		foreign := c.newFile(stranger, domain.UpsertResourceInput{})
		_, err := c.store.AddResourcesToCollection(c.Context(), domain.AddResourcesToCollectionInput{
			CollectionID: folder.CollectionID, OwnerUserID: owner.userID, OwnerOrgID: owner.orgID, ResourceIDs: []string{foreign.ResourceID},
		})
		c.refuses(err, ErrNotFound)
		_, err = c.store.ListResourcesForCollectionForUser(c.Context(), domain.ResourceCollectionResourceListInput{
			CollectionID: folder.CollectionID, UserID: stranger.userID, OrgID: stranger.orgID,
		})
		c.refuses(err, ErrNotFound)

		c.deleteFile(domain.ResourceRecord{ResourceID: ids[0], OwnerUserID: owner.userID, OwnerOrgID: owner.orgID}, time.Now())
		c.lists(c.inFolder(folder, owner, domain.ResourceCollectionResourceListInput{}), ids[2], ids[1])
		found, err := c.store.GetResourceCollectionForUser(c.Context(), folder.CollectionID, owner.userID, owner.orgID)
		c.must(err)
		if found.ResourceCount != 2 {
			c.Fatalf("folder = %+v", found)
		}
		c.lists(idsOf(c.takeOut(folder, ids[1], ids[2], ids[0]).Memberships, member), ids[0], ids[2], ids[1])
	}},

	{"taking files out moves a folder up only when there was one", func(c contract) {
		owner := newSomeone()
		inside, outside := c.newFile(owner, domain.UpsertResourceInput{}), c.newFile(owner, domain.UpsertResourceInput{})
		folder := c.addFiles(c.newFolder(owner, domain.CreateResourceCollectionInput{}), inside.ResourceID).Collection
		later := folder.UpdatedAt.Add(time.Hour)
		for _, step := range []struct {
			file      string
			removed   int
			updatedAt time.Time
		}{{outside.ResourceID, 0, folder.UpdatedAt}, {inside.ResourceID, 1, later}} {
			result, err := c.store.RemoveResourcesFromCollection(c.Context(), domain.RemoveResourcesFromCollectionInput{
				CollectionID: folder.CollectionID, OwnerUserID: owner.userID, OwnerOrgID: owner.orgID, ResourceIDs: []string{step.file}, RemovedAt: later,
			})
			c.must(err)
			if result.RemovedCount != step.removed || len(result.Memberships) != step.removed || !result.Collection.UpdatedAt.Equal(step.updatedAt) {
				c.Fatalf("removed %s: %+v, want %d at %s", step.file, result, step.removed, step.updatedAt)
			}
		}
	}},

	{"a file remembers each change of its folder once", func(c contract) {
		owner := newSomeone()
		folder := c.newFolder(owner, domain.CreateResourceCollectionInput{Name: "Maps", CollectionType: "dataset"})
		file, deleted, outside := c.newFile(owner, domain.UpsertResourceInput{}), c.newFile(owner, domain.UpsertResourceInput{}), c.newFile(owner, domain.UpsertResourceInput{})
		c.addFiles(folder, deleted.ResourceID)
		c.deleteFile(deleted, time.Now())
		before, at, name := len(c.history(deleted)), domain.Now(), "Maps"
		for step, change := range c.folderChanges(folder, file) {
			at = at.Add(time.Minute)
			c.must(change.do(at))
			// The same again changes nothing: a deleted folder is not found, and the others are left as they are.
			if err := change.do(at.Add(time.Second)); err != nil {
				c.refuses(err, ErrNotFound)
			}
			want := domain.JSONMap{"collection_id": folder.CollectionID, "collection_type": "dataset"}
			if change.event == "resource.collection_renamed" {
				want["previous_name"], name = name, "Atlas"
			}
			want["collection_name"] = name
			events := c.history(file)
			if len(events) != step+1 || events[0].EventType != change.event || !events[0].TS.Equal(at) ||
				events[0].ActorUserID != owner.userID || events[0].ActorOrgID != owner.orgID || !maps.Equal(events[0].Metadata, want) {
				c.Fatalf("history after %s = %+v, want one more entry with %v", change.event, events, want)
			}
		}
		if len(c.history(deleted)) != before || len(c.history(outside)) != 0 {
			c.Fatal("a file that is deleted or outside of the folder has entries of it")
		}
	}},

	{"a folder with subfolders stays, and nobody else learns of it", func(c contract) {
		owner, stranger := newSomeone(), newSomeone()
		parent := c.newFolder(owner, domain.CreateResourceCollectionInput{Name: "Study"})
		child := c.newFolder(owner, domain.CreateResourceCollectionInput{Name: "Slides", ParentCollectionID: parent.CollectionID})
		if child.ParentCollectionID != parent.CollectionID {
			c.Fatalf("subfolder = %+v", child)
		}
		_, err := c.store.SoftDeleteResourceCollectionForUser(c.Context(), parent.CollectionID, stranger.userID, stranger.orgID, time.Time{})
		c.refuses(err, ErrNotFound)
		c.refuses(c.deleteFolder(parent), ErrConflict)
		c.must(c.deleteFolder(child))
		c.must(c.deleteFolder(parent))
		c.refuses(c.deleteFolder(parent), ErrNotFound)
		c.lists(c.folders(owner, domain.ResourceCollectionListInput{}))

		for index, folder := range []domain.ResourceCollectionRecord{child, parent} {
			restored, err := c.store.RestoreResourceCollectionForUser(
				c.Context(), folder.CollectionID, owner.userID, owner.orgID, time.Now().Add(time.Duration(index)*time.Second))
			c.must(err)
			if restored.Status != "active" || restored.ParentCollectionID != folder.ParentCollectionID {
				c.Fatalf("restored folder = %+v, was %+v", restored, folder)
			}
		}
		c.lists(c.folders(owner, domain.ResourceCollectionListInput{}), parent.CollectionID, child.CollectionID)
	}},

	{"a folder needs its parent", func(c contract) {
		owner := newSomeone()
		deleted := c.newFolder(owner, domain.CreateResourceCollectionInput{})
		c.must(c.deleteFolder(deleted))
		for _, parentID := range []string{domain.NewID("collection"), deleted.CollectionID} {
			_, err := c.newSubfolder(owner, parentID)
			c.refuses(err, ErrNotFound)
		}
	}},

	{"nothing is put into a folder at the moment it is deleted", func(c contract) {
		owner := newSomeone()
		for range 25 {
			parent := c.newFolder(owner, domain.CreateResourceCollectionInput{})
			var created, deleted error
			c.atOnce(
				func() error { _, created = c.newSubfolder(owner, parent.CollectionID); return nil },
				func() error { deleted = c.deleteFolder(parent); return nil },
			)
			if created == nil {
				c.refuses(deleted, ErrConflict)
			} else {
				c.refuses(created, ErrNotFound)
				c.must(deleted)
			}
		}
	}},

	{"folders of the same moment are listed by id", func(c contract) {
		owner := newSomeone()
		at := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
		ids := make([]string, 0, resourcePageSize+1)
		for range cap(ids) {
			ids = append(ids, c.newFolder(owner, domain.CreateResourceCollectionInput{CreatedAt: at, UpdatedAt: at}).CollectionID)
		}
		page, err := c.store.ListResourceCollectionsForUser(c.Context(), domain.ResourceCollectionListInput{UserID: owner.userID, OrgID: owner.orgID, Offset: -1})
		c.must(err)
		slices.Sort(ids)
		c.lists(idsOf(page.Collections, collectionID), ids[:resourcePageSize]...)
		if page.TotalCount != len(ids) || page.Limit != resourcePageSize || page.Offset != 0 {
			c.Fatalf("page = %d folders, limit %d, offset %d", page.TotalCount, page.Limit, page.Offset)
		}
	}},

	{"a search for folders reads names, descriptions and ids", func(c contract) {
		owner := newSomeone()
		literal := c.newFolder(owner, domain.CreateResourceCollectionInput{Name: "cell_lab 50%", ProjectID: "nph-study", CollectionType: "album"})
		described := c.newFolder(owner, domain.CreateResourceCollectionInput{Name: "cellxlab 50 slides", Description: "Curated brains"})
		for query, want := range map[string][]string{
			"CELL_LAB":             {literal.CollectionID},
			"50%":                  {literal.CollectionID},
			"curated":              {described.CollectionID},
			described.CollectionID: {described.CollectionID},
			"nph-study":            {},
			"album":                {},
		} {
			c.lists(c.folders(owner, domain.ResourceCollectionListInput{Query: query}), want...)
		}
		c.lists(c.folders(owner, domain.ResourceCollectionListInput{Type: "album"}), literal.CollectionID)
		c.lists(c.folders(owner, domain.ResourceCollectionListInput{ProjectID: "nph-study"}), literal.CollectionID)
	}},

	{"a shared folder shows its files, also those added later", func(c contract) {
		alice, bob := newSomeone(), newSomeone()
		first, second := c.newFile(alice, domain.UpsertResourceInput{}), c.newFile(alice, domain.UpsertResourceInput{})
		folder := c.newFolder(alice, domain.CreateResourceCollectionInput{Name: "Shared study"})
		c.addFiles(folder, first.ResourceID)
		c.lists(c.folders(bob, domain.ResourceCollectionListInput{}))

		shared := c.shareFolder(folder, bob)
		if shared.Grant.CollectionID != folder.CollectionID || len(shared.ResourceGrants) != 1 || shared.ResourceGrants[0].ResourceID != first.ResourceID {
			c.Fatalf("shared = %+v", shared)
		}
		added := c.addFiles(folder, second.ResourceID)
		if len(added.InheritedShareGrants) != 1 {
			c.Fatalf("shares of the added file = %+v", added.InheritedShareGrants)
		}
		inherited := added.InheritedShareGrants[0]
		if inherited.ResourceID != second.ResourceID || inherited.GranteeUserID != bob.userID || inherited.Role != "read" || inherited.Status != "active" ||
			inherited.Metadata["collection_share_grant_id"] != shared.Grant.GrantID || inherited.Metadata["source"] != "resource_collection_share_inherited" {
			c.Fatalf("share of the added file = %+v", inherited)
		}

		c.lists(c.folders(bob, domain.ResourceCollectionListInput{Query: "shared"}), folder.CollectionID)
		seen, err := c.store.GetResourceCollectionForUser(c.Context(), folder.CollectionID, bob.userID, bob.orgID)
		c.must(err)
		if seen.ResourceCount != 2 {
			c.Fatalf("folder as seen by its reader = %+v", seen)
		}
		c.lists(c.inFolder(folder, bob, domain.ResourceCollectionResourceListInput{}), first.ResourceID, second.ResourceID)
		if files := c.library(bob, domain.ResourceListInput{}); len(files) != 2 {
			c.Fatalf("library of the reader = %v", files)
		}

		// A folder that its owner deleted is gone for its readers.
		_, err = c.store.SoftDeleteResourceCollectionForUser(c.Context(), folder.CollectionID, alice.userID, alice.orgID, time.Time{})
		c.must(err)
		c.lists(c.folders(bob, domain.ResourceCollectionListInput{}))
		c.lists(c.folders(bob, domain.ResourceCollectionListInput{Status: "deleted"}))
		c.lists(c.folders(alice, domain.ResourceCollectionListInput{Status: "deleted"}), folder.CollectionID)
	}},
}

func TestPostgresChangesNoFolderWithoutItsHistory(t *testing.T) {
	c := contract{T: t, store: newPostgresTestStore(t)}
	owner := newSomeone()
	folder, file := c.newFolder(owner, domain.CreateResourceCollectionInput{}), c.newFile(owner, domain.UpsertResourceInput{})
	// The connections of this store find a history that takes no entries.
	refused := contract{T: t, store: newPostgresTestStoreWith(t, `CREATE TABLE control_resource_events ()`)}.folderChanges(folder, file)
	for step, change := range c.folderChanges(folder, file) {
		if err := refused[step].do(time.Now()); err == nil {
			t.Errorf("%s was not refused", change.event)
		}
		// If it had been done nevertheless, doing it now would leave no trace.
		c.must(change.do(time.Now()))
		if events := c.history(file); len(events) != step+1 || events[0].EventType != change.event {
			t.Fatalf("history after %s = %+v", change.event, events)
		}
	}
}
