package store

import (
	"slices"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/jackc/pgx/v5/pgxpool"
)

// atOnce runs the steps at the same moment and waits for all of them.
func (c contract) atOnce(steps ...func() error) {
	c.Helper()
	start, results := make(chan struct{}), make(chan error, len(steps))
	for _, step := range steps {
		go func() {
			<-start
			results <- step()
		}()
	}
	close(start)
	for range steps {
		c.must(<-results)
	}
}

func (c contract) reads(reader someone, file domain.ResourceRecord) bool {
	c.Helper()
	_, err := c.store.GetResourceForUser(c.Context(), file.ResourceID, reader.userID, reader.orgID)
	if err != nil {
		c.refuses(err, ErrNotFound)
	}
	return err == nil
}

// people returns with whom a file is shared, as its owner sees it.
func (c contract) people(file domain.ResourceRecord, status string) []domain.ResourceShareGrantRecord {
	c.Helper()
	listed, err := c.store.ListResourceShareGrantsForResource(c.Context(), domain.ListResourceShareGrantsInput{
		ResourceID: file.ResourceID, OwnerUserID: file.OwnerUserID, OwnerOrgID: file.OwnerOrgID, Status: status,
	})
	c.must(err)
	return listed
}

func (c contract) endFileShare(grant domain.ResourceShareGrantRecord) domain.ResourceShareGrantRecord {
	c.Helper()
	ended, err := c.store.RevokeResourceShareGrant(c.Context(), domain.RevokeResourceShareGrantInput{
		ResourceID: grant.ResourceID, GrantID: grant.GrantID, OwnerUserID: grant.OwnerUserID, OwnerOrgID: grant.OwnerOrgID,
	})
	c.must(err)
	return ended
}

func (c contract) endFolderShare(grant domain.ResourceCollectionShareGrantRecord) error {
	_, err := c.store.RevokeResourceCollectionShareGrant(c.Context(), grant.CollectionID, grant.GrantID, grant.OwnerUserID, grant.OwnerOrgID, time.Now())
	return err
}

func (c contract) takeOut(folder domain.ResourceCollectionRecord, files ...string) domain.RemoveResourcesFromCollectionResult {
	c.Helper()
	result, err := c.store.RemoveResourcesFromCollection(c.Context(), domain.RemoveResourcesFromCollectionInput{
		CollectionID: folder.CollectionID, OwnerUserID: folder.OwnerUserID, OwnerOrgID: folder.OwnerOrgID, ResourceIDs: files,
	})
	c.must(err)
	return result
}

// losses returns when somebody could no longer read a file, as its history tells it.
func (c contract) losses(file domain.ResourceRecord) []domain.ResourceEventRecord {
	c.Helper()
	events, err := c.store.ListResourceEvents(c.Context(), file.ResourceID, 100)
	c.must(err)
	return slices.DeleteFunc(events, func(event domain.ResourceEventRecord) bool { return event.EventType != "resource.share_revoked" })
}

// sharedFolders returns folders that hold a file and are shared with a reader, and these shares.
func (c contract) sharedFolders(file domain.ResourceRecord, reader someone, count int) ([]domain.ResourceCollectionRecord, []domain.ResourceCollectionShareGrantRecord) {
	c.Helper()
	folders := make([]domain.ResourceCollectionRecord, count)
	shares := make([]domain.ResourceCollectionShareGrantRecord, count)
	for index := range folders {
		folder := c.newFolder(someone{userID: file.OwnerUserID, orgID: file.OwnerOrgID}, domain.CreateResourceCollectionInput{})
		folders[index] = c.addFiles(folder, file.ResourceID).Collection
		shares[index] = c.shareFolder(folder, reader).Grant
	}
	return folders, shares
}

var shareContract = []contractCase{
	{"what one folder gives does not end with another folder", func(c contract) {
		owner, reader := newSomeone(), newSomeone()
		for endedFirst := range 2 {
			file := c.newFile(owner, domain.UpsertResourceInput{})
			folders, shares := c.sharedFolders(file, reader, 2)
			c.must(c.endFolderShare(shares[endedFirst]))
			if !c.reads(reader, file) {
				c.Fatalf("the end of share %d took away what the other folder gives", endedFirst)
			}
			c.takeOut(folders[1-endedFirst], file.ResourceID)
			if c.reads(reader, file) {
				c.Fatal("the file is still shared, although no folder gives it any more")
			}
		}
	}},

	{"what a file gives on its own does not end with a folder", func(c contract) {
		owner, reader := newSomeone(), newSomeone()
		for _, order := range []string{"file first", "folder first"} {
			file := c.newFile(owner, domain.UpsertResourceInput{})
			folder := c.addFiles(c.newFolder(owner, domain.CreateResourceCollectionInput{}), file.ResourceID).Collection
			if order == "file first" {
				c.shareFile(file, reader)
			}
			share := c.shareFolder(folder, reader).Grant
			if order == "folder first" {
				c.shareFile(file, reader)
			}
			c.must(c.endFolderShare(share))
			if !c.reads(reader, file) {
				c.Fatalf("%s: the end of the folder's share took away the file's own", order)
			}
			c.takeOut(folder, file.ResourceID)
			if !c.reads(reader, file) {
				c.Fatalf("%s: taking the file out of the folder took away its own share", order)
			}
		}
	}},

	{"the owner sees each person once and ends all of their access to a file", func(c contract) {
		owner, reader, colleague := newSomeone(), newSomeone(), newSomeone()
		file, other := c.newFile(owner, domain.UpsertResourceInput{}), c.newFile(owner, domain.UpsertResourceInput{})
		folders, _ := c.sharedFolders(file, reader, 2)
		c.addFiles(folders[0], other.ResourceID)
		throughFolders := c.people(file, "")
		if len(throughFolders) != 1 {
			c.Fatalf("people = %+v", throughFolders)
		}
		c.shareFile(file, colleague)
		direct := c.shareFile(file, reader)
		c.lists(idsOf(c.people(file, "active"), func(grant domain.ResourceShareGrantRecord) string { return grant.GranteeUserID }), reader.userID, colleague.userID)
		if listed := c.people(file, "")[0]; listed.GrantID != direct.GrantID {
			c.Fatalf("listed = %+v, want the file's own share %+v", listed, direct)
		}
		for person, want := range map[someone]domain.ResourceShareSummary{
			owner:  {ShareStatus: "shared_by_me", ActiveGrantCount: 2, SharedByMe: true},
			reader: {ShareStatus: "shared_with_me", ActiveGrantCount: 1, SharedWithMe: true},
		} {
			page, err := c.store.ListResourcesForUser(c.Context(), domain.ResourceListInput{UserID: person.userID, OrgID: person.orgID})
			c.must(err)
			for _, listed := range page.Resources {
				if listed.ResourceID == file.ResourceID && listed.ShareSummary != want {
					c.Fatalf("share of the file for %+v = %+v, want %+v", person, listed.ShareSummary, want)
				}
			}
		}

		if ended := c.endFileShare(direct); ended.GrantID != direct.GrantID || ended.Status != "revoked" {
			c.Fatalf("ended = %+v", ended)
		}
		if c.reads(reader, file) || !c.reads(reader, other) || !c.reads(colleague, file) {
			c.Fatalf("reader reads the file: %v, the other file: %v; colleague: %v", c.reads(reader, file), c.reads(reader, other), c.reads(colleague, file))
		}
		c.lists(idsOf(c.people(file, ""), func(grant domain.ResourceShareGrantRecord) string { return grant.GranteeUserID + " " + grant.Status }),
			reader.userID+" revoked", colleague.userID+" active")
	}},

	{"the history says once that a person can no longer read a file", func(c contract) {
		owner, reader, colleague := newSomeone(), newSomeone(), newSomeone()
		file := c.newFile(owner, domain.UpsertResourceInput{})
		folders, shares := c.sharedFolders(file, reader, 2)
		own := c.shareFile(file, reader)
		c.must(c.endFolderShare(shares[0]))
		c.takeOut(folders[1], file.ResourceID)
		if lost := c.losses(file); len(lost) != 0 {
			c.Fatalf("lost = %+v, although the file is still shared on its own", lost)
		}
		c.endFileShare(own)
		lost := c.losses(file)
		if len(lost) != 1 || lost[0].Metadata["grant_id"] != own.GrantID || lost[0].Metadata["grantee_user_id"] != reader.userID {
			c.Fatalf("lost = %+v, want one, of %+v", lost, own)
		}

		folders, _ = c.sharedFolders(file, colleague, 2)
		c.takeOut(folders[0], file.ResourceID)
		if lost := c.losses(file); len(lost) != 1 {
			c.Fatalf("lost = %+v, although the other folder still gives it", lost)
		}
		c.takeOut(folders[1], file.ResourceID)
		if lost := c.losses(file); len(lost) != 2 || lost[0].Metadata["grantee_user_id"] != colleague.userID || lost[0].Metadata["collection_id"] != folders[1].CollectionID {
			c.Fatalf("lost = %+v, want the colleague's through %s", lost, folders[1].CollectionID)
		}
	}},

	{"of two shares that end at the same moment one is the last", func(c contract) {
		owner := newSomeone()
		for range 25 {
			reader := newSomeone()
			file := c.newFile(owner, domain.UpsertResourceInput{})
			_, shares := c.sharedFolders(file, reader, 2)
			c.atOnce(func() error { return c.endFolderShare(shares[0]) }, func() error { return c.endFolderShare(shares[1]) })
			if lost := c.losses(file); len(lost) != 1 || c.reads(reader, file) {
				c.Fatalf("lost = %+v, want one; reads the file: %v", lost, c.reads(reader, file))
			}
		}
	}},

	{"sharing a folder again completes the share that is there", func(c contract) {
		owner, reader := newSomeone(), newSomeone()
		first, second := c.newFile(owner, domain.UpsertResourceInput{}), c.newFile(owner, domain.UpsertResourceInput{})
		folder := c.addFiles(c.newFolder(owner, domain.CreateResourceCollectionInput{}), first.ResourceID, second.ResourceID).Collection
		shared := c.shareFolder(folder, reader)
		c.lists(idsOf(shared.ResourceGrants, func(grant domain.ResourceShareGrantRecord) string { return grant.ResourceID }), first.ResourceID, second.ResourceID)
		c.endFileShare(shared.ResourceGrants[1])
		if c.reads(reader, second) {
			c.Fatal("the end of a file's share is not heeded")
		}

		again := c.shareFolder(folder, reader)
		if again.Grant.GrantID != shared.Grant.GrantID || len(again.ResourceGrants) != 2 || again.ResourceGrants[0].GrantID != shared.ResourceGrants[0].GrantID {
			c.Fatalf("shared again = %+v, first %+v", again, shared)
		}
		if !c.reads(reader, second) {
			c.Fatal("the folder is shared again, but not all of its files")
		}
		listed := func(by someone) ([]domain.ResourceCollectionShareGrantRecord, error) {
			return c.store.ListResourceCollectionShareGrantsForCollection(c.Context(), folder.CollectionID, by.userID, by.orgID)
		}
		grants, err := listed(owner)
		c.must(err)
		if len(grants) != 1 || grants[0].GrantID != shared.Grant.GrantID || grants[0].CreatedByUserID != owner.userID {
			c.Fatalf("shares of the folder = %+v", grants)
		}
		_, err = listed(reader)
		c.refuses(err, ErrNotFound)

		c.must(c.endFolderShare(shared.Grant))
		c.refuses(c.endFolderShare(shared.Grant), ErrNotFound)
		if c.reads(reader, first) || c.reads(reader, second) {
			c.Fatal("files stay shared after the end of the folder's share")
		}
		if later := c.shareFolder(folder, reader); later.Grant.GrantID == shared.Grant.GrantID || !c.reads(reader, first) {
			c.Fatalf("shared after the end = %+v", later)
		}
	}},

	// Both change what the other one depends on: which files a folder has, and with whom it is shared.
	{"a file added at the same moment is shared as its folder is in the end", func(c contract) {
		owner := newSomeone()
		for range 25 {
			reader := newSomeone()
			folder := c.newFolder(owner, domain.CreateResourceCollectionInput{})
			first, second := c.newFile(owner, domain.UpsertResourceInput{}), c.newFile(owner, domain.UpsertResourceInput{})
			add := func(file domain.ResourceRecord) func() error {
				return func() error {
					_, err := c.store.AddResourcesToCollection(c.Context(), domain.AddResourcesToCollectionInput{
						CollectionID: folder.CollectionID, OwnerUserID: owner.userID, OwnerOrgID: owner.orgID, ResourceIDs: []string{file.ResourceID},
					})
					return err
				}
			}
			var share domain.CreateResourceCollectionShareGrantResult
			c.atOnce(add(first), func() (err error) {
				share, err = c.store.CreateResourceCollectionShareGrant(c.Context(), domain.CreateResourceCollectionShareGrantInput{
					CollectionID: folder.CollectionID, OwnerUserID: owner.userID, OwnerOrgID: owner.orgID, GranteeUserID: reader.userID,
				})
				return err
			})
			if !c.reads(reader, first) {
				c.Fatal("added while the folder was being shared, the file is not shared")
			}
			c.atOnce(add(second), func() error { return c.endFolderShare(share.Grant) })
			if c.reads(reader, second) {
				c.Fatal("added while the folder's share ended, the file is still shared")
			}
		}
	}},

	{"a file's own share does not pass for one of a folder", func(c contract) {
		owner, reader := newSomeone(), newSomeone()
		file := c.newFile(owner, domain.UpsertResourceInput{})
		folder := c.addFiles(c.newFolder(owner, domain.CreateResourceCollectionInput{}), file.ResourceID).Collection
		ofFolder := c.shareFolder(folder, reader)
		var ids []string
		for range 2 {
			grant, err := c.store.CreateResourceShareGrant(c.Context(), domain.CreateResourceShareGrantInput{
				ResourceID: file.ResourceID, OwnerUserID: owner.userID, OwnerOrgID: owner.orgID,
				GranteeUserID: reader.userID, GranteeOrgID: reader.orgID, Metadata: ofFolder.ResourceGrants[0].Metadata,
			})
			c.must(err)
			ids = append(ids, grant.GrantID)
		}
		if ids[0] == ofFolder.ResourceGrants[0].GrantID || ids[0] != ids[1] {
			c.Fatalf("own shares = %v, of the folder %s", ids, ofFolder.ResourceGrants[0].GrantID)
		}
		c.must(c.endFolderShare(ofFolder.Grant))
		if !c.reads(reader, file) {
			c.Fatal("the file's own share ended with the folder's")
		}
	}},

	{"a folder without an organization takes and shares files that have one", func(c contract) {
		owner, reader := newSomeone(), newSomeone()
		folder, err := c.store.CreateResourceCollection(c.Context(), domain.CreateResourceCollectionInput{OwnerUserID: owner.userID, Name: "Slides"})
		c.must(err)
		folder.OwnerOrgID = owner.orgID
		first, second := c.newFile(owner, domain.UpsertResourceInput{}), c.newFile(owner, domain.UpsertResourceInput{})
		c.addFiles(folder, first.ResourceID)
		c.shareFolder(folder, reader)
		c.addFiles(folder, second.ResourceID)
		if !c.reads(reader, first) || !c.reads(reader, second) {
			c.Fatalf("shared before: %v, added later: %v", c.reads(reader, first), c.reads(reader, second))
		}
	}},
}

// An earlier release may run again after a rollback. It names the folder's share only in the metadata of a file's grant,
// and adds another share when a folder is shared again.
func TestSharesOfAnEarlierReleaseEndWithTheFolders(t *testing.T) {
	c := contract{T: t, store: newPostgresTestStore(t)}
	owner, reader := newSomeone(), newSomeone()
	first, second := c.newFile(owner, domain.UpsertResourceInput{}), c.newFile(owner, domain.UpsertResourceInput{})
	folder := c.newFolder(owner, domain.CreateResourceCollectionInput{})
	share := c.shareFolder(folder, reader).Grant
	db := c.store.(*PostgresStore).pool
	if _, err := db.Exec(t.Context(), `
WITH member AS (
  INSERT INTO control_resource_collection_members (collection_id, resource_id, added_at) VALUES ($1, $2, now())
), again AS (
  INSERT INTO control_resource_collection_share_grants (
    grant_id, collection_id, owner_user_id, owner_org_id, grantee_user_id, grantee_org_id, created_at, updated_at
  ) VALUES ($9, $1, $4, $5, $6, $7, now(), now())
)
INSERT INTO control_resource_share_grants (
  grant_id, resource_id, owner_user_id, owner_org_id, grantee_user_id, grantee_org_id, created_at, updated_at, metadata
) VALUES ($3, $2, $4, $5, $6, $7, now(), now(), jsonb_build_object('collection_share_grant_id', $8::text))`,
		folder.CollectionID, first.ResourceID, domain.NewID("resource_grant"), owner.userID, owner.orgID, reader.userID, reader.orgID,
		share.GrantID, domain.NewID("collection_grant")); err != nil {
		t.Fatal(err)
	}
	c.addFiles(folder, second.ResourceID)
	if !c.reads(reader, first) || !c.reads(reader, second) || len(c.people(second, "active")) != 1 {
		t.Fatalf("reads the first file: %v, the second: %v, whose people are %+v", c.reads(reader, first), c.reads(reader, second), c.people(second, ""))
	}
	c.must(c.endFolderShare(share))
	if c.reads(reader, first) || c.reads(reader, second) || len(c.losses(second)) != 1 {
		t.Fatalf("still reads the first file: %v, the second: %v, whose history is %+v", c.reads(reader, first), c.reads(reader, second), c.losses(second))
	}
	if folders := c.folders(reader, domain.ResourceCollectionListInput{}); len(folders) != 0 {
		t.Fatalf("still sees %v", folders)
	}
}

// Databases that predate source_grant_id have one active grant for each file and person, of the folder that came first.
func requireFolderSharesUpgrade(t *testing.T, db *pgxpool.Pool) {
	c := contract{T: t, store: NewPostgresStore(db)}
	owner, reader := newSomeone(), newSomeone()
	newFile := func() domain.ResourceRecord { return c.newFile(owner, domain.UpsertResourceInput{}) }
	inTwo, onItsOwn, twice, taken, takenFromOne := newFile(), newFile(), newFile(), newFile(), newFile()
	shares := make([]domain.ResourceCollectionShareGrantRecord, 3)
	for index, files := range [][]string{
		{inTwo.ResourceID, onItsOwn.ResourceID, taken.ResourceID, takenFromOne.ResourceID},
		{inTwo.ResourceID, taken.ResourceID},
		{takenFromOne.ResourceID},
	} {
		folder := c.addFiles(c.newFolder(owner, domain.CreateResourceCollectionInput{}), files...).Collection
		shares[index] = c.shareFolder(folder, reader).Grant
	}

	if _, err := db.Exec(c.Context(), `
ALTER TABLE control_resource_share_grants DROP COLUMN source_grant_id;
DELETE FROM control_resource_share_grants`); err != nil {
		t.Fatal(err)
	}
	for _, grant := range []struct {
		file           domain.ResourceRecord
		status, source string
	}{
		{inTwo, "active", shares[0].GrantID},
		{onItsOwn, "active", ""},
		{twice, "active", ""},
		{twice, "active", ""},
		{taken, "revoked", shares[0].GrantID},
		{takenFromOne, "revoked", shares[0].GrantID},
		{takenFromOne, "active", shares[2].GrantID},
	} {
		if _, err := db.Exec(c.Context(), `
INSERT INTO control_resource_share_grants (
  grant_id, resource_id, owner_user_id, owner_org_id, grantee_user_id, grantee_org_id, status, created_at, updated_at, metadata
) VALUES ($1, $2, $3, $4, $5, $6, $7, now(), now(), jsonb_strip_nulls(jsonb_build_object('collection_share_grant_id', NULLIF($8::text, ''))))`,
			domain.NewID("resource_grant"), grant.file.ResourceID, owner.userID, owner.orgID, reader.userID, reader.orgID, grant.status, grant.source); err != nil {
			t.Fatal(err)
		}
	}
	for range 2 {
		if err := ApplyPostgresSchema(c.Context(), db); err != nil {
			t.Fatal(err)
		}
	}

	readable := func(when string, want ...domain.ResourceRecord) {
		t.Helper()
		for name, file := range map[string]domain.ResourceRecord{
			"in two folders": inTwo, "shared on its own": onItsOwn, "shared twice": twice, "taken back": taken, "taken back in one folder": takenFromOne,
		} {
			wanted := slices.ContainsFunc(want, func(other domain.ResourceRecord) bool { return other.ResourceID == file.ResourceID })
			if c.reads(reader, file) != wanted {
				t.Errorf("%s, the file %s is shared: %v, want %v", when, name, !wanted, wanted)
			}
		}
	}
	readable("after the upgrade", inTwo, onItsOwn, twice, takenFromOne)
	c.must(c.endFolderShare(shares[2]))
	readable("after the end of the third share", inTwo, onItsOwn, twice)
	c.must(c.endFolderShare(shares[0]))
	readable("after the end of the first share", inTwo, onItsOwn, twice)
	c.must(c.endFolderShare(shares[1]))
	c.endFileShare(c.people(twice, "active")[0])
	readable("in the end", onItsOwn)
}
