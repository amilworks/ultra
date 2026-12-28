package store

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"maps"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jackc/pgx/v5"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/testdb"
)

type resourceStore interface {
	CreateUploadSession(context.Context, domain.CreateUploadSessionInput) (domain.UploadSessionRecord, error)
	GetUploadSessionForUser(context.Context, string, string, string) (domain.UploadSessionRecord, error)
	CloseIdleUploadSessions(context.Context, []string, time.Duration) (map[string]string, error)

	AdoptResource(context.Context, domain.AdoptResourceInput) (domain.AdoptResourceResult, error)
	CheckResourceLimits(context.Context, []domain.ResourceLimit, domain.ResourceRequest) error
	GetResourceForOwner(context.Context, string, string, string) (domain.ResourceRecord, error)
	UpdateResourceForUser(context.Context, domain.UpdateResourceInput) (domain.ResourceRecord, error)
	SoftDeleteResourceForUserWithEvent(context.Context, domain.ResourceLifecycleMutationInput) (domain.ResourceLifecycleMutationResult, error)
	RestoreResourceForUserWithEvent(context.Context, domain.ResourceLifecycleMutationInput) (domain.ResourceLifecycleMutationResult, error)
	ListResourceEvents(context.Context, string, int) ([]domain.ResourceEventRecord, error)

	CreateResourceShareGrant(context.Context, domain.CreateResourceShareGrantInput) (domain.ResourceShareGrantRecord, error)
	RevokeResourceShareGrant(context.Context, domain.RevokeResourceShareGrantInput) (domain.ResourceShareGrantRecord, error)
	CreateResourceCollection(context.Context, domain.CreateResourceCollectionInput) (domain.ResourceCollectionRecord, error)
	AddResourcesToCollection(context.Context, domain.AddResourcesToCollectionInput) (domain.AddResourcesToCollectionResult, error)
	RemoveResourcesFromCollection(context.Context, domain.RemoveResourcesFromCollectionInput) (domain.RemoveResourcesFromCollectionResult, error)
	CreateResourceCollectionShareGrant(context.Context, domain.CreateResourceCollectionShareGrantInput) (domain.CreateResourceCollectionShareGrantResult, error)
	RevokeResourceCollectionShareGrant(context.Context, string, string, string, string, time.Time) (domain.ResourceCollectionShareGrantRecord, error)
}

// eachResourceStore runs a test against the in-memory store and, where a database is set, PostgreSQL.
func eachResourceStore(t *testing.T, test func(t *testing.T, store resourceStore)) {
	t.Run("memory", func(t *testing.T) { test(t, NewMemoryStore()) })
	t.Run("postgres", func(t *testing.T) {
		pool := testdb.Pool(t)
		if err := ApplyPostgresSchema(context.Background(), pool); err != nil {
			t.Fatal(err)
		}
		test(t, NewPostgresStore(pool))
	})
}

func TestCloseIdleUploadSessions(t *testing.T) {
	eachResourceStore(t, func(t *testing.T, store resourceStore) {
		ctx := context.Background()
		owner := domain.NewID("user")
		create := func(status string, updatedAt time.Time) string {
			session, err := store.CreateUploadSession(ctx, domain.CreateUploadSessionInput{
				OwnerUserID: owner, Status: status, CreatedAt: updatedAt, UpdatedAt: updatedAt,
			})
			if err != nil {
				t.Fatal(err)
			}
			return session.SessionID
		}
		now := domain.Now()
		fresh, idle := create("active", now), create("paused", now.Add(-2*time.Hour))
		done, notAsked := create("completed", now.Add(-2*time.Hour)), create("active", now.Add(-2*time.Hour))

		statuses, err := store.CloseIdleUploadSessions(ctx, []string{fresh, idle, done, "unknown"}, time.Hour)
		if err != nil {
			t.Fatal(err)
		}
		if want := map[string]string{fresh: "active", idle: "canceled", done: "completed"}; !maps.Equal(statuses, want) {
			t.Fatalf("statuses = %v, want %v", statuses, want)
		}
		session, err := store.GetUploadSessionForUser(ctx, idle, owner, "")
		if err != nil || session.Status != "canceled" || session.Error == "" || session.UpdatedAt.Before(now.Add(-time.Minute)) {
			t.Fatalf("idle upload = %+v, %v, want it canceled now, with a reason", session, err)
		}
		if session, err = store.GetUploadSessionForUser(ctx, notAsked, owner, ""); err != nil || session.Status != "active" {
			t.Fatalf("an upload that was not asked for = %+v, %v, want it unchanged", session, err)
		}
	})
}

// softDelete puts a file into the trash.
func softDelete(t *testing.T, store interface {
	SoftDeleteResourceForUserWithEvent(context.Context, domain.ResourceLifecycleMutationInput) (domain.ResourceLifecycleMutationResult, error)
}, resourceID, owner, org string, at time.Time) {
	t.Helper()
	if _, err := store.SoftDeleteResourceForUserWithEvent(t.Context(), domain.ResourceLifecycleMutationInput{
		ResourceID: resourceID, OwnerUserID: owner, OwnerOrgID: org, TS: at,
	}); err != nil {
		t.Fatal(err)
	}
}

// newFile describes a file of owner whose content is text.
func newFile(owner, text string) domain.AdoptResourceInput {
	id := domain.NewID("file")
	digest := sha256.Sum256([]byte(text))
	return domain.AdoptResourceInput{
		Resource: domain.UpsertResourceInput{
			ResourceID: id, OwnerUserID: owner, OriginalName: "notes.txt", SizeBytes: int64(len(text)),
			SHA256: hex.EncodeToString(digest[:]), StorageURI: "file:///uploads/" + id + "__notes.txt",
		},
		Event: domain.AppendResourceEventInput{ActorUserID: owner, EventType: "resource.uploaded"},
	}
}

func eventTypes(t *testing.T, store resourceStore, resourceID string) []string {
	t.Helper()
	events, err := store.ListResourceEvents(context.Background(), resourceID, 10)
	if err != nil {
		t.Fatal(err)
	}
	types := []string{}
	for _, event := range events {
		types = append(types, event.EventType)
	}
	slices.Sort(types)
	return types
}

func TestAdoptResourceEntersAFileOnce(t *testing.T) {
	eachResourceStore(t, func(t *testing.T, store resourceStore) {
		ctx := context.Background()
		owner := domain.NewID("user")
		input := newFile(owner, "a")
		for _, existing := range []bool{false, true} {
			result, err := store.AdoptResource(ctx, input)
			if err != nil || result.Existing != existing || result.Resource.ResourceID != input.Resource.ResourceID || result.Resource.Status != "active" {
				t.Fatalf("adopted = %+v, %v, want the file", result, err)
			}
		}
		if types := eventTypes(t, store, input.Resource.ResourceID); !slices.Equal(types, []string{"resource.uploaded"}) {
			t.Fatalf("events = %v, want one of the upload", types)
		}

		other := input
		other.Resource.SHA256 = newFile(owner, "b").Resource.SHA256
		if _, err := store.AdoptResource(ctx, other); !errors.Is(err, ErrConflict) {
			t.Fatalf("other content under the same id: %v, want a conflict", err)
		}
		other = input
		other.Resource.OwnerUserID = domain.NewID("user")
		if _, err := store.AdoptResource(ctx, other); !errors.Is(err, ErrConflict) {
			t.Fatalf("another owner for the same id: %v, want a conflict", err)
		}
		softDelete(t, store, input.Resource.ResourceID, owner, "", time.Now())
		if _, err := store.AdoptResource(ctx, input); !errors.Is(err, ErrConflict) {
			t.Fatalf("a deleted file: %v, want a conflict", err)
		}
	})
}

func TestAdoptResourceFindsTheSameContent(t *testing.T) {
	eachResourceStore(t, func(t *testing.T, store resourceStore) {
		ctx := context.Background()
		owner := domain.NewID("user")
		adopt := func(input domain.AdoptResourceInput) domain.AdoptResourceResult {
			t.Helper()
			result, err := store.AdoptResource(ctx, input)
			if err != nil {
				t.Fatal(err)
			}
			return result
		}
		again := func(owner string) domain.AdoptResourceInput {
			input := newFile(owner, "a")
			input.DuplicateEvent = &domain.AppendResourceEventInput{ActorUserID: owner, EventType: "resource.upload_deduplicated"}
			return input
		}
		old, first := newFile(owner, "a"), newFile(owner, "a")
		old.Resource.CreatedAt = domain.Now().Add(-time.Hour)
		adopt(old)
		if result := adopt(first); result.Existing {
			t.Fatal("a file that asked for no comparison was compared")
		}

		second := again(owner)
		result := adopt(second)
		if !result.Existing || result.Resource.ResourceID != first.Resource.ResourceID {
			t.Fatalf("same content = %+v, want the newest file with it, %s", result, first.Resource.ResourceID)
		}
		if _, err := store.GetResourceForOwner(ctx, second.Resource.ResourceID, owner, ""); !errors.Is(err, ErrNotFound) {
			t.Fatalf("the second copy: %v, want no row", err)
		}
		if types := eventTypes(t, store, first.Resource.ResourceID); !slices.Equal(types, []string{"resource.upload_deduplicated", "resource.uploaded"}) {
			t.Fatalf("events = %v, want the upload and the repeat", types)
		}
		if result := adopt(again(domain.NewID("user"))); result.Existing {
			t.Fatal("a file of another person was used")
		}
		for _, input := range []domain.AdoptResourceInput{old, first} {
			softDelete(t, store, input.Resource.ResourceID, owner, "", time.Now())
		}
		if result := adopt(again(owner)); result.Existing {
			t.Fatal("a deleted file was used")
		}
	})
}

func TestResourceLimitsCountActiveFilesOfTheirScope(t *testing.T) {
	eachResourceStore(t, func(t *testing.T, store resourceStore) {
		ctx := context.Background()
		owner, colleague, org, project := domain.NewID("user"), domain.NewID("user"), domain.NewID("org"), domain.NewID("project")
		add := func(owner, text string) string {
			t.Helper()
			input := newFile(owner, text)
			input.Resource.OwnerOrgID, input.Resource.ProjectID = org, project
			if _, err := store.AdoptResource(ctx, input); err != nil {
				t.Fatal(err)
			}
			return input.Resource.ResourceID
		}
		add(owner, "1234")
		add(colleague, "12345")
		softDelete(t, store, add(owner, "deleted files do not count"), owner, org, time.Now())

		for _, scope := range []struct {
			name, id  string
			resources int
			bytes     int64
		}{{"user", owner, 1, 4}, {"org", org, 2, 9}, {"project", project, 2, 9}} {
			t.Run(scope.name, func(t *testing.T) {
				request := domain.ResourceRequest{ProjectID: project, Resources: 1, Bytes: 6}
				limit := domain.ResourceLimit{ScopeType: scope.name, ScopeID: scope.id, MaxResources: scope.resources + 1, MaxBytes: scope.bytes + 6}
				if err := store.CheckResourceLimits(ctx, []domain.ResourceLimit{limit}, request); err != nil {
					t.Fatalf("a file that just fits: %v", err)
				}
				input := newFile(owner, "123456")
				input.Resource.OwnerOrgID, input.Resource.ProjectID = org, project
				for _, limit := range []domain.ResourceLimit{
					{ScopeType: scope.name, ScopeID: scope.id, MaxResources: scope.resources},
					{ScopeType: scope.name, ScopeID: scope.id, MaxBytes: scope.bytes + 5},
				} {
					want := domain.ResourceQuotaError{
						ScopeType: scope.name, ScopeID: scope.id, ProjectID: project,
						LimitResources: limit.MaxResources, CurrentResources: scope.resources,
						LimitBytes: limit.MaxBytes, CurrentBytes: scope.bytes, RequestedBytes: 6,
					}
					input.Limits = []domain.ResourceLimit{limit}
					_, adoptErr := store.AdoptResource(ctx, input)
					for _, err := range []error{store.CheckResourceLimits(ctx, input.Limits, request), adoptErr} {
						var refusal *domain.ResourceQuotaError
						if !errors.As(err, &refusal) || *refusal != want {
							t.Fatalf("limit %+v: %+v, want %+v", limit, err, want)
						}
					}
				}
				if _, err := store.GetResourceForOwner(ctx, input.Resource.ResourceID, owner, org); !errors.Is(err, ErrNotFound) {
					t.Fatalf("the refused file: %v, want no row", err)
				}
			})
		}
	})
}

// Every upload of an organization with a limit adds up what the organization keeps. That must not read all files.
func TestPostgresAddsUpAnOrganizationFromAnIndex(t *testing.T) {
	t.Parallel()

	store := newPostgresTestStore(t)
	tx, err := store.pool.Begin(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = tx.Rollback(context.WithoutCancel(t.Context())) }()
	// So few files are read fastest without any index.
	if _, err := tx.Exec(t.Context(), `SET LOCAL enable_seqscan = off`); err != nil {
		t.Fatal(err)
	}
	rows, err := tx.Query(t.Context(), `EXPLAIN `+resourcesKeptSQL(resourceScopeColumns["org"]), "lab")
	if err != nil {
		t.Fatal(err)
	}
	plan, err := pgx.CollectRows(rows, pgx.RowTo[string])
	if err != nil {
		t.Fatal(err)
	}
	if text := strings.Join(plan, "\n"); !strings.Contains(text, "Index Only Scan using control_resources_org_active_idx") {
		t.Fatalf("plan:\n%s", text)
	}
}

func TestARestoredFileHasToFit(t *testing.T) {
	eachResourceStore(t, func(t *testing.T, store resourceStore) {
		ctx := context.Background()
		owner, project := domain.NewID("user"), domain.NewID("project")
		deleted, kept := newFile(owner, "123456"), newFile(owner, "1234")
		deleted.Resource.ProjectID = project
		for _, input := range []domain.AdoptResourceInput{deleted, kept} {
			if _, err := store.AdoptResource(ctx, input); err != nil {
				t.Fatal(err)
			}
		}
		id := deleted.Resource.ResourceID
		softDelete(t, store, id, owner, "", time.Now())
		restore := func(maxBytes int64) error {
			_, err := store.RestoreResourceForUserWithEvent(ctx, domain.ResourceLifecycleMutationInput{
				ResourceID: id, OwnerUserID: owner, Limits: []domain.ResourceLimit{{ScopeType: "user", ScopeID: owner, MaxBytes: maxBytes}},
			})
			return err
		}
		want := domain.ResourceQuotaError{
			ScopeType: "user", ScopeID: owner, ProjectID: project, CurrentResources: 1, LimitBytes: 9, CurrentBytes: 4, RequestedBytes: 6,
		}
		var refusal *domain.ResourceQuotaError
		if err := restore(9); !errors.As(err, &refusal) || *refusal != want {
			t.Fatalf("a file that does not fit = %+v, want %+v", err, want)
		}
		if file, err := store.GetResourceForOwner(ctx, id, owner, ""); err != nil || file.Status != domain.ResourceStatusDeleted {
			t.Fatalf("the refused file = %+v, %v, want it deleted", file, err)
		}
		if err := restore(10); err != nil {
			t.Fatalf("a file that just fits: %v", err)
		}
		if types := eventTypes(t, store, id); !slices.Equal(types, []string{"resource.deleted", "resource.restored", "resource.uploaded"}) {
			t.Fatalf("events = %v, want one for the restored file", types)
		}
	})
}

func TestFilesThatFinishTogether(t *testing.T) {
	const files = 8
	together := func(change func(index int) error) []error {
		errs := make([]error, files)
		var wait sync.WaitGroup
		for index := range files {
			wait.Go(func() { errs[index] = change(index) })
		}
		wait.Wait()
		return errs
	}
	accepted := func(t *testing.T, errs []error) (count int) {
		t.Helper()
		for _, err := range errs {
			var refusal *domain.ResourceQuotaError
			if err == nil {
				count++
			} else if !errors.As(err, &refusal) {
				t.Fatal(err)
			}
		}
		return count
	}
	eachResourceStore(t, func(t *testing.T, store resourceStore) {
		ctx := context.Background()
		t.Run("cannot pass a limit", func(t *testing.T) {
			// The files belong to different people, so only the project makes them wait for each other.
			project := domain.NewID("project")
			limits := []domain.ResourceLimit{{ScopeType: "project", ScopeID: project, MaxResources: 3}}
			inputs := make([]domain.AdoptResourceInput, files)
			for index := range inputs {
				inputs[index] = newFile(domain.NewID("user"), strconv.Itoa(index))
				inputs[index].Resource.ProjectID = project
			}
			entered := accepted(t, together(func(index int) error {
				input := inputs[index]
				input.Limits = limits
				_, err := store.AdoptResource(ctx, input)
				return err
			}))
			if entered != 3 {
				t.Fatalf("%d files were entered, the limit is 3", entered)
			}

			for _, input := range inputs {
				if _, err := store.AdoptResource(ctx, input); err != nil {
					t.Fatal(err)
				}
				softDelete(t, store, input.Resource.ResourceID, input.Resource.OwnerUserID, "", time.Now())
			}
			restored := accepted(t, together(func(index int) error {
				_, err := store.RestoreResourceForUserWithEvent(ctx, domain.ResourceLifecycleMutationInput{
					ResourceID: inputs[index].Resource.ResourceID, OwnerUserID: inputs[index].Resource.OwnerUserID, Limits: limits,
				})
				return err
			}))
			if restored != 3 {
				t.Fatalf("%d files were restored, the limit is 3", restored)
			}
		})
		t.Run("do not become duplicates", func(t *testing.T) {
			owner := domain.NewID("user")
			results := make([]domain.AdoptResourceResult, files)
			errs := together(func(index int) (err error) {
				input := newFile(owner, "the same")
				input.DuplicateEvent = &domain.AppendResourceEventInput{EventType: "resource.upload_deduplicated"}
				results[index], err = store.AdoptResource(ctx, input)
				return err
			})
			for index, result := range results {
				if errs[index] != nil || result.Resource.ResourceID != results[0].Resource.ResourceID {
					t.Fatalf("file %d = %+v, %v, want one file for all", index, result, errs[index])
				}
			}
		})
	})
}

func TestAFileRemembersWhoCouldReadIt(t *testing.T) {
	eachResourceStore(t, func(t *testing.T, store resourceStore) {
		ctx := context.Background()
		owner := domain.NewID("user")
		file := newFile(owner, "shared")
		id := file.Resource.ResourceID
		if _, err := store.AdoptResource(ctx, file); err != nil {
			t.Fatal(err)
		}
		folder, err := store.CreateResourceCollection(ctx, domain.CreateResourceCollectionInput{OwnerUserID: owner, Name: "Maps"})
		if err != nil {
			t.Fatal(err)
		}
		var grant domain.ResourceShareGrantRecord
		var folderGrant domain.ResourceCollectionShareGrantRecord
		shareFolder := func(at time.Time) error {
			shared, err := store.CreateResourceCollectionShareGrant(ctx, domain.CreateResourceCollectionShareGrantInput{
				CollectionID: folder.CollectionID, OwnerUserID: owner, GranteeUserID: "eve", CreatedAt: at,
			})
			folderGrant = shared.Grant
			return err
		}
		add := func(at time.Time) error {
			_, err := store.AddResourcesToCollection(ctx, domain.AddResourcesToCollectionInput{
				CollectionID: folder.CollectionID, OwnerUserID: owner, ResourceIDs: []string{id}, AddedAt: at,
			})
			return err
		}
		start := domain.Now().Truncate(time.Microsecond)
		for step, change := range []struct {
			event, reader, source string
			do                    func(at time.Time) error
		}{
			{"resource.shared", "bob", "", func(at time.Time) (err error) {
				grant, err = store.CreateResourceShareGrant(ctx, domain.CreateResourceShareGrantInput{
					ResourceID: id, OwnerUserID: owner, GranteeUserID: "bob", CreatedAt: at,
				})
				return err
			}},
			{"resource.share_revoked", "bob", "", func(at time.Time) error {
				_, err := store.RevokeResourceShareGrant(ctx, domain.RevokeResourceShareGrantInput{
					ResourceID: id, GrantID: grant.GrantID, OwnerUserID: owner, RevokedAt: at,
				})
				return err
			}},
			{"resource.shared", "eve", "resource_collection_share_inherited", func(at time.Time) error {
				return errors.Join(shareFolder(at), add(at))
			}},
			{"resource.share_revoked", "eve", "resource_collection_membership", func(at time.Time) error {
				_, err := store.RemoveResourcesFromCollection(ctx, domain.RemoveResourcesFromCollectionInput{
					CollectionID: folder.CollectionID, OwnerUserID: owner, ResourceIDs: []string{id}, RemovedAt: at,
				})
				return err
			}},
			{"resource.shared", "eve", "resource_collection_share_inherited", add},
			{"resource.share_revoked", "eve", "resource_collection_share", func(at time.Time) error {
				_, err := store.RevokeResourceCollectionShareGrant(ctx, folder.CollectionID, folderGrant.GrantID, owner, "", at)
				return err
			}},
			{"resource.shared", "eve", "resource_collection_share", shareFolder},
		} {
			at := start.Add(time.Duration(step+1) * time.Minute)
			if err := change.do(at); err != nil {
				t.Fatalf("step %d: %v", step, err)
			}
			events, err := store.ListResourceEvents(ctx, id, 100)
			events = slices.DeleteFunc(events, func(event domain.ResourceEventRecord) bool { return event.Metadata["grantee_user_id"] == nil })
			if err != nil || len(events) != step+1 {
				t.Fatalf("step %d: events = %+v, %v, want one more", step, events, err)
			}
			event := events[0]
			if event.EventType != change.event || !event.TS.Equal(at) || event.ActorUserID != owner || event.Metadata["grantee_user_id"] != change.reader {
				t.Fatalf("step %d: event = %+v, want %+v at %v", step, event, change, at)
			}
			if change.source != "" && (event.Metadata["source"] != change.source || event.Metadata["collection_name"] != "Maps" ||
				event.Metadata["collection_share_grant_id"] != folderGrant.GrantID) {
				t.Fatalf("step %d: event = %+v, want the folder and why", step, event)
			}
		}
	})
}

func TestAnUpdatedFileRemembersWhatChanged(t *testing.T) {
	eachResourceStore(t, func(t *testing.T, store resourceStore) {
		ctx, ann := t.Context(), domain.NewID("ann")
		file := newFile(ann, "a scene of "+ann)
		file.Resource.Metadata = domain.JSONMap{"site": "A", "cohort": "NPH", "tags": []string{"raw"}}
		if _, err := store.AdoptResource(ctx, file); err != nil {
			t.Fatal(err)
		}
		id, revision, at := file.Resource.ResourceID, 0, domain.Now().Add(time.Hour).Truncate(time.Microsecond)
		update := domain.UpdateResourceInput{
			ResourceID: id, UserID: ann, OrgID: "lab", OriginalName: " scene.ply ", Source: "test", UpdatedAt: at,
			Patch: domain.JSONMap{"site": "B", "tags": []string{"checked"}}, ExpectedSourceSHA256: file.Resource.SHA256,
			Scene3dExpectedRevision: &revision, SelectionExpectedRevisions: map[string]int{"c0:t0": revision},
		}
		maps.Copy(update.Patch, scene3dCalibrationPatch(file.Resource.SHA256, 1, 0.5))
		maps.Copy(update.Patch, viewerCalibrationPatch(file.Resource.SHA256, 1, 100))

		if _, err := store.UpdateResourceForUser(ctx, update); err != nil {
			t.Fatal(err)
		}
		asUpdated := func(after string) {
			t.Helper()
			got, err := store.GetResourceForOwner(ctx, id, ann, "")
			if err != nil {
				t.Fatal(err)
			}
			if got.OriginalName != "scene.ply" || got.Metadata["site"] != "B" || got.Metadata["cohort"] != "NPH" ||
				got.Metadata["ultra_scene3d_calibration_v1"] == nil || !slices.Equal(got.Tags, []string{"checked"}) || !got.UpdatedAt.Equal(at) {
				t.Fatalf("file after %s = %+v", after, got)
			}
			want := []string{
				"resource.metadata_updated", "resource.renamed", "resource.scene3d_calibration_updated", "resource.uploaded",
				"resource.viewer_calibration_updated",
			}
			if events := eventTypes(t, store, id); !slices.Equal(events, want) {
				t.Fatalf("events after %s = %v, want %v", after, events, want)
			}
		}
		asUpdated("the update")

		if same, err := store.UpdateResourceForUser(ctx, domain.UpdateResourceInput{ResourceID: id, UserID: ann, OriginalName: "scene.ply"}); err != nil || same.OriginalName != "scene.ply" {
			t.Fatalf("an update without a change = %+v, %v", same, err)
		}
		asUpdated("an update without a change")
		if _, err := store.UpdateResourceForUser(ctx, update); !errors.Is(err, ErrConflict) {
			t.Fatalf("a calibration of an old revision = %v, want a conflict", err)
		}
		if _, err := store.UpdateResourceForUser(ctx, domain.UpdateResourceInput{ResourceID: id, UserID: "bob", OriginalName: "mine.ply"}); !errors.Is(err, ErrNotFound) {
			t.Fatalf("an update by somebody else = %v, want not found", err)
		}
		if _, ok := store.(*PostgresStore); ok {
			// The database cannot store a zero byte, so the event is refused and the name with it.
			if _, err := store.UpdateResourceForUser(ctx, domain.UpdateResourceInput{ResourceID: id, UserID: ann, OriginalName: "lost.ply", Source: "\x00"}); err == nil {
				t.Fatal("an event with a zero byte was stored")
			}
		}
		asUpdated("the refused updates")

		softDelete(t, store, id, ann, "", at)
		if _, err := store.UpdateResourceForUser(ctx, domain.UpdateResourceInput{ResourceID: id, UserID: ann, OriginalName: "late.ply"}); !errors.Is(err, ErrNotFound) {
			t.Fatalf("an update of a deleted file = %v, want not found", err)
		}
	})
}
