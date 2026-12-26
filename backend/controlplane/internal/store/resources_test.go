package store

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"maps"
	"slices"
	"strconv"
	"sync"
	"testing"
	"time"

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
	SoftDeleteResourceForUser(context.Context, string, string, string, time.Time) (domain.ResourceRecord, error)
	RestoreResourceForUserWithEvent(context.Context, domain.ResourceLifecycleMutationInput) (domain.ResourceLifecycleMutationResult, error)
	ListResourceEvents(context.Context, string, int) ([]domain.ResourceEventRecord, error)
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
		if _, err := store.SoftDeleteResourceForUser(ctx, input.Resource.ResourceID, owner, "", time.Now()); err != nil {
			t.Fatal(err)
		}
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
			if _, err := store.SoftDeleteResourceForUser(ctx, input.Resource.ResourceID, owner, "", time.Now()); err != nil {
				t.Fatal(err)
			}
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
		if _, err := store.SoftDeleteResourceForUser(ctx, add(owner, "deleted files do not count"), owner, org, time.Now()); err != nil {
			t.Fatal(err)
		}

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
		if _, err := store.SoftDeleteResourceForUser(ctx, id, owner, "", time.Now()); err != nil {
			t.Fatal(err)
		}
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
		if types := eventTypes(t, store, id); !slices.Equal(types, []string{"resource.restored", "resource.uploaded"}) {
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
				if _, err := store.SoftDeleteResourceForUser(ctx, input.Resource.ResourceID, input.Resource.OwnerUserID, "", time.Now()); err != nil {
					t.Fatal(err)
				}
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
