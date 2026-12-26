package store

import (
	"context"
	"maps"
	"os"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/jackc/pgx/v5/pgxpool"
)

type resourceStore interface {
	CreateUploadSession(context.Context, domain.CreateUploadSessionInput) (domain.UploadSessionRecord, error)
	GetUploadSessionForUser(context.Context, string, string, string) (domain.UploadSessionRecord, error)
	CloseIdleUploadSessions(context.Context, []string, time.Duration) (map[string]string, error)
}

// eachResourceStore runs a test against the in-memory store and, where a database is set, PostgreSQL.
func eachResourceStore(t *testing.T, test func(t *testing.T, store resourceStore)) {
	t.Run("memory", func(t *testing.T) { test(t, NewMemoryStore()) })
	t.Run("postgres", func(t *testing.T) {
		dsn := os.Getenv("ULTRA_CONTROL_TEST_DATABASE_URL")
		if dsn == "" {
			t.Skip("ULTRA_CONTROL_TEST_DATABASE_URL is not set")
		}
		pool, err := pgxpool.New(context.Background(), dsn)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(pool.Close)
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
