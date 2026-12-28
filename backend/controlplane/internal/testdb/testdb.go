// Package testdb gives tests the PostgreSQL and NATS servers they run against.
package testdb

import (
	"context"
	"os"
	"strings"
	"testing"

	"github.com/jackc/pgx/v5/pgxpool"
)

const (
	databaseVariable = "ULTRA_CONTROL_TEST_DATABASE_URL"
	natsVariable     = "ULTRA_CONTROL_TEST_NATS_URL"
	// Set to 1 where the servers must be there, as in CI: a test without its server then fails.
	requireVariable = "ULTRA_CONTROL_TEST_REQUIRE_SERVICES"
)

// Pool returns connections to the test database, closed when the test ends. The schema is the caller's part.
func Pool(t testing.TB) *pgxpool.Pool {
	t.Helper()
	pool, err := pgxpool.New(context.Background(), DatabaseURL(t))
	if err != nil {
		t.Fatalf("connect to the test database: %v", err)
	}
	t.Cleanup(pool.Close)
	return pool
}

// DatabaseURL returns the address of the test database, for a test that opens its own connections.
func DatabaseURL(t testing.TB) string {
	t.Helper()
	return address(t, databaseVariable)
}

// NATSURL returns the address of the test NATS server.
func NATSURL(t testing.TB) string {
	t.Helper()
	return address(t, natsVariable)
}

func address(t testing.TB, variable string) string {
	t.Helper()
	value := strings.TrimSpace(os.Getenv(variable))
	switch {
	case value != "":
		return value
	case os.Getenv(requireVariable) == "1":
		t.Fatalf("%s is not set, and %s=1 asks for it", variable, requireVariable)
	default:
		t.Skipf("%s is not set", variable)
	}
	return ""
}
