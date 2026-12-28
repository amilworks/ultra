// Package resources holds the rules for people's files: how a file is stored and what happens to it later.
package resources

import (
	"context"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// Store is what the service needs from the database.
type Store interface {
	CloseIdleUploadSessions(ctx context.Context, sessionIDs []string, idle time.Duration) (map[string]string, error)
	ListUploadedFiles(ctx context.Context, sessionID string) ([]domain.UploadedFile, error)
}

var (
	_ Store = (*store.PostgresStore)(nil)
	_ Store = (*store.MemoryStore)(nil)
)

// Service applies the rules. HTTP handlers decode a request, call it and encode the answer.
type Service struct {
	root  string
	store Store
}

// New returns the service for the files under root.
func New(root string, store Store) *Service {
	return &Service{root: root, store: store}
}
