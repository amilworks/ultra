package store

import (
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// newThreadMessages prepares the messages that one call adds to a thread, for
// the run it starts or, with runID "", for a new thread. The messages are read
// back by time, so each is a microsecond later than the one before it, the
// smallest step PostgreSQL stores.
func newThreadMessages(threadID string, runID string, messages []domain.ThreadMessage, now time.Time) []domain.ThreadMessage {
	stored := make([]domain.ThreadMessage, 0, len(messages))
	for index, message := range messages {
		message.MessageID = domain.NewID("msg")
		message.ThreadID = threadID
		message.RunID = threadMessageRunID(message, runID)
		message.CreatedAt = now.Add(time.Duration(index) * time.Microsecond)
		message.Metadata = mapOrEmpty(message.Metadata)
		stored = append(stored, message)
	}
	return stored
}

func threadMessageRunID(message domain.ThreadMessage, currentRunID string) string {
	if message.RunID != "" && currentRunID != "" {
		return message.RunID
	}
	if strings.EqualFold(message.Role, "user") {
		return currentRunID
	}
	return ""
}
