package store

import (
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func isTerminalRunStatus(status domain.RunStatus) bool {
	return status == domain.RunStatusSucceeded ||
		status == domain.RunStatusFailed ||
		status == domain.RunStatusCanceled
}

func isInternalRunMetadata(metadata domain.JSONMap) bool {
	if metadata == nil {
		return false
	}
	if internal, ok := metadata["internal"].(bool); ok && internal {
		return true
	}
	if visible, ok := metadata["visible_in_thread"].(bool); ok && !visible {
		return true
	}
	return false
}

// RunEventAppendOutcome reports what a conditional event append did.
type RunEventAppendOutcome int

const (
	// RunEventAppendOutcomeDropped: no duplicate exists and the run is
	// missing or terminal; nothing was written.
	RunEventAppendOutcomeDropped RunEventAppendOutcome = iota
	// RunEventAppendOutcomeAppended: the event was inserted.
	RunEventAppendOutcomeAppended
	// RunEventAppendOutcomeDuplicate: an event with this ID already exists;
	// the stored record is returned and nothing was written.
	RunEventAppendOutcomeDuplicate
)

// runHistorySnippetChars bounds the response excerpt returned per episodic hit.
const runHistorySnippetChars = 600

// runHistorySearchTerms splits an episodic query into up to 10 lowercase terms.
// Empty result means "no keyword filter" (recency-only).
func runHistorySearchTerms(query string) []string {
	terms := make([]string, 0, 10)
	for _, field := range strings.Fields(strings.ToLower(query)) {
		terms = append(terms, firstRunes(field, 64))
		if len(terms) >= 10 {
			break
		}
	}
	return terms
}
