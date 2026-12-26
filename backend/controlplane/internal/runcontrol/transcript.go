package runcontrol

import (
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func priorRunIDsFromMessages(messages []domain.ThreadMessage) []string {
	seen := map[string]bool{}
	runIDs := make([]string, 0)
	for index := len(messages) - 1; index >= 0; index-- {
		runID := strings.TrimSpace(messages[index].RunID)
		if runID == "" || seen[runID] {
			continue
		}
		seen[runID] = true
		runIDs = append(runIDs, runID)
	}
	return runIDs
}

func copyMessages(values []domain.ThreadMessage) []domain.ThreadMessage {
	return append([]domain.ThreadMessage(nil), values...)
}

func assignPriorAssistantRunIDs(messages []domain.ThreadMessage, priorRunID string) []domain.ThreadMessage {
	if strings.TrimSpace(priorRunID) == "" {
		return messages
	}
	for index := range messages {
		if messages[index].RunID != "" {
			continue
		}
		if strings.EqualFold(strings.TrimSpace(messages[index].Role), "assistant") {
			messages[index].RunID = priorRunID
		}
	}
	return messages
}

func sameTranscriptMessage(left domain.ThreadMessage, right domain.ThreadMessage) bool {
	leftRole := strings.TrimSpace(left.Role)
	rightRole := strings.TrimSpace(right.Role)
	if !strings.EqualFold(leftRole, rightRole) {
		return false
	}
	if strings.EqualFold(leftRole, "assistant") {
		return true
	}
	return left.Content == right.Content
}
