package store

import (
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// A deleted file can be restored for this long.
const defaultResourceRetention = 30 * 24 * time.Hour

func uniqueTrimmedStrings(values []string) []string {
	seen := map[string]struct{}{}
	out := make([]string, 0, len(values))
	for _, value := range values {
		value = strings.TrimSpace(value)
		if value == "" {
			continue
		}
		if _, ok := seen[value]; ok {
			continue
		}
		seen[value] = struct{}{}
		out = append(out, value)
	}
	return out
}

func textOr(value string, fallback string) string {
	if value = strings.TrimSpace(value); value != "" {
		return value
	}
	return strings.TrimSpace(fallback)
}

func timeOr(value time.Time, fallback time.Time) time.Time {
	if value.IsZero() {
		return fallback.UTC()
	}
	return value.UTC()
}

// firstRunes cuts text to at most count characters, never inside one.
func firstRunes(text string, count int) string {
	for index := range text {
		if count == 0 {
			return text[:index]
		}
		count--
	}
	return text
}

func mapOrEmpty(value domain.JSONMap) domain.JSONMap {
	if value == nil {
		return domain.JSONMap{}
	}
	return value
}

func cloneJSONMap(value domain.JSONMap) domain.JSONMap {
	if value == nil {
		return domain.JSONMap{}
	}
	out := make(domain.JSONMap, len(value))
	for key, item := range value {
		out[key] = item
	}
	return out
}

func normalizeEmail(email string) string {
	return strings.ToLower(strings.TrimSpace(email))
}

func normalizeOrgID(orgID string) string {
	return strings.ToLower(strings.TrimSpace(orgID))
}

func tokenUsageBucketDay(day time.Time, occurredAt time.Time) time.Time {
	if day.IsZero() {
		if occurredAt.IsZero() {
			occurredAt = domain.Now()
		}
		return occurredAt.UTC().Truncate(24 * time.Hour)
	}
	return day.UTC().Truncate(24 * time.Hour)
}

func leaseNow(now time.Time) time.Time {
	if now.IsZero() {
		return domain.Now()
	}
	return now.UTC()
}

func positiveLeaseTTL(ttl time.Duration) time.Duration {
	if ttl <= 0 {
		return time.Minute
	}
	return ttl
}
