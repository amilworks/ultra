package store

import (
	"slices"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// How many records a list returns when the caller names no limit.
const (
	accountPageSize              = 250 // organizations, users and workers
	threadPageSize               = 100 // conversations and runs
	runRecordPageSize            = 500 // events and artifacts of a run
	runHistoryPageSize           = 20  // and never more
	resourcePageSize             = 200 // files, folders, their shares and events
	resourceScanPageSize         = 1000
	lifecycleFencePageSize       = 100
	defaultThreadMessagePageSize = 30
)

// pageOf returns the asked part of records, as LIMIT and OFFSET do in
// PostgreSQL. No limit means fallback records, never all of them.
func pageOf[T any](records []T, limit int, offset int, fallback int) []T {
	if limit <= 0 {
		limit = fallback
	}
	start := min(max(offset, 0), len(records))
	return records[start : start+min(limit, len(records)-start)]
}

// sortNewestFirst orders records by time, the newest first. The id decides
// between equal times, so that no record is on two pages or on none.
func sortNewestFirst[T any](records []T, key func(T) (time.Time, string)) {
	slices.SortFunc(records, func(a T, b T) int {
		timeA, idA := key(a)
		timeB, idB := key(b)
		if order := timeB.Compare(timeA); order != 0 {
			return order
		}
		return strings.Compare(idA, idB)
	})
}

// pageThreadMessagesTail returns the most-recent `limit` messages from an ascending message slice,
// ending just BEFORE `beforeMessageID` (exclusive) — i.e. the "load earlier" page for infinite
// scroll-up. The page is returned in ascending (chronological) order, plus whether older messages
// remain before it. An empty beforeMessageID pages the newest tail. The API contract (limit +
// before-cursor + hasMore) is keyset-friendly, so the in-memory slice here can be swapped for a
// keyset DB query without changing callers once threads grow large enough to warrant it.
func pageThreadMessagesTail(
	all []domain.ThreadMessage,
	beforeMessageID string,
	limit int,
) (page []domain.ThreadMessage, hasMore bool) {
	if limit <= 0 {
		limit = defaultThreadMessagePageSize
	}
	end := len(all)
	if beforeMessageID != "" {
		for i := range all {
			if all[i].MessageID == beforeMessageID {
				end = i
				break
			}
		}
	}
	start := end - limit
	hasMore = start > 0
	if start < 0 {
		start = 0
	}
	page = append([]domain.ThreadMessage(nil), all[start:end]...)
	return page, hasMore
}
