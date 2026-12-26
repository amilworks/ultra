package domain

import (
	"testing"
	"time"
)

func TestWeekStartIsTheMondayInUTC(t *testing.T) {
	t.Parallel()

	monday := time.Date(2026, 6, 22, 0, 0, 0, 0, time.UTC)
	newYork := time.FixedZone("UTC-4", -4*60*60)
	for _, at := range []time.Time{
		monday,
		time.Date(2026, 6, 26, 23, 0, 0, 0, time.UTC),
		time.Date(2026, 6, 28, 23, 59, 59, 0, time.UTC),
		time.Date(2026, 6, 21, 21, 0, 0, 0, newYork),
	} {
		if got := WeekStart(at); !got.Equal(monday) {
			t.Errorf("WeekStart(%v) = %v, want %v", at, got, monday)
		}
	}
}
