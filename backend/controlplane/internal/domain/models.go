package domain

import (
	"crypto/rand"
	"encoding/hex"
	"strings"
	"time"
)

type JSONMap map[string]any

func NewID(prefix string) string {
	var bytes [16]byte
	if _, err := rand.Read(bytes[:]); err != nil {
		return strings.TrimSuffix(prefix, "_") + "_" + time.Now().UTC().Format("20060102150405.000000000")
	}
	return strings.TrimSuffix(prefix, "_") + "_" + hex.EncodeToString(bytes[:])
}

func Now() time.Time {
	return time.Now().UTC()
}

// DayStart is the midnight, in UTC, of the day at falls in.
func DayStart(at time.Time) time.Time {
	return at.UTC().Truncate(24 * time.Hour)
}

// WeekStart is the midnight, in UTC, of the Monday that begins the week at falls in. It
// agrees with date_trunc('week', ...) of PostgreSQL.
func WeekStart(at time.Time) time.Time {
	day := DayStart(at)
	return day.AddDate(0, 0, -((int(day.Weekday()) + 6) % 7))
}
