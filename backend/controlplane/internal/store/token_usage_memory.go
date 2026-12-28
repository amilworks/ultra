package store

import (
	"context"
	"sort"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func (s *MemoryStore) RecordRunTokenUsage(ctx context.Context, input domain.RecordRunTokenUsageInput) (domain.RunTokenUsageRecord, bool, error) {
	_ = ctx
	runID := strings.TrimSpace(input.RunID)
	usageEventID := strings.TrimSpace(input.UsageEventID)
	userID := strings.TrimSpace(input.UserID)
	if runID == "" || usageEventID == "" || userID == "" {
		return domain.RunTokenUsageRecord{}, false, nil
	}
	totalTokens := input.TotalTokens
	if totalTokens <= 0 {
		totalTokens = input.InputTokens + input.OutputTokens
	}
	if totalTokens <= 0 && input.InputTokens <= 0 && input.OutputTokens <= 0 {
		return domain.RunTokenUsageRecord{}, false, nil
	}
	now := input.OccurredAt
	if now.IsZero() {
		now = domain.Now()
	}
	day := tokenUsageBucketDay(input.Day, now)
	key := runTokenUsageKey(runID, usageEventID)
	s.mu.Lock()
	defer s.mu.Unlock()
	if existing, ok := s.runTokenUsage[key]; ok {
		return existing, false, nil
	}
	record := domain.RunTokenUsageRecord{
		RunID:        runID,
		UsageEventID: usageEventID,
		UserID:       userID,
		Model:        strings.TrimSpace(input.Model),
		Day:          day,
		InputTokens:  input.InputTokens,
		OutputTokens: input.OutputTokens,
		TotalTokens:  totalTokens,
		OccurredAt:   now,
		CreatedAt:    now,
	}
	s.runTokenUsage[key] = record
	s.addUserTokenUsageLocked(userID, day, input.InputTokens, input.OutputTokens, totalTokens, 0, now)
	return record, true, nil
}

func (s *MemoryStore) FinalizeRunTokenUsage(ctx context.Context, input domain.FinalizeRunTokenUsageInput) (domain.RunTokenUsageSummary, bool, error) {
	_ = ctx
	runID := strings.TrimSpace(input.RunID)
	if runID == "" {
		return domain.RunTokenUsageSummary{}, false, nil
	}
	completedAt := input.CompletedAt
	if completedAt.IsZero() {
		completedAt = domain.Now()
	}
	day := completedAt.UTC().Truncate(24 * time.Hour)
	s.mu.Lock()
	defer s.mu.Unlock()
	summary := domain.RunTokenUsageSummary{RunID: runID, Day: day}
	for _, record := range s.runTokenUsage {
		if record.RunID != runID {
			continue
		}
		if summary.UserID == "" {
			summary.UserID = record.UserID
		}
		if summary.Model == "" {
			summary.Model = record.Model
		}
		summary.InputTokens += record.InputTokens
		summary.OutputTokens += record.OutputTokens
		summary.TotalTokens += record.TotalTokens
	}
	if summary.UserID == "" || (summary.TotalTokens <= 0 && summary.InputTokens <= 0 && summary.OutputTokens <= 0) {
		return summary, false, nil
	}
	if s.runTokenUsageFinalized[runID] {
		summary.Finalized = true
		return summary, false, nil
	}
	s.runTokenUsageFinalized[runID] = true
	s.addUserTokenUsageLocked(summary.UserID, day, 0, 0, 0, 1, completedAt)
	summary.Finalized = true
	return summary, true, nil
}

func runTokenUsageKey(runID string, usageEventID string) string {
	return runID + "\x00" + usageEventID
}

func (s *MemoryStore) addUserTokenUsageLocked(userID string, day time.Time, inputTokens int64, outputTokens int64, totalTokens int64, runCount int64, now time.Time) {
	dayKey := day.Format("2006-01-02")
	byDay, ok := s.tokenUsageDaily[userID]
	if !ok {
		byDay = map[string]*domain.UserTokenUsageDaily{}
		s.tokenUsageDaily[userID] = byDay
	}
	daily, ok := byDay[dayKey]
	if !ok {
		daily = &domain.UserTokenUsageDaily{Day: day}
		byDay[dayKey] = daily
	}
	daily.InputTokens += inputTokens
	daily.OutputTokens += outputTokens
	daily.TotalTokens += totalTokens
	daily.RunCount += runCount

	lifetime := s.tokenUsageLifetime[userID]
	lifetime.UserID = userID
	lifetime.InputTokens += inputTokens
	lifetime.OutputTokens += outputTokens
	lifetime.TotalTokens += totalTokens
	if daily.TotalTokens > lifetime.PeakDailyTotal {
		lifetime.PeakDailyTotal = daily.TotalTokens
	}
	lastActive := day
	lifetime.LastActiveDay = &lastActive
	lifetime.UpdatedAt = now
	s.tokenUsageLifetime[userID] = lifetime
}

func (s *MemoryStore) GetUserTokenUsageStats(ctx context.Context, userID string) (domain.UserTokenUsageStats, error) {
	_ = ctx
	userID = strings.TrimSpace(userID)
	if userID == "" {
		return domain.UserTokenUsageStats{}, nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	stats, ok := s.tokenUsageLifetime[userID]
	if !ok {
		return domain.UserTokenUsageStats{UserID: userID}, nil
	}
	if stats.LastActiveDay != nil {
		day := *stats.LastActiveDay
		stats.LastActiveDay = &day
	}
	return stats, nil
}

func (s *MemoryStore) ListUserTokenUsageDaily(ctx context.Context, userID string, since time.Time) ([]domain.UserTokenUsageDaily, error) {
	_ = ctx
	userID = strings.TrimSpace(userID)
	if userID == "" {
		return []domain.UserTokenUsageDaily{}, nil
	}
	sinceDay := since.UTC().Truncate(24 * time.Hour)
	s.mu.RLock()
	defer s.mu.RUnlock()
	byDay := s.tokenUsageDaily[userID]
	daily := make([]domain.UserTokenUsageDaily, 0, len(byDay))
	for _, record := range byDay {
		if record.Day.Before(sinceDay) {
			continue
		}
		daily = append(daily, *record)
	}
	sort.Slice(daily, func(i, j int) bool {
		return daily[i].Day.Before(daily[j].Day)
	})
	return daily, nil
}

func (s *MemoryStore) GetUserLongestRunSeconds(ctx context.Context, userID string) (int64, error) {
	_ = ctx
	userID = strings.TrimSpace(userID)
	if userID == "" {
		return 0, nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	var longest int64
	for _, run := range s.runs {
		if run.UserID != userID || run.StartedAt == nil || run.CompletedAt == nil {
			continue
		}
		if run.CompletedAt.Before(*run.StartedAt) {
			continue
		}
		seconds := int64(run.CompletedAt.Sub(*run.StartedAt).Seconds())
		if seconds > longest {
			longest = seconds
		}
	}
	return longest, nil
}
