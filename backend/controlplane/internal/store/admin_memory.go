package store

import (
	"cmp"
	"context"
	"maps"
	"slices"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// The counts behind the admin screens. PostgresStore makes each of them with a grouped
// query; admin_test.go holds the two together.

// AdminUserMessageStats counts the messages in each user's threads.
func (s *MemoryStore) AdminUserMessageStats(ctx context.Context, since24h, since7d, since30d time.Time) ([]domain.AdminUserMessageStats, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	windows := adminWindows{since24h, since7d, since30d}
	users := map[string]domain.AdminUserMessageStats{}
	for threadID, messages := range s.messages {
		for _, message := range messages {
			userID := s.threads[threadID].UserID
			stats := users[userID]
			stats.UserID = userID
			windows.count(&stats.Messages, message.CreatedAt)
			switch strings.ToLower(message.Role) {
			case "user":
				windows.count(&stats.UserMessages, message.CreatedAt)
			case "assistant":
				windows.count(&stats.AssistantMessages, message.CreatedAt)
			}
			users[userID] = stats
		}
	}
	return slices.Collect(maps.Values(users)), nil
}

// AdminUserEventStats counts the tool calls and the artifacts in each user's runs.
func (s *MemoryStore) AdminUserEventStats(ctx context.Context, since24h, since7d, since30d time.Time) ([]domain.AdminUserEventStats, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	windows := adminWindows{since24h, since7d, since30d}
	users := map[string]domain.AdminUserEventStats{}
	for runID, events := range s.events {
		for _, event := range events {
			userID := s.runs[runID].UserID
			stats := users[userID]
			stats.UserID = userID
			switch event.EventKind {
			case domain.EventToolCallStarted:
				windows.count(&stats.ToolCalls, event.TS)
			case domain.EventArtifactCreated:
				windows.count(&stats.Artifacts, event.TS)
			default:
				continue
			}
			users[userID] = stats
		}
	}
	return slices.Collect(maps.Values(users)), nil
}

// AdminUserThreadStats counts each user's conversations.
func (s *MemoryStore) AdminUserThreadStats(ctx context.Context, since24h, since7d, since30d time.Time) ([]domain.AdminUserThreadStats, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	windows := adminWindows{since24h, since7d, since30d}
	users := map[string]domain.AdminUserThreadStats{}
	for _, thread := range s.threads {
		stats := users[thread.UserID]
		stats.UserID = thread.UserID
		windows.count(&stats.Threads, thread.CreatedAt)
		if thread.UpdatedAt.After(stats.LastActivityAt) {
			stats.LastActivityAt = thread.UpdatedAt
		}
		users[thread.UserID] = stats
	}
	return slices.Collect(maps.Values(users)), nil
}

// AdminUserRunStats counts each user's runs.
func (s *MemoryStore) AdminUserRunStats(ctx context.Context, since24h, since7d, since30d time.Time) ([]domain.AdminUserRunStats, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	windows := adminWindows{since24h, since7d, since30d}
	users := map[string]domain.AdminUserRunStats{}
	for _, run := range s.runs {
		stats := users[run.UserID]
		stats.UserID = run.UserID
		windows.count(&stats.Runs, run.CreatedAt)
		switch run.Status {
		case domain.RunStatusSucceeded:
			windows.count(&stats.Succeeded, run.CreatedAt)
		case domain.RunStatusFailed:
			windows.count(&stats.Failed, run.CreatedAt)
		}
		if !run.Status.Finished() {
			stats.Unfinished++
		}
		if run.UpdatedAt.After(stats.LastActivityAt) {
			stats.LastActivityAt = run.UpdatedAt
		}
		users[run.UserID] = stats
	}
	return slices.Collect(maps.Values(users)), nil
}

// adminWindows holds the starts of the last 24 hours, 7 days and 30 days.
type adminWindows struct{ since24h, since7d, since30d time.Time }

func (w adminWindows) count(counts *domain.AdminWindowCounts, at time.Time) {
	counts.Total++
	if !at.Before(w.since24h) {
		counts.Last24h++
	}
	if !at.Before(w.since7d) {
		counts.Last7d++
	}
	if !at.Before(w.since30d) {
		counts.Last30d++
	}
}

// AdminResourceStats sums up the files in the catalog, in all and for each owner.
func (s *MemoryStore) AdminResourceStats(ctx context.Context) (domain.AdminResourceStats, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	stats := domain.AdminResourceStats{}
	users, orgs, projects := adminOwners{}, adminOwners{}, adminOwners{}
	for _, resource := range s.resources {
		switch resource.Status {
		case "deleted":
			stats.SoftDeletedResources++
		case "active":
			stats.ActiveResources++
			stats.ActiveBytes += resource.SizeBytes
			users.add(cmp.Or(strings.TrimSpace(resource.OwnerUserID), "local-user"), resource.SizeBytes)
			orgs.add(strings.TrimSpace(resource.OwnerOrgID), resource.SizeBytes)
			projects.add(strings.TrimSpace(resource.ProjectID), resource.SizeBytes)
		}
	}
	stats.Users = slices.Collect(maps.Values(users))
	stats.Orgs = slices.Collect(maps.Values(orgs))
	stats.Projects = slices.Collect(maps.Values(projects))
	return stats, nil
}

type adminOwners map[string]domain.AdminResourceOwnerStats

func (o adminOwners) add(owner string, bytes int64) {
	if owner == "" {
		return
	}
	stats := o[owner]
	stats.Owner = owner
	stats.Uploads++
	stats.StorageBytes += bytes
	o[owner] = stats
}

// AdminUploadsByHour counts the files that arrived since a time, hour by hour.
func (s *MemoryStore) AdminUploadsByHour(ctx context.Context, since time.Time) ([]domain.AdminHourCount, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	counts := map[time.Time]int{}
	for _, resource := range s.resources {
		if !resource.CreatedAt.Before(since) {
			counts[resource.CreatedAt.UTC().Truncate(time.Hour)]++
		}
	}
	hours := []domain.AdminHourCount{}
	for _, hour := range slices.SortedFunc(maps.Keys(counts), time.Time.Compare) {
		hours = append(hours, domain.AdminHourCount{Hour: hour, Count: counts[hour]})
	}
	return hours, nil
}

// AdminRunsByHour counts the runs that began since a time, hour by hour.
func (s *MemoryStore) AdminRunsByHour(ctx context.Context, since time.Time) ([]domain.AdminHourRuns, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	hours := map[time.Time]domain.AdminHourRuns{}
	for _, run := range s.runs {
		if run.CreatedAt.Before(since) {
			continue
		}
		at := run.CreatedAt.UTC().Truncate(time.Hour)
		hour := hours[at]
		hour.Hour = at
		hour.Runs++
		switch run.Status {
		case domain.RunStatusSucceeded:
			hour.Succeeded++
		case domain.RunStatusFailed:
			hour.Failed++
		}
		hours[at] = hour
	}
	return slices.SortedFunc(maps.Values(hours), func(a, b domain.AdminHourRuns) int { return a.Hour.Compare(b.Hour) }), nil
}

// AdminRunActivity sums up the events of each of these runs.
func (s *MemoryStore) AdminRunActivity(ctx context.Context, runIDs []string) (map[string]domain.AdminRunActivity, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	count := func(events *int, first **time.Time, at time.Time) {
		*events++
		if *first == nil || at.Before(**first) {
			*first = &at
		}
	}
	runs := make(map[string]domain.AdminRunActivity, len(runIDs))
	for _, runID := range runIDs {
		var run domain.AdminRunActivity
		for _, event := range s.events[runID] {
			run.EventCount++
			run.LastEventKind, run.LastEventAt, run.LastEventSequence = event.EventKind, &event.TS, &event.Sequence
			switch event.EventKind {
			case domain.EventMessageDelta:
				count(&run.MessageDeltaCount, &run.FirstDeltaAt, event.TS)
			case domain.EventToolCallStarted:
				count(&run.ToolCallCount, &run.FirstToolAt, event.TS)
			case domain.EventArtifactCreated:
				count(&run.ArtifactCount, &run.FirstArtifactAt, event.TS)
			case domain.EventRunHeartbeat:
				run.HeartbeatCount++
			}
			if strings.HasPrefix(event.EventKind, "tool_call.") {
				run.LastToolName, _ = event.Payload["tool_name"].(string)
				run.LastToolAt = &event.TS
			}
		}
		if lease := s.leases.read(runID, time.Time{}); lease.LeaseToken != "" {
			run.Lease = &domain.RunLeaseRecord{RunID: runID, Lease: lease}
		}
		runs[runID] = run
	}
	return runs, nil
}

// AdminToolUsage counts, for each tool, the runs that called it since a time. The most
// used comes first.
func (s *MemoryStore) AdminToolUsage(ctx context.Context, since time.Time) ([]domain.AdminToolUsage, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	tools := map[string]domain.AdminToolUsage{}
	for runID, events := range s.events {
		called := map[string]bool{}
		for _, event := range events {
			name, _ := event.Payload["tool_name"].(string)
			if name != "" && event.EventKind == domain.EventToolCallStarted && !event.TS.Before(since) {
				called[name] = true
			}
		}
		for name := range called {
			tool := tools[name]
			tool.ToolName = name
			tool.Runs++
			switch s.runs[runID].Status {
			case domain.RunStatusSucceeded:
				tool.Succeeded++
			case domain.RunStatusFailed:
				tool.Failed++
			}
			tools[name] = tool
		}
	}
	return slices.SortedFunc(maps.Values(tools), func(a, b domain.AdminToolUsage) int {
		return cmp.Or(cmp.Compare(b.Runs, a.Runs), cmp.Compare(a.ToolName, b.ToolName))
	}), nil
}

// AdminMetrics computes the numbers of the value screen. A run is useful when it succeeded
// and made an artifact; a user is active when they start a run or write a message.
func (s *MemoryStore) AdminMetrics(ctx context.Context, p domain.AdminMetricsParams) (domain.AdminMetrics, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	metrics := domain.AdminMetrics{ActivationWindowDays: p.ActivationWindowDays}
	users := s.adminUserTimesLocked()

	usefulUsersByWeek := map[time.Time]int{}
	usersByDaysActive := map[int]int{}
	for _, times := range users {
		metrics.TotalRuns += countSince(times.runs, p.RangeStart)
		metrics.UsefulRuns += countSince(times.useful, p.RangeStart)
		if countSince(times.active, p.Now.AddDate(0, 0, -7)) > 0 {
			metrics.WAU++
		}
		if countSince(times.active, p.Now.AddDate(0, 0, -28)) > 0 {
			metrics.MAU++
		}
		for week := range distinctSince(times.useful, p.RangeStart, domain.WeekStart) {
			usefulUsersByWeek[week]++
		}
		days := distinctSince(times.active, p.Now.AddDate(0, 0, -p.PowerUserWindowDays), domain.DayStart)
		usersByDaysActive[len(days)]++
	}
	metrics.NorthStar.Weekly = []domain.AdminWeekPoint{}
	for _, week := range slices.SortedFunc(maps.Keys(usefulUsersByWeek), time.Time.Compare) {
		metrics.NorthStar.Weekly = append(metrics.NorthStar.Weekly, domain.AdminWeekPoint{WeekStart: week, Value: usefulUsersByWeek[week]})
	}
	metrics.PowerUserCurve = powerUserCurve(p.PowerUserWindowDays, p.PowerUserThreshold, usersByDaysActive)

	s.adminCohortsLocked(&metrics, users, p)
	s.adminTokensLocked(&metrics, p)
	return metrics, nil
}

// adminUserTimes holds when a user started runs, which of these were useful, and when the
// user was active at all.
type adminUserTimes struct{ runs, useful, active []time.Time }

func (s *MemoryStore) adminUserTimesLocked() map[string]adminUserTimes {
	withArtifact := map[string]bool{}
	for _, artifact := range s.artifacts {
		withArtifact[artifact.RunID] = true
	}
	users := map[string]adminUserTimes{}
	for _, run := range s.runs {
		times := users[run.UserID]
		times.runs = append(times.runs, run.CreatedAt)
		times.active = append(times.active, run.CreatedAt)
		if run.Status == domain.RunStatusSucceeded && withArtifact[run.RunID] {
			times.useful = append(times.useful, run.CreatedAt)
		}
		users[run.UserID] = times
	}
	for threadID, messages := range s.messages {
		userID := s.threads[threadID].UserID
		for _, message := range messages {
			if strings.EqualFold(message.Role, "user") {
				times := users[userID]
				times.active = append(times.active, message.CreatedAt)
				users[userID] = times
			}
		}
	}
	return users
}

// adminCohortsLocked follows the users who signed up in the range: how many had a useful
// run soon, how many came back in which week, and how far they got.
func (s *MemoryStore) adminCohortsLocked(metrics *domain.AdminMetrics, users map[string]adminUserTimes, p domain.AdminMetricsParams) {
	cohorts := map[time.Time]*domain.AdminRetentionCohort{}
	startedRun, producedOutput, returned := 0, 0, 0
	for _, account := range s.users {
		if account.CreatedAt.Before(p.RangeStart) {
			continue
		}
		metrics.NewUsers++
		times := users[account.UserID]
		if countSince(times.runs, p.RangeStart) > 0 {
			startedRun++
		}
		if countSince(times.useful, p.RangeStart) > 0 {
			producedOutput++
		}
		if account.CreatedAt.Before(p.Now.AddDate(0, 0, -p.ActivationWindowDays)) {
			metrics.ActivationCohort++
			deadline := account.CreatedAt.AddDate(0, 0, p.ActivationWindowDays)
			if slices.ContainsFunc(times.useful, func(at time.Time) bool { return !at.After(deadline) }) {
				metrics.ActivationActivated++
			}
		}

		signupWeek := domain.WeekStart(account.CreatedAt)
		cohort := cohorts[signupWeek]
		if cohort == nil {
			cohort = &domain.AdminRetentionCohort{CohortStart: signupWeek, Retained: make([]int, p.CohortMaxPeriods)}
			cohorts[signupWeek] = cohort
		}
		cohort.Size++
		lastPeriod := 0
		for week := range distinctSince(times.active, p.RangeStart, domain.WeekStart) {
			period := int(week.Sub(signupWeek) / (7 * 24 * time.Hour))
			if period >= 0 && period < p.CohortMaxPeriods {
				cohort.Retained[period]++
			}
			lastPeriod = max(lastPeriod, period)
		}
		if lastPeriod > 0 {
			returned++
		}
	}
	metrics.RetentionCohorts = []domain.AdminRetentionCohort{}
	for _, week := range slices.SortedFunc(maps.Keys(cohorts), time.Time.Compare) {
		metrics.RetentionCohorts = append(metrics.RetentionCohorts, *cohorts[week])
	}
	metrics.Funnel = activationFunnel(metrics.NewUsers, startedRun, producedOutput, returned)
}

func (s *MemoryStore) adminTokensLocked(metrics *domain.AdminMetrics, p domain.AdminMetricsParams) {
	type dayModel struct {
		day   time.Time
		model string
	}
	models := map[string]domain.AdminModelTokens{}
	runs := map[string]map[string]bool{}
	days := map[dayModel]domain.AdminDayModelTokens{}
	for _, usage := range s.runTokenUsage {
		if !usage.OccurredAt.Before(p.RangeStart) {
			if runs[usage.Model] == nil {
				runs[usage.Model] = map[string]bool{}
			}
			runs[usage.Model][usage.RunID] = true
			total := models[usage.Model]
			total.Model = usage.Model
			total.InputTokens += usage.InputTokens
			total.OutputTokens += usage.OutputTokens
			total.TotalTokens += usage.TotalTokens
			total.Runs = len(runs[usage.Model])
			models[usage.Model] = total
		}
		if !usage.Day.Before(domain.DayStart(p.CostSince)) {
			key := dayModel{usage.Day, usage.Model}
			total := days[key]
			total.Day, total.Model = usage.Day, usage.Model
			total.InputTokens += usage.InputTokens
			total.OutputTokens += usage.OutputTokens
			total.TotalTokens += usage.TotalTokens
			days[key] = total
		}
	}
	metrics.TokensByModel = slices.SortedFunc(maps.Values(models), func(a, b domain.AdminModelTokens) int {
		return cmp.Compare(b.TotalTokens, a.TotalTokens)
	})
	metrics.TokensDaily = slices.SortedFunc(maps.Values(days), func(a, b domain.AdminDayModelTokens) int {
		return a.Day.Compare(b.Day)
	})
}

func countSince(times []time.Time, since time.Time) int {
	count := 0
	for _, at := range times {
		if !at.Before(since) {
			count++
		}
	}
	return count
}

// distinctSince returns the days or weeks, by their start, in which a time falls.
func distinctSince(times []time.Time, since time.Time, start func(time.Time) time.Time) map[time.Time]bool {
	distinct := map[time.Time]bool{}
	for _, at := range times {
		if !at.Before(since) {
			distinct[start(at)] = true
		}
	}
	return distinct
}
