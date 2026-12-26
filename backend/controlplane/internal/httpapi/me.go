package httpapi

import (
	"encoding/json"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/go-chi/chi/v5"
)

type meUser struct {
	UserID      string `json:"user_id"`
	Email       string `json:"email,omitempty"`
	DisplayName string `json:"display_name,omitempty"`
	Role        string `json:"role,omitempty"`
	OrgID       string `json:"org_id,omitempty"`
}

type meResponse struct {
	User    meUser             `json:"user"`
	Profile domain.UserProfile `json:"profile"`
}

type updateProfileRequest struct {
	DisplayName       *string `json:"display_name"`
	Title             *string `json:"title"`
	Institution       *string `json:"institution"`
	ResearchInterests *string `json:"research_interests"`
	Bio               *string `json:"bio"`
}

func (req updateProfileRequest) apply(profile *domain.UserProfile) {
	if req.DisplayName != nil {
		profile.DisplayName = clampProfileField(*req.DisplayName, 200)
	}
	if req.Title != nil {
		profile.Title = clampProfileField(*req.Title, 200)
	}
	if req.Institution != nil {
		profile.Institution = clampProfileField(*req.Institution, 200)
	}
	if req.ResearchInterests != nil {
		profile.ResearchInterests = clampProfileField(*req.ResearchInterests, 1000)
	}
	if req.Bio != nil {
		profile.Bio = clampProfileField(*req.Bio, 4000)
	}
}

func clampProfileField(value string, max int) string {
	value = strings.TrimSpace(value)
	if len(value) > max {
		return strings.TrimSpace(value[:max])
	}
	return value
}

func userProfileFromAccount(account domain.UserAccount) domain.UserProfile {
	profile := domain.UserProfile{}
	if account.Metadata == nil {
		return profile
	}
	raw, ok := account.Metadata["profile"]
	if !ok {
		return profile
	}
	data, err := json.Marshal(raw)
	if err != nil {
		return profile
	}
	_ = json.Unmarshal(data, &profile)
	return profile
}

func buildMeResponse(account domain.UserAccount) meResponse {
	profile := userProfileFromAccount(account)
	if strings.TrimSpace(profile.DisplayName) == "" {
		profile.DisplayName = account.DisplayName
	}
	return meResponse{
		User: meUser{
			UserID:      account.UserID,
			Email:       account.Email,
			DisplayName: firstNonEmpty(account.DisplayName, profile.DisplayName),
			Role:        account.Role,
			OrgID:       account.OrgID,
		},
		Profile: profile,
	}
}

func (deps ServerDeps) handleGetCurrentUser(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	principal := principalFromRequest(r)
	account, found, err := deps.Store.GetUserByID(r.Context(), principal.UserID)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	if !found {
		account = domain.UserAccount{
			UserID: principal.UserID,
			Role:   principal.Role,
			OrgID:  principal.OrgID,
			Status: "active",
		}
	}
	writeJSON(w, http.StatusOK, buildMeResponse(account))
}

func (deps ServerDeps) handleUpdateCurrentUser(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	principal := principalFromRequest(r)
	var req updateProfileRequest
	if !decodeOptionalJSON(w, r, &req) {
		return
	}
	ctx := r.Context()
	existing, found, err := deps.Store.GetUserByID(ctx, principal.UserID)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	if !found {
		created, createErr := deps.Store.CreateUser(ctx, domain.CreateUserInput{
			UserID: principal.UserID,
			Role:   principal.Role,
			OrgID:  principal.OrgID,
			Status: "active",
		})
		if createErr != nil {
			writeError(w, http.StatusInternalServerError, createErr)
			return
		}
		existing = created
	}
	profile := userProfileFromAccount(existing)
	req.apply(&profile)
	account, err := deps.Store.UpdateUserProfile(ctx, domain.UpdateUserProfileInput{
		UserID:  principal.UserID,
		Profile: profile,
	})
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	writeJSON(w, http.StatusOK, buildMeResponse(account))
}

// handleGetRunUserProfile lets a trusted worker fetch the profile of a run's
// owner (derived from the run record, authorized by the worker token). This is
// the worker-safe equivalent of GET /v2/me, which is bound to the browser's
// WorkOS session and cannot be read with a worker token.
func (deps ServerDeps) handleGetRunUserProfile(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	runID := strings.TrimSpace(chi.URLParam(r, "run_id"))
	run, resolved := deps.runForWorkerOrUser(w, r, runID)
	if !resolved {
		return
	}
	account, found, err := deps.Store.GetUserByID(r.Context(), run.UserID)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	if !found {
		writeJSON(w, http.StatusOK, meResponse{
			User:    meUser{UserID: run.UserID},
			Profile: domain.UserProfile{},
		})
		return
	}
	writeJSON(w, http.StatusOK, buildMeResponse(account))
}

type tokenUsageSummaryResponse struct {
	LifetimeInputTokens  int64  `json:"lifetime_input_tokens"`
	LifetimeOutputTokens int64  `json:"lifetime_output_tokens"`
	LifetimeTotalTokens  int64  `json:"lifetime_total_tokens"`
	PeakDailyTotal       int64  `json:"peak_daily_total"`
	LongestTaskSeconds   int64  `json:"longest_task_seconds"`
	CurrentStreakDays    int    `json:"current_streak_days"`
	LongestStreakDays    int    `json:"longest_streak_days"`
	ActiveDays           int    `json:"active_days"`
	LastActiveDay        string `json:"last_active_day,omitempty"`
}

type tokenUsageDailyPoint struct {
	Day          string `json:"day"`
	InputTokens  int64  `json:"input_tokens"`
	OutputTokens int64  `json:"output_tokens"`
	TotalTokens  int64  `json:"total_tokens"`
	RunCount     int64  `json:"run_count"`
}

type tokenUsageResponse struct {
	Days    int                       `json:"days"`
	Summary tokenUsageSummaryResponse `json:"summary"`
	Daily   []tokenUsageDailyPoint    `json:"daily"`
}

func (deps ServerDeps) handleGetTokenUsage(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	principal := principalFromRequest(r)
	days := parseDaysQuery(r, 365, 730)
	ctx := r.Context()
	today := domain.Now().UTC().Truncate(24 * time.Hour)
	since := today.AddDate(0, 0, -(days - 1))

	stats, err := deps.Store.GetUserTokenUsageStats(ctx, principal.UserID)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	daily, err := deps.Store.ListUserTokenUsageDaily(ctx, principal.UserID, since)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	longestSeconds, err := deps.Store.GetUserLongestRunSeconds(ctx, principal.UserID)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	writeJSON(w, http.StatusOK, buildTokenUsageResponse(stats, daily, longestSeconds, days, today))
}

func buildTokenUsageResponse(
	stats domain.UserTokenUsageStats,
	daily []domain.UserTokenUsageDaily,
	longestSeconds int64,
	days int,
	today time.Time,
) tokenUsageResponse {
	points := make([]tokenUsageDailyPoint, 0, len(daily))
	active := make(map[string]bool, len(daily))
	for _, record := range daily {
		key := record.Day.UTC().Format("2006-01-02")
		points = append(points, tokenUsageDailyPoint{
			Day:          key,
			InputTokens:  record.InputTokens,
			OutputTokens: record.OutputTokens,
			TotalTokens:  record.TotalTokens,
			RunCount:     record.RunCount,
		})
		if record.TotalTokens > 0 || record.RunCount > 0 {
			active[key] = true
		}
	}
	current, longest := computeActivityStreaks(active, today)
	summary := tokenUsageSummaryResponse{
		LifetimeInputTokens:  stats.InputTokens,
		LifetimeOutputTokens: stats.OutputTokens,
		LifetimeTotalTokens:  stats.TotalTokens,
		PeakDailyTotal:       stats.PeakDailyTotal,
		LongestTaskSeconds:   longestSeconds,
		CurrentStreakDays:    current,
		LongestStreakDays:    longest,
		ActiveDays:           len(active),
	}
	if stats.LastActiveDay != nil && !stats.LastActiveDay.IsZero() {
		summary.LastActiveDay = stats.LastActiveDay.UTC().Format("2006-01-02")
	}
	return tokenUsageResponse{
		Days:    days,
		Summary: summary,
		Daily:   points,
	}
}

// computeActivityStreaks derives the current and longest run of consecutive
// active days from the set of active day keys (formatted YYYY-MM-DD, UTC).
func computeActivityStreaks(active map[string]bool, today time.Time) (current int, longest int) {
	if len(active) == 0 {
		return 0, 0
	}
	today = today.UTC().Truncate(24 * time.Hour)
	dayKey := func(t time.Time) string { return t.Format("2006-01-02") }

	// The current streak ends today, or yesterday when today has no activity yet.
	anchor := today
	if !active[dayKey(anchor)] {
		anchor = anchor.AddDate(0, 0, -1)
	}
	for active[dayKey(anchor)] {
		current++
		anchor = anchor.AddDate(0, 0, -1)
	}

	parsedDays := make([]time.Time, 0, len(active))
	for key := range active {
		parsed, err := time.Parse("2006-01-02", key)
		if err != nil {
			continue
		}
		parsedDays = append(parsedDays, parsed)
	}
	sort.Slice(parsedDays, func(i, j int) bool { return parsedDays[i].Before(parsedDays[j]) })
	run := 0
	var prev time.Time
	for i, day := range parsedDays {
		if i > 0 && day.Equal(prev.AddDate(0, 0, 1)) {
			run++
		} else {
			run = 1
		}
		if run > longest {
			longest = run
		}
		prev = day
	}
	return current, longest
}
