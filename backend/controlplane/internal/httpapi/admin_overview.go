package httpapi

import (
	"context"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
)

const adminWorkerStaleThreshold = 3 * time.Minute

type adminPlatformKPIs struct {
	TotalUsers                 int     `json:"total_users"`
	ActiveUsers24h             int     `json:"active_users_24h"`
	TotalConversations         int     `json:"total_conversations"`
	ConversationsStarted24h    int     `json:"conversations_started_24h"`
	TotalMessages              int     `json:"total_messages"`
	MessagesLast24h            int     `json:"messages_last_24h"`
	UserMessagesLast24h        int     `json:"user_messages_last_24h"`
	AssistantMessagesLast24h   int     `json:"assistant_messages_last_24h"`
	TotalRuns                  int     `json:"total_runs"`
	RunsLast24h                int     `json:"runs_last_24h"`
	SuccessRateLast24h         float64 `json:"success_rate_last_24h"`
	RunningRuns                int     `json:"running_runs"`
	StaleRunningRuns           int     `json:"stale_running_runs"`
	FailedRuns24h              int     `json:"failed_runs_24h"`
	TotalUploads               int     `json:"total_uploads"`
	SoftDeletedUploads         int     `json:"soft_deleted_uploads"`
	TotalStorageBytes          int64   `json:"total_storage_bytes"`
	AvgMessagesPerConversation float64 `json:"avg_messages_per_conversation"`
}

type RuntimeSummary struct {
	AppVersion              string  `json:"app_version,omitempty"`
	StoreBackend            string  `json:"store_backend"`
	DispatchMode            string  `json:"dispatch_mode"`
	JobTransport            string  `json:"job_transport"`
	EventTransport          string  `json:"event_transport"`
	NATSConfigured          bool    `json:"nats_configured"`
	NATSStream              string  `json:"nats_stream,omitempty"`
	NATSJobsSubject         string  `json:"nats_jobs_subject,omitempty"`
	NATSImageJobsSubject    string  `json:"nats_image_jobs_subject,omitempty"`
	NATSEventsSubject       string  `json:"nats_events_subject,omitempty"`
	NATSCancelSubject       string  `json:"nats_cancel_subject,omitempty"`
	NATSEventConsumer       string  `json:"nats_event_consumer,omitempty"`
	ArtifactRoot            string  `json:"artifact_root,omitempty"`
	UploadRoot              string  `json:"upload_root,omitempty"`
	RunRecoveryEnabled      bool    `json:"run_recovery_enabled"`
	RunRecoveryIntervalSecs float64 `json:"run_recovery_interval_seconds,omitempty"`
	RunRecoveryBatchLimit   int     `json:"run_recovery_batch_limit,omitempty"`
}

type adminQueueDiagnostics struct {
	Available      bool                           `json:"available"`
	Mode           string                         `json:"mode"`
	Stream         string                         `json:"stream,omitempty"`
	StreamSubjects []string                       `json:"stream_subjects,omitempty"`
	StreamMessages uint64                         `json:"stream_messages"`
	StreamBytes    uint64                         `json:"stream_bytes"`
	FirstSequence  uint64                         `json:"first_sequence"`
	LastSequence   uint64                         `json:"last_sequence"`
	ConsumerCount  int                            `json:"consumer_count"`
	Consumers      []adminQueueConsumerDiagnostic `json:"consumers"`
	Error          string                         `json:"error,omitempty"`
}

type adminQueueConsumerDiagnostic struct {
	Name                    string  `json:"name"`
	Role                    string  `json:"role,omitempty"`
	Subject                 string  `json:"subject,omitempty"`
	Active                  bool    `json:"active"`
	AckWaitSeconds          float64 `json:"ack_wait_seconds,omitempty"`
	MaxDeliver              int     `json:"max_deliver,omitempty"`
	PendingMessages         uint64  `json:"pending_messages"`
	InFlightMessages        int     `json:"in_flight_messages"`
	RedeliveredMessages     int     `json:"redelivered_messages"`
	WaitingPullRequests     int     `json:"waiting_pull_requests"`
	DeliveredStreamSequence uint64  `json:"delivered_stream_sequence,omitempty"`
	AckFloorStreamSequence  uint64  `json:"ack_floor_stream_sequence,omitempty"`
	Error                   string  `json:"error,omitempty"`
}

type adminUsageBucket struct {
	BucketStart   string `json:"bucket_start"`
	RunsTotal     int    `json:"runs_total"`
	RunsSucceeded int    `json:"runs_succeeded"`
	RunsFailed    int    `json:"runs_failed"`
	Uploads       int    `json:"uploads"`
	NewUsers      int    `json:"new_users"`
}

type adminToolUsageRecord struct {
	ToolName  string `json:"tool_name"`
	Count     int    `json:"count"`
	Succeeded int    `json:"succeeded"`
	Failed    int    `json:"failed"`
}

type adminActivityPeriod struct {
	Label             string `json:"label"`
	Window            string `json:"window"`
	Messages          int    `json:"messages"`
	UserMessages      int    `json:"user_messages"`
	AssistantMessages int    `json:"assistant_messages"`
	ToolCalls         int    `json:"tool_calls"`
	ActiveUsers       int    `json:"active_users"`
	Runs              int    `json:"runs"`
	FailedRuns        int    `json:"failed_runs"`
	Artifacts         int    `json:"artifacts"`
}

type adminUserSummary struct {
	UserID         string  `json:"user_id"`
	Email          string  `json:"email,omitempty"`
	DisplayName    string  `json:"display_name,omitempty"`
	Role           string  `json:"role,omitempty"`
	Status         string  `json:"status,omitempty"`
	OrgID          string  `json:"org_id,omitempty"`
	CreatedAt      string  `json:"created_at,omitempty"`
	Conversations  int     `json:"conversations"`
	Messages       int     `json:"messages"`
	RunsTotal      int     `json:"runs_total"`
	RunsRunning    int     `json:"runs_running"`
	RunsFailed     int     `json:"runs_failed"`
	RunsSucceeded  int     `json:"runs_succeeded"`
	Uploads        int     `json:"uploads"`
	StorageBytes   int64   `json:"storage_bytes"`
	LastActivityAt *string `json:"last_activity_at,omitempty"`
}

type adminIssueRecord struct {
	IssueType      string         `json:"issue_type"`
	Severity       string         `json:"severity"`
	UserID         string         `json:"user_id,omitempty"`
	RunID          string         `json:"run_id,omitempty"`
	UploadID       string         `json:"upload_id,omitempty"`
	ConversationID string         `json:"conversation_id,omitempty"`
	Message        string         `json:"message"`
	OccurredAt     string         `json:"occurred_at"`
	Metadata       domain.JSONMap `json:"metadata"`
}

type adminWorkerRecord struct {
	WorkerID            string         `json:"worker_id"`
	WorkerKind          string         `json:"worker_kind"`
	Status              string         `json:"status"`
	CurrentRunID        *string        `json:"current_run_id,omitempty"`
	Hostname            *string        `json:"hostname,omitempty"`
	Version             *string        `json:"version,omitempty"`
	StartedAt           string         `json:"started_at"`
	LastHeartbeatAt     string         `json:"last_heartbeat_at"`
	UpdatedAt           string         `json:"updated_at"`
	HeartbeatAgeSeconds *float64       `json:"heartbeat_age_seconds,omitempty"`
	Active              bool           `json:"active"`
	Stale               bool           `json:"stale"`
	Metadata            domain.JSONMap `json:"metadata"`
}

type adminImageCacheStats struct {
	Enabled  bool    `json:"enabled"`
	Hits     uint64  `json:"hits"`
	Misses   uint64  `json:"misses"`
	HitRate  float64 `json:"hit_rate"`
	Entries  int     `json:"entries"`
	Bytes    int64   `json:"bytes"`
	MaxBytes int64   `json:"max_bytes"`
}

// adminRetentionBacklog surfaces how much storage is held by soft-deleted resources past
// their undelete window — the unbounded-growth backlog a retention GC reclaims.
type adminRetentionBacklog struct {
	ExpiredResources int64 `json:"expired_resources"`
	ReclaimableBytes int64 `json:"reclaimable_bytes"`
	BlockedResources int64 `json:"blocked_resources"`
	BlockedBytes     int64 `json:"blocked_bytes"`
	PurgingResources int64 `json:"purging_resources"`
	PurgingBytes     int64 `json:"purging_bytes"`
}

type adminOverviewResponse struct {
	GeneratedAt      string                                 `json:"generated_at"`
	Runtime          RuntimeSummary                         `json:"runtime"`
	Queue            adminQueueDiagnostics                  `json:"queue"`
	Database         adminDatabaseDiagnostics               `json:"database"`
	ImageCache       adminImageCacheStats                   `json:"image_cache"`
	RetentionBacklog adminRetentionBacklog                  `json:"retention_backlog"`
	KPIs             adminPlatformKPIs                      `json:"kpis"`
	UploadSessions   domain.UploadSessionOperationalMetrics `json:"upload_sessions"`
	Activity         []adminActivityPeriod                  `json:"activity"`
	UsageLast24h     []adminUsageBucket                     `json:"usage_last_24h"`
	ToolUsage7d      []adminToolUsageRecord                 `json:"tool_usage_7d"`
	Workers          []adminWorkerRecord                    `json:"workers"`
	TopUsers         []adminUserSummary                     `json:"top_users"`
	ResourceProjects []adminResourceOwnerSummary            `json:"resource_projects"`
	RecentIssues     []adminIssueRecord                     `json:"recent_issues"`
}

type adminResourceOwnerSummary struct {
	ID           string `json:"id"`
	Uploads      int    `json:"uploads"`
	StorageBytes int64  `json:"storage_bytes"`
}

func (deps ServerDeps) handleAdminOverview(w http.ResponseWriter, r *http.Request) {
	if !deps.ready(w) {
		return
	}
	data, err := deps.loadAdminSnapshot(r.Context())
	if err != nil {
		writeStoreError(w, err)
		return
	}
	topUsers := take(data.Users, clampLimit(parseLimitParam(r, "top_users", 8), 500))
	recentIssues := take(data.Issues, clampLimit(parseLimitParam(r, "issue_limit", 12), 500))
	writeJSON(w, http.StatusOK, adminOverviewResponse{
		GeneratedAt:      data.GeneratedAt,
		Runtime:          deps.adminRuntimeSummary(),
		Queue:            deps.adminQueueDiagnostics(r.Context()),
		Database:         deps.adminDatabaseDiagnostics(r.Context()),
		ImageCache:       deps.adminImageCacheStats(),
		RetentionBacklog: deps.adminRetentionBacklog(r.Context()),
		KPIs:             data.KPIs,
		UploadSessions:   data.UploadSessions,
		Activity:         data.Activity,
		UsageLast24h:     data.UsageLast24h,
		ToolUsage7d:      data.ToolUsage7d,
		Workers:          data.Workers,
		TopUsers:         topUsers,
		ResourceProjects: take(data.ResourceProjects, clampLimit(parseLimitParam(r, "resource_project_limit", 12), 500)),
		RecentIssues:     recentIssues,
	})
}

// adminImageCacheStats surfaces the image response cache's hit rate and saturation
// so an operator can see whether the viewer's hot path is being served from memory
// (hits) or hammering the decode engine (misses), and how full the cache is.
func (deps ServerDeps) adminImageCacheStats() adminImageCacheStats {
	// Combine the main (tile/atlas/thumbnail) cache and the dedicated /slice cache so
	// the operator sees total image-cache effectiveness across both partitions.
	caches := []*imageResponseCache{deps.imageCache, deps.sliceCache}
	var hits, misses uint64
	var entries int
	var bytes, maxBytes int64
	enabled := false
	for _, c := range caches {
		if c == nil {
			continue
		}
		enabled = true
		h, m, e, b := c.stats()
		hits += h
		misses += m
		entries += e
		bytes += b
		maxBytes += c.maxBytes
	}
	if !enabled {
		return adminImageCacheStats{Enabled: false}
	}
	rate := 0.0
	if total := hits + misses; total > 0 {
		rate = float64(hits) / float64(total)
	}
	return adminImageCacheStats{
		Enabled:  true,
		Hits:     hits,
		Misses:   misses,
		HitRate:  rate,
		Entries:  entries,
		Bytes:    bytes,
		MaxBytes: maxBytes,
	}
}

// adminRetentionBacklog reports the storage held by soft-deleted resources past their
// undelete window — the reclaimable backlog an operator watches to decide whether to
// enable the retention GC. Read-only; never deletes.
func (deps ServerDeps) adminRetentionBacklog(ctx context.Context) adminRetentionBacklog {
	backlog, err := deps.Store.RetentionBacklog(ctx, time.Now())
	if err != nil {
		return adminRetentionBacklog{}
	}
	return adminRetentionBacklog{
		ExpiredResources: backlog.Count,
		ReclaimableBytes: backlog.Bytes,
		BlockedResources: backlog.BlockedCount,
		BlockedBytes:     backlog.BlockedBytes,
		PurgingResources: backlog.PurgingCount,
		PurgingBytes:     backlog.PurgingBytes,
	}
}

func (deps ServerDeps) adminQueueDiagnostics(ctx context.Context) adminQueueDiagnostics {
	runtime := deps.adminRuntimeSummary()
	if deps.QueueDiagnostics == nil {
		return adminQueueDiagnostics{
			Available: false,
			Mode:      runtime.DispatchMode,
			Stream:    runtime.NATSStream,
			Error:     "queue diagnostics are not configured",
		}
	}
	diagnostics, err := deps.QueueDiagnostics.QueueDiagnostics(ctx)
	if err != nil && diagnostics.Error == "" {
		diagnostics.Error = err.Error()
	}
	return adminQueueDiagnosticsFromEventBus(diagnostics)
}

func adminQueueDiagnosticsFromEventBus(diagnostics eventbus.QueueDiagnostics) adminQueueDiagnostics {
	consumers := make([]adminQueueConsumerDiagnostic, 0, len(diagnostics.Consumers))
	for _, consumer := range diagnostics.Consumers {
		consumers = append(consumers, adminQueueConsumerDiagnostic{
			Name:                    consumer.Name,
			Role:                    consumer.Role,
			Subject:                 consumer.Subject,
			Active:                  consumer.Active,
			AckWaitSeconds:          consumer.AckWaitSeconds,
			MaxDeliver:              consumer.MaxDeliver,
			PendingMessages:         consumer.PendingMessages,
			InFlightMessages:        consumer.InFlightMessages,
			RedeliveredMessages:     consumer.RedeliveredMessages,
			WaitingPullRequests:     consumer.WaitingPullRequests,
			DeliveredStreamSequence: consumer.DeliveredStreamSequence,
			AckFloorStreamSequence:  consumer.AckFloorStreamSequence,
			Error:                   consumer.Error,
		})
	}
	return adminQueueDiagnostics{
		Available:      diagnostics.Available,
		Mode:           diagnostics.Mode,
		Stream:         diagnostics.Stream,
		StreamSubjects: append([]string(nil), diagnostics.StreamSubjects...),
		StreamMessages: diagnostics.StreamMessages,
		StreamBytes:    diagnostics.StreamBytes,
		FirstSequence:  diagnostics.FirstSequence,
		LastSequence:   diagnostics.LastSequence,
		ConsumerCount:  diagnostics.ConsumerCount,
		Consumers:      consumers,
		Error:          diagnostics.Error,
	}
}

func (deps ServerDeps) adminRuntimeSummary() RuntimeSummary {
	runtime := deps.Runtime
	if strings.TrimSpace(runtime.AppVersion) == "" {
		runtime.AppVersion = deps.Version
	}
	if strings.TrimSpace(runtime.StoreBackend) == "" {
		runtime.StoreBackend = "memory"
	}
	if strings.TrimSpace(runtime.DispatchMode) == "" {
		runtime.DispatchMode = "local_memory"
	}
	if strings.TrimSpace(runtime.JobTransport) == "" {
		runtime.JobTransport = runtime.DispatchMode
	}
	if strings.TrimSpace(runtime.EventTransport) == "" {
		runtime.EventTransport = runtime.DispatchMode
	}
	if strings.TrimSpace(runtime.ArtifactRoot) == "" {
		runtime.ArtifactRoot = deps.ArtifactRoot
	}
	if strings.TrimSpace(runtime.UploadRoot) == "" {
		runtime.UploadRoot = deps.UploadRoot
	}
	return runtime
}

type adminSnapshot struct {
	GeneratedAt      string
	KPIs             adminPlatformKPIs
	UploadSessions   domain.UploadSessionOperationalMetrics
	Activity         []adminActivityPeriod
	UsageLast24h     []adminUsageBucket
	ToolUsage7d      []adminToolUsageRecord
	Workers          []adminWorkerRecord
	Users            []adminUserSummary
	ResourceProjects []adminResourceOwnerSummary
	Issues           []adminIssueRecord
}

type adminActivityWindow struct {
	label  string
	window string
	since  *time.Time
}

type adminActivityCounter struct {
	label             string
	window            string
	messages          int
	userMessages      int
	assistantMessages int
	toolCalls         int
	runs              int
	failedRuns        int
	artifacts         int
	activeUsers       map[string]bool
}

type adminActivityAccumulator struct {
	windows  []adminActivityWindow
	counters []*adminActivityCounter
}

func newAdminActivityAccumulator(now time.Time) *adminActivityAccumulator {
	daily := now.Add(-24 * time.Hour)
	weekly := now.Add(-7 * 24 * time.Hour)
	monthly := now.Add(-30 * 24 * time.Hour)
	windows := []adminActivityWindow{
		{label: "Daily", window: "24h", since: &daily},
		{label: "Weekly", window: "7d", since: &weekly},
		{label: "Monthly", window: "30d", since: &monthly},
		{label: "Total", window: "all"},
	}
	counters := make([]*adminActivityCounter, 0, len(windows))
	for _, window := range windows {
		counters = append(counters, &adminActivityCounter{
			label:       window.label,
			window:      window.window,
			activeUsers: map[string]bool{},
		})
	}
	return &adminActivityAccumulator{windows: windows, counters: counters}
}

func (a *adminActivityAccumulator) addRun(ts time.Time, userID string, status domain.RunStatus) {
	for _, counter := range a.matchingCounters(ts) {
		counter.runs++
		if status == domain.RunStatusFailed {
			counter.failedRuns++
		}
		counter.addActiveUser(userID)
	}
}

// addUserMessageStats and addUserEventStats fold pre-aggregated per-user
// window counts into the accumulator. They depend on the counter order
// established in newAdminActivityAccumulator: Daily, Weekly, Monthly, Total.
func (a *adminActivityAccumulator) addUserMessageStats(stat domain.AdminUserMessageStats) {
	buckets := []struct {
		index             int
		messages          int
		userMessages      int
		assistantMessages int
	}{
		{0, stat.Messages.Last24h, stat.UserMessages.Last24h, stat.AssistantMessages.Last24h},
		{1, stat.Messages.Last7d, stat.UserMessages.Last7d, stat.AssistantMessages.Last7d},
		{2, stat.Messages.Last30d, stat.UserMessages.Last30d, stat.AssistantMessages.Last30d},
		{3, stat.Messages.Total, stat.UserMessages.Total, stat.AssistantMessages.Total},
	}
	for _, bucket := range buckets {
		counter := a.counters[bucket.index]
		counter.messages += bucket.messages
		counter.userMessages += bucket.userMessages
		counter.assistantMessages += bucket.assistantMessages
		if bucket.messages > 0 {
			counter.addActiveUser(stat.UserID)
		}
	}
}

func (a *adminActivityAccumulator) addUserEventStats(stat domain.AdminUserEventStats) {
	buckets := []struct {
		index     int
		toolCalls int
		artifacts int
	}{
		{0, stat.ToolCalls.Last24h, stat.Artifacts.Last24h},
		{1, stat.ToolCalls.Last7d, stat.Artifacts.Last7d},
		{2, stat.ToolCalls.Last30d, stat.Artifacts.Last30d},
		{3, stat.ToolCalls.Total, stat.Artifacts.Total},
	}
	for _, bucket := range buckets {
		counter := a.counters[bucket.index]
		counter.toolCalls += bucket.toolCalls
		counter.artifacts += bucket.artifacts
		if bucket.toolCalls > 0 || bucket.artifacts > 0 {
			counter.addActiveUser(stat.UserID)
		}
	}
}

func (a *adminActivityAccumulator) matchingCounters(ts time.Time) []*adminActivityCounter {
	if ts.IsZero() {
		return a.counters
	}
	matches := make([]*adminActivityCounter, 0, len(a.counters))
	for index, window := range a.windows {
		if window.since == nil || !ts.Before(*window.since) {
			matches = append(matches, a.counters[index])
		}
	}
	return matches
}

func (counter *adminActivityCounter) addActiveUser(userID string) {
	userID = strings.TrimSpace(userID)
	if userID != "" {
		counter.activeUsers[userID] = true
	}
}

func (a *adminActivityAccumulator) periods() []adminActivityPeriod {
	periods := make([]adminActivityPeriod, 0, len(a.counters))
	for _, counter := range a.counters {
		periods = append(periods, adminActivityPeriod{
			Label:             counter.label,
			Window:            counter.window,
			Messages:          counter.messages,
			UserMessages:      counter.userMessages,
			AssistantMessages: counter.assistantMessages,
			ToolCalls:         counter.toolCalls,
			ActiveUsers:       len(counter.activeUsers),
			Runs:              counter.runs,
			FailedRuns:        counter.failedRuns,
			Artifacts:         counter.artifacts,
		})
	}
	return periods
}

// adminUsageHours counts hour by hour: the current one and the 23 before it.
type adminUsageHours struct {
	first   time.Time
	buckets [24]adminUsageBucket
}

func newAdminUsageHours(now time.Time) *adminUsageHours {
	hours := &adminUsageHours{first: now.UTC().Truncate(time.Hour).Add(-23 * time.Hour)}
	for i := range hours.buckets {
		hours.buckets[i].BucketStart = hours.first.Add(time.Duration(i) * time.Hour).Format(time.RFC3339)
	}
	return hours
}

// at returns the hour a time falls in, or nil when it is none of these.
func (h *adminUsageHours) at(ts time.Time) *adminUsageBucket {
	i := int(ts.Sub(h.first) / time.Hour)
	if ts.Before(h.first) || i >= len(h.buckets) {
		return nil
	}
	return &h.buckets[i]
}

func (deps ServerDeps) loadAdminSnapshot(ctx context.Context) (adminSnapshot, error) {
	if deps.adminSnapshots == nil {
		return deps.computeAdminSnapshot(ctx)
	}
	// Concurrent admin requests share one computation; a stampede of
	// dashboard tabs costs one snapshot. The shared call is detached from
	// the first caller's context so its cancellation does not fail the rest.
	result, err, _ := deps.adminSnapshots.Do("admin_snapshot", func() (any, error) {
		computeCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
		defer cancel()
		return deps.computeAdminSnapshot(computeCtx)
	})
	if err != nil {
		return adminSnapshot{}, err
	}
	return result.(adminSnapshot), nil
}

func (deps ServerDeps) computeAdminSnapshot(ctx context.Context) (adminSnapshot, error) {
	now := domain.Now()
	since := now.Add(-24 * time.Hour)
	since7d := now.Add(-7 * 24 * time.Hour)
	since30d := now.Add(-30 * 24 * time.Hour)
	activity := newAdminActivityAccumulator(now)
	threadPage, err := deps.Store.ListThreads(ctx, 10000, 0, "")
	if err != nil {
		return adminSnapshot{}, err
	}
	threads := threadPage.Threads
	runs, err := deps.Store.ListRuns(ctx, domain.RunListInput{Limit: 10000})
	if err != nil {
		return adminSnapshot{}, err
	}
	resourceStats, err := deps.Store.AdminResourceStats(ctx)
	if err != nil {
		return adminSnapshot{}, err
	}
	messageStats, err := deps.Store.AdminUserMessageStats(ctx, since, since7d, since30d)
	if err != nil {
		return adminSnapshot{}, err
	}
	eventStats, err := deps.Store.AdminUserEventStats(ctx, since, since7d, since30d)
	if err != nil {
		return adminSnapshot{}, err
	}
	hours := newAdminUsageHours(now)
	uploadsByHour, err := deps.Store.AdminUploadsByHour(ctx, hours.first)
	if err != nil {
		return adminSnapshot{}, err
	}
	for _, uploads := range uploadsByHour {
		if hour := hours.at(uploads.Hour); hour != nil {
			hour.Uploads = uploads.Count
		}
	}
	toolUsage, err := deps.Store.AdminToolUsage(ctx, since7d)
	if err != nil {
		return adminSnapshot{}, err
	}
	uploadSessionMetrics, err := deps.Store.UploadSessionOperationalMetrics(ctx)
	if err != nil {
		return adminSnapshot{}, err
	}
	heartbeats, err := deps.Store.ListWorkerHeartbeats(ctx, 250)
	if err != nil {
		return adminSnapshot{}, err
	}
	workers := adminWorkerRecords(heartbeats, now)

	users := map[string]*adminUserSummary{}
	accounts, err := deps.Store.ListUsers(ctx, 10000, "")
	if err != nil {
		return adminSnapshot{}, err
	}
	for _, record := range accounts {
		summary := adminUser(users, record.UserID)
		applyAccountToAdminUser(summary, record)
		if hour := hours.at(record.CreatedAt); hour != nil {
			hour.NewUsers++
		}
	}
	userSeen24h := map[string]bool{}
	totalMessages := 0
	messages24h := 0
	userMessages24h := 0
	assistantMessages24h := 0
	conversationsStarted24h := 0
	for _, thread := range threads {
		user := adminUser(users, thread.UserID)
		user.Conversations++
		updateLastActivity(user, thread.UpdatedAt)
		if thread.CreatedAt.After(since) {
			conversationsStarted24h++
			userSeen24h[user.UserID] = true
		}
	}
	for _, stat := range messageStats {
		user := adminUser(users, stat.UserID)
		user.Messages += stat.Messages.Total
		totalMessages += stat.Messages.Total
		messages24h += stat.Messages.Last24h
		userMessages24h += stat.UserMessages.Last24h
		assistantMessages24h += stat.AssistantMessages.Last24h
		if stat.Messages.Last24h > 0 {
			userSeen24h[user.UserID] = true
		}
		activity.addUserMessageStats(stat)
	}
	for _, stat := range eventStats {
		adminUser(users, stat.UserID)
		activity.addUserEventStats(stat)
	}

	runs24h := 0
	runsSucceeded24h := 0
	runsFailed24h := 0
	runningRuns := 0
	staleRunningRuns := 0
	issues := []adminIssueRecord{}
	for _, run := range runs {
		user := adminUser(users, run.UserID)
		user.RunsTotal++
		updateLastActivity(user, run.UpdatedAt)
		activity.addRun(run.CreatedAt, user.UserID, run.Status)
		if run.UpdatedAt.After(since) {
			userSeen24h[user.UserID] = true
		}
		switch run.Status {
		case domain.RunStatusRunning, domain.RunStatusQueued, domain.RunStatusWaitingForInput, domain.RunStatusWaitingForTask:
			diagnostic, err := deps.adminRunStaleCheck(ctx, run, now)
			if err != nil {
				return adminSnapshot{}, err
			}
			user.RunsRunning++
			runningRuns++
			if diagnostic.Stale {
				staleRunningRuns++
				leaseWorkerID, leaseExpiresAt, _ := leaseTimeFields(diagnostic.Lease)
				issues = append(issues, adminIssueRecord{
					IssueType:      "stalled_run",
					Severity:       "high",
					UserID:         run.UserID,
					RunID:          run.RunID,
					ConversationID: run.ThreadID,
					Message:        firstNonEmpty(diagnostic.StaleReason, "Run has not emitted worker progress recently."),
					OccurredAt:     diagnostic.LastActivityAt.UTC().Format(time.RFC3339Nano),
					Metadata: domain.JSONMap{
						"status":                    string(run.Status),
						"last_event_kind":           valueOrEmpty(diagnostic.LastEventKind),
						"last_event_at":             timePtrString(diagnostic.LastEventAt),
						"last_event_sequence":       int64PtrValue(diagnostic.LastEventSequence),
						"last_activity_age_seconds": diagnostic.LastActivityAgeSeconds,
						"stale_after_seconds":       adminStaleRunThreshold.Seconds(),
						"lease_worker_id":           valueOrEmpty(leaseWorkerID),
						"lease_expires_at":          valueOrEmpty(leaseExpiresAt),
						"lease_active":              diagnostic.LeaseActive,
						"lease_expired":             diagnostic.LeaseExpired,
					},
				})
			}
		case domain.RunStatusFailed:
			user.RunsFailed++
		case domain.RunStatusSucceeded:
			user.RunsSucceeded++
		}
		if run.CreatedAt.After(since) {
			runs24h++
			if run.Status == domain.RunStatusSucceeded {
				runsSucceeded24h++
			}
			if run.Status == domain.RunStatusFailed {
				runsFailed24h++
			}
		}
		if hour := hours.at(run.CreatedAt); hour != nil {
			hour.RunsTotal++
			switch run.Status {
			case domain.RunStatusSucceeded:
				hour.RunsSucceeded++
			case domain.RunStatusFailed:
				hour.RunsFailed++
			}
		}
		if run.Status == domain.RunStatusFailed {
			issues = append(issues, adminIssueRecord{
				IssueType:      "failed_run",
				Severity:       "high",
				UserID:         run.UserID,
				RunID:          run.RunID,
				ConversationID: run.ThreadID,
				Message:        firstNonEmpty(run.Error, "Run failed."),
				OccurredAt:     run.UpdatedAt.UTC().Format(time.RFC3339Nano),
				Metadata:       domain.JSONMap{"status": string(run.Status)},
			})
		}
	}

	for _, owner := range resourceStats.Users {
		user := adminUser(users, owner.Owner)
		user.Uploads += owner.Uploads
		user.StorageBytes += owner.StorageBytes
	}
	resourceProjects := resourceOwnerSummaries(resourceStats.Projects)
	userList := make([]adminUserSummary, 0, len(users))
	for _, user := range users {
		userList = append(userList, *user)
	}
	sort.Slice(userList, func(i, j int) bool {
		return userList[i].RunsTotal > userList[j].RunsTotal
	})
	issueList := issues
	sort.Slice(issueList, func(i, j int) bool {
		return issueList[i].OccurredAt > issueList[j].OccurredAt
	})
	toolList := make([]adminToolUsageRecord, 0, len(toolUsage))
	for _, tool := range toolUsage {
		toolList = append(toolList, adminToolUsageRecord{
			ToolName: tool.ToolName, Count: tool.Runs, Succeeded: tool.Succeeded, Failed: tool.Failed,
		})
	}
	successRate := 0.0
	if runs24h > 0 {
		successRate = float64(runsSucceeded24h) / float64(runs24h)
	}
	avgMessages := 0.0
	if len(threads) > 0 {
		avgMessages = float64(totalMessages) / float64(len(threads))
	}
	return adminSnapshot{
		GeneratedAt: now.UTC().Format(time.RFC3339Nano),
		KPIs: adminPlatformKPIs{
			TotalUsers:                 len(users),
			ActiveUsers24h:             len(userSeen24h),
			TotalConversations:         len(threads),
			ConversationsStarted24h:    conversationsStarted24h,
			TotalMessages:              totalMessages,
			MessagesLast24h:            messages24h,
			UserMessagesLast24h:        userMessages24h,
			AssistantMessagesLast24h:   assistantMessages24h,
			TotalRuns:                  len(runs),
			RunsLast24h:                runs24h,
			SuccessRateLast24h:         successRate,
			RunningRuns:                runningRuns,
			StaleRunningRuns:           staleRunningRuns,
			FailedRuns24h:              runsFailed24h,
			TotalUploads:               resourceStats.ActiveResources,
			SoftDeletedUploads:         resourceStats.SoftDeletedResources,
			TotalStorageBytes:          resourceStats.ActiveBytes,
			AvgMessagesPerConversation: avgMessages,
		},
		UploadSessions:   uploadSessionMetrics,
		Activity:         activity.periods(),
		UsageLast24h:     hours.buckets[:],
		ToolUsage7d:      toolList,
		Workers:          workers,
		Users:            userList,
		ResourceProjects: resourceProjects,
		Issues:           issueList,
	}, nil
}

func resourceOwnerSummaries(owners []domain.AdminResourceOwnerStats) []adminResourceOwnerSummary {
	summaries := make([]adminResourceOwnerSummary, 0, len(owners))
	for _, owner := range owners {
		summaries = append(summaries, adminResourceOwnerSummary{
			ID:           owner.Owner,
			Uploads:      owner.Uploads,
			StorageBytes: owner.StorageBytes,
		})
	}
	sort.Slice(summaries, func(i, j int) bool {
		if summaries[i].StorageBytes == summaries[j].StorageBytes {
			if summaries[i].Uploads == summaries[j].Uploads {
				return summaries[i].ID < summaries[j].ID
			}
			return summaries[i].Uploads > summaries[j].Uploads
		}
		return summaries[i].StorageBytes > summaries[j].StorageBytes
	})
	return summaries
}

func adminWorkerRecords(workers []domain.WorkerHeartbeatRecord, now time.Time) []adminWorkerRecord {
	records := make([]adminWorkerRecord, 0, len(workers))
	for _, worker := range workers {
		lastHeartbeatAt := worker.LastHeartbeatAt
		if lastHeartbeatAt.IsZero() {
			lastHeartbeatAt = worker.UpdatedAt
		}
		age := now.Sub(lastHeartbeatAt)
		if age < 0 {
			age = 0
		}
		ageSeconds := age.Seconds()
		stale := age >= adminWorkerStaleThreshold
		records = append(records, adminWorkerRecord{
			WorkerID:            worker.WorkerID,
			WorkerKind:          worker.WorkerKind,
			Status:              worker.Status,
			CurrentRunID:        stringPtr(worker.CurrentRunID),
			Hostname:            stringPtr(worker.Hostname),
			Version:             stringPtr(worker.Version),
			StartedAt:           worker.StartedAt.UTC().Format(time.RFC3339Nano),
			LastHeartbeatAt:     lastHeartbeatAt.UTC().Format(time.RFC3339Nano),
			UpdatedAt:           worker.UpdatedAt.UTC().Format(time.RFC3339Nano),
			HeartbeatAgeSeconds: &ageSeconds,
			Active:              !stale,
			Stale:               stale,
			Metadata:            worker.Metadata,
		})
	}
	return records
}

// adminRunStaleCheck computes the lease and staleness portion of the run
// diagnostic from the run's latest event only. The admin snapshot uses it
// for watchable (non-terminal) runs, where staleness matters, instead of
// fetching every event of every run.
func (deps ServerDeps) adminRunStaleCheck(ctx context.Context, run domain.RunRecord, now time.Time) (adminRunDiagnostic, error) {
	events, err := deps.Store.ListRunEvents(ctx, run.RunID, 1)
	if err != nil {
		return adminRunDiagnostic{}, err
	}
	diagnostic := adminRunDiagnostic{LastActivityAt: run.UpdatedAt}
	if diagnostic.LastActivityAt.IsZero() {
		diagnostic.LastActivityAt = run.CreatedAt
	}
	if len(events) > 0 {
		latest := events[len(events)-1]
		latestTS := latest.TS
		if latestTS.IsZero() {
			latestTS = diagnostic.LastActivityAt
		}
		diagnostic.LastEventKind = stringPtr(latest.EventKind)
		diagnostic.LastEventAt = &latestTS
		diagnostic.LastEventSequence = int64Ptr(latest.Sequence)
		diagnostic.LastActivityAt = latestTS
	}
	if diagnostic.LastActivityAt.IsZero() {
		diagnostic.LastActivityAt = now
	}
	if err := deps.applyAdminRunLeaseAndStaleness(ctx, run, now, &diagnostic); err != nil {
		return adminRunDiagnostic{}, err
	}
	return diagnostic, nil
}

func valueOrEmpty(value *string) string {
	if value == nil {
		return ""
	}
	return *value
}

func timePtrString(value *time.Time) string {
	if value == nil || value.IsZero() {
		return ""
	}
	return value.UTC().Format(time.RFC3339Nano)
}

func int64PtrValue(value *int64) int64 {
	if value == nil {
		return 0
	}
	return *value
}

func adminUser(users map[string]*adminUserSummary, userID string) *adminUserSummary {
	userID = strings.TrimSpace(userID)
	if userID == "" {
		userID = "local-user"
	}
	if existing := users[userID]; existing != nil {
		return existing
	}
	user := &adminUserSummary{UserID: userID}
	users[userID] = user
	return user
}

func applyAccountToAdminUser(user *adminUserSummary, account domain.UserAccount) {
	user.Email = account.Email
	user.DisplayName = account.DisplayName
	user.Role = account.Role
	user.Status = account.Status
	user.OrgID = account.OrgID
	if !account.CreatedAt.IsZero() {
		user.CreatedAt = account.CreatedAt.UTC().Format(time.RFC3339Nano)
	}
}

func updateLastActivity(user *adminUserSummary, ts time.Time) {
	if ts.IsZero() {
		return
	}
	if user.LastActivityAt != nil {
		parsed, err := time.Parse(time.RFC3339Nano, *user.LastActivityAt)
		if err == nil && !ts.After(parsed) {
			return
		}
	}
	formatted := ts.UTC().Format(time.RFC3339Nano)
	user.LastActivityAt = &formatted
}
