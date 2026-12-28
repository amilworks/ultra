package httpapi

import (
	"cmp"
	"context"
	"maps"
	"math"
	"net/http"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
)

const (
	adminWorkerStaleThreshold = 3 * time.Minute
	maxAdminIssues            = 500 // the most that one request can ask for
)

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
	OccurredAt     time.Time      `json:"occurred_at"`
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
	backlog, err := deps.adminRetentionBacklog(r.Context())
	if err != nil {
		writeStoreError(w, err)
		return
	}
	topUsers := take(data.Users, clampLimit(parseLimitParam(r, "top_users", 8), 500))
	recentIssues := take(data.Issues, clampLimit(parseLimitParam(r, "issue_limit", 12), maxAdminIssues))
	writeJSON(w, http.StatusOK, adminOverviewResponse{
		GeneratedAt:      data.GeneratedAt,
		Runtime:          deps.adminRuntimeSummary(),
		Queue:            deps.adminQueueDiagnostics(r.Context()),
		Database:         deps.adminDatabaseDiagnostics(r.Context()),
		ImageCache:       deps.adminImageCacheStats(),
		RetentionBacklog: backlog,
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
func (deps ServerDeps) adminRetentionBacklog(ctx context.Context) (adminRetentionBacklog, error) {
	backlog, err := deps.Store.RetentionBacklog(ctx, time.Now())
	if err != nil {
		return adminRetentionBacklog{}, err
	}
	return adminRetentionBacklog{
		ExpiredResources: backlog.Count,
		ReclaimableBytes: backlog.Bytes,
		BlockedResources: backlog.BlockedCount,
		BlockedBytes:     backlog.BlockedBytes,
		PurgingResources: backlog.PurgingCount,
		PurgingBytes:     backlog.PurgingBytes,
	}, nil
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

// adminSnapshot is what the admin screens show of the whole platform. The store does the
// counting, so no total depends on how long a list may get.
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
	Issues           []adminIssueRecord // the latest first; of the failed runs only the last maxAdminIssues
	IssueCount       int                // all of them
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
	files, err := deps.Store.AdminResourceStats(ctx)
	if err != nil {
		return adminSnapshot{}, err
	}
	users, err := deps.adminUsers(ctx, now, files.Users)
	if err != nil {
		return adminSnapshot{}, err
	}
	usage, err := deps.adminUsageByHour(ctx, now, users)
	if err != nil {
		return adminSnapshot{}, err
	}
	issues, stalledRuns, err := deps.adminIssues(ctx, now)
	if err != nil {
		return adminSnapshot{}, err
	}
	tools, err := deps.Store.AdminToolUsage(ctx, now.Add(-7*24*time.Hour))
	if err != nil {
		return adminSnapshot{}, err
	}
	uploadSessions, err := deps.Store.UploadSessionOperationalMetrics(ctx)
	if err != nil {
		return adminSnapshot{}, err
	}
	workers, err := deps.Store.ListWorkerHeartbeats(ctx, 250)
	if err != nil {
		return adminSnapshot{}, err
	}
	issueCount := stalledRuns
	for _, user := range users {
		issueCount += user.runs.Failed.Total
	}
	return adminSnapshot{
		GeneratedAt:      now.UTC().Format(time.RFC3339Nano),
		KPIs:             adminKPIs(now, users, files, stalledRuns),
		UploadSessions:   uploadSessions,
		Activity:         adminActivity(users),
		UsageLast24h:     usage,
		ToolUsage7d:      adminToolUsageRecords(tools),
		Workers:          adminWorkerRecords(workers, now),
		Users:            adminUserSummaries(users),
		ResourceProjects: resourceOwnerSummaries(files.Projects),
		Issues:           issues,
		IssueCount:       issueCount,
	}, nil
}

// adminUserStats is the account of a user and what the store counted for them. Whoever
// works without an account, as in development, has only the counts.
type adminUserStats struct {
	account  domain.UserAccount
	threads  domain.AdminUserThreadStats
	runs     domain.AdminUserRunStats
	messages domain.AdminUserMessageStats
	events   domain.AdminUserEventStats
	files    domain.AdminResourceOwnerStats
}

// adminUsers brings together what the store knows about each user.
func (deps ServerDeps) adminUsers(ctx context.Context, now time.Time, files []domain.AdminResourceOwnerStats) ([]*adminUserStats, error) {
	day, week, month := now.Add(-24*time.Hour), now.Add(-7*24*time.Hour), now.Add(-30*24*time.Hour)
	accounts, err := deps.Store.ListUsers(ctx, math.MaxInt32, "")
	if err != nil {
		return nil, err
	}
	threads, err := deps.Store.AdminUserThreadStats(ctx, day, week, month)
	if err != nil {
		return nil, err
	}
	runs, err := deps.Store.AdminUserRunStats(ctx, day, week, month)
	if err != nil {
		return nil, err
	}
	messages, err := deps.Store.AdminUserMessageStats(ctx, day, week, month)
	if err != nil {
		return nil, err
	}
	events, err := deps.Store.AdminUserEventStats(ctx, day, week, month)
	if err != nil {
		return nil, err
	}

	users := map[string]*adminUserStats{}
	user := func(id string) *adminUserStats {
		if users[id] == nil {
			users[id] = &adminUserStats{account: domain.UserAccount{UserID: id}}
		}
		return users[id]
	}
	for _, account := range accounts {
		user(account.UserID).account = account
	}
	for _, stats := range threads {
		user(stats.UserID).threads = stats
	}
	for _, stats := range runs {
		user(stats.UserID).runs = stats
	}
	for _, stats := range messages {
		user(stats.UserID).messages = stats
	}
	for _, stats := range events {
		user(stats.UserID).events = stats
	}
	for _, stats := range files {
		user(stats.Owner).files = stats
	}
	return slices.Collect(maps.Values(users)), nil
}

func adminKPIs(now time.Time, users []*adminUserStats, files domain.AdminResourceStats, stalledRuns int) adminPlatformKPIs {
	kpis := adminPlatformKPIs{
		TotalUsers:         len(users),
		StaleRunningRuns:   stalledRuns,
		TotalUploads:       files.ActiveResources,
		SoftDeletedUploads: files.SoftDeletedResources,
		TotalStorageBytes:  files.ActiveBytes,
	}
	succeeded24h := 0
	for _, user := range users {
		if user.threads.Threads.Last24h > 0 || user.messages.Messages.Last24h > 0 || user.runs.LastActivityAt.After(now.Add(-24*time.Hour)) {
			kpis.ActiveUsers24h++
		}
		kpis.TotalConversations += user.threads.Threads.Total
		kpis.ConversationsStarted24h += user.threads.Threads.Last24h
		kpis.TotalMessages += user.messages.Messages.Total
		kpis.MessagesLast24h += user.messages.Messages.Last24h
		kpis.UserMessagesLast24h += user.messages.UserMessages.Last24h
		kpis.AssistantMessagesLast24h += user.messages.AssistantMessages.Last24h
		kpis.TotalRuns += user.runs.Runs.Total
		kpis.RunsLast24h += user.runs.Runs.Last24h
		kpis.RunningRuns += user.runs.Unfinished
		kpis.FailedRuns24h += user.runs.Failed.Last24h
		succeeded24h += user.runs.Succeeded.Last24h
	}
	if kpis.RunsLast24h > 0 {
		kpis.SuccessRateLast24h = float64(succeeded24h) / float64(kpis.RunsLast24h)
	}
	if kpis.TotalConversations > 0 {
		kpis.AvgMessagesPerConversation = float64(kpis.TotalMessages) / float64(kpis.TotalConversations)
	}
	return kpis
}

// adminActivity adds up what all users did in the last day, week and month, and in all.
func adminActivity(users []*adminUserStats) []adminActivityPeriod {
	periods := []adminActivityPeriod{}
	for _, window := range []struct {
		label, name string
		of          func(domain.AdminWindowCounts) int
	}{
		{"Daily", "24h", func(counts domain.AdminWindowCounts) int { return counts.Last24h }},
		{"Weekly", "7d", func(counts domain.AdminWindowCounts) int { return counts.Last7d }},
		{"Monthly", "30d", func(counts domain.AdminWindowCounts) int { return counts.Last30d }},
		{"Total", "all", func(counts domain.AdminWindowCounts) int { return counts.Total }},
	} {
		period := adminActivityPeriod{Label: window.label, Window: window.name}
		for _, user := range users {
			messages, runs := window.of(user.messages.Messages), window.of(user.runs.Runs)
			toolCalls, artifacts := window.of(user.events.ToolCalls), window.of(user.events.Artifacts)
			if messages+runs+toolCalls+artifacts > 0 {
				period.ActiveUsers++
			}
			period.Messages += messages
			period.UserMessages += window.of(user.messages.UserMessages)
			period.AssistantMessages += window.of(user.messages.AssistantMessages)
			period.ToolCalls += toolCalls
			period.Runs += runs
			period.FailedRuns += window.of(user.runs.Failed)
			period.Artifacts += artifacts
		}
		periods = append(periods, period)
	}
	return periods
}

// adminUserSummaries lists the users with the most runs first. The id decides between equal
// numbers, so that the list does not change from one request to the next.
func adminUserSummaries(users []*adminUserStats) []adminUserSummary {
	summaries := make([]adminUserSummary, 0, len(users))
	for _, user := range users {
		summaries = append(summaries, user.summary())
	}
	slices.SortFunc(summaries, func(a, b adminUserSummary) int {
		return cmp.Or(cmp.Compare(b.RunsTotal, a.RunsTotal), cmp.Compare(a.UserID, b.UserID))
	})
	return summaries
}

func (user *adminUserStats) summary() adminUserSummary {
	lastActivity := user.threads.LastActivityAt
	if user.runs.LastActivityAt.After(lastActivity) {
		lastActivity = user.runs.LastActivityAt
	}
	return adminUserSummary{
		UserID:         user.account.UserID,
		Email:          user.account.Email,
		DisplayName:    user.account.DisplayName,
		Role:           user.account.Role,
		Status:         user.account.Status,
		OrgID:          user.account.OrgID,
		CreatedAt:      timePtrString(&user.account.CreatedAt),
		Conversations:  user.threads.Threads.Total,
		Messages:       user.messages.Messages.Total,
		RunsTotal:      user.runs.Runs.Total,
		RunsRunning:    user.runs.Unfinished,
		RunsFailed:     user.runs.Failed.Total,
		RunsSucceeded:  user.runs.Succeeded.Total,
		Uploads:        user.files.Uploads,
		StorageBytes:   user.files.StorageBytes,
		LastActivityAt: stringPtr(timePtrString(&lastActivity)),
	}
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

func (deps ServerDeps) adminUsageByHour(ctx context.Context, now time.Time, users []*adminUserStats) ([]adminUsageBucket, error) {
	hours := newAdminUsageHours(now)
	runs, err := deps.Store.AdminRunsByHour(ctx, hours.first)
	if err != nil {
		return nil, err
	}
	uploads, err := deps.Store.AdminUploadsByHour(ctx, hours.first)
	if err != nil {
		return nil, err
	}
	for _, began := range runs {
		if hour := hours.at(began.Hour); hour != nil {
			hour.RunsTotal, hour.RunsSucceeded, hour.RunsFailed = began.Runs, began.Succeeded, began.Failed
		}
	}
	for _, arrived := range uploads {
		if hour := hours.at(arrived.Hour); hour != nil {
			hour.Uploads = arrived.Count
		}
	}
	for _, user := range users {
		if hour := hours.at(user.account.CreatedAt); hour != nil {
			hour.NewUsers++
		}
	}
	return hours.buckets[:], nil
}

// adminIssues lists all stalled runs and the last runs that failed, the latest first. It
// also says how many of them are stalled.
func (deps ServerDeps) adminIssues(ctx context.Context, now time.Time) (issues []adminIssueRecord, stalledRuns int, err error) {
	unfinished, err := deps.Store.ListRuns(ctx, domain.RunListInput{Unfinished: true, Limit: math.MaxInt32})
	if err != nil {
		return nil, 0, err
	}
	issues = []adminIssueRecord{}
	for _, run := range unfinished {
		diagnostic, err := deps.adminRunStaleCheck(ctx, run, now)
		if err != nil {
			return nil, 0, err
		}
		if diagnostic.Stale {
			issues = append(issues, stalledRunIssue(run, diagnostic))
		}
	}
	stalledRuns = len(issues)
	failed, err := deps.Store.ListRuns(ctx, domain.RunListInput{Status: string(domain.RunStatusFailed), Limit: maxAdminIssues})
	if err != nil {
		return nil, 0, err
	}
	for _, run := range failed {
		issues = append(issues, adminIssueRecord{
			IssueType:      "failed_run",
			Severity:       "high",
			UserID:         run.UserID,
			RunID:          run.RunID,
			ConversationID: run.ThreadID,
			Message:        firstNonEmpty(run.Error, "Run failed."),
			OccurredAt:     run.UpdatedAt.UTC(),
			Metadata:       domain.JSONMap{"status": string(run.Status)},
		})
	}
	slices.SortStableFunc(issues, func(a, b adminIssueRecord) int { return b.OccurredAt.Compare(a.OccurredAt) })
	return issues, stalledRuns, nil
}

func stalledRunIssue(run domain.RunRecord, diagnostic adminRunDiagnostic) adminIssueRecord {
	leaseWorkerID, leaseExpiresAt, _ := leaseTimeFields(diagnostic.Lease)
	return adminIssueRecord{
		IssueType:      "stalled_run",
		Severity:       "high",
		UserID:         run.UserID,
		RunID:          run.RunID,
		ConversationID: run.ThreadID,
		Message:        firstNonEmpty(diagnostic.StaleReason, "Run has not emitted worker progress recently."),
		OccurredAt:     diagnostic.LastActivityAt.UTC(),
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
	}
}

func adminToolUsageRecords(tools []domain.AdminToolUsage) []adminToolUsageRecord {
	records := make([]adminToolUsageRecord, 0, len(tools))
	for _, tool := range tools {
		records = append(records, adminToolUsageRecord{
			ToolName: tool.ToolName, Count: tool.Runs, Succeeded: tool.Succeeded, Failed: tool.Failed,
		})
	}
	return records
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

// adminRunStaleCheck is the part of the run diagnostic that says whether an unfinished run
// is stale. It needs only the latest event, not all of them.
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
