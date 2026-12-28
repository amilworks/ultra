package domain

import (
	"time"
)

// AdminWindowCounts carries one metric counted over the admin dashboard's
// standard activity windows.
type AdminWindowCounts struct {
	Total   int
	Last24h int
	Last7d  int
	Last30d int
}

// AdminUserMessageStats is one user's thread-message activity, aggregated in
// the store instead of by fetching every thread's messages.
type AdminUserMessageStats struct {
	UserID            string
	Messages          AdminWindowCounts
	UserMessages      AdminWindowCounts
	AssistantMessages AdminWindowCounts
}

// AdminUserEventStats is one user's tool-call/artifact event activity,
// aggregated in the store instead of by fetching every run's events.
type AdminUserEventStats struct {
	UserID    string
	ToolCalls AdminWindowCounts
	Artifacts AdminWindowCounts
}

// AdminUserThreadStats counts one user's conversations by when they began.
type AdminUserThreadStats struct {
	UserID         string
	Threads        AdminWindowCounts
	LastActivityAt time.Time
}

// AdminUserRunStats counts one user's runs by when they began, in all and by how they ended.
type AdminUserRunStats struct {
	UserID         string
	Runs           AdminWindowCounts
	Succeeded      AdminWindowCounts
	Failed         AdminWindowCounts
	Unfinished     int
	LastActivityAt time.Time
}

// AdminResourceOwnerStats is one owner's (user/org/project) resource usage.
type AdminResourceOwnerStats struct {
	Owner        string
	Uploads      int
	StorageBytes int64
}

// AdminResourceStats summarizes the resource catalog for the admin
// dashboard without listing every resource row.
type AdminResourceStats struct {
	ActiveResources      int
	SoftDeletedResources int
	ActiveBytes          int64
	Users                []AdminResourceOwnerStats
	Orgs                 []AdminResourceOwnerStats
	Projects             []AdminResourceOwnerStats
}

// AdminHourCount counts what happened in the hour that began at Hour.
type AdminHourCount struct {
	Hour  time.Time
	Count int
}

// AdminHourRuns counts the runs that began in the hour at Hour, and how they ended.
type AdminHourRuns struct {
	Hour      time.Time
	Runs      int
	Succeeded int
	Failed    int
}

// AdminRunActivity sums up the events of a run, and holds its lease. A field is nil or empty
// when there is no such event, or no lease.
type AdminRunActivity struct {
	EventCount        int
	MessageDeltaCount int
	ToolCallCount     int
	ArtifactCount     int
	HeartbeatCount    int
	FirstDeltaAt      *time.Time
	FirstToolAt       *time.Time
	FirstArtifactAt   *time.Time
	LastEventKind     string
	LastEventAt       *time.Time
	LastEventSequence *int64
	LastToolName      string
	LastToolAt        *time.Time
	Lease             *RunLeaseRecord
}

// AdminToolUsage counts the runs that called a tool, and how these runs ended.
type AdminToolUsage struct {
	ToolName  string
	Runs      int
	Succeeded int
	Failed    int
}

// AdminMetricsParams configures the value-proving ("platform value") metric
// computation. Time boundaries are computed by the handler so the store stays
// deterministic and testable.
type AdminMetricsParams struct {
	Now                  time.Time
	RangeStart           time.Time
	CohortMaxPeriods     int
	ActivationWindowDays int
	PowerUserWindowDays  int
	PowerUserThreshold   int
	CostSince            time.Time
}

// AdminWeekPoint is one weekly value in a trend series. WeekStart is the
// ISO-week Monday (UTC) the value is bucketed under.
type AdminWeekPoint struct {
	WeekStart time.Time
	Value     int
}

// AdminNorthStar is the headline value metric: weekly active researchers who
// complete at least one useful run (a succeeded run that produced an output).
type AdminNorthStar struct {
	Weekly []AdminWeekPoint
}

// AdminRetentionCohort is one signup-week cohort. Retained[p] is the count of
// distinct cohort members active during the p-th week after signup, so
// Retained[0] is week-zero activity. Size is the cohort's signup count.
type AdminRetentionCohort struct {
	CohortStart time.Time
	Size        int
	Retained    []int
}

// AdminPowerUserBucket is one bar of the L28 power-user curve.
type AdminPowerUserBucket struct {
	DaysActive int
	Users      int
}

// AdminPowerUserCurve is the histogram of distinct active days per user over a
// trailing window — the "smile" that reveals a near-daily core.
type AdminPowerUserCurve struct {
	WindowDays         int
	PowerUserThreshold int
	Buckets            []AdminPowerUserBucket
}

// AdminFunnelStage is one step of the new-user activation funnel.
type AdminFunnelStage struct {
	Stage string
	Users int
}

// AdminModelTokens is per-model token consumption over the metrics range.
type AdminModelTokens struct {
	Model        string
	InputTokens  int64
	OutputTokens int64
	TotalTokens  int64
	Runs         int
}

// AdminDayModelTokens is per-day, per-model token consumption used to build the
// daily cost/usage trend (priced in the handler from the configured price map).
type AdminDayModelTokens struct {
	Day          time.Time
	Model        string
	InputTokens  int64
	OutputTokens int64
	TotalTokens  int64
}

// AdminMetrics is the raw value-proving metric set computed in the store. Cost
// in currency is layered on in the handler from the configured model price map;
// the store only reports token volumes and run counts.
type AdminMetrics struct {
	NorthStar            AdminNorthStar
	WAU                  int
	MAU                  int
	NewUsers             int
	ActivationActivated  int
	ActivationCohort     int
	ActivationWindowDays int
	RetentionCohorts     []AdminRetentionCohort
	PowerUserCurve       AdminPowerUserCurve
	Funnel               []AdminFunnelStage
	UsefulRuns           int
	TotalRuns            int
	TokensByModel        []AdminModelTokens
	TokensDaily          []AdminDayModelTokens
}
