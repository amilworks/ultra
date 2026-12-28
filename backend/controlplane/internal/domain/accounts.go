package domain

import (
	"time"
)

type UserAccount struct {
	UserID      string    `json:"user_id"`
	Email       string    `json:"email,omitempty"`
	DisplayName string    `json:"display_name,omitempty"`
	Role        string    `json:"role,omitempty"`
	Status      string    `json:"status,omitempty"`
	OrgID       string    `json:"org_id,omitempty"`
	CreatedAt   time.Time `json:"created_at"`
	UpdatedAt   time.Time `json:"updated_at"`
	Metadata    JSONMap   `json:"metadata"`
}

// RecordRunTokenUsageInput records one observed model-call usage delta. The
// (run_id, usage_event_id) pair is the idempotency key for redeliveries.
type RecordRunTokenUsageInput struct {
	RunID        string
	UsageEventID string
	UserID       string
	Model        string
	Day          time.Time
	InputTokens  int64
	OutputTokens int64
	TotalTokens  int64
	OccurredAt   time.Time
}

// RunTokenUsageRecord is one durable model-call usage ledger entry.
type RunTokenUsageRecord struct {
	RunID        string    `json:"run_id"`
	UsageEventID string    `json:"usage_event_id"`
	UserID       string    `json:"user_id"`
	Model        string    `json:"model,omitempty"`
	Day          time.Time `json:"day"`
	InputTokens  int64     `json:"input_tokens"`
	OutputTokens int64     `json:"output_tokens"`
	TotalTokens  int64     `json:"total_tokens"`
	OccurredAt   time.Time `json:"occurred_at"`
	CreatedAt    time.Time `json:"created_at"`
}

// RunTokenUsageSummary is the aggregate token spend for a run.
type RunTokenUsageSummary struct {
	RunID        string    `json:"run_id"`
	UserID       string    `json:"user_id"`
	Model        string    `json:"model,omitempty"`
	Day          time.Time `json:"day"`
	InputTokens  int64     `json:"input_tokens"`
	OutputTokens int64     `json:"output_tokens"`
	TotalTokens  int64     `json:"total_tokens"`
	Finalized    bool      `json:"finalized"`
}

type FinalizeRunTokenUsageInput struct {
	RunID       string
	CompletedAt time.Time
}

// UserTokenUsageStats is the lifetime aggregate row for a user.
type UserTokenUsageStats struct {
	UserID         string     `json:"user_id"`
	InputTokens    int64      `json:"input_tokens"`
	OutputTokens   int64      `json:"output_tokens"`
	TotalTokens    int64      `json:"total_tokens"`
	PeakDailyTotal int64      `json:"peak_daily_total"`
	LastActiveDay  *time.Time `json:"last_active_day,omitempty"`
	UpdatedAt      time.Time  `json:"updated_at"`
}

// UserTokenUsageDaily is one day's token aggregate for a user.
type UserTokenUsageDaily struct {
	Day          time.Time `json:"day"`
	InputTokens  int64     `json:"input_tokens"`
	OutputTokens int64     `json:"output_tokens"`
	TotalTokens  int64     `json:"total_tokens"`
	RunCount     int64     `json:"run_count"`
}

// UserProfile is the self-described, user-editable profile that personalizes a
// researcher's agent runs. It is persisted under UserAccount.metadata.profile.
type UserProfile struct {
	DisplayName       string `json:"display_name,omitempty"`
	Title             string `json:"title,omitempty"`
	Institution       string `json:"institution,omitempty"`
	ResearchInterests string `json:"research_interests,omitempty"`
	Bio               string `json:"bio,omitempty"`
}

// UpdateUserProfileInput carries a full replacement of the editable profile.
type UpdateUserProfileInput struct {
	UserID  string
	Profile UserProfile
}

type BisqueCredentialRecord struct {
	SessionID          string    `json:"session_id"`
	UserID             string    `json:"user_id"`
	OrgID              string    `json:"org_id,omitempty"`
	RootURL            string    `json:"root_url"`
	Username           string    `json:"username"`
	PasswordCiphertext string    `json:"password_ciphertext"`
	PasswordNonce      string    `json:"password_nonce"`
	PasswordKeyID      string    `json:"password_key_id"`
	PasswordAlgorithm  string    `json:"password_algorithm"`
	Status             string    `json:"status"`
	LastVerifiedAt     time.Time `json:"last_verified_at,omitempty"`
	CreatedAt          time.Time `json:"created_at"`
	UpdatedAt          time.Time `json:"updated_at"`
	Metadata           JSONMap   `json:"metadata"`
}

type Organization struct {
	OrgID     string    `json:"org_id"`
	Name      string    `json:"name"`
	Status    string    `json:"status,omitempty"`
	CreatedAt time.Time `json:"created_at"`
	UpdatedAt time.Time `json:"updated_at"`
	Metadata  JSONMap   `json:"metadata"`
}

type CreateUserInput struct {
	UserID      string
	Email       string
	DisplayName string
	Role        string
	Status      string
	OrgID       string
	Metadata    JSONMap
}

type CreateOrganizationInput struct {
	OrgID    string
	Name     string
	Status   string
	Metadata JSONMap
}

type UpsertBisqueCredentialInput struct {
	SessionID          string
	UserID             string
	OrgID              string
	RootURL            string
	Username           string
	PasswordCiphertext string
	PasswordNonce      string
	PasswordKeyID      string
	PasswordAlgorithm  string
	Status             string
	LastVerifiedAt     time.Time
	Metadata           JSONMap
}
