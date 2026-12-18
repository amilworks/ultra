package domain

import "time"

// Review boxes use the original, unrotated source raster's pixel coordinates.
type TrainingReviewBox struct {
	X      float64 `json:"x"`
	Y      float64 `json:"y"`
	Width  float64 `json:"width"`
	Height float64 `json:"height"`
}

type TrainingReviewProposal struct {
	ID         string            `json:"id"`
	ClassName  string            `json:"class_name"`
	Box        TrainingReviewBox `json:"box"`
	Stability  *float64          `json:"stability,omitempty"`
	Confidence *float64          `json:"confidence,omitempty"`
}

type TrainingReviewAnnotation struct {
	ID        string            `json:"id"`
	Decision  string            `json:"decision"` // accepted, rejected, deferred
	ClassName string            `json:"class_name"`
	Box       TrainingReviewBox `json:"box"`
}

// PredictionSource preserves the exact imported artifact independently of its
// later catalog lifecycle. Proposals still require human review.
type TrainingReviewPredictionSource struct {
	ResourceID   string `json:"resource_id"`
	SHA256       string `json:"sha256"`
	OriginalName string `json:"original_name"`
}

type ReviewSuggestion struct {
	VersionID     string `json:"version_id"`
	WeightsSHA256 string `json:"weights_sha256"`
	JobID         string `json:"job_id"`
	Phash         string `json:"phash"`
	Revision      int64  `json:"revision"`
}
type TrainingReviewFrame struct {
	Suggestion       *ReviewSuggestion               `json:"suggestion,omitempty"`
	FrameID          string                          `json:"frame_id"`
	ModelKey         string                          `json:"model_key"`
	ResourceID       string                          `json:"resource_id"`
	OwnerUserID      string                          `json:"-"`
	SourceName       string                          `json:"source_name"`
	SourceSHA256     string                          `json:"source_sha256"`
	Width            int                             `json:"width"`
	Height           int                             `json:"height"`
	Provenance       string                          `json:"provenance"`
	PredictionSource *TrainingReviewPredictionSource `json:"prediction_source,omitempty"`
	Proposals        []TrainingReviewProposal        `json:"proposals"`
	Annotations      []TrainingReviewAnnotation      `json:"annotations"`
	Status           string                          `json:"status"` // draft, complete
	Revision         int64                           `json:"revision"`
	CreatedAt        time.Time                       `json:"created_at"`
	UpdatedAt        time.Time                       `json:"updated_at"`
}

type UpdateTrainingReviewInput struct {
	FrameID           string                     `json:"-"`
	ModelKey          string                     `json:"-"`
	UserID            string                     `json:"-"`
	MutationID        string                     `json:"mutation_id"`
	ExpectedRevision  int64                      `json:"expected_revision"`
	Annotations       []TrainingReviewAnnotation `json:"annotations"`
	Status            string                     `json:"status"`
	FullFrameReviewed bool                       `json:"full_frame_reviewed"`
}

type TrainingReviewReceipt struct {
	MutationID string              `json:"mutation_id"`
	Frame      TrainingReviewFrame `json:"frame"`
}

// Human edits (including undo and reopening a completed image) advance the
// revision past the one written by the last inference job.
func (f TrainingReviewFrame) CanSuggest(version string) bool {
	return f.Status == "draft" && len(f.Annotations) == 0 && f.Suggestion != nil &&
		f.Suggestion.Revision == f.Revision && f.Suggestion.VersionID != version
}

type ReviewActivity struct {
	Score, Sync, Train, Latest TrainingJobRecord
}
