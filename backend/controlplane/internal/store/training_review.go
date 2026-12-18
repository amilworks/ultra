package store

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"regexp"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

var ErrInvalidTrainingReview = errors.New("invalid training review")
var reviewIDPattern = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,128}$`)

func validReviewClass(value string) bool { return value == "prairie_dog" || value == "burrow" }

func validReviewBox(b domain.TrainingReviewBox, width, height int) bool {
	for _, n := range []float64{b.X, b.Y, b.Width, b.Height} {
		if math.IsNaN(n) || math.IsInf(n, 0) {
			return false
		}
	}
	return b.X >= 0 && b.Y >= 0 && b.Width >= 2 && b.Height >= 2 && b.X+b.Width <= float64(width)+0.001 && b.Y+b.Height <= float64(height)+0.001
}

func ValidateTrainingReviewFrame(f domain.TrainingReviewFrame) error {
	if f.ModelKey != "yolov5_rarespot" || f.ResourceID == "" || f.OwnerUserID == "" || f.Width < 1 || f.Height < 1 || int64(f.Width)*int64(f.Height) > 100_000_000 || len(f.Proposals) > 10000 || len(f.SourceSHA256) != 64 {
		return fmt.Errorf("%w: a supported source image is required", ErrInvalidTrainingReview)
	}
	ids := map[string]bool{}
	if origin := f.PredictionSource; origin != nil {
		if origin.ResourceID == "" || origin.OriginalName == "" || len(origin.SHA256) != 64 {
			return fmt.Errorf("%w: invalid prediction source", ErrInvalidTrainingReview)
		}
		if _, err := hex.DecodeString(origin.SHA256); err != nil {
			return fmt.Errorf("%w: invalid prediction digest", ErrInvalidTrainingReview)
		}
	}
	for _, p := range f.Proposals {
		if !reviewIDPattern.MatchString(p.ID) || ids[p.ID] || !validReviewClass(p.ClassName) || !validReviewBox(p.Box, f.Width, f.Height) || (p.Stability != nil && (math.IsNaN(*p.Stability) || *p.Stability < 0 || *p.Stability > 1)) || (p.Confidence != nil && (math.IsNaN(*p.Confidence) || *p.Confidence < 0 || *p.Confidence > 1)) {
			return fmt.Errorf("%w: invalid proposal %q", ErrInvalidTrainingReview, p.ID)
		}
		ids[p.ID] = true
	}
	return nil
}

func validateReviewUpdate(f domain.TrainingReviewFrame, in domain.UpdateTrainingReviewInput) error {
	if !reviewIDPattern.MatchString(in.MutationID) || in.ExpectedRevision < 1 || len(in.Annotations) > 10000 || (in.Status != "draft" && in.Status != "complete") {
		return fmt.Errorf("%w: invalid review request", ErrInvalidTrainingReview)
	}
	if f.Revision != in.ExpectedRevision {
		return ErrConflict
	}
	if f.Status == "complete" && in.Status == "complete" {
		return fmt.Errorf("%w: reopen this frame before editing it", ErrInvalidTrainingReview)
	}
	ids := map[string]bool{}
	originals := map[string]domain.TrainingReviewBox{}
	for _, p := range f.Proposals {
		originals[p.ID] = p.Box
	}
	type label struct {
		name string
		box  domain.TrainingReviewBox
	}
	accepted := map[label]bool{}
	for _, a := range in.Annotations {
		if a.Decision == "accepted" {
			key := label{a.ClassName, a.Box}
			if accepted[key] {
				return fmt.Errorf("%w: this object is already labeled", ErrInvalidTrainingReview)
			}
			accepted[key] = true
		}
		original, exists := originals[a.ID]
		legacyReject := a.Decision == "rejected" && exists && original == a.Box
		// Reopen legacy feedback unchanged so that the reviewer can fix it.
		if in.Status == "draft" && !validReviewBox(a.Box, f.Width, f.Height) {
			for _, previous := range f.Annotations {
				if previous == a {
					legacyReject = true
					break
				}
			}
		}
		if !reviewIDPattern.MatchString(a.ID) || ids[a.ID] || !validReviewClass(a.ClassName) || (!legacyReject && !validReviewBox(a.Box, f.Width, f.Height)) || (a.Decision != "accepted" && a.Decision != "rejected" && a.Decision != "deferred") {
			return fmt.Errorf("%w: invalid annotation %q", ErrInvalidTrainingReview, a.ID)
		}
		if in.Status == "complete" && a.Decision == "deferred" {
			return fmt.Errorf("%w: resolve uncertain annotations first", ErrInvalidTrainingReview)
		}
		ids[a.ID] = true
	}
	if in.Status == "complete" {
		if !in.FullFrameReviewed {
			return fmt.Errorf("%w: inspect the full source frame before completing it", ErrInvalidTrainingReview)
		}
		for _, p := range f.Proposals {
			if !ids[p.ID] {
				return fmt.Errorf("%w: review every proposal before completing this frame", ErrInvalidTrainingReview)
			}
		}
	}
	return nil
}

// reviewReceiptsPerFrame bounds the replay receipts kept for one frame. Each
// receipt holds the whole frame and a reviewer saves once per decision, so an
// unbounded history grows with decisions times frame size. A client only ever
// replays its newest save (every save carries the current revision); a replay
// whose receipt was pruned falls through to the revision check and gets 409,
// which the client's recovery path reconciles.
const reviewReceiptsPerFrame = 8

func reviewRequestHash(in domain.UpdateTrainingReviewInput) string {
	data, _ := json.Marshal(in)
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func cloneReview(f domain.TrainingReviewFrame) domain.TrainingReviewFrame {
	data, _ := json.Marshal(f)
	owner := f.OwnerUserID
	var result domain.TrainingReviewFrame
	_ = json.Unmarshal(data, &result)
	result.OwnerUserID = owner
	return result
}

func applyReviewUpdate(f domain.TrainingReviewFrame, in domain.UpdateTrainingReviewInput) domain.TrainingReviewFrame {
	f.Annotations = append([]domain.TrainingReviewAnnotation{}, in.Annotations...)
	f.Status = in.Status
	f.Revision++
	f.UpdatedAt = domain.Now()
	return f
}
