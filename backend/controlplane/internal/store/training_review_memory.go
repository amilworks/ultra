package store

import (
	"context"
	"sort"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

type memoryReviewReceipt struct {
	hash    string
	receipt domain.TrainingReviewReceipt
}

func (s *MemoryStore) reviewAccessibleLocked(f domain.TrainingReviewFrame, user string) bool {
	r, ok := s.resources[f.ResourceID]
	return ok && r.Status == "active" && r.OwnerUserID == user && f.OwnerUserID == user && r.SHA256 == f.SourceSHA256
}

func (s *MemoryStore) reviewGoldLocked(f domain.TrainingReviewFrame) bool {
	for id, items := range s.training.goldItems {
		gold := s.training.goldSets[id]
		if gold.ModelKey != f.ModelKey {
			continue
		}
		for _, item := range items {
			if item.ContentSHA256 == f.SourceSHA256 {
				return true
			}
		}
	}
	return false
}

func (s *MemoryStore) CreateTrainingReviewFrame(ctx context.Context, f domain.TrainingReviewFrame) (domain.TrainingReviewFrame, error) {
	if err := ValidateTrainingReviewFrame(f); err != nil {
		return domain.TrainingReviewFrame{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.reviewAccessibleLocked(f, f.OwnerUserID) {
		return domain.TrainingReviewFrame{}, ErrNotFound
	}
	if origin := f.PredictionSource; origin != nil {
		resource, found := s.resources[origin.ResourceID]
		if !found || resource.OwnerUserID != f.OwnerUserID || resource.Status != "active" {
			return domain.TrainingReviewFrame{}, ErrNotFound
		}
		if resource.SHA256 != origin.SHA256 {
			return domain.TrainingReviewFrame{}, ErrConflict
		}
	}
	if s.reviewGoldLocked(f) {
		return domain.TrainingReviewFrame{}, ErrConflict
	}
	count := 0
	for _, existing := range s.training.reviewFrames {
		if existing.ModelKey == f.ModelKey && s.reviewAccessibleLocked(existing, f.OwnerUserID) && !s.reviewGoldLocked(existing) {
			count++
		}
		if existing.OwnerUserID == f.OwnerUserID && existing.ModelKey == f.ModelKey && existing.SourceSHA256 == f.SourceSHA256 {
			if !s.reviewAccessibleLocked(existing, f.OwnerUserID) {
				return domain.TrainingReviewFrame{}, ErrNotFound
			}
			return cloneReview(existing), nil
		}
	}
	if count >= 1000 {
		return domain.TrainingReviewFrame{}, ErrReviewPoolFull
	}
	f.FrameID = domain.NewID("review")
	f.Revision = 1
	f.Status = "draft"
	f.Annotations = []domain.TrainingReviewAnnotation{}
	if f.Proposals == nil {
		f.Proposals = []domain.TrainingReviewProposal{}
	}
	f.CreatedAt = domain.Now()
	f.UpdatedAt = f.CreatedAt
	s.training.reviewFrames[f.FrameID] = cloneReview(f)
	return cloneReview(f), nil
}

func (s *MemoryStore) ListTrainingReviewFrames(ctx context.Context, model, user string, limit, offset int) ([]domain.TrainingReviewFrame, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	frames := []domain.TrainingReviewFrame{}
	for _, f := range s.training.reviewFrames {
		if f.ModelKey == model && s.reviewAccessibleLocked(f, user) && !s.reviewGoldLocked(f) {
			frames = append(frames, cloneReview(f))
		}
	}
	sort.Slice(frames, func(i, j int) bool {
		if frames[i].CreatedAt.Equal(frames[j].CreatedAt) {
			return frames[i].FrameID < frames[j].FrameID
		}
		return frames[i].CreatedAt.Before(frames[j].CreatedAt)
	})
	return paginateTraining(frames, limit, offset), nil
}

func (s *MemoryStore) GetTrainingReviewFrame(ctx context.Context, id, model, user string) (domain.TrainingReviewFrame, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	f, ok := s.training.reviewFrames[id]
	if !ok || f.ModelKey != model || !s.reviewAccessibleLocked(f, user) || s.reviewGoldLocked(f) {
		return domain.TrainingReviewFrame{}, ErrNotFound
	}
	return cloneReview(f), nil
}

func (s *MemoryStore) UpdateTrainingReviewFrame(ctx context.Context, in domain.UpdateTrainingReviewInput) (domain.TrainingReviewReceipt, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, ok := s.training.reviewFrames[in.FrameID]
	if !ok || f.ModelKey != in.ModelKey || !s.reviewAccessibleLocked(f, in.UserID) {
		return domain.TrainingReviewReceipt{}, ErrNotFound
	}
	key := in.FrameID + "/" + in.MutationID
	if saved, ok := s.training.reviewReceipts[key]; ok {
		if saved.hash != reviewRequestHash(in) {
			return domain.TrainingReviewReceipt{}, ErrConflict
		}
		receipt := saved.receipt
		receipt.Frame = cloneReview(receipt.Frame)
		return receipt, nil
	}
	if s.reviewGoldLocked(f) {
		return domain.TrainingReviewReceipt{}, ErrConflict
	}
	if err := validateReviewUpdate(f, in); err != nil {
		return domain.TrainingReviewReceipt{}, err
	}
	f = applyReviewUpdate(f, in)
	s.training.reviewFrames[f.FrameID] = cloneReview(f)
	receipt := domain.TrainingReviewReceipt{MutationID: in.MutationID, Frame: cloneReview(f)}
	s.training.reviewReceipts[key] = memoryReviewReceipt{hash: reviewRequestHash(in), receipt: receipt}
	order := append(s.training.reviewReceiptOrder[f.FrameID], key)
	for len(order) > reviewReceiptsPerFrame {
		delete(s.training.reviewReceipts, order[0])
		order = order[1:]
	}
	s.training.reviewReceiptOrder[f.FrameID] = order
	return receipt, nil
}
