package store

import (
	"context"
	"errors"
	"sort"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func (s *MemoryStore) CreateTrainingGoldSetDraft(ctx context.Context, input domain.CreateTrainingGoldSetInput) (domain.TrainingGoldSetRecord, error) {
	_ = ctx
	modelKey := strings.TrimSpace(input.ModelKey)
	if modelKey == "" {
		return domain.TrainingGoldSetRecord{}, errors.New("gold set model key is required")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.training.models[modelKey]; !ok {
		return domain.TrainingGoldSetRecord{}, ErrNotFound
	}
	goldSetID := strings.TrimSpace(input.GoldSetID)
	if goldSetID == "" {
		goldSetID = domain.NewID("gold_set")
	}
	if _, exists := s.training.goldSets[goldSetID]; exists {
		return domain.TrainingGoldSetRecord{}, ErrConflict
	}
	var version int64
	for _, set := range s.training.goldSets {
		if set.ModelKey != modelKey {
			continue
		}
		if set.Status == "draft" || set.Status == "freezing" {
			return domain.TrainingGoldSetRecord{}, ErrConflict
		}
		if set.Version > version {
			version = set.Version
		}
	}
	createdByUserID := strings.TrimSpace(input.CreatedByUserID)
	if createdByUserID == "" {
		createdByUserID = "local-user"
	}
	record := domain.TrainingGoldSetRecord{
		GoldSetID:       goldSetID,
		ModelKey:        modelKey,
		Version:         version + 1,
		LabelStats:      domain.JSONMap{},
		StrataSummary:   domain.JSONMap{},
		Provenance:      domain.JSONMap{},
		Status:          "draft",
		CreatedAt:       domain.Now(),
		CreatedByUserID: createdByUserID,
	}
	s.training.goldSets[record.GoldSetID] = record
	return cloneTrainingGoldSet(record), nil
}

func (s *MemoryStore) GetTrainingGoldSet(ctx context.Context, goldSetID string) (domain.TrainingGoldSetRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	record, ok := s.training.goldSets[strings.TrimSpace(goldSetID)]
	if !ok {
		return domain.TrainingGoldSetRecord{}, ErrNotFound
	}
	return cloneTrainingGoldSet(record), nil
}

func (s *MemoryStore) GetCurrentTrainingGoldSet(ctx context.Context, modelKey string) (domain.TrainingGoldSetRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	modelKey = strings.TrimSpace(modelKey)
	var current domain.TrainingGoldSetRecord
	found := false
	for _, set := range s.training.goldSets {
		if set.ModelKey != modelKey || set.Status != "frozen" {
			continue
		}
		if !found || set.Version > current.Version {
			current = set
			found = true
		}
	}
	if !found {
		return domain.TrainingGoldSetRecord{}, ErrNotFound
	}
	return cloneTrainingGoldSet(current), nil
}

func (s *MemoryStore) ListTrainingGoldSets(ctx context.Context, modelKey string, limit int) ([]domain.TrainingGoldSetRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	modelKey = strings.TrimSpace(modelKey)
	records := []domain.TrainingGoldSetRecord{}
	for _, set := range s.training.goldSets {
		if set.ModelKey != modelKey {
			continue
		}
		records = append(records, cloneTrainingGoldSet(set))
	}
	sort.Slice(records, func(i, j int) bool { return records[i].Version > records[j].Version })
	return take(records, limit), nil
}

func (s *MemoryStore) nextTrainingGoldSetLocked(input domain.UpdateTrainingGoldSetStateInput) (domain.TrainingGoldSetRecord, error) {
	record, ok := s.training.goldSets[strings.TrimSpace(input.GoldSetID)]
	if !ok {
		return domain.TrainingGoldSetRecord{}, ErrNotFound
	}
	var err error
	if record.Status, err = nextTrainingGoldSetStatus(record.Status, input.Status); err != nil {
		return domain.TrainingGoldSetRecord{}, err
	}
	if contentHash := strings.TrimSpace(input.ContentHash); contentHash != "" {
		for _, other := range s.training.goldSets {
			if other.GoldSetID != record.GoldSetID && other.ContentHash == contentHash {
				return domain.TrainingGoldSetRecord{}, ErrConflict
			}
		}
		record.ContentHash = contentHash
	}
	if input.ItemCount > 0 {
		record.ItemCount = input.ItemCount
	}
	if input.LabelStats != nil {
		record.LabelStats = cloneJSONMap(input.LabelStats)
	}
	if input.StrataSummary != nil {
		record.StrataSummary = cloneJSONMap(input.StrataSummary)
	}
	if input.Provenance != nil {
		record.Provenance = cloneJSONMap(input.Provenance)
	}
	if uri := strings.TrimSpace(input.SplitManifestURI); uri != "" {
		record.SplitManifestURI = uri
	}
	if record.Status == "frozen" && record.FrozenAt == nil {
		now := domain.Now()
		record.FrozenAt = &now
	}
	return record, nil
}

func (s *MemoryStore) finishTrainingGoldFreezeLocked(input domain.TrainingGoldFreezeResult) (domain.TrainingGoldSetRecord, error) {
	set, err := s.nextTrainingGoldSetLocked(input.State)
	if err != nil {
		return domain.TrainingGoldSetRecord{}, err
	}
	seen := map[string]struct{}{}
	records := make([]domain.TrainingGoldItemRecord, 0, len(input.Items))
	for _, item := range input.Items {
		itemID := strings.TrimSpace(item.ItemID)
		if itemID == "" {
			return domain.TrainingGoldSetRecord{}, errors.New("gold item id is required")
		}
		if _, dup := seen[itemID]; dup {
			return domain.TrainingGoldSetRecord{}, ErrConflict
		}
		seen[itemID] = struct{}{}
		records = append(records, cloneTrainingGoldItem(domain.TrainingGoldItemRecord{
			GoldSetID:     set.GoldSetID,
			ItemID:        itemID,
			SourceRef:     item.SourceRef,
			Slice:         strings.TrimSpace(item.Slice),
			LabelKind:     strings.TrimSpace(item.LabelKind),
			ContentSHA256: strings.TrimSpace(item.ContentSHA256),
			Phash:         item.Phash,
			GTLabelSHA256: strings.TrimSpace(item.GTLabelSHA256),
			GTLabelURI:    strings.TrimSpace(item.GTLabelURI),
			Width:         item.Width,
			Height:        item.Height,
			Metadata:      item.Metadata,
			FootprintGeom: item.FootprintGeom,
			StrataTags:    item.StrataTags,
		}))
	}
	s.training.goldSets[set.GoldSetID], s.training.goldItems[set.GoldSetID] = set, records
	return set, nil
}

func (s *MemoryStore) ListTrainingGoldItems(ctx context.Context, goldSetID string, limit int, offset int) ([]domain.TrainingGoldItemRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	items := s.training.goldItems[strings.TrimSpace(goldSetID)]
	records := make([]domain.TrainingGoldItemRecord, 0, len(items))
	for _, item := range items {
		records = append(records, cloneTrainingGoldItem(item))
	}
	sort.Slice(records, func(i, j int) bool { return records[i].ItemID < records[j].ItemID })
	return paginateTraining(records, limit, offset), nil
}

// trainingGoldSetTransitionAllowed encodes the gold-set lifecycle:
// draft→freezing→frozen|failed, failed→freezing (retry). Frozen gold sets are
// immutable.
func trainingGoldSetTransitionAllowed(from string, to string) bool {
	switch from {
	case "draft":
		return to == "freezing"
	case "freezing":
		return to == "frozen" || to == "failed"
	case "failed":
		return to == "freezing"
	default:
		return false
	}
}

func nextTrainingGoldSetStatus(from string, to string) (string, error) {
	if !trainingGoldSetTransitionAllowed(from, to) {
		return "", Conflictf("the gold set has changed in the meantime: it is %s now", from)
	}
	return to, nil
}

func cloneTrainingGoldSet(record domain.TrainingGoldSetRecord) domain.TrainingGoldSetRecord {
	record.LabelStats = cloneJSONMap(record.LabelStats)
	record.StrataSummary = cloneJSONMap(record.StrataSummary)
	record.Provenance = cloneJSONMap(record.Provenance)
	record.FrozenAt = utcTimePtr(record.FrozenAt)
	return record
}

func cloneTrainingGoldItem(record domain.TrainingGoldItemRecord) domain.TrainingGoldItemRecord {
	record.SourceRef = cloneJSONMap(record.SourceRef)
	record.Metadata = cloneJSONMap(record.Metadata)
	record.FootprintGeom = cloneJSONMap(record.FootprintGeom)
	record.StrataTags = cloneJSONMap(record.StrataTags)
	record.Phash = cloneStringPtr(record.Phash)
	record.Width = cloneInt64Ptr(record.Width)
	record.Height = cloneInt64Ptr(record.Height)
	return record
}
