package store

import (
	"context"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func (s *MemoryStore) CreateArtifact(ctx context.Context, input domain.CreateArtifactInput) (domain.ArtifactRecord, error) {
	_ = ctx
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.runs[input.RunID]; !ok {
		return domain.ArtifactRecord{}, ErrNotFound
	}
	artifactID := input.ArtifactID
	if artifactID == "" {
		artifactID = domain.NewID("artifact")
	}
	if existing, ok := s.artifacts[artifactID]; ok {
		return existing, nil
	}
	now := domain.Now()
	artifact := domain.ArtifactRecord{
		ArtifactID:    artifactID,
		RunID:         input.RunID,
		ThreadID:      input.ThreadID,
		Kind:          input.Kind,
		Path:          input.Path,
		SourcePath:    input.SourcePath,
		PreviewPath:   input.PreviewPath,
		Title:         input.Title,
		ResultGroupID: input.ResultGroupID,
		MimeType:      input.MimeType,
		SizeBytes:     input.SizeBytes,
		SHA256:        input.SHA256,
		StorageURI:    input.StorageURI,
		ToolName:      input.ToolName,
		Category:      input.Category,
		CreatedAt:     now,
		UpdatedAt:     now,
		Metadata:      mapOrEmpty(input.Metadata),
	}
	s.artifacts[artifact.ArtifactID] = artifact
	return artifact, nil
}

func (s *MemoryStore) ListRunArtifactsForUser(ctx context.Context, runID string, userID string, limit int) ([]domain.ArtifactRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	run, ok := s.runs[runID]
	if !ok || run.UserID != userID {
		return nil, ErrNotFound
	}
	artifacts := []domain.ArtifactRecord{}
	for _, artifact := range s.artifacts {
		if artifact.RunID == runID {
			artifacts = append(artifacts, artifact)
		}
	}
	sortNewestFirst(artifacts, func(artifact domain.ArtifactRecord) (time.Time, string) {
		return artifact.CreatedAt, artifact.ArtifactID
	})
	return pageOf(artifacts, limit, 0, runRecordPageSize), nil
}

func (s *MemoryStore) GetArtifactForUser(ctx context.Context, artifactID string, userID string) (domain.ArtifactRecord, error) {
	_ = ctx
	s.mu.RLock()
	defer s.mu.RUnlock()
	artifact, ok := s.artifacts[artifactID]
	if !ok {
		return domain.ArtifactRecord{}, ErrNotFound
	}
	run, ok := s.runs[artifact.RunID]
	if !ok || run.UserID != userID {
		return domain.ArtifactRecord{}, ErrNotFound
	}
	return artifact, nil
}
