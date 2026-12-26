package store

import (
	"context"
	"errors"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store/sqlc"
)

func (s *PostgresStore) CreateArtifact(ctx context.Context, input domain.CreateArtifactInput) (domain.ArtifactRecord, error) {
	artifactID := input.ArtifactID
	if artifactID == "" {
		artifactID = domain.NewID("artifact")
	}
	if input.ArtifactID != "" {
		existing, err := s.getArtifact(ctx, input.ArtifactID)
		if err == nil {
			return existing, nil
		}
		if !errors.Is(err, ErrNotFound) {
			return domain.ArtifactRecord{}, err
		}
	}
	now := domain.Now()
	row, err := s.queries.CreateArtifact(ctx, sqlc.CreateArtifactParams{
		ArtifactID:    artifactID,
		RunID:         input.RunID,
		ThreadID:      nullableText(input.ThreadID),
		Kind:          input.Kind,
		Path:          nullableText(input.Path),
		SourcePath:    nullableText(input.SourcePath),
		PreviewPath:   nullableText(input.PreviewPath),
		Title:         nullableText(input.Title),
		ResultGroupID: nullableText(input.ResultGroupID),
		MimeType:      nullableText(input.MimeType),
		SizeBytes:     nullableInt8(input.SizeBytes),
		Sha256:        nullableText(input.SHA256),
		StorageUri:    nullableText(input.StorageURI),
		ToolName:      nullableText(input.ToolName),
		Category:      nullableText(input.Category),
		CreatedAt:     timestamptz(now),
		UpdatedAt:     timestamptz(now),
		Metadata:      jsonBytes(input.Metadata),
	})
	if err != nil {
		if input.ArtifactID != "" {
			if existing, getErr := s.getArtifact(ctx, input.ArtifactID); getErr == nil {
				return existing, nil
			}
		}
		return domain.ArtifactRecord{}, mapPgError(err)
	}
	return artifactFromRow(row), nil
}

func (s *PostgresStore) ListRunArtifactsForUser(ctx context.Context, runID string, userID string, limit int) ([]domain.ArtifactRecord, error) {
	if _, err := s.GetRunForUser(ctx, runID, userID); err != nil {
		return nil, err
	}
	rows, err := s.queries.ListRunArtifactsForUser(ctx, sqlc.ListRunArtifactsForUserParams{
		RunID:  runID,
		UserID: userID,
		Limit:  limit32(limit, runRecordPageSize),
	})
	if err != nil {
		return nil, err
	}
	artifacts := make([]domain.ArtifactRecord, 0, len(rows))
	for _, row := range rows {
		artifacts = append(artifacts, artifactFromRow(row))
	}
	return artifacts, nil
}

func (s *PostgresStore) getArtifact(ctx context.Context, artifactID string) (domain.ArtifactRecord, error) {
	row, err := s.queries.GetArtifact(ctx, artifactID)
	if err != nil {
		return domain.ArtifactRecord{}, mapPgError(err)
	}
	return artifactFromRow(row), nil
}

func (s *PostgresStore) GetArtifactForUser(ctx context.Context, artifactID string, userID string) (domain.ArtifactRecord, error) {
	row, err := s.queries.GetArtifactForUser(ctx, sqlc.GetArtifactForUserParams{
		ArtifactID: artifactID,
		UserID:     userID,
	})
	if err != nil {
		return domain.ArtifactRecord{}, mapPgError(err)
	}
	return artifactFromRow(row), nil
}

func artifactFromRow(row sqlc.ControlArtifact) domain.ArtifactRecord {
	return domain.ArtifactRecord{
		ArtifactID:    row.ArtifactID,
		RunID:         row.RunID,
		ThreadID:      textValue(row.ThreadID),
		Kind:          row.Kind,
		Path:          textValue(row.Path),
		SourcePath:    textValue(row.SourcePath),
		PreviewPath:   textValue(row.PreviewPath),
		Title:         textValue(row.Title),
		ResultGroupID: textValue(row.ResultGroupID),
		MimeType:      textValue(row.MimeType),
		SizeBytes:     int8Value(row.SizeBytes),
		SHA256:        textValue(row.Sha256),
		StorageURI:    textValue(row.StorageUri),
		ToolName:      textValue(row.ToolName),
		Category:      textValue(row.Category),
		CreatedAt:     timeValue(row.CreatedAt),
		UpdatedAt:     timeValue(row.UpdatedAt),
		Metadata:      jsonMap(row.Metadata),
	}
}
