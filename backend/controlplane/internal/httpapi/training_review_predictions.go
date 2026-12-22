package httpapi

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"path"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

const maxReviewPredictionsBytes = 8 << 20

type reviewPredictionRow struct {
	InputPath  string          `json:"input_path"`
	ResourceID string          `json:"source_resource_id"`
	SHA256     string          `json:"source_sha256"`
	Width      *int            `json:"width"`
	Height     *int            `json:"height"`
	Boxes      json.RawMessage `json:"boxes"`
}

// Read the owned artifact on the server. Neither a browser-provided path nor a
// filename grants file access; both catalog ownership and managed-root checks
// apply before any bytes are decoded.
func (deps ServerDeps) readReviewPredictions(r *http.Request, p requestPrincipal, id string, source domain.ResourceRecord, width, height int) ([]domain.TrainingReviewProposal, *domain.TrainingReviewPredictionSource, error) {
	f, record, err := deps.openReviewSource(r.Context(), id, p)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, maxReviewPredictionsBytes+1))
	if err != nil {
		return nil, nil, err
	}
	if len(data) > maxReviewPredictionsBytes {
		return nil, nil, fmt.Errorf("%w: predictions must be smaller than 8 MB", store.ErrInvalidTrainingReview)
	}
	sum := sha256.Sum256(data)
	digest := hex.EncodeToString(sum[:])
	if digest != record.SHA256 {
		return nil, nil, store.Conflictf("the bytes of %s changed since it was uploaded; re-import it", record.OriginalName)
	}
	proposals, err := parseReviewPredictions(data, source, width, height)
	if err != nil {
		return nil, nil, err
	}
	return proposals, &domain.TrainingReviewPredictionSource{ResourceID: record.ResourceID, SHA256: digest, OriginalName: record.OriginalName}, nil
}

func parseReviewPredictions(data []byte, source domain.ResourceRecord, width, height int) ([]domain.TrainingReviewProposal, error) {
	return parseReviewPredictionFile(data, source, width, height, false)
}

func parseReviewPredictionFile(data []byte, source domain.ResourceRecord, width, height int, local bool) ([]domain.TrainingReviewProposal, error) {
	invalid := func(message string) ([]domain.TrainingReviewProposal, error) {
		return nil, fmt.Errorf("%w: %s", store.ErrInvalidTrainingReview, message)
	}
	var payload struct {
		reviewPredictionRow
		Predictions json.RawMessage `json:"predictions"`
	}
	if err := json.Unmarshal(data, &payload); err != nil {
		return invalid("choose a valid RareSpot predictions JSON file")
	}
	row := payload.reviewPredictionRow
	if !local && payload.Predictions == nil && row.ResourceID == "" && row.InputPath == "" {
		return invalid("stored predictions must identify their source image; use RareSpot predictions.json or include source_resource_id")
	}
	if payload.Predictions != nil {
		if row.ResourceID != "" || row.SHA256 != "" || row.Width != nil || row.Height != nil || row.InputPath != "" || row.Boxes != nil {
			return invalid("ambiguous source identity in the file header")
		}
		var rows []reviewPredictionRow
		if err := json.Unmarshal(payload.Predictions, &rows); err != nil || len(rows) == 0 || len(rows) > 1000 {
			return invalid("predictions must contain 1–1,000 source frames")
		}
		// Display filenames are not identity: two catalog resources can share
		// a name even when the artifact contains only one of them.
		matches := []reviewPredictionRow{}
		best := 0
		for _, candidate := range rows {
			base := path.Base(strings.ReplaceAll(candidate.InputPath, `\`, "/"))
			rank := 0
			if candidate.ResourceID != "" {
				if candidate.ResourceID == source.ResourceID {
					rank = 3
				}
			} else if candidate.SHA256 != "" && candidate.SHA256 == source.SHA256 && candidate.InputPath == "" {
				rank = 2
			} else if base == path.Base(strings.ReplaceAll(source.StoragePath, `\`, "/")) && source.StoragePath != "" {
				rank = 2
			}
			if local && rank > 0 && best > 0 {
				return invalid("multiple rows match this image")
			}
			if rank > best {
				best = rank
				matches = nil
			}
			if rank > 0 && rank == best {
				matches = append(matches, candidate)
			}
		}
		if len(matches) != 1 {
			return invalid("predictions must contain exactly one matching source image; use resource IDs or original storage filenames to resolve duplicate names")
		}
		row = matches[0]
	} else if row.ResourceID != "" && row.ResourceID != source.ResourceID {
		return invalid("predictions belong to another source image")
	} else if row.ResourceID == "" && row.InputPath != "" {
		base := path.Base(strings.ReplaceAll(row.InputPath, `\`, "/"))
		if source.StoragePath == "" || base != path.Base(strings.ReplaceAll(source.StoragePath, `\`, "/")) {
			return invalid("predictions belong to another source image")
		}
	}
	if local && row.InputPath != "" {
		base := path.Base(strings.ReplaceAll(row.InputPath, `\`, "/"))
		if base != path.Base(strings.ReplaceAll(source.StoragePath, `\`, "/")) && !(base == source.OriginalName && (row.ResourceID == source.ResourceID || row.SHA256 == source.SHA256)) {
			return invalid("the source path does not identify this image")
		}
	}
	if row.SHA256 != "" && row.SHA256 != source.SHA256 {
		return invalid("prediction source digest does not match this image")
	}
	if (row.Width != nil && *row.Width != width) || (row.Height != nil && *row.Height != height) {
		return invalid("prediction dimensions do not match the source raster")
	}
	var boxes []struct {
		ClassName  string    `json:"class_name"`
		XYXY       []float64 `json:"xyxy"`
		Stability  *float64  `json:"stability"`
		Confidence *float64  `json:"confidence"`
	}
	if len(row.Boxes) == 0 || string(row.Boxes) == "null" {
		return invalid("predictions require an explicit boxes array, including for an empty frame")
	}
	if err := json.Unmarshal(row.Boxes, &boxes); err != nil || len(boxes) > 10000 {
		return invalid("predictions require at most 10,000 valid boxes per frame")
	}
	proposals := make([]domain.TrainingReviewProposal, 0, len(boxes))
	for index, box := range boxes {
		if len(box.XYXY) != 4 {
			return invalid("prediction boxes require four source-pixel coordinates")
		}
		b := domain.TrainingReviewBox{X: box.XYXY[0], Y: box.XYXY[1], Width: box.XYXY[2] - box.XYXY[0], Height: box.XYXY[3] - box.XYXY[1]}
		proposals = append(proposals, domain.TrainingReviewProposal{ID: fmt.Sprintf("proposal_%d", index), ClassName: box.ClassName, Box: b, Stability: box.Stability, Confidence: box.Confidence})
	}
	frame := domain.TrainingReviewFrame{ModelKey: "yolov5_rarespot", ResourceID: source.ResourceID, OwnerUserID: source.OwnerUserID, SourceSHA256: source.SHA256, Width: width, Height: height, Proposals: proposals}
	if err := store.ValidateTrainingReviewFrame(frame); err != nil {
		return nil, err
	}
	return proposals, nil
}
