package httpapi

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// The Python services have the same test, so both sides stay equal to backend/shared/imaging_limits.json.
func TestImagingLimitsMatchTheSharedFile(t *testing.T) {
	t.Parallel()

	data, err := os.ReadFile(filepath.Join("..", "..", "..", "shared", "imaging_limits.json"))
	if err != nil {
		t.Fatal(err)
	}
	var shared domain.JSONMap
	if err := json.Unmarshal(data, &shared); err != nil {
		t.Fatal(err)
	}
	delete(shared, "_comment")
	limits, err := storedJSON(map[string]any{
		"max_tile_edge":                maxImageTileEdge,
		"max_composite_channels":       maxCompositeImageChannels,
		"max_scalar_volume_bytes":      defaultScalarVolumeInFlightBytes,
		"max_video_frames":             videoExportCompleteFrameLimit,
		"video_frames_per_second":      videoExportFPS,
		"max_video_frame_edge":         videoExportFrameEdge,
		"max_video_enhancement_length": videoExportEnhancementLimit,
		"max_feature_ids":              hdf5FeatureIDsMaxUnique,
		"max_feature_ids_bytes":        hdf5FeatureIDsMaxQueryBytes,
		"bioio_extensions":             bioioExtensions,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(limits, shared) {
		t.Errorf("limits = %v, the shared file has %v", limits, shared)
	}
}
