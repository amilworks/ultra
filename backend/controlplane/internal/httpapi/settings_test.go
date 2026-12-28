package httpapi

import (
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/config"
)

func TestSettingsOfThisPackageStopTheStartWhenTheyCannotBeRead(t *testing.T) {
	names := []string{
		"ULTRA_CONTROL_IMAGE_CACHE_BYTES",
		"ULTRA_CONTROL_IMAGE_SERVICE_MAX_CONNS",
		"ULTRA_CONTROL_IMAGE_SLICE_CACHE_BYTES",
		"ULTRA_CONTROL_MODEL_NOTES_PROPOSALS_ENABLED",
		"ULTRA_CONTROL_MODEL_NOTES_READ_ENABLED",
		"ULTRA_CONTROL_MODEL_PRICES",
		"ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE",
		"ULTRA_CONTROL_NIFTI_DECOMPRESS_CONCURRENCY",
		"ULTRA_CONTROL_NIFTI_DECOMPRESS_TIMEOUT_S",
		"ULTRA_CONTROL_NOTES_REQUIRE_EXPECTED_REVISION",
		"ULTRA_CONTROL_PREVIEW_INFLIGHT_BYTES",
		"ULTRA_CONTROL_PYRAMID_FAILURE_BACKOFF_SECONDS",
		"ULTRA_CONTROL_SCALAR_VOLUME_INFLIGHT_BYTES",
		"ULTRA_CONTROL_SCENE3D_FAILURE_BACKOFF_SECONDS",
		"ULTRA_CONTROL_SCENE3D_INFLIGHT_BYTES",
		"ULTRA_CONTROL_THUMBNAIL_INFLIGHT_BYTES",
		"ULTRA_CONTROL_TRAINING_MIN_SOAK_HOURS",
		"ULTRA_CONTROL_TRAINING_MIN_SOAK_RUNS",
		"ULTRA_CONTROL_VLM_ENABLED",
		"ULTRA_CONTROL_VLM_MAX_CONCURRENCY",
		"ULTRA_CONTROL_VLM_MAX_EDGE",
		"ULTRA_CONTROL_VLM_TIMEOUT_S",
		"ULTRA_RARESPOT_SERVING_RESOLVER",
	}
	for _, name := range names {
		t.Setenv(name, "yes please")
	}

	err := config.Load().Validate()

	if err == nil {
		t.Fatal("Validate accepts values that cannot be read")
	}
	for _, name := range names {
		if !strings.Contains(err.Error(), name+" must be ") {
			t.Errorf("the message does not name %s: %v", name, err)
		}
	}
}
