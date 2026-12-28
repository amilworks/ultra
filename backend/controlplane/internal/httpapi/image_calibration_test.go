package httpapi

import (
	"math"
	"testing"
)

// maskSourceForTest is a TIFF that can be shown as a mask.
func maskSourceForTest(t *testing.T, timepoints, channels int, dtype string) maskSource {
	t.Helper()
	source, ok := maskSourceOf(testScalarMaskViewerInfo(timepoints, channels, 5, dtype), resourceRecord{
		OriginalName: "volume.tif", ContentType: "image/tiff", SHA256: "source-sha",
	})
	if !ok {
		t.Fatalf("a complete description of a %s volume was refused", dtype)
	}
	return source
}

func TestMasksNeedTheWholePromiseOfTheImageService(t *testing.T) {
	t.Parallel()

	info := testScalarMaskViewerInfo(1, 1, 3, "uint16")
	delete(info, "phys")
	delete(info["viewer"].(map[string]any), "volume_mode")
	record := resourceRecord{OriginalName: "volume.tif", ContentType: "image/tiff", SHA256: "source-sha"}
	withoutEachKey(info, func(key string) {
		if _, ok := maskSourceOf(info, record); ok {
			t.Errorf("masks are offered without %s", key)
		}
	})
	info["scalar_mask_capability"].(map[string]any)["projection"] = "maximum"
	if _, ok := maskSourceOf(info, record); ok {
		t.Error("masks are offered with a promise that the page does not know")
	}
}

func TestASavedMaskNeedsAllOfItsEvidence(t *testing.T) {
	t.Parallel()

	source := maskSourceForTest(t, 3, 2, "uint8")
	evidence := map[string]any{
		"method": "otsu-256-v1", "value": 120.5, "domain": "raw", "foreground": "above", "channel": 1, "t": 2,
		"sample_scope": "stratified_z", "sample_count": 100, "sampling_algorithm": "scalar-profile-otsu-256-v1",
		"sampling_strategy": "stratified-z-spatial", "z_samples": []any{0, 2, 4}, "source_sha256": "source-sha", "bins": 256,
	}
	sent := map[string]any{
		"version": 1, "source_sha256": "source-sha",
		"selections": map[string]any{"c1:t2": map[string]any{
			"channel": 1, "t": 2, "render_mode": "mask", "threshold_method": "manual", "threshold_value": 133.5,
			"threshold_foreground": "above", "threshold_provenance": evidence, "expected_revision": 4,
		}},
	}

	stored, replaced, err := validateViewerCalibrationMetadata(sent, source)
	if err != nil || len(replaced) != 1 || replaced["c1:t2"] != 4 {
		t.Fatalf("a complete mask was refused: %v, replaced = %v", err, replaced)
	}
	core := testScalarMaskViewerInfo(3, 2, 5, "uint8")
	core["display_defaults"] = map[string]any{"volume_channel": 1, "time_index": 2}
	injectViewerCalibrationDefaults(core, stored, source)
	selection, ok := core["viewer_calibrations"].(map[string]any)["selections"].(map[string]any)["c1:t2"].(calibrationSelection)
	if !ok || *selection.Revision != 5 || selection.ExpectedRevision != nil ||
		selection.ThresholdValue != 133 || selection.ThresholdProvenance.Value != 120 {
		t.Errorf("the stored mask reads as %+v", selection)
	}
	if defaults := core["display_defaults"].(map[string]any); defaults["scalar_threshold_value"] != 133.0 {
		t.Errorf("the page opens with %v", defaults)
	}

	withoutEachKey(sent, func(key string) {
		if _, _, err := validateViewerCalibrationMetadata(sent, source); err == nil {
			t.Errorf("a mask was stored without %s", key)
		}
	})
	for name, change := range map[string]map[string]any{
		"another file":             {"source_sha256": "other-sha"},
		"another channel":          {"channel": 0},
		"another scope":            {"sample_scope": "volume"},
		"an unknown strategy":      {"sampling_strategy": "every other", "sample_scope": ""},
		"samples from no plane":    {"z_samples": []any{}},
		"a plane twice":            {"z_samples": []any{0, 2, 2}},
		"a plane before the first": {"z_samples": []any{-1, 2}},
		"a note":                   {"note": "by hand"},
	} {
		kept := map[string]any{}
		for key, value := range change {
			kept[key] = evidence[key]
			evidence[key] = value
		}
		if _, _, err := validateViewerCalibrationMetadata(sent, source); err == nil {
			t.Errorf("a mask was stored with evidence from %s", name)
		}
		for key, value := range kept {
			evidence[key] = value
			if value == nil {
				delete(evidence, key)
			}
		}
	}
}

func TestAThresholdSelectsTheSameVoxelsWhenRounded(t *testing.T) {
	t.Parallel()

	for dtype, limits := range maskDTypes {
		source := maskSourceForTest(t, 1, 1, dtype)
		for _, limit := range []float64{-1e9, limits[0] - 1, limits[0] - 0.5, limits[0], 12.7, 13, limits[1] - 0.5, limits[1], 1e9} {
			rounded := source.threshold(limit)
			if rounded != math.Trunc(rounded) || rounded < limits[0]-1 || rounded > limits[1] {
				t.Errorf("%s: %v is rounded to %v", dtype, limit, rounded)
			}
			for value := limits[0]; value <= limits[1]; value++ {
				if (value > limit) != (value > rounded) {
					t.Fatalf("%s: %v selects the value %v, %v does not", dtype, limit, value, rounded)
				}
			}
		}
	}
}
