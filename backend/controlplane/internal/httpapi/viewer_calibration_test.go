package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func testScalarMaskViewerInfo(timeCount, channelCount, depth int, dtype string) map[string]any {
	return map[string]any{
		"axis_sizes": map[string]any{"T": timeCount, "C": channelCount, "Z": depth},
		"metadata":   map[string]any{"array_dtype": dtype},
		"phys":       map[string]any{},
		"viewer": map[string]any{
			"volume_mode":        "slice_stack",
			"render_policy":      "scalar",
			"available_surfaces": []any{"2d", "metadata", "mpr", "volume"},
		},
		"scalar_mask_capability": map[string]any{
			"version":              1,
			"source_authority":     "original",
			"source_format":        "tiff",
			"dtype":                dtype,
			"threshold_domain":     "raw",
			"threshold_foreground": "above",
			"slice_delivery":       "thresholded_png",
			"volume_delivery":      "raw_scalar",
			"volume_sampling":      "nearest",
			"channel_selection":    "single",
			"time_selection":       "single",
			"surfaces":             []any{"2d", "mpr", "volume"},
		},
	}
}

func TestInjectViewerCalibrationDefaultsRequiresMatchingSourceSHA(t *testing.T) {
	t.Parallel()

	baseCore := func() map[string]any {
		core := testScalarMaskViewerInfo(3, 1, 5, "uint8")
		core["data_semantics"] = map[string]any{
			"supported_modes": []any{"intensity", "mask"},
		}
		core["display_defaults"] = map[string]any{
			"volume_channel":          0,
			"time_index":              0,
			"scalar_render_mode":      "auto",
			"scalar_threshold_method": "otsu-256-v1",
			"scalar_threshold_value":  float64(120),
		}
		return core
	}
	selection := func(timeIndex int, threshold float64) domain.JSONMap {
		return domain.JSONMap{
			"channel":              0,
			"t":                    timeIndex,
			"render_mode":          "mask",
			"threshold_method":     "manual",
			"threshold_value":      threshold,
			"threshold_foreground": "above",
			"revision":             1,
			"threshold_provenance": domain.JSONMap{
				"method":             "otsu-256-v1",
				"value":              threshold - 1,
				"domain":             "raw",
				"foreground":         "above",
				"channel":            0,
				"t":                  timeIndex,
				"sample_scope":       "volume",
				"sample_count":       100,
				"sampling_algorithm": "scalar-profile-otsu-256-v1",
				"sampling_strategy":  "exact",
				"z_samples":          []any{0, 1, 2, 3, 4},
				"source_sha256":      "source-sha",
				"bins":               256,
			},
		}
	}
	record := resourceRecord{
		OriginalName: "source.tif",
		ContentType:  "image/tiff",
		SHA256:       "source-sha",
		Metadata: domain.JSONMap{
			"ultra_viewer_calibration_v1": domain.JSONMap{
				"version":       1,
				"source_sha256": "source-sha",
				"selections": domain.JSONMap{
					"c0:t0": selection(0, 133.5),
					"c0:t2": selection(2, 211.5),
				},
			},
		},
	}
	matching := baseCore()
	injectControlPlaneViewerFields(matching, record)
	defaults := matching["display_defaults"].(map[string]any)
	if defaults["scalar_render_mode"] != "mask" || defaults["scalar_threshold_value"] != float64(133) {
		t.Fatalf("matching calibration defaults = %#v", defaults)
	}
	calibrations, ok := matching["viewer_calibrations"].(map[string]any)
	if !ok {
		t.Fatalf("sanitized per-selection calibration map missing: %#v", matching)
	}
	selections := calibrations["selections"].(map[string]any)
	if len(selections) != 2 {
		t.Fatalf("per-selection calibration map = %#v", selections)
	}

	stale := baseCore()
	staleRecord := record
	staleRecord.SHA256 = "new-source-sha"
	injectControlPlaneViewerFields(stale, staleRecord)
	staleDefaults := stale["display_defaults"].(map[string]any)
	if staleDefaults["scalar_render_mode"] != "auto" || staleDefaults["scalar_threshold_value"] != float64(120) {
		t.Fatalf("stale calibration mutated defaults = %#v", staleDefaults)
	}
	if _, exists := stale["viewer_calibrations"]; exists {
		t.Fatalf("stale calibration map was injected: %#v", stale)
	}

	malformed := baseCore()
	malformedRecord := record
	malformedRecord.Metadata = domain.JSONMap{
		"ultra_viewer_calibration_v1": domain.JSONMap{
			"version":       1,
			"source_sha256": "source-sha",
			"selections": domain.JSONMap{
				"c0:t0": selection(0, 133.5),
				"c0:t2": domain.JSONMap{"threshold_method": "manual"},
			},
		},
	}
	injectControlPlaneViewerFields(malformed, malformedRecord)
	malformedDefaults := malformed["display_defaults"].(map[string]any)
	if malformedDefaults["scalar_render_mode"] != "mask" {
		t.Fatalf("valid calibration selection was not retained = %#v", malformedDefaults)
	}
	malformedCalibrations := malformed["viewer_calibrations"].(map[string]any)
	malformedSelections := malformedCalibrations["selections"].(map[string]any)
	if len(malformedSelections) != 1 {
		t.Fatalf("invalid calibration selection was not skipped individually: %#v", malformedSelections)
	}
}

func TestScalarMaskCapabilityFailsClosedForNonTiffOrMalformedDelivery(t *testing.T) {
	t.Parallel()

	for name, testCase := range map[string]struct {
		record resourceRecord
		mutate func(map[string]any)
	}{
		"non-tiff": {
			record: resourceRecord{OriginalName: "volume.nii", ContentType: "application/x-nifti", SHA256: "sha"},
			mutate: func(map[string]any) {},
		},
		"wrong sampling": {
			record: resourceRecord{OriginalName: "volume.tif", ContentType: "image/tiff", SHA256: "sha"},
			mutate: func(core map[string]any) {
				core["scalar_mask_capability"].(map[string]any)["volume_sampling"] = "box"
			},
		},
		"missing surface": {
			record: resourceRecord{OriginalName: "volume.tif", ContentType: "image/tiff", SHA256: "sha"},
			mutate: func(core map[string]any) {
				core["scalar_mask_capability"].(map[string]any)["surfaces"] = []any{"2d"}
			},
		},
	} {
		t.Run(name, func(t *testing.T) {
			core := testScalarMaskViewerInfo(1, 1, 3, "uint16")
			testCase.mutate(core)
			injectControlPlaneViewerFields(core, testCase.record)
			if _, exists := core["scalar_mask_capability"]; exists {
				t.Fatalf("invalid capability survived sanitization: %#v", core["scalar_mask_capability"])
			}
		})
	}
}

func TestViewerCalibrationPatchValidatesBeforeStoreAndMergesSelections(t *testing.T) {
	t.Parallel()

	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/viewerinfo" {
			http.NotFound(w, r)
			return
		}
		info := testScalarMaskViewerInfo(3, 1, 2, "uint8")
		info["display_defaults"] = map[string]any{
			"volume_channel":          0,
			"time_index":              0,
			"scalar_render_mode":      "auto",
			"scalar_threshold_method": "otsu-256-v1",
			"scalar_threshold_value":  120,
		}
		_ = json.NewEncoder(w).Encode(info)
	}))
	defer imageSvc.Close()

	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:           mem,
		UploadRoot:      t.TempDir(),
		ImageServiceURL: imageSvc.URL,
	})
	fileID := uploadNamedFileForProxyTest(t, router, "calibration.tif", testPNGBytes(t, 4, 4))
	resource, err := mem.GetResourceForUser(
		context.Background(),
		fileID,
		"field-researcher",
		"smithsonian",
	)
	if err != nil {
		t.Fatal(err)
	}

	selection := func(
		timeIndex int,
		method string,
		threshold float64,
		provenanceValue float64,
	) map[string]any {
		return map[string]any{
			"channel":              0,
			"t":                    timeIndex,
			"render_mode":          "mask",
			"threshold_method":     method,
			"threshold_value":      threshold,
			"threshold_foreground": "above",
			"expected_revision":    0,
			"threshold_provenance": map[string]any{
				"method":             "otsu-256-v1",
				"value":              provenanceValue,
				"domain":             "raw",
				"foreground":         "above",
				"channel":            0,
				"t":                  timeIndex,
				"sample_scope":       "volume",
				"sample_count":       8,
				"sampling_algorithm": "scalar-profile-otsu-256-v1",
				"sampling_strategy":  "exact",
				"z_samples":          []any{0, 1},
				"source_sha256":      resource.SHA256,
				"bins":               256,
			},
		}
	}
	patch := func(selectionKey string, selected map[string]any) *httptest.ResponseRecorder {
		body, marshalErr := json.Marshal(map[string]any{
			"metadata": map[string]any{
				"ultra_viewer_calibration_v1": map[string]any{
					"version":       1,
					"source_sha256": resource.SHA256,
					"selections": map[string]any{
						selectionKey: selected,
					},
				},
			},
		})
		if marshalErr != nil {
			t.Fatal(marshalErr)
		}
		req := httptest.NewRequest(
			http.MethodPatch,
			"/v2/resources/"+fileID,
			bytes.NewReader(body),
		)
		req.Header.Set("Content-Type", "application/json")
		setProxyOwnerHeaders(req)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}

	invalid := patch("c0:t0", selection(0, "otsu-256-v1", 121, 120))
	if invalid.Code != http.StatusBadRequest {
		t.Fatalf("invalid Otsu patch status=%d body=%s", invalid.Code, invalid.Body.String())
	}
	unchanged, err := mem.GetResourceForUser(
		context.Background(),
		fileID,
		"field-researcher",
		"smithsonian",
	)
	if err != nil {
		t.Fatal(err)
	}
	if _, exists := unchanged.Metadata["ultra_viewer_calibration_v1"]; exists {
		t.Fatalf("invalid calibration mutated resource metadata: %#v", unchanged.Metadata)
	}

	if rec := patch("c0:t0", selection(0, "otsu-256-v1", 120, 120)); rec.Code != http.StatusOK {
		t.Fatalf("T0 calibration patch status=%d body=%s", rec.Code, rec.Body.String())
	}
	twoSelectionResponse := patch("c0:t2", selection(2, "manual", 230, 220))
	if twoSelectionResponse.Code != http.StatusOK {
		t.Fatalf(
			"T2 calibration patch status=%d body=%s",
			twoSelectionResponse.Code,
			twoSelectionResponse.Body.String(),
		)
	}
	var patched resourceResponse
	if err := json.Unmarshal(twoSelectionResponse.Body.Bytes(), &patched); err != nil {
		t.Fatal(err)
	}
	calibration, ok := jsonObject(patched.Resource.Metadata["ultra_viewer_calibration_v1"])
	if !ok {
		t.Fatalf("PATCH response omitted calibration: %#v", patched.Resource.Metadata)
	}
	selections, ok := jsonObject(calibration["selections"])
	if !ok || len(selections) != 2 {
		t.Fatalf("PATCH response did not preserve T0 while adding T2: %#v", calibration)
	}
	for selectionKey, rawSelection := range selections {
		saved, savedOK := jsonObject(rawSelection)
		revision, revisionOK := jsonInt(saved["revision"])
		provenance, provenanceOK := jsonObject(saved["threshold_provenance"])
		if !savedOK || !revisionOK || revision != 1 || !provenanceOK ||
			provenance["source_sha256"] != resource.SHA256 ||
			provenance["sampling_strategy"] != "exact" {
			t.Fatalf("saved selection %s is not reconstructive: %#v", selectionKey, rawSelection)
		}
		if _, exists := saved["expected_revision"]; exists {
			t.Fatalf("write-only expected revision leaked into selection %s: %#v", selectionKey, saved)
		}
	}

	viewerReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/viewer", nil)
	setProxyOwnerHeaders(viewerReq)
	viewerRec := httptest.NewRecorder()
	router.ServeHTTP(viewerRec, viewerReq)
	if viewerRec.Code != http.StatusOK {
		t.Fatalf("viewer reload status=%d body=%s", viewerRec.Code, viewerRec.Body.String())
	}
	var viewer map[string]any
	if err := json.Unmarshal(viewerRec.Body.Bytes(), &viewer); err != nil {
		t.Fatal(err)
	}
	viewerCalibration, ok := jsonObject(viewer["viewer_calibrations"])
	if !ok {
		t.Fatalf("viewer reload omitted calibration: %#v", viewer)
	}
	viewerSelections, ok := jsonObject(viewerCalibration["selections"])
	if !ok || len(viewerSelections) != 2 {
		t.Fatalf("viewer reload selections=%#v, want T0 and T2", viewerCalibration["selections"])
	}

	outOfBounds := patch("c0:t3", selection(3, "manual", 240, 220))
	if outOfBounds.Code != http.StatusBadRequest {
		t.Fatalf("out-of-bounds patch status=%d body=%s", outOfBounds.Code, outOfBounds.Body.String())
	}
}
