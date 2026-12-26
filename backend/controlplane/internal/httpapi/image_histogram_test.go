package httpapi

import (
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestV2UploadHistogramMicroscopyViaImageService(t *testing.T) {
	t.Parallel()

	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/viewerinfo" {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"axis_sizes": map[string]any{"T": 1, "C": 2, "Z": 3},
			})
			return
		}
		if r.URL.Path != "/histogram" {
			http.NotFound(w, r)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"bins": 8, "channel": 0, "t": 0, "scope": "volume",
			"dtype": "uint8", "sample_count": 10,
			"sampling": map[string]any{
				"algorithm": "scalar-profile-otsu-256-v1", "scope": "volume",
				"strategy": "exact", "sample_count": 10, "z_samples": []any{0, 1, 2},
			},
			"threshold": map[string]any{
				"method": "otsu-256-v1", "value": 120, "domain": "raw",
				"foreground": "above", "sample_scope": "volume", "sample_count": 10,
				"channel": 0, "t": 0, "sampling_algorithm": "scalar-profile-otsu-256-v1",
				"z_samples": []any{0, 1, 2},
			},
			"channels": []any{
				map[string]any{"index": 0, "counts": []any{1, 1, 1, 1, 1, 1, 2, 2}, "edges": []any{0, 32, 64, 96, 128, 160, 192, 224, 256}, "min": 0.0, "max": 255.0},
				map[string]any{"index": 1, "counts": []any{9, 9, 9, 9}, "min": 0.0, "max": 4095.0},
			},
		})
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
	// .czi is a microscopy container the native Go decoder cannot read.
	fileID := uploadNamedFileForProxyTest(t, router, "cells.czi", testPNGBytes(t, 4, 4))

	req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/histogram?bins=8&channel=0&scope=volume", nil)
	setProxyOwnerHeaders(req)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("histogram status = %d body=%s", rec.Code, rec.Body.String())
	}
	var resp struct {
		Source      string         `json:"source"`
		Dtype       string         `json:"dtype"`
		Channel     int            `json:"channel"`
		Time        int            `json:"t"`
		Scope       string         `json:"scope"`
		Sampling    map[string]any `json:"sampling"`
		Threshold   map[string]any `json:"threshold"`
		SampleCount int            `json:"sample_count"`
		Histogram   struct {
			Bins  []int     `json:"bins"`
			Edges []float64 `json:"edges"`
			Min   float64   `json:"min"`
			Max   float64   `json:"max"`
		} `json:"histogram"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode histogram: %v", err)
	}
	if resp.Source != "image-service-source" {
		t.Fatalf("histogram source = %q, want image-service-source", resp.Source)
	}
	if len(resp.Histogram.Bins) != 8 || resp.Histogram.Bins[7] != 2 || resp.Histogram.Max != 255.0 {
		t.Fatalf("histogram channel-0 mapping wrong: %+v", resp.Histogram)
	}
	if resp.Dtype != "uint8" || resp.Channel != 0 || resp.Time != 0 || resp.Scope != "volume" ||
		resp.SampleCount != 10 || resp.Sampling["strategy"] != "exact" ||
		resp.Threshold["method"] != "otsu-256-v1" || len(resp.Histogram.Edges) != 9 {
		t.Fatalf("histogram provenance was not preserved: %+v", resp)
	}
}

func TestV2UploadDisplayHistogramPreservesExactScientificSelection(t *testing.T) {
	t.Parallel()

	for _, filename := range []string{"cells.czi", "cells.ome.tiff"} {
		filename := filename
		t.Run(filename, func(t *testing.T) {
			t.Parallel()

			var gotPath, gotScope, gotChannels, gotTime string
			imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/viewerinfo":
					_ = json.NewEncoder(w).Encode(map[string]any{
						"axis_sizes": map[string]any{"T": 2, "C": 3, "Z": 4},
						"viewer":     map[string]any{"render_policy": "scalar"},
					})
				case "/histogram":
					gotPath = r.URL.Query().Get("path")
					gotScope = r.URL.Query().Get("scope")
					gotChannels = r.URL.Query().Get("channels")
					gotTime = r.URL.Query().Get("t")
					_ = json.NewEncoder(w).Encode(map[string]any{
						"bins": 8, "dtype": "uint16", "scope": "display", "t": 1,
						"channels": []any{
							map[string]any{
								"index": 0, "sample_count": 8,
								"counts": []any{1, 1, 1, 1, 1, 1, 1, 1},
								"edges":  []any{0, 1, 2, 3, 4, 5, 6, 7, 8},
								"min":    0, "max": 7,
							},
							map[string]any{
								"index": 2, "sample_count": 8,
								"counts": []any{1, 1, 1, 1, 1, 1, 1, 1},
								"edges":  []any{0, 1, 2, 3, 4, 5, 6, 7, 8},
								"min":    0, "max": 7,
							},
						},
					})
				default:
					http.NotFound(w, r)
				}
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
			fileID := uploadNamedFileForProxyTest(t, router, filename, testPNGBytes(t, 4, 4))
			req := httptest.NewRequest(
				http.MethodGet,
				"/v2/uploads/"+fileID+"/histogram?bins=8&channels=0,2&t=1",
				nil,
			)
			setProxyOwnerHeaders(req)
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)
			if rec.Code != http.StatusOK {
				t.Fatalf("display histogram status=%d body=%s", rec.Code, rec.Body.String())
			}
			if gotPath == "" || gotScope != "display" || gotChannels != "0,2" || gotTime != "1" {
				t.Fatalf(
					"image-service selection path=%q scope=%q channels=%q t=%q",
					gotPath,
					gotScope,
					gotChannels,
					gotTime,
				)
			}
			var response uploadHistogramResponse
			if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(response.Channels, []int{0, 2}) ||
				!slices.Equal(response.Histogram.ChannelIndices, []int{0, 2}) ||
				response.Histogram.TimeIndex != 1 {
				t.Fatalf("display histogram lost exact identity: %+v", response)
			}
		})
	}
}

func TestMapImageServiceDisplayHistogramRejectsIdentityMismatch(t *testing.T) {
	t.Parallel()

	valid := func() map[string]any {
		return map[string]any{
			"bins": 2, "dtype": "uint16", "scope": "display", "t": 1,
			"channels": []any{
				map[string]any{
					"index": 0, "sample_count": 2,
					"counts": []any{1, 1}, "edges": []any{0, 1, 2},
					"min": 0, "max": 1,
				},
				map[string]any{
					"index": 2, "sample_count": 2,
					"counts": []any{1, 1}, "edges": []any{0, 1, 2},
					"min": 0, "max": 1,
				},
			},
		}
	}
	if _, err := mapImageServiceDisplayHistogram(valid(), "file", 2, []int{0, 2}, 1); err != nil {
		t.Fatalf("valid exact display identity rejected: %v", err)
	}
	for name, mutate := range map[string]func(map[string]any){
		"wrong time": func(core map[string]any) {
			core["t"] = 0
		},
		"reordered channels": func(core map[string]any) {
			channels := core["channels"].([]any)
			core["channels"] = []any{channels[1], channels[0]}
		},
	} {
		t.Run(name, func(t *testing.T) {
			core := valid()
			mutate(core)
			if _, err := mapImageServiceDisplayHistogram(
				core,
				"file",
				2,
				[]int{0, 2},
				1,
			); err == nil {
				t.Fatalf("accepted %s", name)
			}
		})
	}
	core := valid()
	withoutEachKey(core, func(key string) {
		if _, err := mapImageServiceDisplayHistogram(core, "file", 2, []int{0, 2}, 1); err == nil {
			t.Errorf("accepted a histogram without %s", key)
		}
	})
}

func TestParseExactHistogramChannelRejectsRepeatedLegacySelector(t *testing.T) {
	t.Parallel()

	req := httptest.NewRequest(http.MethodGet, "/histogram?channels=0&channels=1", nil)
	if _, err := parseExactHistogramChannel(req); err == nil {
		t.Fatal("repeated histogram channels selector was accepted")
	}
}

func TestMapImageServiceHistogramRejectsMalformedScientificEvidence(t *testing.T) {
	t.Parallel()

	valid := func() map[string]any {
		return map[string]any{
			"bins": 2, "channel": 0, "t": 2, "scope": "volume",
			"dtype": "uint16", "sample_count": 4,
			"sampling": map[string]any{
				"algorithm": "scalar-profile-otsu-256-v1", "scope": "volume",
				"strategy": "exact", "sample_count": 4, "z_samples": []any{0, 1, 2},
			},
			"threshold": map[string]any{
				"method": "otsu-256-v1", "value": 120, "domain": "raw",
				"foreground": "above", "sample_scope": "volume", "sample_count": 4,
				"channel": 0, "t": 2, "sampling_algorithm": "scalar-profile-otsu-256-v1",
				"z_samples": []any{0, 1, 2},
			},
			"channels": []any{
				map[string]any{
					"index": 0, "counts": []any{1, 3}, "edges": []any{0, 128, 256},
					"min": 0, "max": 255,
				},
			},
		}
	}
	encoded, err := json.Marshal(valid())
	if err != nil {
		t.Fatal(err)
	}
	var decoded map[string]any
	if err := json.Unmarshal(encoded, &decoded); err != nil {
		t.Fatal(err)
	}
	if _, err := mapImageServiceHistogram(decoded, "file", "source-sha", 0, 2, 2); err != nil {
		t.Fatalf("valid evidence rejected: %v", err)
	}

	for name, mutate := range map[string]func(map[string]any){
		"fractional count": func(core map[string]any) {
			core["channels"].([]any)[0].(map[string]any)["counts"] = []any{1.5, 2.5}
		},
		"sample mismatch": func(core map[string]any) {
			core["channels"].([]any)[0].(map[string]any)["counts"] = []any{1, 2}
		},
		"nonmonotonic edges": func(core map[string]any) {
			core["channels"].([]any)[0].(map[string]any)["edges"] = []any{0, 128, 127}
		},
		"nonfinite extrema": func(core map[string]any) {
			core["channels"].([]any)[0].(map[string]any)["max"] = math.Inf(1)
		},
		"wrong threshold domain": func(core map[string]any) {
			core["threshold"].(map[string]any)["domain"] = "normalized"
		},
		"wrong threshold selection": func(core map[string]any) {
			core["threshold"].(map[string]any)["t"] = 1
		},
		"missing sampling algorithm": func(core map[string]any) {
			delete(core["sampling"].(map[string]any), "algorithm")
		},
		"stratified sampling with exact scope": func(core map[string]any) {
			core["sampling"].(map[string]any)["strategy"] = "stratified-z-spatial"
		},
	} {
		t.Run(name, func(t *testing.T) {
			core := valid()
			mutate(core)
			if _, err := mapImageServiceHistogram(core, "file", "source-sha", 0, 2, 2); err == nil {
				t.Fatalf("accepted malformed %s evidence", name)
			}
		})
	}

	core := valid()
	withoutEachKey(core, func(key string) {
		if _, err := mapImageServiceHistogram(core, "file", "source-sha", 0, 2, 2); err == nil {
			t.Errorf("accepted evidence without %s", key)
		}
	})

	stratified := valid()
	stratified["sampling"].(map[string]any)["strategy"] = "stratified-z-spatial"
	stratified["threshold"].(map[string]any)["sample_scope"] = "stratified_z"
	if _, err := mapImageServiceHistogram(stratified, "file", "source-sha", 0, 2, 2); err != nil {
		t.Fatalf("matching stratified sampling provenance rejected: %v", err)
	}
}

func TestAHistogramWithoutEvidenceIsAFailureOfTheService(t *testing.T) {
	t.Parallel()

	service := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		answer := map[string]any{"axis_sizes": map[string]any{"T": 1, "C": 1, "Z": 4}}
		if r.URL.Path == "/histogram" {
			answer = map[string]any{"bins": 8, "channels": []any{}}
		}
		writeJSON(w, http.StatusOK, answer)
	}))
	defer service.Close()
	control := newImagingTest(t, service.URL, "")
	fileID := uploadNamedFileForProxyTest(t, control.router, "cells.czi", []byte("czi"))
	for _, query := range []string{"?bins=8", "?bins=8&scope=volume"} {
		answer := getAsOwner(t, control.router, "/v2/uploads/"+fileID+"/histogram"+query, nil)
		if answer.Code != http.StatusBadGateway {
			t.Errorf("%s: status = %d, body = %s, want 502", query, answer.Code, answer.Body)
		}
	}
}

func TestAVolumeHistogramSaysWhatTheVolumeHolds(t *testing.T) {
	t.Parallel()

	const samples = 1 << 20
	evidence := func(value float64, count int) map[string]any {
		return map[string]any{
			"method": "otsu-256-v1", "value": value, "domain": "raw", "foreground": "above",
			"sample_scope": "volume", "sample_count": count, "channel": 0, "t": 0,
			"sampling_algorithm": "scalar-profile-otsu-256-v1", "z_samples": []int{0, 1, 2, 3},
		}
	}
	for name, test := range map[string]struct {
		threshold map[string]any
		kept      bool
	}{
		"same threshold":  {evidence(0.5, samples), true},
		"other threshold": {evidence(0.25, samples), false},
		"other samples":   {evidence(0.5, samples-1), false},
	} {
		service := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/viewerinfo" {
				writeJSON(w, http.StatusOK, map[string]any{"axis_sizes": map[string]any{"T": 1, "C": 1, "Z": 4}})
				return
			}
			writeJSON(w, http.StatusOK, map[string]any{
				"bins": 8, "channel": 0, "t": 0, "scope": "volume", "dtype": "uint8", "sample_count": samples,
				"sampling": map[string]any{
					"algorithm": "scalar-profile-otsu-256-v1", "scope": "volume", "strategy": "exact",
					"sample_count": samples, "z_samples": []int{0, 1, 2, 3},
				},
				"threshold": evidence(0.5, samples),
				"channels": []any{map[string]any{
					"index": 0, "counts": []int{samples - 1000, 0, 0, 0, 0, 0, 0, 1000}, "edges": []int{0, 1, 2, 3, 4, 5, 6, 7, 8}, "min": 0, "max": 8,
				}},
				"data_semantics": map[string]any{
					"kind": "binary_mask", "basis": "bounded_scalar_profile", "strength": "exact",
					"supported_modes": []string{"intensity", "mask"}, "recommended_view": "mask", "threshold": test.threshold,
				},
			})
		}))
		defer service.Close()
		control := newImagingTest(t, service.URL, "")
		fileID := uploadNamedFileForProxyTest(t, control.router, "cells.czi", []byte("czi"))

		answer := getAsOwner(t, control.router, "/v2/uploads/"+fileID+"/histogram?bins=8&channel=0&scope=volume", nil)
		var histogram struct {
			DataSemantics *struct {
				Kind      string `json:"kind"`
				Threshold struct {
					SampleCount int `json:"sample_count"`
				} `json:"threshold"`
			} `json:"data_semantics"`
		}
		if err := json.Unmarshal(answer.Body.Bytes(), &histogram); err != nil || answer.Code != http.StatusOK {
			t.Fatalf("%s: status = %d, body = %s", name, answer.Code, answer.Body)
		}
		semantics := histogram.DataSemantics
		if !test.kept {
			if semantics != nil {
				t.Errorf("%s: data_semantics = %+v, want none", name, semantics)
			}
		} else if semantics == nil || semantics.Kind != "binary_mask" || semantics.Threshold.SampleCount != samples {
			t.Errorf("%s: data_semantics = %+v", name, semantics)
		}
	}
}

func TestV2UploadHistogramUsesOriginalSourceImageService(t *testing.T) {
	t.Parallel()

	var gotPath string
	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/viewerinfo" {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"axis_sizes": map[string]any{"T": 1, "C": 1, "Z": 2},
			})
			return
		}
		if r.URL.Path != "/histogram" {
			http.NotFound(w, r)
			return
		}
		gotPath = r.URL.Query().Get("path")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"bins": 8, "channel": 0, "t": 0, "scope": "volume",
			"dtype": "uint8", "sample_count": 10,
			"sampling": map[string]any{
				"algorithm": "scalar-profile-otsu-256-v1", "scope": "volume",
				"strategy": "exact", "sample_count": 10, "z_samples": []any{0, 1},
			},
			"threshold": map[string]any{
				"method": "otsu-256-v1", "value": 120, "domain": "raw",
				"foreground": "above", "sample_scope": "volume", "sample_count": 10,
				"channel": 0, "t": 0, "sampling_algorithm": "scalar-profile-otsu-256-v1",
				"z_samples": []any{0, 1},
			},
			"channels": []any{
				map[string]any{"index": 0, "counts": []any{1, 1, 1, 1, 1, 1, 2, 2}, "edges": []any{0, 32, 64, 96, 128, 160, 192, 224, 256}, "min": 0.0, "max": 255.0},
			},
		})
	}))
	defer imageSvc.Close()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:           mem,
		UploadRoot:      uploadRoot,
		ImageServiceURL: imageSvc.URL,
	})
	fileID := uploadNamedFileForProxyTest(t, router, "large.tif", testPNGBytes(t, 4, 4))

	derivedDir := filepath.Join(uploadRoot, "derived")
	if err := os.MkdirAll(derivedDir, 0o755); err != nil {
		t.Fatalf("mkdir derived: %v", err)
	}
	pyramidPath := filepath.Join(derivedDir, derivedPyramidName(fileID))
	if err := os.WriteFile(pyramidPath, []byte("PYRAMID-BYTES"), 0o644); err != nil {
		t.Fatalf("write pyramid: %v", err)
	}

	req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/histogram?bins=8&scope=volume", nil)
	setProxyOwnerHeaders(req)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("histogram status = %d body=%s", rec.Code, rec.Body.String())
	}
	if strings.Contains(gotPath, "__pyramid.tif") {
		t.Fatalf("histogram served from display derivative %q", gotPath)
	}
}
