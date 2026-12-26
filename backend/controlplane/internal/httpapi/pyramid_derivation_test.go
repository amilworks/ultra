package httpapi

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestReadDerivativeManifestAcceptsV1DuringV2Rollout(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	const fileID = "file_manifest_v1_compat"
	sourceBytes := []byte("source-generation")
	sourcePath := filepath.Join(root, fileID+"__source.tif")
	if err := os.WriteFile(sourcePath, sourceBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	record := resourceRecord{
		FileID: fileID, SizeBytes: int64(len(sourceBytes)),
		SHA256: fmt.Sprintf("%x", sha256.Sum256(sourceBytes)),
	}
	viewerInfo := derivativeViewerInfoForTest(1, 1, 1, 8, 16, 512)
	semantics, ok := viewerDerivativeSemantics(viewerInfo)
	if !ok {
		t.Fatal("invalid compatibility fixture semantics")
	}
	writeStrictDerivativeForTest(
		t, root, sourcePath, record, viewerInfo,
		derivativeCapabilitiesForViewer(viewerInfo, semantics),
		[]byte("compatible-v1-artifact"),
	)
	manifestPath := derivedPyramidManifestPath(root, fileID)
	manifestBytes, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Fatal(err)
	}
	var manifest derivativeManifest
	if err := json.Unmarshal(manifestBytes, &manifest); err != nil {
		t.Fatal(err)
	}
	manifest.Schema = derivedPyramidManifestSchemaV1
	manifest.Request = nil
	manifestBytes, err = json.Marshal(manifest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(manifestPath, manifestBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	_, _, admitted := readDerivativeManifest(root, record, sourcePath)
	if !admitted {
		t.Fatal("v1 derivative manifest was not admitted during the v2 rollout")
	}
}

// TestV2UploadViewerPrefersDerivedPyramidTileScheme locks in the fix for the deep-zoom
// over-fetch: when a derived pyramid exists it serves the tile PIXELS, so the viewer must
// use the PYRAMID's tile_scheme (its tile size + level grid) even when the source
// advertised its own. Otherwise the viewer fetches at the source geometry (e.g. 256-px /
// fewer levels) while pixels come from the 512-tiled pyramid, decoding each tile 4x.
func TestV2UploadViewerPrefersDerivedPyramidTileScheme(t *testing.T) {
	t.Parallel()

	sourceInfo := derivativeViewerInfoForTest(1, 3, 1, 4096, 4096, 256)
	sourceInfo["backend_mode"] = "pyramid"
	derivedInfo := derivativeViewerInfoForTest(1, 3, 1, 4096, 4096, 512)
	derivedInfo["backend_mode"] = "pyramid"
	derivedTileScheme := derivedInfo["tile_scheme"].(map[string]any)
	derivedTileScheme["levels"] = []any{
		map[string]any{"level": 0, "width": 4096, "height": 4096, "downsample": 1},
		map[string]any{"level": 1, "width": 2048, "height": 2048, "downsample": 2},
		map[string]any{"level": 2, "width": 1024, "height": 1024, "downsample": 4},
	}
	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/viewerinfo" {
			http.NotFound(w, r)
			return
		}
		if strings.Contains(r.URL.Query().Get("path"), "pyramid") {
			// The derived pyramid: 512-px tiles, 3 levels — this is what serves the pixels.
			_ = json.NewEncoder(w).Encode(derivedInfo)
			return
		}
		// The source advertises its OWN, mismatched 256-px / 2-level scheme.
		_ = json.NewEncoder(w).Encode(sourceInfo)
	}))
	defer imageSvc.Close()

	mem := store.NewMemoryStore()
	root := t.TempDir()
	router := NewRouter(ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:           mem,
		UploadRoot:      root,
		ImageServiceURL: imageSvc.URL,
	})
	fileID := uploadNamedFileForProxyTest(t, router, "ortho.tif", testPNGBytes(t, 4, 4))
	record := uploadedResourceRecordForTest(t, mem, fileID)
	writeStrictDerivativeForTest(
		t, root, uploadedSourcePathForTest(t, root, fileID), record, sourceInfo,
		derivativeCapabilities{Tile: true, TileT: true, TileZ: true, Slice: true, Thumbnail: true, OrderedChannels: true, LUT: true},
		[]byte("pyramid bytes"),
	)

	req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/viewer", nil)
	setProxyOwnerHeaders(req)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("viewer status = %d body=%s", rec.Code, rec.Body.String())
	}
	var vi map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &vi); err != nil {
		t.Fatal(err)
	}
	ts, _ := vi["tile_scheme"].(map[string]any)
	if ts == nil {
		t.Fatalf("no tile_scheme served: %#v", vi["tile_scheme"])
	}
	if int(ts["tile_size"].(float64)) != 512 {
		t.Fatalf("served tile_size = %v, want 512 (the pyramid's, not the source's 256)", ts["tile_size"])
	}
	if levels, _ := ts["levels"].([]any); len(levels) != 3 {
		t.Fatalf("served %d levels, want 3 (the pyramid's, not the source's 2)", len(levels))
	}
	if vi["backend_mode"] != "pyramid" {
		t.Fatalf("backend_mode = %v, want pyramid", vi["backend_mode"])
	}
}

func TestV2PreferredBioioViewerUsesManifestAuthorityWithoutSourceViewerInfo(t *testing.T) {
	t.Parallel()

	sourceInfo := derivativeViewerInfoForTest(2, 2, 3, 8, 16, 0)
	sourceInfo["channel_names"] = []any{"DAPI", "FITC"}
	sourceInfo["physical_spacing"] = map[string]any{"x": 0.11, "y": 0.22, "z": 1.7}
	sourceInfo["metadata"].(map[string]any)["spacing_units"] = map[string]any{
		"x": "um", "y": "um", "z": "um",
	}
	sourceInfo["display_defaults"] = map[string]any{"channels": []any{1, 0}}
	sourceInfo["scene_count"] = 3
	sourceInfo["selected_scene_index"] = 0
	sourceInfo["selected_scene_id"] = "Scene0"
	derivedInfo := derivativeViewerInfoForTest(2, 2, 3, 8, 16, 512)
	derivedInfo["channel_names"] = []any{"DAPI", "FITC"}
	derivedInfo["physical_spacing"] = map[string]any{"x": 0.11, "y": 0.22, "z": 1.7}
	derivedInfo["metadata"].(map[string]any)["spacing_units"] = map[string]any{
		"x": "um", "y": "um", "z": "um",
	}
	derivedInfo["display_defaults"] = map[string]any{"channels": []any{1, 0}}
	derivedInfo["metadata"].(map[string]any)["reader"] = "libbioimage"
	var sourceViewerInfoCalls, derivativeViewerInfoCalls int
	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/viewerinfo":
			if strings.Contains(r.URL.Query().Get("path"), "sha256-") {
				derivativeViewerInfoCalls++
				_ = json.NewEncoder(w).Encode(derivedInfo)
				return
			}
			sourceViewerInfoCalls++
			writeError(w, http.StatusUnprocessableEntity, errors.New("libbioimage source reader must not be consulted"))
		case "/tile", "/slice", "/atlas":
			w.Header().Set("Content-Type", "image/png")
			_, _ = w.Write([]byte("PNG"))
		default:
			http.NotFound(w, r)
		}
	}))
	defer imageSvc.Close()

	root := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:           mem,
		UploadRoot:      root,
		ImageServiceURL: imageSvc.URL,
	})
	fileID := uploadNamedFileForProxyTest(t, router, "source.nd2", testPNGBytes(t, 4, 4))
	record := uploadedResourceRecordForTest(t, mem, fileID)
	writeStrictDerivativeForTest(
		t,
		root,
		uploadedSourcePathForTest(t, root, fileID),
		record,
		sourceInfo,
		derivativeCapabilitiesForViewer(derivedInfo, func() derivativeSemantics {
			semantics, _ := viewerDerivativeSemantics(sourceInfo)
			return semantics
		}()),
		[]byte("bioio-derived-pyramid"),
	)
	manifestPath := derivedPyramidManifestPath(root, fileID)
	manifestBytes, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Fatal(err)
	}
	var manifest derivativeManifest
	if err := json.Unmarshal(manifestBytes, &manifest); err != nil {
		t.Fatal(err)
	}
	manifest.Producer.Reader = "bioio"
	manifestBytes, err = json.Marshal(manifest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(manifestPath, manifestBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, admitted := readDerivativeManifest(root, record, uploadedSourcePathForTest(t, root, fileID)); !admitted {
		t.Fatal("preferred-reader strict manifest was not admitted")
	}

	req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/viewer", nil)
	setProxyOwnerHeaders(req)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("viewer status = %d body=%s", rec.Code, rec.Body.String())
	}
	if sourceViewerInfoCalls != 0 || derivativeViewerInfoCalls != 1 {
		t.Fatalf("viewer-info calls source=%d derivative=%d, want 0/1", sourceViewerInfoCalls, derivativeViewerInfoCalls)
	}
	var response map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatal(err)
	}
	metadata := response["metadata"].(map[string]any)
	if metadata["reader"] != "bioio" || metadata["scene_count"] != float64(3) || metadata["selected_scene_id"] != "Scene0" {
		t.Fatalf("preferred reader authority metadata = %#v", metadata)
	}
	phys, ok := response["phys"].(map[string]any)
	if !ok {
		t.Fatalf("preferred reader response omitted phys: %#v", response)
	}
	if !slices.Equal(phys["channel_names"].([]any), []any{"DAPI", "FITC"}) {
		t.Fatalf("preferred reader phys channel_names = %#v", phys["channel_names"])
	}
	if !slices.Equal(phys["pixel_size"].([]any), []any{0.11, 0.22, 1.7, float64(1)}) {
		t.Fatalf("preferred reader phys pixel_size = %#v", phys["pixel_size"])
	}
	if !slices.Equal(phys["pixel_units"].([]any), []any{"um", "um", "um", "frame"}) {
		t.Fatalf("preferred reader phys pixel_units = %#v", phys["pixel_units"])
	}
	if !slices.Equal(phys["display_channels"].([]any), []any{float64(1), float64(0)}) {
		t.Fatalf("preferred reader phys display_channels = %#v", phys["display_channels"])
	}
	for _, requestPath := range []string{
		"/v2/uploads/" + fileID + "/tiles/z/0/0/0",
		"/v2/uploads/" + fileID + "/slice?axis=z&z=0",
		"/v2/uploads/" + fileID + "/atlas",
	} {
		req := httptest.NewRequest(http.MethodGet, requestPath, nil)
		setProxyOwnerHeaders(req)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("preferred reader delivery %q status = %d body=%s", requestPath, rec.Code, rec.Body.String())
		}
	}
	if sourceViewerInfoCalls != 0 {
		t.Fatalf("preferred-reader delivery consulted libbioimage source viewer-info %d times", sourceViewerInfoCalls)
	}
}

func TestV2PreferredBioioViewerPublishesExactManifestDTypeMetadata(t *testing.T) {
	for _, tc := range []struct {
		dtype       string
		pixelDepth  float64
		pixelFormat string
	}{
		{dtype: "uint16", pixelDepth: 16, pixelFormat: "u"},
		{dtype: "float64", pixelDepth: 64, pixelFormat: "f"},
	} {
		t.Run(tc.dtype, func(t *testing.T) {
			sourceInfo := derivativeViewerInfoForTest(1, 1, 1, 8, 16, 0)
			sourceInfo["dtype"] = tc.dtype
			derivedInfo := derivativeViewerInfoForTest(1, 1, 1, 8, 16, 512)
			derivedInfo["dtype"] = tc.dtype
			imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/viewerinfo" && strings.Contains(r.URL.Query().Get("path"), "sha256-") {
					_ = json.NewEncoder(w).Encode(derivedInfo)
					return
				}
				http.NotFound(w, r)
			}))
			defer imageSvc.Close()

			root := t.TempDir()
			mem := store.NewMemoryStore()
			router := NewRouter(ServerDeps{
				Version:         "test-version",
				Runs:            runcontrol.NewService(mem, eventbus.NewMemoryBus()),
				Store:           mem,
				UploadRoot:      root,
				ImageServiceURL: imageSvc.URL,
			})
			fileID := uploadNamedFileForProxyTest(t, router, "source.nd2", testPNGBytes(t, 4, 4))
			record := uploadedResourceRecordForTest(t, mem, fileID)
			semantics, semanticsOK := viewerDerivativeSemantics(sourceInfo)
			if !semanticsOK {
				t.Fatal("source viewer semantics are invalid")
			}
			writeStrictDerivativeForTest(
				t,
				root,
				uploadedSourcePathForTest(t, root, fileID),
				record,
				sourceInfo,
				derivativeCapabilitiesForViewer(derivedInfo, semantics),
				[]byte("bioio-derived-pyramid"),
			)
			manifestPath := derivedPyramidManifestPath(root, fileID)
			manifestBytes, err := os.ReadFile(manifestPath)
			if err != nil {
				t.Fatal(err)
			}
			var manifest derivativeManifest
			if err := json.Unmarshal(manifestBytes, &manifest); err != nil {
				t.Fatal(err)
			}
			manifest.Producer.Reader = "bioio"
			manifestBytes, err = json.Marshal(manifest)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(manifestPath, manifestBytes, 0o644); err != nil {
				t.Fatal(err)
			}

			req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/viewer", nil)
			setProxyOwnerHeaders(req)
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)
			if rec.Code != http.StatusOK {
				t.Fatalf("viewer status = %d body=%s", rec.Code, rec.Body.String())
			}
			var response map[string]any
			if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
				t.Fatal(err)
			}
			metadata, _ := response["metadata"].(map[string]any)
			phys, _ := response["phys"].(map[string]any)
			if response["dtype"] != tc.dtype || metadata["array_dtype"] != tc.dtype {
				t.Fatalf("dtype authority response=%v metadata=%v, want %s", response["dtype"], metadata["array_dtype"], tc.dtype)
			}
			if phys["pixel_depth"] != tc.pixelDepth || phys["pixel_format"] != tc.pixelFormat {
				t.Fatalf("phys dtype = depth:%v format:%v, want %.0f/%s", phys["pixel_depth"], phys["pixel_format"], tc.pixelDepth, tc.pixelFormat)
			}
		})
	}
}

func TestV2UploadViewerAndPixelsIgnoreShapeIncompatibleDerivedPyramid(t *testing.T) {
	t.Parallel()

	servedPaths := map[string]string{}
	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path := r.URL.Query().Get("path")
		if r.URL.Path == "/viewerinfo" {
			channelCount := 260
			tileSize := 256
			if strings.Contains(path, "__pyramid.tif") {
				channelCount = 1
				tileSize = 512
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"axis_sizes": map[string]any{"T": 1, "C": channelCount, "Z": 1, "Y": 4096, "X": 4096},
				"tile_scheme": map[string]any{"tile_size": tileSize, "format": "png", "levels": []any{
					map[string]any{"level": 0, "width": 4096, "height": 4096, "downsample": 1},
				}},
			})
			return
		}
		servedPaths[r.URL.Path] = path
		w.Header().Set("Content-Type", "image/png")
		_, _ = w.Write([]byte("\x89PNG\r\n\x1a\nX"))
	}))
	defer imageSvc.Close()

	root := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(mem, eventbus.NewMemoryBus()),
		Store:           mem,
		UploadRoot:      root,
		ImageServiceURL: imageSvc.URL,
	})
	fileID := uploadNamedFileForProxyTest(t, router, "hyperspectral.tif", testPNGBytes(t, 4, 4))
	if err := os.MkdirAll(filepath.Join(root, "derived"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "derived", derivedPyramidName(fileID)), []byte("collapsed pyramid"), 0o644); err != nil {
		t.Fatal(err)
	}

	viewerReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/viewer", nil)
	setProxyOwnerHeaders(viewerReq)
	viewerRec := httptest.NewRecorder()
	router.ServeHTTP(viewerRec, viewerReq)
	if viewerRec.Code != http.StatusOK {
		t.Fatalf("viewer status = %d body=%s", viewerRec.Code, viewerRec.Body.String())
	}
	var viewer map[string]any
	if err := json.Unmarshal(viewerRec.Body.Bytes(), &viewer); err != nil {
		t.Fatal(err)
	}
	tileScheme, _ := viewer["tile_scheme"].(map[string]any)
	if tileScheme["tile_size"] != float64(256) {
		t.Fatalf("viewer advertised incompatible derived tile scheme: %#v", tileScheme)
	}

	for _, endpoint := range []string{
		"/tiles/z/0/0/0",
		"/slice?axis=z&z=0",
		"/atlas",
	} {
		req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+endpoint, nil)
		setProxyOwnerHeaders(req)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("%s status = %d body=%s", endpoint, rec.Code, rec.Body.String())
		}
	}
	for endpoint, path := range servedPaths {
		if strings.Contains(path, "__pyramid.tif") {
			t.Fatalf("%s used shape-incompatible derived pyramid %q", endpoint, path)
		}
	}
}

func TestCompatibleDerivedPyramidRejectsArtifactOlderThanSource(t *testing.T) {
	t.Parallel()

	root := t.TempDir()
	fileID := "file_freshness"
	sourcePath := filepath.Join(root, "source.tif")
	if err := os.WriteFile(sourcePath, []byte("source"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(root, "derived"), 0o755); err != nil {
		t.Fatal(err)
	}
	derivedPath := filepath.Join(root, "derived", derivedPyramidName(fileID))
	if err := os.WriteFile(derivedPath, []byte("stale derivative"), 0o644); err != nil {
		t.Fatal(err)
	}
	now := time.Now()
	if err := os.Chtimes(sourcePath, now, now); err != nil {
		t.Fatal(err)
	}
	staleTime := now.Add(-time.Hour)
	if err := os.Chtimes(derivedPath, staleTime, staleTime); err != nil {
		t.Fatal(err)
	}

	metadataCalls := 0
	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		metadataCalls++
		http.Error(w, "stale artifact metadata must not be consulted", http.StatusInternalServerError)
	}))
	defer imageSvc.Close()
	deps := ServerDeps{ImageServiceURL: imageSvc.URL}

	if path, info, compatible := deps.compatibleDerivedPyramid(
		context.Background(), root, resourceRecord{FileID: fileID}, sourcePath, nil,
		derivativeUse{capability: "tile"},
	); compatible || path != "" || info != nil {
		t.Fatalf("stale derived artifact accepted: path=%q info=%v", path, info)
	}
	if metadataCalls != 0 {
		t.Fatalf("viewer metadata calls = %d, want freshness rejection before decode", metadataCalls)
	}
}

func TestV2UploadSlicePrefersDerivedPyramidAndForwardsFullResolution(t *testing.T) {
	t.Parallel()

	// /slice should read the derived tiled pyramid when one exists (its native
	// level is pixel-identical but a far faster bounded read), and forward the
	// full_resolution scrub/settle signal to the image service.
	var gotPath, gotFullRes string
	viewerInfo := derivativeViewerInfoForTest(1, 3, 10, 4, 4, 0)
	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/viewerinfo" {
			_ = json.NewEncoder(w).Encode(viewerInfo)
			return
		}
		if r.URL.Path != "/slice" {
			http.NotFound(w, r)
			return
		}
		gotPath = r.URL.Query().Get("path")
		gotFullRes = r.URL.Query().Get("full_resolution")
		w.Header().Set("Content-Type", "image/png")
		_, _ = w.Write([]byte("\x89PNG\r\n\x1a\nX"))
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
	fileID := uploadNamedFileForProxyTest(t, router, "zstack.ome.tiff", testPNGBytes(t, 4, 4))
	setAuthoritativeImageAxesForTest(t, mem, fileID, 1, 3, 10)
	record := uploadedResourceRecordForTest(t, mem, fileID)
	writeStrictDerivativeForTest(
		t, uploadRoot, uploadedSourcePathForTest(t, uploadRoot, fileID), record, viewerInfo,
		derivativeCapabilities{Slice: true, Atlas: true, AtlasT: true, Thumbnail: true, OrderedChannels: true, LUT: true},
		[]byte("OME-BIGTIFF"),
	)

	req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/slice?axis=z&z=5&full_resolution=false", nil)
	setProxyOwnerHeaders(req)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("slice status = %d body=%s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(gotPath, "__pyramid.sha256-") {
		t.Fatalf("slice served from %q, want the derived pyramid", gotPath)
	}
	if gotFullRes != "false" {
		t.Fatalf("full_resolution forwarded = %q, want false", gotFullRes)
	}
}

func TestConvertOnUploadEnqueuesPyramidForMicroscopy(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	router := NewRouter(ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(mem, bus),
		Store:           mem,
		UploadRoot:      t.TempDir(),
		ImageJobs:       bus,
		ImageServiceURL: "http://image-service.invalid", // only presence matters for the gate
	})

	fileID := uploadNamedFileForProxyTest(t, router, "cells.czi", testPNGBytes(t, 4, 4))

	select {
	case job := <-bus.ImageJobs():
		if job.JobType != "image.derive_pyramid" {
			t.Fatalf("auto job type = %q, want image.derive_pyramid", job.JobType)
		}
		if len(job.ResourceIDs) != 1 || job.ResourceIDs[0] != fileID {
			t.Fatalf("auto job resources = %v, want [%s]", job.ResourceIDs, fileID)
		}
		if job.Metadata["trigger"] != "upload" {
			t.Fatalf("auto job trigger = %v, want upload", job.Metadata["trigger"])
		}
		if force, present := job.Metadata["force"]; present && force == true {
			t.Fatalf("automatic derivation disabled replay with force=%v", force)
		}
	default:
		t.Fatal("convert-on-upload did not enqueue image.derive_pyramid for a .czi upload")
	}
}

func TestConvertOnUploadSkipsSmallPlainImage(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	router := NewRouter(ServerDeps{
		Version:         "test-version",
		Runs:            runcontrol.NewService(mem, bus),
		Store:           mem,
		UploadRoot:      t.TempDir(),
		ImageJobs:       bus,
		ImageServiceURL: "http://image-service.invalid",
	})

	_ = uploadNamedFileForProxyTest(t, router, "thumb.png", testPNGBytes(t, 4, 4))

	select {
	case job := <-bus.ImageJobs():
		t.Fatalf("small plain PNG should not auto-derive a pyramid, but enqueued %q", job.JobType)
	default:
		// expected: no job
	}
}

func TestDerivationThrottleReserve(t *testing.T) {
	t.Parallel()

	thr := newDerivationThrottle(2 * time.Minute)
	base := time.Unix(1_700_000_000, 0)
	if !thr.reserve("res-a", base) {
		t.Fatal("first reserve for a resource should be allowed")
	}
	if thr.reserve("res-a", base.Add(30*time.Second)) {
		t.Fatal("a second reserve within the window should be throttled")
	}
	if !thr.reserve("res-b", base.Add(30*time.Second)) {
		t.Fatal("a different resource must not be throttled by another's reservation")
	}
	if !thr.reserve("res-a", base.Add(2*time.Minute)) {
		t.Fatal("a reserve at/after the window should be allowed again")
	}
}

// TestEnsurePyramidDerivationSelfHeals covers the durability guarantee that closes
// the silent-job-loss gap: a pyramid-eligible image with no derived pyramid (its
// upload-time enqueue was lost) must get a derive job re-enqueued at view time, but
// only once per throttle window, and never when a pyramid already exists or the
// resource is not eligible. A failed publish must not panic or wedge serving.
func TestEnsurePyramidDerivationSelfHeals(t *testing.T) {
	t.Parallel()

	newRec := func(name string) resourceRecord {
		return resourceRecord{
			FileID:       domain.NewID("file"), // unique so the package throttle is fresh
			OriginalName: name,
			ContentType:  "image/tiff",
			SizeBytes:    1 << 30,
			SHA256:       strings.Repeat("a", 64),
			Principal:    principalRecord{UserID: "u", OrgID: "o"},
		}
	}

	t.Run("enqueues once then throttles", func(t *testing.T) {
		pub := &recordingImageJobPublisher{}
		deps := ServerDeps{ImageJobs: pub, ImageServiceURL: "http://image-service.invalid"}
		rec := newRec("scan.ome.tiff")
		deps.ensurePyramidDerivation(context.Background(), t.TempDir(), rec, "/data/scan.ome.tiff", "view")
		deps.ensurePyramidDerivation(context.Background(), t.TempDir(), rec, "/data/scan.ome.tiff", "view")
		if len(pub.jobs) != 1 {
			t.Fatalf("self-heal enqueued %d jobs, want exactly 1 (throttled)", len(pub.jobs))
		}
		job := pub.jobs[0]
		if job.JobType != "image.derive_pyramid" || job.Metadata["trigger"] != "view" {
			t.Fatalf("job = type %q trigger %v, want image.derive_pyramid/view", job.JobType, job.Metadata["trigger"])
		}
		if len(job.ResourceIDs) != 1 || job.ResourceIDs[0] != rec.FileID {
			t.Fatalf("job resources = %v, want [%s]", job.ResourceIDs, rec.FileID)
		}
		if job.Metadata["source_sha256"] != rec.SHA256 || job.Metadata["source_size_bytes"] != rec.SizeBytes {
			t.Fatalf("job source identity = sha %v size %v", job.Metadata["source_sha256"], job.Metadata["source_size_bytes"])
		}
	})

	t.Run("legacy raw artifact does not suppress strict derivation", func(t *testing.T) {
		pub := &recordingImageJobPublisher{}
		deps := ServerDeps{ImageJobs: pub, ImageServiceURL: "http://image-service.invalid"}
		rec := newRec("scan.ome.tiff")
		root := t.TempDir()
		if err := os.MkdirAll(filepath.Join(root, "derived"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(root, "derived", derivedPyramidName(rec.FileID)), []byte("p"), 0o644); err != nil {
			t.Fatal(err)
		}
		deps.ensurePyramidDerivation(context.Background(), root, rec, "/data/scan.ome.tiff", "view")
		if len(pub.jobs) != 1 {
			t.Fatalf("enqueued %d jobs with only a legacy raw artifact, want 1", len(pub.jobs))
		}
	})

	t.Run("skips a non-eligible resource", func(t *testing.T) {
		pub := &recordingImageJobPublisher{}
		deps := ServerDeps{ImageJobs: pub, ImageServiceURL: "http://image-service.invalid"}
		rec := newRec("note.txt")
		rec.ContentType = "text/plain"
		deps.ensurePyramidDerivation(context.Background(), t.TempDir(), rec, "/data/note.txt", "view")
		if len(pub.jobs) != 0 {
			t.Fatalf("enqueued %d jobs for a non-image resource, want 0", len(pub.jobs))
		}
	})

	t.Run("survives a publish failure without panic", func(t *testing.T) {
		pub := &recordingImageJobPublisher{err: context.DeadlineExceeded}
		deps := ServerDeps{ImageJobs: pub, ImageServiceURL: "http://image-service.invalid"}
		rec := newRec("scan.ome.tiff")
		deps.ensurePyramidDerivation(context.Background(), t.TempDir(), rec, "/data/scan.ome.tiff", "view")
		// No assertion beyond not panicking: the publish errored, the image stays
		// viewable via the fallback path, and the failure is logged for operators.
	})
}

func TestV2TilesPreferDerivedPyramid(t *testing.T) {
	t.Parallel()

	var gotPath string
	viewerInfo := derivativeViewerInfoForTest(1, 3, 1, 4, 4, 512)
	imageSvc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/viewerinfo" {
			_ = json.NewEncoder(w).Encode(viewerInfo)
			return
		}
		if r.URL.Path == "/tile" {
			gotPath = r.URL.Query().Get("path")
		}
		w.Header().Set("Content-Type", "image/png")
		_, _ = w.Write([]byte("\x89PNG\r\n\x1a\nX"))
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
	fileID := uploadNamedFileForProxyTest(t, router, "slide.png", testPNGBytes(t, 4, 4))

	record := uploadedResourceRecordForTest(t, mem, fileID)
	writeStrictDerivativeForTest(
		t, uploadRoot, uploadedSourcePathForTest(t, uploadRoot, fileID), record, viewerInfo,
		derivativeCapabilities{Tile: true, TileT: true, TileZ: true, Slice: true, Thumbnail: true, OrderedChannels: true, LUT: true},
		[]byte("PYRAMID-BYTES"),
	)

	req := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+fileID+"/tiles/z/0/0/0", nil)
	setProxyOwnerHeaders(req)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("tile status = %d body=%s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(gotPath, "__pyramid.sha256-") {
		t.Fatalf("tile served from %q, want the derived pyramid", gotPath)
	}
}

func TestShouldDerivePyramidMatrix(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		rec  resourceRecord
		want bool
	}{
		{"tiff", resourceRecord{OriginalName: "scan.tif", ContentType: "image/tiff"}, true},
		{"ome-tiff", resourceRecord{OriginalName: "scan.ome.tiff"}, true},
		{"czi", resourceRecord{OriginalName: "cells.czi"}, true},
		{"nd2", resourceRecord{OriginalName: "movie.nd2"}, true},
		{"nifti-skip", resourceRecord{OriginalName: "brain.nii.gz", ContentType: "application/x-nifti"}, false},
		{"small-png", resourceRecord{OriginalName: "i.png", ContentType: "image/png", SizeBytes: 1024}, false},
		{"large-png", resourceRecord{OriginalName: "huge.png", ContentType: "image/png", SizeBytes: 32 << 20}, true},
		{"pdf-skip", resourceRecord{OriginalName: "report.pdf", ContentType: "application/pdf"}, false},
	}
	for _, tc := range cases {
		if got := shouldDerivePyramid(tc.rec); got != tc.want {
			t.Errorf("shouldDerivePyramid(%s) = %v, want %v", tc.name, got, tc.want)
		}
	}
}

func TestPrefersBioioReaderMatchesWorkerProprietaryFormatSet(t *testing.T) {
	t.Parallel()

	for _, name := range []string{
		"scene.czi", "movie.nd2", "acquisition.lif", "volume.dv", "volume.r3d",
		"scene.czi_3", "acquisition.LIF_15",
	} {
		if !prefersBioioReader(name) {
			t.Errorf("prefersBioioReader(%q) = false", name)
		}
	}
	for _, name := range []string{"slide.tif", "slide.svs", "store.ome.zarr", "brain.nii.gz"} {
		if prefersBioioReader(name) {
			t.Errorf("prefersBioioReader(%q) = true", name)
		}
	}
}
