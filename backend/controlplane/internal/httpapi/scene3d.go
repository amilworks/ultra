package httpapi

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/scene3d"
	"github.com/go-chi/chi/v5"
)

// scene3d: Gaussian-splat, point-cloud and COLMAP scenes (kind:"scene3d").
//
// A splat/point .ply is not an image — it has no pixel geometry, so the
// libbioimage ladder can only 415 it, and an imgcnv transcode would burn the
// engine for nothing. It is served instead from a DERIVED, chunked stream that
// the imaging worker builds once (see backend/contracts/scene3d/CONTRACT.md §7):
//
//	{root}/derived/{file_id}__scene3d.v5.sha256-{digest}/manifest.json
//	{root}/derived/{file_id}__scene3d.v5.sha256-{digest}/chunk_{n:05d}.bin
//	{root}/derived/{file_id}__scene3d.v5.sha256-{digest}/scene-lod.{rad,radc}
//	{root}/derived/{file_id}__scene3d.v5.sha256-{digest}.failed
//
// The control plane NEVER parses a scene file in the request path. The real
// files are 3.4 GB with 14.5M splats; it only recognizes them (see package
// internal/imaging/scene3d), and the derived bytes are streamed with
// http.ServeContent so Range and conditional requests cost nothing.

const (
	scene3dManifestName    = "manifest.json"
	scene3dChunkNameFormat = "chunk_%05d.bin"
	scene3dLodHeaderName   = "scene-lod.rad"
	scene3dLodChunkPrefix  = "scene-lod-"
	scene3dLodChunkSuffix  = ".radc"
	scene3dCameraImageName = "camera-image_%05d.jpg"
	scene3dDerivativeRev   = "v5"

	// scene3dMaxChunkIndex caps the addressable chunk space. At the default
	// 50k elements per chunk this is 5e10 elements — far past any real scene —
	// so anything larger is a malformed or hostile request, not a deep scene.
	scene3dMaxChunkIndex = 999_999

	// Derive-job parameters (contract §5/§7). max_splats_per_chunk is the frozen
	// default; tier_count is not fixed by the contract, and this is the value the
	// control plane requests.
	scene3dMaxSplatsPerChunk = 50_000
	scene3dTierCount         = 4
	scene3dPreviewPoints     = 280_000

	defaultScene3dChunkInFlightBytes = int64(256 << 20)

	// scene3dFailureBackoff mirrors pyramidFailureBackoff: long enough that a
	// poison source cannot re-queue a doomed derive on every viewer open, short
	// enough that a transient cause (a worker deploy, a since-fixed bug) retries
	// within the hour. Override with ULTRA_CONTROL_SCENE3D_FAILURE_BACKOFF_SECONDS.
	scene3dFailureBackoff = time.Hour
)

var errScene3dChunkAdmission = errors.New("scene chunk in-flight byte budget is exhausted")

// scene3dChunkInFlightBudget bounds concurrent chunk delivery so ten simultaneous
// scene opens (each streaming megabyte-class chunks) cannot exhaust the edge node.
var scene3dChunkInFlightBudget = byteAdmissionBudgetFromEnv("ULTRA_CONTROL_SCENE3D_INFLIGHT_BYTES", defaultScene3dChunkInFlightBytes)

var scene3dDerivationThrottle = newDerivationThrottle(derivationThrottleWindow)

func resourceIsScene3d(record resourceRecord, path string) bool {
	_, ok := scene3d.Peek(record.OriginalName, path)
	return ok
}

// scene3dCanDerive is the publication boundary, not merely a format check. The
// worker can source-bind regular uploads (PLY and zipped COLMAP models) to the
// catalog's immutable SHA-256 and byte count. A directory has no cataloged byte
// stream to hash or revalidate, so accepting one here would let a changing tree
// publish under a stale identity. Directory models remain recognizable — which
// keeps them away from the image service — but must be archived before deriving.
func scene3dCanDerive(record resourceRecord, info scene3d.Info) bool {
	if !isSHA256Hex(strings.ToLower(strings.TrimSpace(record.SHA256))) || record.SizeBytes < 0 {
		return false
	}
	if info.UnsupportedReason != "" {
		return false
	}
	if info.HasColmap {
		if info.Colmap.Variant == "bundle" {
			return info.Colmap.ModelCount == 1 && info.Colmap.BundlePlyCount == 1
		}
		return info.Colmap.Variant != "directory" && info.Colmap.ModelCount == 1
	}
	return true
}

// --- derived artifacts -------------------------------------------------------

// derivedScene3dName is the deterministic destination the derive job writes into,
// mirroring derivedPyramidName. It is a DIRECTORY (manifest + chunks + poster).
func derivedScene3dName(fileID, sourceSHA256 string) string {
	return fileID + "__scene3d." + scene3dDerivativeRev + ".sha256-" + strings.ToLower(strings.TrimSpace(sourceSHA256))
}

func derivedScene3dDir(root, fileID, sourceSHA256 string) string {
	return filepath.Join(root, "derived", derivedScene3dName(fileID, sourceSHA256))
}

// derivedScene3dFailedMarkerPath is "{dst_dir}.failed" (contract §7): the sidecar
// a permanently-failed derive writes, which the control plane honours as backoff.
func derivedScene3dFailedMarkerPath(root, fileID, sourceSHA256 string) string {
	return derivedScene3dDir(root, fileID, sourceSHA256) + ".failed"
}

func scene3dManifestPath(root, fileID, sourceSHA256 string) string {
	return filepath.Join(derivedScene3dDir(root, fileID, sourceSHA256), scene3dManifestName)
}

func scene3dFailureBackoffWindow() time.Duration {
	if raw := strings.TrimSpace(os.Getenv("ULTRA_CONTROL_SCENE3D_FAILURE_BACKOFF_SECONDS")); raw != "" {
		if seconds, err := strconv.Atoi(raw); err == nil && seconds >= 0 {
			return time.Duration(seconds) * time.Second
		}
	}
	return scene3dFailureBackoff
}

// recentScene3dFailure reports whether a permanent derive failure was recorded
// within the backoff window. The contract freezes the marker's PATH only, so
// presence + mtime is all this can honour (the pyramid marker additionally
// carries a source-bound JSON body). Failure-isolated: any stat error falls
// through to false and never blocks serving.
func recentScene3dFailure(root, fileID, sourceSHA256 string, now time.Time) bool {
	window := scene3dFailureBackoffWindow()
	if window <= 0 {
		return false
	}
	info, err := regularFileInfo(derivedScene3dFailedMarkerPath(root, fileID, sourceSHA256))
	if err != nil {
		return false
	}
	return now.Sub(info.ModTime()) < window
}

// scene3dDeriveStatus is the descriptor's "status": "ready" once the manifest
// exists, "failed" while a permanent-failure marker is fresh, "deriving" otherwise.
func scene3dDeriveStatus(root, fileID, sourceSHA256 string, now time.Time) string {
	if _, err := regularFileInfo(scene3dManifestPath(root, fileID, sourceSHA256)); err == nil {
		return "ready"
	}
	if recentScene3dFailure(root, fileID, sourceSHA256, now) {
		return "failed"
	}
	return "deriving"
}

// enqueueScene3dDerivation publishes the scene.derive job (contract §7). It
// no-ops when the queue is absent, a recent derive permanently failed, or one was
// enqueued inside the throttle window — and, unlike the pyramid lane, it does NOT
// require the image service, because a scene never touches that sidecar and the
// unconfigured viewer path is exactly where this modality has to keep working.
// A failed publish is logged, not silent: continued viewing retries it.
func (deps ServerDeps) enqueueScene3dDerivation(ctx context.Context, root string, record resourceRecord, path, trigger string) {
	if deps.ImageJobs == nil {
		return
	}
	if !isSHA256Hex(strings.ToLower(strings.TrimSpace(record.SHA256))) || record.SizeBytes < 0 {
		slog.WarnContext(ctx, "scene derivation skipped without immutable source identity",
			"resource_id", record.FileID, "trigger", trigger)
		return
	}
	now := time.Now()
	if recentScene3dFailure(root, record.FileID, record.SHA256, now) {
		return
	}
	if !scene3dDerivationThrottle.reserve(record.FileID, now) {
		return // enqueued recently; assume a derive is already in flight
	}
	if err := deps.ImageJobs.PublishImageJob(ctx, eventbus.ImageJob{
		JobID:       domain.NewID("imgjob"),
		OwnerUserID: record.Principal.UserID,
		OwnerOrgID:  record.Principal.OrgID,
		JobType:     "scene.derive",
		ResourceIDs: []string{record.FileID},
		Metadata: domain.JSONMap{
			"resource_id":          record.FileID,
			"src_path":             path,
			"dst_dir":              derivedScene3dDir(root, record.FileID, record.SHA256),
			"max_splats_per_chunk": scene3dMaxSplatsPerChunk,
			"tier_count":           scene3dTierCount,
			"preview_points":       scene3dPreviewPoints,
			"splat_delivery":       "spark-rad-v1",
			"source_sha256":        strings.ToLower(record.SHA256),
			"source_size_bytes":    record.SizeBytes,
		},
	}); err != nil {
		slog.WarnContext(ctx, "scene derivation enqueue failed; will retry on next view",
			"resource_id", record.FileID, "trigger", trigger, "error", err)
	}
}

// --- HTTP -------------------------------------------------------------------

// resolveScene3dRequest authorizes the upload exactly like the CIFTI handlers and
// then re-establishes that the resource really is a scene, so a derived directory
// can never be served for a resource whose source is something else.
func (deps ServerDeps) resolveScene3dRequest(w http.ResponseWriter, r *http.Request) (string, resourceRecord, string, bool) {
	root, record, path, ok := deps.resolveUploadServingRequest(w, r)
	if !ok {
		return "", resourceRecord{}, "", false
	}
	if !resourceIsScene3d(record, path) {
		writeError(w, http.StatusUnsupportedMediaType, errors.New("not a 3D scene file"))
		return "", resourceRecord{}, "", false
	}
	return root, record, path, true
}

// scene3dETag is a strong validator over the artifact's size + mtime. The derive
// writes each artifact once, so this changes only when the scene is re-derived.
func scene3dETag(generation derivativeSourceStat) string {
	return fmt.Sprintf("\"%x-%x\"", generation.SizeBytes, generation.MtimeNS)
}

// handleGetUploadScene3dManifest serves the derived manifest. A missing manifest
// is NOT an error: it means the derive has not landed yet, so the job is
// (re)enqueued and the poll gets 202 with the current status.
func (deps ServerDeps) handleGetUploadScene3dManifest(w http.ResponseWriter, r *http.Request) {
	root, record, path, ok := deps.resolveScene3dRequest(w, r)
	if !ok {
		return
	}
	info, _ := scene3d.Peek(record.OriginalName, path)
	if !scene3dCanDerive(record, info) {
		w.Header().Set("Cache-Control", "no-store")
		writeJSON(w, http.StatusAccepted, map[string]any{
			"status":  "failed",
			"file_id": record.FileID,
			"error":   scene3dMessage(info, "failed"),
		})
		return
	}
	file, generation, err := openRegularNoFollow(scene3dManifestPath(root, record.FileID, record.SHA256))
	if err != nil {
		status := "deriving"
		if recentScene3dFailure(root, record.FileID, record.SHA256, time.Now()) {
			// A permanent failure is recorded: report it honestly instead of
			// telling the viewer to keep polling for something that never lands.
			status = "failed"
		} else {
			deps.enqueueScene3dDerivation(r.Context(), root, record, path, "manifest")
		}
		w.Header().Set("Cache-Control", "no-store")
		writeJSON(w, http.StatusAccepted, map[string]any{
			"status":  status,
			"file_id": record.FileID,
		})
		return
	}
	defer func() { _ = file.Close() }()
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("ETag", scene3dETag(generation))
	// Short freshness + a strong validator: a re-derive replaces the manifest, and
	// every chunk request resolves through the current catalog source digest.
	w.Header().Set("Cache-Control", "private, max-age=60")
	http.ServeContent(w, r, scene3dManifestName, time.Unix(0, generation.MtimeNS), file)
}

// parseScene3dChunkIndex accepts a plain non-negative decimal only. Leading zeros
// are rejected so one chunk has exactly one URL (and therefore one cache entry),
// and everything else — "..", "../x", "-1", "0x10", "1e3", " 1" — never becomes
// a path element at all.
func parseScene3dChunkIndex(raw string) (int, error) {
	invalid := errors.New("scene chunk index must be a plain non-negative integer")
	if raw == "" || len(raw) > len(strconv.Itoa(scene3dMaxChunkIndex)) {
		return 0, invalid
	}
	if raw != "0" && raw[0] == '0' {
		return 0, invalid
	}
	for _, char := range raw {
		if char < '0' || char > '9' {
			return 0, invalid
		}
	}
	index, err := strconv.Atoi(raw)
	if err != nil || index < 0 || index > scene3dMaxChunkIndex {
		return 0, invalid
	}
	return index, nil
}

// parseScene3dLodArtifact accepts only the fixed RAD header and the canonical chunk
// names Spark writes into that header. The filename is later joined to a private,
// digest-bound directory, so rejecting every other character is the path boundary.
func parseScene3dLodArtifact(raw string) (string, error) {
	invalid := errors.New("scene LoD artifact name is invalid")
	if raw == scene3dLodHeaderName {
		return raw, nil
	}
	if !strings.HasPrefix(raw, scene3dLodChunkPrefix) || !strings.HasSuffix(raw, scene3dLodChunkSuffix) {
		return "", invalid
	}
	middle := strings.TrimSuffix(strings.TrimPrefix(raw, scene3dLodChunkPrefix), scene3dLodChunkSuffix)
	index, err := parseScene3dChunkIndex(middle)
	if err != nil || raw != fmt.Sprintf("%s%d%s", scene3dLodChunkPrefix, index, scene3dLodChunkSuffix) {
		return "", invalid
	}
	return raw, nil
}

func serveScene3dArtifact(w http.ResponseWriter, r *http.Request, path, displayName string) {
	file, generation, err := openRegularNoFollow(path)
	if err != nil {
		writeError(w, http.StatusNotFound, fmt.Errorf("scene artifact %q is not derived", displayName))
		return
	}
	defer func() { _ = file.Close() }()
	if !scene3dChunkInFlightBudget.tryAcquire(generation.SizeBytes) {
		w.Header().Set("Retry-After", "1")
		writeError(w, http.StatusServiceUnavailable, errScene3dChunkAdmission)
		return
	}
	defer scene3dChunkInFlightBudget.release(generation.SizeBytes)
	contentType := "application/octet-stream"
	if strings.HasSuffix(strings.ToLower(displayName), ".jpg") {
		contentType = "image/jpeg"
	}
	w.Header().Set("Content-Type", contentType)
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("ETag", scene3dETag(generation))
	w.Header().Set("Cache-Control", "private, max-age=60, must-revalidate")
	http.ServeContent(w, r, displayName, time.Unix(0, generation.MtimeNS), file)
}

// handleGetUploadScene3dChunk streams one derived chunk. http.ServeContent gives
// Range and conditional requests for free, which is what makes a resumed or
// partially-cached scene load cheap.
func (deps ServerDeps) handleGetUploadScene3dChunk(w http.ResponseWriter, r *http.Request) {
	root, record, _, ok := deps.resolveScene3dRequest(w, r)
	if !ok {
		return
	}
	index, err := parseScene3dChunkIndex(chi.URLParam(r, "index"))
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	directory := derivedScene3dDir(root, record.FileID, record.SHA256)
	chunkPath := filepath.Join(directory, fmt.Sprintf(scene3dChunkNameFormat, index))
	// Defense in depth: the name is formatted from a validated integer and cannot
	// escape, but assert containment anyway so a future format change can never
	// silently become a traversal.
	if filepath.Dir(chunkPath) != filepath.Clean(directory) {
		writeError(w, http.StatusBadRequest, errors.New("scene chunk index resolves outside the derived scene directory"))
		return
	}
	// Admit the whole chunk even for a Range read: the budget bounds concurrent
	// delivery, and a partial read is a fraction of an admission we already sized.
	serveScene3dArtifact(w, r, chunkPath, filepath.Base(chunkPath))
}

func (deps ServerDeps) handleGetUploadScene3dCameraImage(w http.ResponseWriter, r *http.Request) {
	root, record, _, ok := deps.resolveScene3dRequest(w, r)
	if !ok {
		return
	}
	index, err := parseScene3dChunkIndex(chi.URLParam(r, "index"))
	if err != nil || index >= 64 {
		writeError(w, http.StatusBadRequest, errors.New("scene camera image index is invalid"))
		return
	}
	directory := derivedScene3dDir(root, record.FileID, record.SHA256)
	imagePath := filepath.Join(directory, fmt.Sprintf(scene3dCameraImageName, index))
	if filepath.Dir(imagePath) != filepath.Clean(directory) {
		writeError(w, http.StatusBadRequest, errors.New("scene camera image resolves outside the derived scene directory"))
		return
	}
	serveScene3dArtifact(w, r, imagePath, filepath.Base(imagePath))
}

// handleGetUploadScene3dLodArtifact serves the paged RAD header and the relative RADC
// files it names. Spark supplies Range requests and the same authenticated headers as
// the rest of Lens; this handler never serves a filename not admitted above.
func (deps ServerDeps) handleGetUploadScene3dLodArtifact(w http.ResponseWriter, r *http.Request) {
	root, record, _, ok := deps.resolveScene3dRequest(w, r)
	if !ok {
		return
	}
	name, err := parseScene3dLodArtifact(chi.URLParam(r, "artifact"))
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	directory := derivedScene3dDir(root, record.FileID, record.SHA256)
	artifactPath := filepath.Join(directory, name)
	if filepath.Dir(artifactPath) != filepath.Clean(directory) {
		writeError(w, http.StatusBadRequest, errors.New("scene LoD artifact resolves outside the derived scene directory"))
		return
	}
	serveScene3dArtifact(w, r, artifactPath, name)
}

// writeScene3dViewer returns the kind:"scene3d" descriptor: what the scene is,
// what the header declares, whether the derived stream is ready, and where to
// fetch it. It reports only header-declared facts — the MEASURED spherical-
// harmonic degree comes from the derive job, in the manifest, because measuring
// it means scanning gigabytes and this path never does that.
func (deps ServerDeps) writeScene3dViewer(w http.ResponseWriter, record resourceRecord, info scene3d.Info, path string) {
	fileIDSegment := url.PathEscape(record.FileID)
	status := "deriving"
	if !scene3dCanDerive(record, info) {
		status = "failed"
	} else if root, err := deps.resolvedUploadRoot(); err == nil {
		status = scene3dDeriveStatus(root, record.FileID, record.SHA256, time.Now())
	}
	// Prefer the size on disk over the catalog's copy: it is the number the derive
	// job and the manifest report.
	sizeBytes := record.SizeBytes
	if stat, err := os.Stat(path); err == nil && stat.Mode().IsRegular() {
		sizeBytes = stat.Size()
	}
	source := map[string]any{
		"format": info.Format,
		"bytes":  sizeBytes,
	}
	if info.HasPly {
		source["vertex_count"] = info.Ply.VertexCount
		source["declared_sh_degree"] = info.Ply.DeclaredSHDegree
		source["property_count"] = info.Ply.PropertyCount
		source["byte_order"] = info.Ply.ByteOrder
		source["data_offset"] = info.Ply.DataOffset
		if info.Ply.StrideBytes > 0 {
			source["stride_bytes"] = info.Ply.StrideBytes
		}
		if info.Ply.Writer != "" {
			source["writer"] = info.Ply.Writer
		}
		source["vertex_properties"] = append([]string(nil), info.Ply.PropertyNames...)
	}
	if info.HasColmap {
		// Layout facts only: which container, where the model root is, how its
		// records are encoded, and which products exist. Camera and point COUNTS are
		// absent on purpose — both require walking a variable-stride file, which is
		// the derive job's work and never this path's.
		source["variant"] = info.Colmap.Variant
		source["model_count"] = info.Colmap.ModelCount
		source["model_paths"] = append([]string(nil), info.Colmap.ModelPaths...)
		if info.Colmap.ModelCount == 1 {
			source["model_path"] = info.Colmap.ModelPath
			source["record_format"] = info.Colmap.RecordFormat
			source["cameras_file"] = info.Colmap.CamerasName
			source["images_file"] = info.Colmap.ImagesName
			source["has_points3d"] = info.Colmap.HasPoints3D
			if info.Colmap.HasPoints3D {
				source["points3d_file"] = info.Colmap.Points3DName
			}
			source["has_rigs"] = info.Colmap.HasRigs
			source["has_frames"] = info.Colmap.HasFrames
		}
		if info.Colmap.Variant == "bundle" {
			source["geometry_member"] = info.Colmap.BundlePlyPath
			source["geometry_member_count"] = info.Colmap.BundlePlyCount
			source["image_member_count"] = info.Colmap.ImageMembers
		}
	}
	decodable := scene3dCanDerive(record, info)
	response := map[string]any{
		"kind":          "scene3d",
		"decodable":     decodable,
		"file_id":       record.FileID,
		"original_name": record.OriginalName,
		"format":        info.Format,
		"modality":      "scene3d",
		"scene_kind":    info.Kind,
		"status":        status,
		"source":        source,
		"limitations":   scene3dLimitations(info, status),
		"service_urls": map[string]any{
			"manifest":     "/v2/uploads/" + fileIDSegment + "/scene3d/manifest",
			"chunk":        "/v2/uploads/" + fileIDSegment + "/scene3d/chunk/{index}",
			"lod":          "/v2/uploads/" + fileIDSegment + "/scene3d/lod/{artifact}",
			"camera_image": "/v2/uploads/" + fileIDSegment + "/scene3d/image/{index}",
			"download":     "/v2/resources/" + fileIDSegment + "/download",
		},
		"message": scene3dMessage(info, status),
	}
	if calibration, ok := scene3dCalibrationForViewer(record); ok {
		response["calibration"] = calibration
	}
	writeJSON(w, http.StatusOK, response)
}

func validateScene3dCalibrationMetadata(value any, sourceSHA string) (map[string]any, int, error) {
	raw, ok := jsonObject(value)
	if !ok || !hasOnlyJSONKeys(
		raw,
		"version",
		"source_sha256",
		"expected_revision",
		"signed_up_axis",
		"handedness",
		"units",
		"units_per_source_unit",
	) {
		return nil, 0, errors.New("3D scene calibration metadata is malformed")
	}
	version, versionOK := jsonInt(raw["version"])
	expectedRevision, revisionOK := jsonInt(raw["expected_revision"])
	calibrationSHA, shaOK := raw["source_sha256"].(string)
	axis, axisOK := raw["signed_up_axis"].(string)
	handedness, handednessOK := raw["handedness"].(string)
	units, unitsOK := raw["units"].(string)
	scale, scaleOK := jsonFiniteFloat(raw["units_per_source_unit"])
	if !versionOK || version != 1 || !revisionOK || expectedRevision < 0 ||
		!shaOK || strings.TrimSpace(calibrationSHA) != strings.TrimSpace(sourceSHA) ||
		!axisOK || !scene3dSignedAxisAllowed(axis) ||
		!handednessOK || (handedness != "right" && handedness != "left") ||
		!unitsOK || !scene3dUnitAllowed(units) ||
		!scaleOK || scale < 1e-12 || scale > 1e12 {
		return nil, 0, errors.New("3D scene calibration metadata is invalid for this source")
	}
	return map[string]any{
		"version":               1,
		"source_sha256":         strings.TrimSpace(calibrationSHA),
		"revision":              expectedRevision + 1,
		"signed_up_axis":        axis,
		"handedness":            handedness,
		"units":                 units,
		"units_per_source_unit": scale,
	}, expectedRevision, nil
}

func scene3dCalibrationForViewer(record resourceRecord) (map[string]any, bool) {
	raw, ok := jsonObject(record.Metadata["ultra_scene3d_calibration_v1"])
	if !ok || !hasOnlyJSONKeys(
		raw,
		"version",
		"source_sha256",
		"revision",
		"signed_up_axis",
		"handedness",
		"units",
		"units_per_source_unit",
	) {
		return nil, false
	}
	version, versionOK := jsonInt(raw["version"])
	revision, revisionOK := jsonInt(raw["revision"])
	calibrationSHA, shaOK := raw["source_sha256"].(string)
	axis, axisOK := raw["signed_up_axis"].(string)
	handedness, handednessOK := raw["handedness"].(string)
	units, unitsOK := raw["units"].(string)
	scale, scaleOK := jsonFiniteFloat(raw["units_per_source_unit"])
	if !versionOK || version != 1 || !revisionOK || revision < 1 ||
		!shaOK || strings.TrimSpace(calibrationSHA) != strings.TrimSpace(record.SHA256) ||
		!axisOK || !scene3dSignedAxisAllowed(axis) ||
		!handednessOK || (handedness != "right" && handedness != "left") ||
		!unitsOK || !scene3dUnitAllowed(units) ||
		!scaleOK || scale < 1e-12 || scale > 1e12 {
		return nil, false
	}
	return map[string]any{
		"version":               1,
		"source_sha256":         strings.TrimSpace(calibrationSHA),
		"revision":              revision,
		"signed_up_axis":        axis,
		"handedness":            handedness,
		"units":                 units,
		"units_per_source_unit": scale,
	}, true
}

func scene3dSignedAxisAllowed(value string) bool {
	switch value {
	case "+x", "-x", "+y", "-y", "+z", "-z":
		return true
	default:
		return false
	}
}

func scene3dUnitAllowed(value string) bool {
	switch value {
	case "arbitrary", "m", "cm", "mm", "um", "nm":
		return true
	default:
		return false
	}
}

func scene3dMessage(info scene3d.Info, status string) string {
	if info.UnsupportedReason != "" {
		return info.UnsupportedReason
	}
	subject := "Point-cloud scene"
	switch info.Kind {
	case "splat":
		subject = "3D Gaussian-splat scene"
	case "colmap":
		subject = "COLMAP reconstruction"
	case "reconstruction":
		subject = "3D reconstruction bundle"
	}
	switch status {
	case "ready":
		return subject + " — streamed as derived, chunked geometry in the source world frame. " +
			"The original file is never sent to the browser; download it to open it in a desktop tool."
	case "failed":
		if info.HasColmap && info.Colmap.ModelCount > 1 {
			return subject + " — this archive contains multiple COLMAP models, so Lens does not choose one. " +
				"Export or upload one reconstruction per archive."
		}
		if info.HasColmap && info.Colmap.Variant == "bundle" && info.Colmap.BundlePlyCount != 1 {
			return subject + " — this archive must contain exactly one primary PLY geometry member."
		}
		if info.HasColmap && info.Colmap.Variant == "directory" {
			return subject + " — archive the model directory as a zip before uploading it. " +
				"That gives every camera and point record one immutable source identity for accurate derivation."
		}
		return subject + " — preparing the streamable scene failed. Download the original to open it in a desktop tool."
	default:
		return subject + " — the streamable scene is still being prepared. It renders as soon as the derived manifest lands."
	}
}

// scene3dLimitations is the CIFTI honesty field: plain sentences stating what the
// viewer is NOT doing, rendered verbatim in the provenance panel.
func scene3dLimitations(info scene3d.Info, status string) []string {
	limitations := []string{}
	if info.UnsupportedReason != "" {
		return []string{info.UnsupportedReason}
	}
	switch status {
	case "deriving":
		limitations = append(limitations, "The streamable scene is still being derived; nothing is rendered until its manifest exists.")
	case "failed":
		if !(info.HasColmap && (info.Colmap.Variant == "directory" || info.Colmap.ModelCount > 1)) {
			limitations = append(limitations, "Deriving the streamable scene failed permanently for this file; nothing is rendered.")
		}
	}
	if info.HasColmap {
		if info.Colmap.ModelCount > 1 {
			limitations = append(limitations,
				fmt.Sprintf("This resource contains %d COLMAP models. Lens reports every model root and does not choose one because they may represent different reconstructions.", info.Colmap.ModelCount),
				"Upload one reconstruction per archive to derive and render it.",
			)
			return limitations
		}
		limitations = append(limitations,
			"The reconstruction is recognized from its layout alone; no camera, image or point record is read until the derive job runs.")
		if info.Colmap.Variant == "bundle" {
			limitations = append(limitations,
				"This reconstruction bundle was recognized from one COLMAP model and one PLY geometry member; member bytes are validated only by the derive job.",
				"Source-image previews are published only when an archive member uniquely matches a registered COLMAP image name; ambiguous names are never guessed.",
			)
			if info.Colmap.BundlePlyCount != 1 {
				limitations = append(limitations,
					fmt.Sprintf("The archive contains %d PLY geometry members. Lens requires exactly one and does not choose among them.", info.Colmap.BundlePlyCount),
				)
				return limitations
			}
		} else if info.Colmap.Variant == "zip" {
			limitations = append(limitations,
				"This model is a zip archive: only its central directory was read here, so nothing inside it has been decompressed or validated yet.")
		} else if info.Colmap.Variant == "directory" {
			limitations = append(limitations,
				"Directory models are not derived because a mutable directory has no single cataloged byte stream to source-bind; archive this model as a zip and upload the archive.")
		}
		limitations = append(limitations,
			"Per-image 2D feature observations are skipped entirely; only camera poses and, where present, the 3D points are used.")
		if info.Colmap.HasPoints3D {
			limitations = append(limitations,
				"COLMAP points are drawn as points; no surface reconstruction, meshing or normal shading is performed.")
		} else {
			limitations = append(limitations,
				"This model has no points3D file, so only the posed cameras are drawn — there is no scene geometry to render.")
		}
	}
	if info.HasPly && info.Ply.DeclaredSHDegree > 0 {
		limitations = append(limitations, fmt.Sprintf(
			"The header declares spherical-harmonic degree %d. That is an allocation, not a measurement — the derived manifest reports the measured degree, which is often lower.",
			info.Ply.DeclaredSHDegree,
		))
	}
	if info.Kind == "pointcloud" {
		limitations = append(limitations, "Points are drawn from the source coordinates; no surface reconstruction, meshing or normal shading is performed.")
	}
	limitations = append(limitations, "The scene keeps its source world frame: geometry is never rotated, and \"up\" is only a hint applied to the camera.")
	return limitations
}
