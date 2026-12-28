package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/config"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
)

// pyramidPlainImageMinBytes is the size past which a plain raster image (JPEG/PNG)
// is worth converting into a tiled pyramid. Below it, the direct path is faster.
const pyramidPlainImageMinBytes = 16 << 20 // 16 MiB

// This file routes the viewer-facing image endpoints (/viewer, /slice,
// /scalar-volume) through the libbioimage image service when it is configured.
// Interactive viewer handlers retain their legacy fallback behavior. Resource
// thumbnails are deliberately fail-closed and never serve original source bytes
// when a renderer or sidecar is unavailable.

// derivedPyramidName is the deterministic destination hint sent to the worker.
// Publication never creates this mutable path: the worker commits an immutable,
// digest-named artifact through derivedPyramidManifestName instead.
func derivedPyramidName(fileID string) string { return fileID + "__pyramid.tif" }

// derivedPyramidFailedName is the sidecar the convert worker writes (see
// imaging/worker.py _failure_marker_path) when a resource's pyramid derivation
// PERMANENTLY fails — e.g. a source format this engine build cannot decode. Its
// presence + mtime let the control plane back off re-enqueueing a doomed conversion.
func derivedPyramidFailedName(fileID string) string { return fileID + "__pyramid.failed" }

func derivedPyramidFailedMarkerPath(root, fileID string) string {
	return filepath.Join(root, "derived", derivedPyramidFailedName(fileID))
}

// pyramidFailureBackoff is how long a recorded permanent-derivation-failure suppresses
// re-enqueueing. Long enough that a poison source (which always fails) can't keep
// burning the engine on every viewer open, short enough that a transient cause (an
// engine deploy, a since-fixed bug) is retried within the hour. Override with
// ULTRA_CONTROL_PYRAMID_FAILURE_BACKOFF_SECONDS.
const pyramidFailureBackoff = time.Hour

var derivativeFailureCodePattern = regexp.MustCompile(`^[a-z][a-z0-9_]{0,63}$`)

var pyramidFailureBackoffWindow = config.Setting("ULTRA_CONTROL_PYRAMID_FAILURE_BACKOFF_SECONDS", pyramidFailureBackoff, config.Seconds(0))

// recentPyramidFailure reports whether a permanent derivation failure was recorded for
// this resource within the backoff window. Failure-isolated: any stat error falls
// through to false (never blocks serving). A zero/disabled window never suppresses.
type derivativeFailureMarker struct {
	Schema          string                   `json:"schema"`
	ResourceID      string                   `json:"resource_id"`
	SourceSHA256    string                   `json:"source_sha256"`
	SourceSizeBytes int64                    `json:"source_size_bytes"`
	ConversionSpec  derivativeConversionSpec `json:"conversion_spec"`
	Code            string                   `json:"code"`
}

func decodeDerivativeFailureMarker(data []byte) (derivativeFailureMarker, error) {
	strict := json.NewDecoder(bytes.NewReader(data))
	strict.UseNumber()
	if err := consumeStrictJSONValue(strict); err != nil {
		return derivativeFailureMarker{}, err
	}
	if _, err := strict.Token(); err != io.EOF {
		if err == nil {
			return derivativeFailureMarker{}, errors.New("failure marker contains trailing JSON")
		}
		return derivativeFailureMarker{}, err
	}
	var raw map[string]any
	if err := json.Unmarshal(data, &raw); err != nil {
		return derivativeFailureMarker{}, err
	}
	if err := exactJSONKeys(raw, "schema", "resource_id", "source_sha256", "source_size_bytes", "conversion_spec", "code"); err != nil {
		return derivativeFailureMarker{}, err
	}
	if err := exactJSONKeys(raw["conversion_spec"], "tile_size", "compression", "layout", "fmt"); err != nil {
		return derivativeFailureMarker{}, err
	}
	var marker derivativeFailureMarker
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&marker); err != nil {
		return derivativeFailureMarker{}, err
	}
	return marker, nil
}

func recentPyramidFailure(root string, record resourceRecord, now time.Time) bool {
	window := pyramidFailureBackoffWindow()
	if window <= 0 {
		return false
	}
	path := derivedPyramidFailedMarkerPath(root, record.FileID)
	file, generation, err := openRegularNoFollow(path)
	if err != nil || generation.SizeBytes <= 0 || generation.SizeBytes > 16<<10 {
		return false
	}
	data, readErr := io.ReadAll(io.LimitReader(file, (16<<10)+1))
	closeErr := file.Close()
	if readErr != nil || closeErr != nil || int64(len(data)) != generation.SizeBytes {
		return false
	}
	marker, markerErr := decodeDerivativeFailureMarker(data)
	if markerErr != nil || marker.Schema != "ultra.image-derived-pyramid-failure.v1" || marker.ResourceID != record.FileID || marker.SourceSHA256 != strings.ToLower(strings.TrimSpace(record.SHA256)) || marker.SourceSizeBytes != record.SizeBytes || marker.ConversionSpec != (derivativeConversionSpec{TileSize: 512, Compression: "lzw", Layout: "topdirs", Format: "auto"}) || !derivativeFailureCodePattern.MatchString(marker.Code) {
		return false
	}
	return now.Sub(time.Unix(0, generation.MtimeNS)) < window
}

// compatibleDerivedPyramid returns a derived artifact only when a strict, source-
// bound manifest commits it; both source and derivative metadata match the exact
// manifest semantics; and the manifest declares the requested serving capability.
// Derived pyramids are accelerators, never semantic authority.
func (deps ServerDeps) compatibleDerivedPyramid(
	ctx context.Context,
	root string,
	record resourceRecord,
	sourcePath string,
	sourceInfo map[string]any,
	use derivativeUse,
) (string, map[string]any, bool) {
	manifest, derivedPath, admitted := readDerivativeManifest(root, record, sourcePath)
	if !admitted {
		return "", nil, false
	}
	preferredBioio := prefersBioioReader(record.OriginalName)
	if preferredBioio && manifest.Producer.Reader != "bioio" {
		return "", nil, false
	}
	repairIncompatible := func() {
		deps.enqueuePyramidDerivation(ctx, root, record, sourcePath, "repair-incompatible")
	}
	if !manifest.Capabilities.supports(use) {
		// A valid derivative may intentionally lack route-specific selectors (for
		// example T-aware tiles). That is an intrinsic delivery limitation, not
		// corruption; use the source fallback without scheduling futile repair.
		return "", nil, false
	}
	sourceStat, sourceErr := os.Stat(sourcePath)
	derivedStat, derivedErr := os.Stat(derivedPath)
	if sourceErr != nil || derivedErr != nil {
		return "", nil, false
	}
	if sourceInfo == nil && !preferredBioio {
		var err error
		sourceInfo, err = deps.imageService().viewerInfo(ctx, sourcePath, deps.pyramidInfoCache)
		if err != nil {
			return "", nil, false
		}
	}
	if !preferredBioio && !derivativeSemanticsMatch(sourceInfo, manifest.Semantics) {
		repairIncompatible()
		return "", nil, false
	}
	derivedInfo, err := deps.imageService().viewerInfo(ctx, derivedPath, deps.pyramidInfoCache)
	if err != nil {
		return "", nil, false
	}
	if !derivativeArtifactSemanticsMatch(derivedInfo, manifest.Semantics) {
		repairIncompatible()
		return "", nil, false
	}
	if manifest.Capabilities != derivativeCapabilitiesForViewer(derivedInfo, manifest.Semantics) {
		repairIncompatible()
		return "", nil, false
	}
	sourceAfter, sourceAfterErr := os.Stat(sourcePath)
	derivedAfter, derivedAfterErr := os.Stat(derivedPath)
	if sourceAfterErr != nil || derivedAfterErr != nil ||
		sourceAfter.Size() != sourceStat.Size() ||
		!sourceAfter.ModTime().Equal(sourceStat.ModTime()) ||
		derivedAfter.Size() != derivedStat.Size() ||
		!derivedAfter.ModTime().Equal(derivedStat.ModTime()) {
		return "", nil, false
	}
	return derivedPath, derivedInfo, true
}

// --- convert-on-upload: auto-derive a tiled pyramid for new image resources ---

// hasPyramidMicroscopyExtension matches non-TIFF microscopy container formats
// that are N-D and benefit from a pre-built tiled pyramid.
func hasPyramidMicroscopyExtension(name string) bool {
	lower := strings.ToLower(strings.TrimSpace(name))
	for _, ext := range []string{
		".czi", ".nd2", ".lsm", ".lif", ".oib", ".oif", ".vsi",
		".scn", ".svs", ".ndpi", ".sld", ".ims", ".zvi", ".ipl",
		".dv", ".r3d", ".mrc", ".sldy", // DeltaVision/MRC + 3i SlideBook (bioio plugins)
	} {
		// Match a clean extension AND a series/page-suffixed export name (some tools
		// write "scan.lif_15" for series 15) so those still derive a pyramid at upload.
		if strings.HasSuffix(lower, ext) || strings.Contains(lower, ext+"_") {
			return true
		}
	}
	return false
}

// bioioExtensions are the microscopy formats that libbioimage cannot read or reads
// wrongly. The convert worker has the same list: backend/shared/imaging_limits.json.
var bioioExtensions = []string{".czi", ".dv", ".lif", ".nd2", ".r3d"}

// prefersBioioReader reports whether a resource's format should be read via bioio (the
// convert worker transcodes it to a pyramid) in preference to libbioimage's native read.
// .zarr is intentionally not among them: OME-Zarr directory bundles are served natively
// by the ngff-service from the store, so they never enter the bioio transcode lane — see
// shouldDerivePyramid.
func prefersBioioReader(name string) bool {
	lower := strings.ToLower(strings.TrimSpace(name))
	for _, ext := range bioioExtensions {
		if strings.HasSuffix(lower, ext) || strings.Contains(lower, ext+"_") {
			return true
		}
	}
	return false
}

// shouldDerivePyramid decides whether a resource warrants a derived pyramid.
// Scientific formats (TIFF/OME-TIFF and microscopy containers) always do — they
// are routinely N-D and 50GB-class. Plain raster images only past a size where
// tiling beats a direct read. NIfTI volumes are served via /scalar-volume.
func shouldDerivePyramid(record resourceRecord) bool {
	// Natively-served special formats (OME-Zarr) need no derived pyramid — the
	// ngff-service serves the store directly.
	if sf := detectSpecialFormatByName(record.OriginalName); sf != nil && sf.Serve == "ngff" {
		return false
	}
	if isNiftiUpload(record.OriginalName, record.ContentType) {
		return false
	}
	if isTIFFUpload(record.OriginalName, record.ContentType) || hasPyramidMicroscopyExtension(record.OriginalName) {
		return true
	}
	if strings.HasPrefix(strings.ToLower(strings.TrimSpace(record.ContentType)), "image/") {
		return record.SizeBytes >= pyramidPlainImageMinBytes
	}
	return false
}

// derivationThrottleWindow bounds how often a derive-pyramid job is (re)enqueued
// for the same resource. It must be long enough that a burst of viewer requests
// (or many tile fetches) for an un-derived image enqueues at most once, but short
// enough that a genuinely lost job is retried promptly on continued access.
const derivationThrottleWindow = 2 * time.Minute

// derivationThrottleMaxEntries caps the throttle map before it prunes stale entries,
// so tracking one timestamp per ever-viewed resource cannot grow without bound.
const derivationThrottleMaxEntries = 8192

// derivationThrottle bounds how often a derive-pyramid job is (re)enqueued per
// resource. The serve-time self-heal calls it on every viewer open for an image
// that should have a pyramid but doesn't; without the throttle a burst of opens
// (or a stretch of failing publishes while NATS reconnects) would flood the queue.
// Per-instance and best-effort: at worst one redundant enqueue per window per
// resource after a restart, which the convert worker's atomic build tolerates.
type derivationThrottle struct {
	mu     sync.Mutex
	window time.Duration
	last   map[string]time.Time
}

func newDerivationThrottle(window time.Duration) *derivationThrottle {
	return &derivationThrottle{window: window, last: make(map[string]time.Time)}
}

// reserve reports whether a derivation may be enqueued for fileID at now, recording
// the attempt time when it returns true. now is a parameter for deterministic tests.
func (t *derivationThrottle) reserve(fileID string, now time.Time) bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	if at, ok := t.last[fileID]; ok && now.Sub(at) < t.window {
		return false
	}
	if len(t.last) >= derivationThrottleMaxEntries {
		for key, at := range t.last { // opportunistic prune of expired entries
			if now.Sub(at) >= t.window {
				delete(t.last, key)
			}
		}
	}
	t.last[fileID] = now
	return true
}

var pyramidDerivationThrottle = newDerivationThrottle(derivationThrottleWindow)

// ensurePyramidDerivation guarantees a pyramid-eligible image gets its derived
// tiled pyramid enqueued at least once, healing a publish that was lost (NATS
// reconnecting, transient error) at upload time. It is safe to call on hot serving
// paths: it no-ops when the queue/image service is absent, the resource is not
// pyramid-eligible, a pyramid already exists, or one was enqueued recently. Unlike
// the old fire-and-forget enqueue, a failed publish is logged (an operator can see
// the drop) and left un-throttled-past-the-window so continued viewing retries it.
func (deps ServerDeps) ensurePyramidDerivation(ctx context.Context, root string, record resourceRecord, path, trigger string) {
	if !shouldDerivePyramid(record) {
		return
	}
	deps.enqueuePyramidDerivation(ctx, root, record, path, trigger)
}

// enqueuePyramidDerivation is ensurePyramidDerivation WITHOUT the format-eligibility
// gate: it still no-ops when the queue/image service is absent, a pyramid already
// exists, a recent derivation permanently failed, or one was enqueued recently. The
// undecodable-source viewer path uses it to request a bioio transcode->pyramid for a
// format libbioimage can't read (which shouldDerivePyramid's extension allowlist may
// not list — e.g. a series-suffixed ".lif_15"), since the engine has already proven it
// recognized-but-couldn't-decode the image.
func (deps ServerDeps) enqueuePyramidDerivation(ctx context.Context, root string, record resourceRecord, path, trigger string) {
	if deps.ImageJobs == nil || !deps.imageService().configured() {
		return
	}
	if !lowercaseSHA256Pattern.MatchString(strings.ToLower(strings.TrimSpace(record.SHA256))) || record.SizeBytes < 0 {
		slog.WarnContext(ctx, "pyramid derivation skipped: resource has no immutable source identity",
			"resource_id", record.FileID, "trigger", trigger)
		return
	}
	if recentPyramidFailure(root, record, time.Now()) {
		// A recent derivation PERMANENTLY failed (a source this engine build can't
		// convert). Back off instead of re-minting a doomed convert on every viewer
		// open — that repeated heavy imgcnv work is exactly what starved the engine
		// in the 707k-redelivery incident. The source still serves via direct/slice,
		// and a view after the backoff window tries again.
		return
	}
	if !pyramidDerivationThrottle.reserve(record.FileID, time.Now()) {
		return // enqueued recently; assume a convert is already in flight
	}
	dst := filepath.Join(root, "derived", derivedPyramidName(record.FileID))
	if err := deps.ImageJobs.PublishImageJob(ctx, eventbus.ImageJob{
		JobID:       domain.NewID("imgjob"),
		OwnerUserID: record.Principal.UserID,
		OwnerOrgID:  record.Principal.OrgID,
		JobType:     "image.derive_pyramid",
		ResourceIDs: []string{record.FileID},
		Metadata: domain.JSONMap{
			"resource_id":       record.FileID,
			"src_path":          path,
			"dst_path":          dst,
			"source_sha256":     strings.ToLower(strings.TrimSpace(record.SHA256)),
			"source_size_bytes": record.SizeBytes,
			"tile_size":         512,
			"compression":       "lzw",
			// Each level is a full page, so the native level stays tile-addressable.
			"layout": "topdirs",
			// The worker picks the container: a z-stack or volume becomes OME-BigTIFF, which
			// keeps its Z planes; a flat 2D slide stays BigTIFF, because the OME wrapper
			// breaks the engine's embedded -tile reader.
			"fmt":     "auto",
			"trigger": trigger,
		},
	}); err != nil {
		// Visible, not silent: the image stays viewable via the direct/slice fallback
		// meanwhile, and a continued view re-attempts after the throttle window.
		slog.WarnContext(ctx, "pyramid derivation enqueue failed; will retry on next view",
			"resource_id", record.FileID, "trigger", trigger, "error", err)
	}
}
