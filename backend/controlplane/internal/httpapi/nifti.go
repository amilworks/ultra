package httpapi

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/config"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/nifti"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"golang.org/x/sync/singleflight"
)

func (deps ServerDeps) serveAuthorizedNiftiScalarVolume(
	w http.ResponseWriter,
	r *http.Request,
	authorization uploadServingAuthorization,
) {
	selection, err := parseNiftiScalarVolumeSelection(r.URL.Query())
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	catalogBounds, boundsErr := validateCatalogNiftiScalarVolumeBounds(
		authorization.record,
		selection,
	)
	if boundsErr != nil {
		writeError(w, http.StatusBadRequest, boundsErr)
		return
	}
	source, ok := deps.resolveImageSource(w, r, authorization, opVolume)
	if !ok {
		return
	}
	path := source.path
	volume, err := openNiftiVolume(path, selection.time, selection.channel, niftiDecompressedSidecarIdentity{
		root:         authorization.root,
		resourceID:   authorization.record.FileID,
		sourceSHA256: authorization.record.SHA256,
	})
	if err != nil {
		writeImageError(w, r, err)
		return
	}
	defer func() { _ = volume.Close() }()
	if !catalogBounds {
		if selection.time >= volume.TimeCount {
			writeError(w, http.StatusBadRequest, errors.New("NIfTI scalar volume time selector is out of range"))
			return
		}
		if selection.channel >= volume.ChannelCount {
			writeError(w, http.StatusBadRequest, errors.New("NIfTI scalar volume channel selector is out of range"))
			return
		}
	}
	release, err := scalarVolumeInFlightBudget.admit(volume.VolumeBytes())
	if err != nil {
		writeImageError(w, r, err)
		return
	}
	defer release()
	voxels, codes, err := volume.Load()
	if err != nil {
		writeImageError(w, r, err)
		return
	}
	maybeDecompressNiftiSidecar(
		authorization.root,
		authorization.record.FileID,
		authorization.record.SHA256,
		path,
		volume.TimeCount,
	)
	w.Header().Set("Content-Type", "application/octet-stream")
	w.Header().Set("Cache-Control", "private, max-age=3600")
	w.Header().Set("x-volume-time", strconv.Itoa(volume.Time))
	w.Header().Set("x-volume-time-count", strconv.Itoa(volume.TimeCount))
	w.Header().Set("x-volume-width", strconv.Itoa(volume.Width))
	w.Header().Set("x-volume-height", strconv.Itoa(volume.Height))
	w.Header().Set("x-volume-depth", strconv.Itoa(volume.Depth))
	w.Header().Set("x-volume-dtype", volume.DType)
	w.Header().Set("x-volume-bytes-per-voxel", strconv.Itoa(volume.BytesPerVoxel))
	w.Header().Set("x-volume-raw-min", formatScalarHeaderFloat(codes.Min))
	w.Header().Set("x-volume-raw-max", formatScalarHeaderFloat(codes.Max))
	w.Header().Set("x-volume-channel", strconv.Itoa(volume.Channel))
	w.Header().Set("x-volume-source-width", strconv.Itoa(volume.Width))
	w.Header().Set("x-volume-source-height", strconv.Itoa(volume.Height))
	w.Header().Set("x-volume-source-depth", strconv.Itoa(volume.Depth))
	w.Header().Set("x-volume-downsample-x", "1")
	w.Header().Set("x-volume-downsample-y", "1")
	w.Header().Set("x-volume-downsample-z", "1")
	w.Header().Set("x-volume-preview-policy", "native-exact-v1")
	w.Header().Set("x-volume-sampling", selection.sampling)
	// Rescale to physical units (HU/SUV) so the client can window in true
	// intensities: physical = slope*code + inter.
	w.Header().Set("x-volume-scl-slope", formatScalarHeaderFloat(volume.SclSlope))
	w.Header().Set("x-volume-scl-inter", formatScalarHeaderFloat(volume.SclInter))
	_, _ = w.Write(voxels)
}

func (deps ServerDeps) writeNiftiUploadViewer(w http.ResponseWriter, r *http.Request, root string, record resourceRecord, path string) {
	volume, err := openNiftiVolume(path, 0, 0, niftiDecompressedSidecarIdentity{
		root: root, resourceID: record.FileID, sourceSHA256: record.SHA256,
	})
	if err != nil {
		writeImageError(w, r, err)
		return
	}
	defer func() { _ = volume.Close() }()
	codes, err := deps.niftiRange(path, volume)
	if err != nil {
		writeImageError(w, r, err)
		return
	}
	physical := volume.Physical(codes)
	// Warm the random-access sidecar for 4D series so the first time-scrub is
	// already fast; no-op for single-timepoint or uncompressed volumes.
	maybeDecompressNiftiSidecar(root, record.FileID, record.SHA256, path, volume.TimeCount)
	dimsOrder, warnings := "ZYX", []string{}
	if volume.TimeCount > 1 {
		dimsOrder = "T" + dimsOrder
		warnings = append(warnings, fmt.Sprintf("NIfTI 4D time series with %d timepoints; serving timepoint %d.", volume.TimeCount, volume.Time))
	}
	if volume.ChannelCount > 1 {
		dimsOrder = "C" + dimsOrder
	}
	channelColors := niftiDefaultChannelColors(volume.ChannelCount)
	displayCapabilities := []string{"slice_navigation", "histogram", "volume_context", "physical_scale", "window_level", "scalar_probe", "diagnostic_mpr", "strict_scalar_slice"}
	viewerCapabilities := []string{"webgl_first_paint", "scalar_volume_delivery", "linear_sampling", "mpr_truth_surface", "slice_navigation", "volume_context", "physical_scale", "window_level"}
	if volume.ChannelCount > 1 {
		displayCapabilities = append(displayCapabilities, "channel_visibility")
		viewerCapabilities = append(viewerCapabilities, "channel_selection")
	}
	if volume.TimeCount > 1 {
		displayCapabilities = append(displayCapabilities, "time_navigation")
		viewerCapabilities = append(viewerCapabilities, "time_series_delivery")
	}
	fileIDSegment := url.PathEscape(record.FileID)
	serviceURLs := map[string]any{
		"preview":       "/v2/uploads/" + fileIDSegment + "/preview",
		"display":       "/v2/uploads/" + fileIDSegment + "/display",
		"slice":         "/v2/uploads/" + fileIDSegment + "/slice",
		"scalar_volume": "/v2/uploads/" + fileIDSegment + "/scalar-volume",
	}
	surfaces, defaultSurface := []string{"2d", "mpr", "volume", "metadata"}, "volume"
	if !scalarVolumeInFlightBudget.fits(volume.VolumeBytes()) {
		delete(serviceURLs, "scalar_volume")
		surfaces, defaultSurface = []string{"2d", "mpr", "metadata"}, "2d"
		warnings = append(warnings, "This volume is too large for the 3D view. Its slices are shown.")
	}
	spacing := map[string]float64{
		"x": volume.SpacingX,
		"y": volume.SpacingY,
		"z": volume.SpacingZ,
	}
	orientationCode, axisEnds, planeAxis := nifti.Orientation(volume.Affine)
	orientationKnown := volume.AffineCode > 0
	spaceUnit := volume.SpaceUnit
	if spaceUnit == "" {
		spaceUnit = "mm" // NIfTI's default spatial unit when xyzt_units is unset
	}
	orientation := map[string]any{
		"frame":         "patient",
		"convention":    "neurological", // on-screen left = patient left
		"code":          orientationCode,
		"known":         orientationKnown,
		"affine_method": nifti.AffineMethod(volume.AffineCode),
		"axis_labels": map[string]any{
			"x": map[string]string{"negative": axisEnds[0][0], "positive": axisEnds[0][1]},
			"y": map[string]string{"negative": axisEnds[1][0], "positive": axisEnds[1][1]},
			"z": map[string]string{"negative": axisEnds[2][0], "positive": axisEnds[2][1]},
		},
		"plane_axis": planeAxis,
	}
	affineRows := [][]float64{
		{volume.Affine[0], volume.Affine[1], volume.Affine[2], volume.Affine[3]},
		{volume.Affine[4], volume.Affine[5], volume.Affine[6], volume.Affine[7]},
		{volume.Affine[8], volume.Affine[9], volume.Affine[10], volume.Affine[11]},
		{0, 0, 0, 1},
	}
	if orientationKnown {
		displayCapabilities = append(displayCapabilities, "orientation_markers")
		viewerCapabilities = append(viewerCapabilities, "anatomical_orientation")
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"kind":          "image",
		"file_id":       record.FileID,
		"original_name": record.OriginalName,
		"modality":      "medical",
		"backend_mode":  "scalar",
		"dims_order":    dimsOrder,
		"axis_sizes": map[string]int{
			"T": volume.TimeCount,
			"C": volume.ChannelCount,
			"Z": volume.Depth,
			"Y": volume.Height,
			"X": volume.Width,
		},
		"selected_indices": map[string]int{"T": volume.Time, "C": volume.Channel, "Z": volume.Depth / 2},
		"is_volume":        volume.Depth > 1,
		"is_timeseries":    volume.TimeCount > 1,
		"is_multichannel":  volume.ChannelCount > 1,
		"service_urls":     serviceURLs,
		"display_defaults": niftiScalarDisplayDefaults(volume.Depth, physical, channelColors),
		"metadata": map[string]any{
			"reader":                   "nifti-1",
			"dims_order":               dimsOrder,
			"array_shape":              volume.Shape(dimsOrder),
			"array_dtype":              volume.DType,
			"array_min":                codes.Min,
			"array_max":                codes.Max,
			"intensity_stats":          map[string]float64{"min": codes.Min, "max": codes.Max},
			"intensity_stats_physical": map[string]float64{"min": physical.Min, "max": physical.Max},
			"rescale_slope":            volume.SclSlope,
			"rescale_intercept":        volume.SclInter,
			"physical_spacing":         spacing,
			"physical_spacing_unit":    spaceUnit,
			"affine":                   affineRows,
			"orientation_code":         orientationCode,
			"scene_count":              1,
			"warnings":                 warnings,
			"content_type":             record.ContentType,
			"size_bytes":               record.SizeBytes,
			"sha256":                   record.SHA256,
		},
		"viewer": map[string]any{
			"status":                "ready",
			"warmup_mode":           "lazy",
			"backend_mode":          "scalar",
			"default_surface":       defaultSurface,
			"available_surfaces":    surfaces,
			"default_axis":          "z",
			"slice_axes":            []string{"z", "y", "x"},
			"orientation":           orientation,
			"physical_spacing_unit": spaceUnit,
			"channel_mode":          "single",
			"volume_mode":           "scalar",
			"render_policy":         "scalar",
			"delivery_mode":         "scalar",
			"diagnostic_surface":    "mpr",
			"first_paint_mode":      "webgl",
			"measurement_policy":    "spacing-aware",
			"texture_policy":        "linear",
			"display_capabilities":  displayCapabilities,
			"viewer_capabilities":   viewerCapabilities,
			"service_urls":          serviceURLs,
			"asset_preparation": map[string]any{
				"status":                "ready",
				"native_supported":      true,
				"tile_pyramid":          "deferred",
				"volume_representation": "scalar",
			},
		},
	})
}

func niftiScalarDisplayDefaults(depth int, physical nifti.Range, channelColors []string) map[string]any {
	defaults := map[string]any{
		"enhancement":        "d",
		"negative":           false,
		"rotate":             0,
		"fusion_method":      "a",
		"channel_mode":       "single",
		"channels":           []int{0},
		"channel_colors":     channelColors,
		"scalar_colormap":    "grayscale",
		"time_index":         0,
		"z_index":            depth / 2,
		"volume_channel":     0,
		"volume_clip_min":    map[string]float64{"x": 0, "y": 0, "z": 0},
		"volume_clip_max":    map[string]float64{"x": 1, "y": 1, "z": 1},
		"volume_view_preset": "iso",
	}
	if physical.LooksLikeCT() {
		// Default head CT to the diagnostic brain window (WC 40 / WW 80 HU). The
		// previous 350/1800 (= window [-550, 1250] HU) is not a clinical window —
		// it washed brain soft tissue into a flat gray. Bone/soft-tissue/lung
		// windows are available as explicit presets.
		defaults["enhancement"] = "hounsfield:40.000:80.000"
		defaults["volume_signal_floor"] = 0.12
		defaults["volume_density"] = 1.75
		defaults["volume_lighting"] = true
		defaults["volume_lighting_strength"] = 0.72
		defaults["volume_camera_mode"] = "orthographic"
	}
	return defaults
}

// --- gzip random-access: decompress a 4D .nii.gz once to a sidecar -----------

// openNiftiVolume opens one timepoint of one channel. Once a packed file has its unpacked copy, any timepoint is found
// at once; until then the file is unpacked up to the timepoint.
func openNiftiVolume(path string, time, channel int, identity niftiDecompressedSidecarIdentity) (*nifti.Volume, error) {
	if nifti.IsGzip(path) {
		if sidecar := readyDecompressedNiftiSidecar(identity); sidecar != "" {
			path = sidecar
		}
	}
	return nifti.OpenVolume(path, time, channel)
}

var niftiRangeFlights singleflight.Group

// niftiRange finds the range of the codes in a volume of a file. That takes going through all of the volume, so it is
// done once for as long as the file does not change.
func (deps ServerDeps) niftiRange(path string, volume *nifti.Volume) (nifti.Range, error) {
	cache := deps.planeCache()
	key, cacheable := imageCacheKey("nifti-range", url.Values{
		"path": {path}, "t": {strconv.Itoa(volume.Time)}, "c": {strconv.Itoa(volume.Channel)},
	})
	if cache == nil || !cacheable {
		return volume.Range()
	}
	if known, ok := cache.get(key); ok {
		var codes nifti.Range
		err := json.Unmarshal(known.body, &codes)
		return codes, err
	}
	found, err, _ := niftiRangeFlights.Do(key, func() (any, error) {
		codes, err := volume.Range()
		if err != nil {
			return codes, err
		}
		body, err := json.Marshal(codes)
		cache.put(key, &cachedResponse{contentType: "application/json", body: body}, int64(len(body)))
		return codes, err
	})
	codes, _ := found.(nifti.Range)
	return codes, err
}

var niftiDecompressInFlight sync.Map // sidecar path -> in-progress marker

// niftiDecompressSem bounds how many gzip sidecar builds run at once, so a burst of
// users opening large .nii.gz files can't saturate disk I/O / fill the disk with many
// simultaneous multi-GB decompressions. Lazily sized from env on first use.
var (
	niftiDecompressSemOnce sync.Once
	niftiDecompressSem     chan struct{}
)

var niftiDecompressConcurrency = config.Setting("ULTRA_CONTROL_NIFTI_DECOMPRESS_CONCURRENCY", 3, config.AtLeast(1))

func niftiDecompressSemaphore() chan struct{} {
	niftiDecompressSemOnce.Do(func() {
		niftiDecompressSem = make(chan struct{}, niftiDecompressConcurrency())
	})
	return niftiDecompressSem
}

// niftiDecompressTimeout caps a single sidecar build so a corrupt/truncated gzip (or a
// stuck disk) can't leak a goroutine + open file handle forever. Generous (a 10GB+
// decompress is legitimate); only a genuine hang trips it.
var niftiDecompressTimeout = config.Setting("ULTRA_CONTROL_NIFTI_DECOMPRESS_TIMEOUT_S", 30*time.Minute, config.Seconds(1))

var niftiDecompressCacheEnabled = config.Setting("ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE", true, config.Switch)

type niftiDecompressedSidecarIdentity struct {
	root         string
	resourceID   string
	sourceSHA256 string
}

// niftiDecompressedSidecarPath binds the cache to both the immutable resource
// identity and the catalog-verified source digest. The global derived namespace
// cannot alias a nested analysis output or another resource's authoritative
// source.
func niftiDecompressedSidecarPath(identity niftiDecompressedSidecarIdentity) (string, bool) {
	root := filepath.Clean(strings.TrimSpace(identity.root))
	resourceID := strings.TrimSpace(identity.resourceID)
	digest := strings.ToLower(strings.TrimSpace(identity.sourceSHA256))
	if !filepath.IsAbs(root) || !domain.IsCanonicalResourceID(resourceID) || !isSHA256Hex(digest) {
		return "", false
	}
	name := resourceID + "__nifti.sha256-" + digest + ".nii"
	return filepath.Join(root, resources.DerivedDir, name), true
}

func readyDecompressedNiftiSidecar(identity niftiDecompressedSidecarIdentity) string {
	if !niftiDecompressCacheEnabled() {
		return ""
	}
	dst, ok := niftiDecompressedSidecarPath(identity)
	if !ok {
		return ""
	}
	uploadRoot, err := os.OpenRoot(filepath.Clean(identity.root))
	if err != nil {
		return ""
	}
	defer uploadRoot.Close()
	derived, err := uploadRoot.OpenRoot(resources.DerivedDir)
	if err != nil {
		return ""
	}
	defer derived.Close()
	if info, err := derived.Lstat(filepath.Base(dst)); err == nil && info.Mode().IsRegular() && info.Size() > 0 {
		return dst
	}
	return ""
}

// maybeDecompressNiftiSidecar kicks off a one-time background decompression of a
// gzipped time series so subsequent timepoints serve via O(1) ReadAt. It is
// best-effort: bounded-memory streaming requests already work without it, so a
// failure (disk full, etc.) never affects correctness. Concurrent callers
// dedupe on the destination path.
func maybeDecompressNiftiSidecar(
	root string,
	resourceID string,
	sourceSHA256 string,
	srcPath string,
	timeCount int,
) {
	if timeCount <= 1 || !niftiDecompressCacheEnabled() {
		return
	}
	if !safeUploadID(resourceID) || !strings.HasSuffix(strings.ToLower(srcPath), ".nii.gz") {
		return
	}
	if _, ok := resources.RelativePath(root, srcPath); !ok {
		return
	}
	dst, ok := niftiDecompressedSidecarPath(niftiDecompressedSidecarIdentity{
		root:         root,
		resourceID:   resourceID,
		sourceSHA256: sourceSHA256,
	})
	if !ok {
		return
	}
	if readyDecompressedNiftiSidecar(niftiDecompressedSidecarIdentity{
		root: root, resourceID: resourceID, sourceSHA256: sourceSHA256,
	}) != "" {
		return
	}
	if _, inFlight := niftiDecompressInFlight.LoadOrStore(dst, struct{}{}); inFlight {
		return
	}
	go func() {
		defer niftiDecompressInFlight.Delete(dst)
		// Bound concurrency: if too many sidecar builds are already running, skip —
		// the bounded streaming reader still serves correctly, and the build retries
		// on a later request. Non-blocking so we never pile up goroutines.
		sem := niftiDecompressSemaphore()
		select {
		case sem <- struct{}{}:
			defer func() { <-sem }()
		default:
			return
		}
		// Best-effort + time-bounded: a failed/hung sidecar (disk full, corrupt gzip)
		// only forgoes the random-access speedup and must not surface or leak.
		ctx, cancel := context.WithTimeout(context.Background(), niftiDecompressTimeout())
		defer cancel()
		_ = buildAndPublishDecompressedNiftiSidecar(
			ctx, root, resourceID, sourceSHA256, srcPath, dst,
		)
	}()
}

func niftiDefaultChannelColors(channelCount int) []string {
	if channelCount <= 0 {
		channelCount = 1
	}
	palette := []string{"#ffffff", "#00ff00", "#ff00ff", "#00ffff", "#ffcc00", "#ff4d4d"}
	colors := make([]string, channelCount)
	for index := range colors {
		colors[index] = palette[index%len(palette)]
	}
	return colors
}

func formatScalarHeaderFloat(value float64) string {
	return strconv.FormatFloat(value, 'g', -1, 64)
}

// serveNiftiSliceAsPNG draws one plane of a NIfTI file, the nearest there is to the one that the request names.
func (deps ServerDeps) serveNiftiSliceAsPNG(w http.ResponseWriter, r *http.Request, path string, identity niftiDecompressedSidecarIdentity) error {
	volume, err := openNiftiVolume(path, parseUploadScalarTimeIndex(r), parseUploadScalarChannelIndex(r), identity)
	if err != nil {
		return err
	}
	defer func() { _ = volume.Close() }()
	query := r.URL.Query()
	axis, planes := "z", volume.Depth
	switch strings.ToLower(strings.TrimSpace(query.Get("axis"))) {
	case "x":
		axis, planes = "x", volume.Width
	case "y":
		axis, planes = "y", volume.Height
	}
	// In memory are the voxels of the plane and its picture.
	width, height := volume.PlaneSize(axis)
	release, err := previewInFlightBudget.admit(int64(width) * int64(height) * int64(volume.BytesPerVoxel+1))
	if err != nil {
		return err
	}
	defer release()
	transform := uploadPreviewTransformFromRequest(r)
	window, err := niftiWindow(volume.Geometry, transform, func() (nifti.Range, error) { return deps.niftiRange(path, volume) })
	if err != nil {
		return err
	}
	plane, err := volume.Plane(axis, parseNonNegativeInt(query.Get(axis), planes/2))
	if err != nil {
		return err
	}
	sendPNG(w, plane.Draw(window, transform.Gamma, transform.Negative))
	return nil
}

// niftiWindow gives the physical values that become black and white. Where the request does not say, they come from the
// range of the codes, which codes finds.
func niftiWindow(geometry nifti.Geometry, transform uploadPreviewTransform, codes func() (nifti.Range, error)) (nifti.Range, error) {
	asked := nifti.Range{Min: transform.WindowMin, Max: transform.WindowMax}
	switch {
	case transform.FullRange && geometry.DType == "uint8":
		return geometry.Physical(nifti.Range{Min: 0, Max: math.MaxUint8}), nil
	case transform.FullRange || !transform.WindowActive || !(asked.Min < asked.Max):
		found, err := codes()
		// Full range means that of the data: an MRI with values up to 1000 would be nearly black in the range of int16.
		if transform.FullRange && found.Min == found.Max {
			switch geometry.DType {
			case "int16":
				found = nifti.Range{Min: math.MinInt16, Max: math.MaxInt16}
			case "uint16":
				found = nifti.Range{Min: 0, Max: math.MaxUint16}
			}
		}
		return geometry.Physical(found), err
	case transform.WindowIsPhysical:
		return asked, nil
	default:
		return geometry.Physical(asked), nil
	}
}

// handleGetUploadScalarVolumeService backs /scalar-volume for non-NIfTI volumes
// (microscopy z-stacks) by streaming the image service's raw scalar grid plus
// its x-volume-* headers. NIfTI keeps its native loader.
func (deps ServerDeps) handleGetUploadScalarVolumeService(w http.ResponseWriter, r *http.Request) {
	authorization, ok := deps.authorizeUploadServingRequest(w, r)
	if !ok {
		return
	}
	record := authorization.record
	if isNiftiUpload(record.OriginalName, record.ContentType) {
		deps.serveAuthorizedNiftiScalarVolume(w, r, authorization)
		return
	}
	channelIndex, err := parseExactScalarIndex(r, []string{"channel", "c"})
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	timeIndex, err := parseExactScalarIndex(r, []string{"t", "time", "timepoint"})
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	sampling, _, samplingErr := exactRawQueryValue(
		r.URL.Query(),
		[]string{"sampling"},
		"scalar volume sampling",
	)
	if samplingErr != nil {
		writeError(w, http.StatusBadRequest, samplingErr)
		return
	}
	if sampling == "" {
		sampling = "box"
	} else if sampling != "box" && sampling != "nearest" {
		writeError(w, http.StatusBadRequest, errors.New("scalar volume sampling must be box or nearest"))
		return
	}
	source, ok := deps.resolveImageSource(w, r, authorization, opVolume)
	if !ok {
		return
	}
	_, timeCount, channelCount, _, authorityErr := deps.sourceImageServiceViewerInfo(
		r.Context(),
		source.path,
	)
	if authorityErr != nil {
		writeImageSourceAuthorityError(w, r, authorityErr)
		return
	}
	if channelIndex >= channelCount {
		writeError(
			w,
			http.StatusBadRequest,
			fmt.Errorf(
				"scalar volume channel index %d is out of range for C=%d",
				channelIndex,
				channelCount,
			),
		)
		return
	}
	if timeIndex >= timeCount {
		writeError(
			w,
			http.StatusBadRequest,
			fmt.Errorf(
				"scalar volume time index %d is out of range for T=%d",
				timeIndex,
				timeCount,
			),
		)
		return
	}
	query := url.Values{
		"path":     {source.path},
		"channel":  {strconv.Itoa(channelIndex)},
		"t":        {strconv.Itoa(timeIndex)},
		"sampling": {sampling},
	}
	if err := deps.imageService().proxy(w, r, nil, "/scalar-volume", query, volumeLimits); err != nil {
		writeImageError(w, r, err)
	}
}

type niftiScalarVolumeSelection struct {
	time     int
	channel  int
	sampling string
}

func parseNiftiScalarVolumeSelection(query url.Values) (niftiScalarVolumeSelection, error) {
	allowed := map[string]bool{
		"t": true, "time": true, "timepoint": true,
		"channel": true, "c": true, "sampling": true,
	}
	for key := range query {
		if !allowed[key] {
			return niftiScalarVolumeSelection{}, fmt.Errorf("unsupported NIfTI scalar volume selector %q", key)
		}
	}
	selection := niftiScalarVolumeSelection{sampling: "box"}
	timeRaw, timePresent, err := exactRawQueryValue(
		query,
		[]string{"t", "time", "timepoint"},
		"NIfTI scalar volume time selector",
	)
	if err != nil {
		return niftiScalarVolumeSelection{}, err
	}
	if timePresent {
		selection.time, err = parseExactNonNegativeDecimal(
			timeRaw,
			"NIfTI scalar volume time selector",
		)
		if err != nil {
			return niftiScalarVolumeSelection{}, err
		}
	}
	channelRaw, channelPresent, err := exactRawQueryValue(
		query,
		[]string{"channel", "c"},
		"NIfTI scalar volume channel selector",
	)
	if err != nil {
		return niftiScalarVolumeSelection{}, err
	}
	if channelPresent {
		selection.channel, err = parseExactNonNegativeDecimal(
			channelRaw,
			"NIfTI scalar volume channel selector",
		)
		if err != nil {
			return niftiScalarVolumeSelection{}, err
		}
	}
	sampling, samplingPresent, err := exactRawQueryValue(
		query,
		[]string{"sampling"},
		"NIfTI scalar volume sampling",
	)
	if err != nil {
		return niftiScalarVolumeSelection{}, err
	}
	if samplingPresent {
		if sampling != "box" && sampling != "nearest" {
			return niftiScalarVolumeSelection{}, errors.New("NIfTI scalar volume sampling must be box or nearest")
		}
		selection.sampling = sampling
	}
	return selection, nil
}

func validateCatalogNiftiScalarVolumeBounds(
	record resourceRecord,
	selection niftiScalarVolumeSelection,
) (bool, error) {
	timeCount, channelCount, _, authoritative := catalogImageSelectorLimits(record)
	if !authoritative {
		return false, nil
	}
	if selection.time >= timeCount {
		return true, errors.New("NIfTI scalar volume time selector is out of range")
	}
	if selection.channel >= channelCount {
		return true, errors.New("NIfTI scalar volume channel selector is out of range")
	}
	return true, nil
}
