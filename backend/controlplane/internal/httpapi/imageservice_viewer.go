package httpapi

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image/png"
	"net/http"
	"net/url"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/scene3d"
	"golang.org/x/sync/singleflight"
)

var imageViewerInfoFlights singleflight.Group

// viewerInfo fetches /viewerinfo through the in-process image
// response cache (keyed on path + file stat-stamp), so a repeated viewer open serves
// the metadata from this node's RAM instead of re-hitting the sidecar. On a large
// microscopy source over NFS, /viewerinfo is a multi-second cold decode; worse, the
// image service's per-worker caches don't share across its N worker processes, so a
// given open lands warm only by luck. A single shared cache here makes repeat opens
// reliably instant. Returns a freshly-decoded map each call so callers may mutate it.
func (client imageServiceClient) viewerInfo(
	ctx context.Context,
	path string,
	cache *imageResponseCache,
) (map[string]any, error) {
	query := url.Values{"path": {path}}
	if cache == nil {
		return client.getJSON(ctx, "/viewerinfo", query)
	}
	key, ok := imageCacheKey("/viewerinfo", query)
	if !ok {
		return client.getJSON(ctx, "/viewerinfo", query)
	}
	if resp, hit := cache.get(key); hit {
		var out map[string]any
		if err := json.Unmarshal(resp.body, &out); err == nil {
			return out, nil
		}
		// Corrupt cached entry: fall through and recompute.
	}
	value, err, _ := imageViewerInfoFlights.Do(client.base+"|"+key, func() (any, error) {
		// The shared load must not inherit the first waiter's cancellation; otherwise
		// one disconnected client cancels metadata delivery for every joined viewer.
		out, fetchErr := client.getJSON(context.WithoutCancel(ctx), "/viewerinfo", query)
		if fetchErr != nil {
			return nil, fetchErr
		}
		body, marshalErr := json.Marshal(out)
		if marshalErr != nil {
			return nil, marshalErr
		}
		cache.put(key, &cachedResponse{contentType: "application/json", body: body}, int64(len(body)))
		return body, nil
	})
	if err != nil {
		return nil, err
	}
	body, ok := value.([]byte)
	if !ok {
		return nil, errors.New("image service viewer-info flight returned an invalid result")
	}
	var out map[string]any
	if err := json.Unmarshal(body, &out); err != nil {
		return nil, err
	}
	return out, nil
}

func sourceViewerAxes(info map[string]any) (t, c, z int, ok bool) {
	axes, ok := info["axis_sizes"].(map[string]any)
	if !ok {
		return 0, 0, 0, false
	}
	t, tOK := jsonInt(axes["T"])
	c, cOK := jsonInt(axes["C"])
	z, zOK := jsonInt(axes["Z"])
	if !tOK || !cOK || !zOK || t < 1 || c < 1 || z < 1 {
		return 0, 0, 0, false
	}
	return t, c, z, true
}

var errMalformedImageViewerAxes = errors.New("image service returned malformed source axes")

// sourceImageServiceViewerInfo obtains T/C/Z from the original upload. A
// display pyramid is an acceleration artifact and must never become the
// authority for semantic channel or time selection.
func (deps ServerDeps) sourceImageServiceViewerInfo(
	ctx context.Context,
	sourcePath string,
) (info map[string]any, t, c, z int, err error) {
	info, err = deps.imageService().viewerInfo(ctx, sourcePath, deps.imageCache)
	if err != nil {
		return nil, 0, 0, 0, err
	}
	t, c, z, ok := sourceViewerAxes(info)
	if !ok {
		return nil, 0, 0, 0, errMalformedImageViewerAxes
	}
	return info, t, c, z, nil
}

// preferredBioioDerivedViewerInfo admits a preferred-reader derivative without
// consulting libbioimage for the proprietary source. The strict Go manifest is
// the source/scene semantic authority; the derivative viewer-info contributes
// only delivery fields after its pixel semantics and capabilities are verified.
func (deps ServerDeps) preferredBioioDerivedViewerInfo(
	ctx context.Context,
	root string,
	record resourceRecord,
	sourcePath string,
) (map[string]any, bool) {
	manifest, derivedPath, admitted := readDerivativeManifest(root, record, sourcePath)
	if !admitted || manifest.Producer.Reader != "bioio" || !manifest.Capabilities.Thumbnail {
		return nil, false
	}
	derivedInfo, err := deps.imageService().viewerInfo(ctx, derivedPath, deps.pyramidInfoCache)
	if err != nil || !derivativeArtifactSemanticsMatch(derivedInfo, manifest.Semantics) {
		return nil, false
	}
	if manifest.Capabilities != derivativeCapabilitiesForViewer(derivedInfo, manifest.Semantics) {
		return nil, false
	}
	return preferredReaderViewerInfo(manifest, derivedInfo), true
}

func preferredReaderViewerInfo(manifest derivativeManifest, delivery map[string]any) map[string]any {
	core := make(map[string]any)
	for _, key := range []string{
		"kind", "modality", "backend_mode", "decodable", "is_volume", "is_timeseries",
		"is_multichannel", "tile_scheme", "display_defaults", "selected_indices", "viewer",
	} {
		if value, present := delivery[key]; present {
			core[key] = value
		}
	}
	semantics := manifest.Semantics
	core["dims_order"] = semantics.DimsOrder
	core["dtype"] = semantics.DType
	core["axis_sizes"] = map[string]any{
		"T": semantics.AxisSizes.T,
		"C": semantics.AxisSizes.C,
		"Z": semantics.AxisSizes.Z,
		"Y": semantics.AxisSizes.Y,
		"X": semantics.AxisSizes.X,
	}
	channelNames := make([]string, len(semantics.Channels))
	for index, channel := range semantics.Channels {
		channelNames[index] = channel.Name
	}
	core["channel_names"] = channelNames
	core["physical_spacing"] = map[string]any{
		"x": semantics.Spacing.X.Value,
		"y": semantics.Spacing.Y.Value,
		"z": semantics.Spacing.Z.Value,
	}
	displayChannels := []int(nil)
	channelColors := []any{}
	if phys, ok := jsonObject(delivery["phys"]); ok {
		displayChannels = preferredReaderDisplayChannels(
			phys["display_channels"],
			semantics.AxisSizes.C,
		)
		if colors, ok := phys["channel_colors"].([]any); ok && len(colors) == semantics.AxisSizes.C {
			channelColors = colors
		}
	}
	if len(displayChannels) == 0 {
		if defaults, ok := jsonObject(delivery["display_defaults"]); ok {
			displayChannels = preferredReaderDisplayChannels(
				defaults["channels"],
				semantics.AxisSizes.C,
			)
		}
	}
	if len(displayChannels) == 0 {
		for channel := 0; channel < min(semantics.AxisSizes.C, 3); channel++ {
			displayChannels = append(displayChannels, channel)
		}
	}
	phys := map[string]any{
		"x":                semantics.AxisSizes.X,
		"y":                semantics.AxisSizes.Y,
		"z":                semantics.AxisSizes.Z,
		"t":                semantics.AxisSizes.T,
		"ch":               semantics.AxisSizes.C,
		"pixel_size":       []float64{semantics.Spacing.X.Value, semantics.Spacing.Y.Value, semantics.Spacing.Z.Value, 1},
		"pixel_units":      []string{semantics.Spacing.X.Unit, semantics.Spacing.Y.Unit, semantics.Spacing.Z.Unit, "frame"},
		"channel_names":    channelNames,
		"channel_colors":   channelColors,
		"display_channels": displayChannels,
	}
	if pixelDepth, pixelFormat, ok := preferredReaderDType(semantics.DType); ok {
		phys["pixel_depth"] = pixelDepth
		phys["pixel_format"] = pixelFormat
	}
	core["phys"] = phys
	metadata := map[string]any{
		"reader":               manifest.Producer.Reader,
		"array_dtype":          semantics.DType,
		"scene_count":          semantics.Scene.Count,
		"selected_scene_index": semantics.Scene.Index,
		"spacing_units": map[string]any{
			"x": semantics.Spacing.X.Unit,
			"y": semantics.Spacing.Y.Unit,
			"z": semantics.Spacing.Z.Unit,
		},
	}
	if semantics.Scene.ID != nil {
		metadata["selected_scene_id"] = *semantics.Scene.ID
		core["selected_scene_id"] = *semantics.Scene.ID
	}
	core["scene_count"] = semantics.Scene.Count
	core["selected_scene_index"] = semantics.Scene.Index
	core["metadata"] = metadata
	return core
}

func preferredReaderDType(dtype string) (pixelDepth int, pixelFormat string, ok bool) {
	switch strings.ToLower(strings.TrimSpace(dtype)) {
	case "uint8":
		return 8, "u", true
	case "uint16":
		return 16, "u", true
	case "int16":
		return 16, "s", true
	case "float32":
		return 32, "f", true
	case "float64":
		return 64, "f", true
	default:
		return 0, "", false
	}
}

func preferredReaderDisplayChannels(value any, channelCount int) []int {
	var raw []any
	switch values := value.(type) {
	case []any:
		raw = values
	case []int:
		raw = make([]any, len(values))
		for index, channel := range values {
			raw[index] = channel
		}
	default:
		return nil
	}
	channels := make([]int, 0, len(raw))
	for _, item := range raw {
		channel, ok := jsonInt(item)
		if !ok || channel < 0 || channel >= channelCount || slices.Contains(channels, channel) {
			return nil
		}
		channels = append(channels, channel)
	}
	return channels
}

func writeImageSourceAuthorityError(w http.ResponseWriter, r *http.Request, err error) {
	status := http.StatusUnprocessableEntity
	if !errors.Is(err, errMalformedImageViewerAxes) {
		status = imageErrorStatus(w, r, err)
	}
	writeError(w, status, &publicError{text: "authoritative source image metadata is unavailable", cause: err})
}

// handleGetUploadViewerService backs /viewer with libbioimage metadata. The
// source drives axis sizes/channels/spacing (so z-scrub planes stay correct);
// when the source is not natively pyramidal, a derived pyramid's tile scheme is
// folded in so the viewer can use the bounded DeepZoom path.
func (deps ServerDeps) handleGetUploadViewerService(w http.ResponseWriter, r *http.Request) {
	root, record, path, ok := deps.resolveUploadServingRequest(w, r)
	if !ok {
		return
	}
	source, err := deps.imageSource(record, path, opViewer)
	if errors.Is(err, errNgffServiceNotConfigured) {
		deps.writeImageSourceError(w, r, err)
		return
	}
	if err != nil { // nobody here can show the file, but it can be downloaded
		deps.writeUnsupportedFormatViewer(w, record)
		return
	}
	// CIFTI is stored as NIfTI-2, but holds a matrix of brain places, not a volume. See cifti.go.
	if source.format == formatCifti {
		deps.writeCiftiViewer(w, record, path)
		return
	}
	// NIfTI keeps the dedicated, volume-specialized medical viewer.
	if source.format == formatNifti {
		deps.writeNiftiUploadViewer(w, r, root, record, path)
		return
	}
	// 3D scenes (Gaussian splats / point clouds) are served from a derived, chunked
	// stream and must be routed BEFORE the libbioimage probe below: a .ply has no
	// pixel geometry, so the engine can only 415 it and the undecodable path would
	// then enqueue a pointless imgcnv transcode of a multi-gigabyte scene. See scene3d.go.
	if source.format == formatScene {
		info, _ := scene3d.Peek(record.OriginalName, path)
		if scene3dCanDerive(record, info) {
			deps.enqueueScene3dDerivation(r.Context(), root, record, path, "view")
		}
		deps.writeScene3dViewer(w, record, info, path)
		return
	}
	// OME-Zarr (and other ngff-served special formats) is served natively by the
	// ngff-service — its viewer-info comes from the zarr store, and the Lens viewer
	// consumes it identically to a libbioimage image.
	if source.reader == readerNgff {
		core, err := deps.ngffService().viewerInfo(r.Context(), path, deps.imageCache)
		if err != nil {
			if imageServiceUndecodable(err) {
				deps.writeUnsupportedFormatViewer(w, record)
				return
			}
			writeError(w, http.StatusBadGateway, err)
			return
		}
		injectControlPlaneViewerFields(core, record)
		writeJSON(w, http.StatusOK, core)
		return
	}
	if source.reader == readerGo {
		if !deps.writeNativeUploadViewer(w, record, path) {
			deps.writeUnsupportedFormatViewer(w, record)
		}
		return
	}
	if source.format == formatMicroscope {
		if preferred, admitted := deps.preferredBioioDerivedViewerInfo(r.Context(), root, record, path); admitted {
			injectControlPlaneViewerFields(preferred, record)
			writeJSON(w, http.StatusOK, preferred)
			return
		}
		deps.enqueuePyramidDerivation(r.Context(), root, record, path, "prefer-bioio")
		deps.writeUnsupportedFormatViewer(w, record)
		return
	}
	core, err := deps.imageService().viewerInfo(r.Context(), path, deps.imageCache)
	if err != nil {
		// Without authoritative source axes, an existing derivative cannot prove
		// that it preserved C/T/Z shape.
		if source.standIn == readerGo && deps.writeNativeUploadViewer(w, record, path) {
			return
		}
		if !imageServiceUndecodable(err) {
			writeImageError(w, r, err)
			return
		}
		// The engine recognized the file but cannot decode it (415/422), e.g. a Leica
		// .lif in this libbioimage build. Kick off a bioio transcode->pyramid conversion
		// so a later open renders it (bypassing the extension allowlist), and meanwhile
		// show a calm "preview unavailable" card. The browser plays videos itself.
		if source.format != formatVideo {
			deps.enqueuePyramidDerivation(r.Context(), root, record, path, "transcode")
		}
		deps.writeUnsupportedFormatViewer(w, record)
		return
	}
	derivedPath, derivedInfo, derivedCompatible := deps.compatibleDerivedPyramid(
		r.Context(), root, record, path, core, derivativeUse{capability: "thumbnail"},
	)
	// A slice_stack volume (microscopy z-stack) derives to an OME-BigTIFF whose
	// embedded -tile reader is broken (the OME wrapper); it serves 3D via /atlas
	// and 2D via /slice, so it must NOT advertise the derived pyramid's tile_scheme
	// (that would route the viewer to the failing deferred-multiscale tile path).
	if !viewerIsSliceStackVolume(core) {
		if derivedCompatible {
			// The derived pyramid serves the tile PIXELS (resolveUploadTilePathForImageService),
			// so the viewer must use the PYRAMID's tile_scheme — its tile size and level grid —
			// even when the source advertised its own. Otherwise the viewer fetches at the
			// source geometry (e.g. 256-px / 8 levels) while pixels come from the pyramid
			// (512-px / 11 levels): every pyramid tile is decoded 4x and the engine is
			// needlessly overloaded on deep zoom. Overriding here aligns grid with data.
			mergePyramidTileScheme(core, derivedInfo)
		} else if core["tile_scheme"] == nil {
			// No derived pyramid and the source is not directly tile-servable: kick off
			// derivation so a later open gets the bounded DeepZoom path; the direct/slice
			// path still works meanwhile.
			if derivedPath == "" {
				deps.ensurePyramidDerivation(r.Context(), root, record, path, "view")
			}
		}
	}
	injectControlPlaneViewerFields(core, record)
	writeJSON(w, http.StatusOK, core)
}

// writeUnsupportedFormatViewer emits an explicit "this engine build cannot decode
// this format" viewer descriptor. It returns HTTP 200 (not an error) so the frontend
// receives structured fields — kind:"unsupported", decodable:false, the format, and a
// download URL — and can render a calm "preview unavailable, download instead" card
// rather than a broken 1x1 canvas stuck on "Loading…". axis_sizes is kept (zeroed) so
// existing viewer-info parsers that read it unconditionally don't choke.
func (deps ServerDeps) writeUnsupportedFormatViewer(w http.ResponseWriter, record resourceRecord) {
	label := strings.ToUpper(strings.TrimPrefix(filepath.Ext(record.OriginalName), "."))
	if label == "" {
		label = "this format"
	}
	deps.writeUndecodableViewer(w, record, fmt.Sprintf("%s files can't be previewed by the image engine yet. Download the original to open it in a desktop tool.", label))
}

func (deps ServerDeps) writeUndecodableViewer(w http.ResponseWriter, record resourceRecord, message string) {
	fileIDSegment := url.PathEscape(record.FileID)
	ext := strings.TrimPrefix(strings.ToLower(filepath.Ext(record.OriginalName)), ".")
	writeJSON(w, http.StatusOK, map[string]any{
		"kind":             "unsupported",
		"decodable":        false,
		"file_id":          record.FileID,
		"original_name":    record.OriginalName,
		"format":           ext,
		"modality":         "image",
		"backend_mode":     "none",
		"dims_order":       "YX",
		"axis_sizes":       map[string]int{"T": 1, "C": 1, "Z": 1, "Y": 0, "X": 0},
		"selected_indices": map[string]int{"T": 0, "C": 0, "Z": 0},
		"is_volume":        false,
		"is_timeseries":    false,
		"is_multichannel":  false,
		"service_urls": map[string]any{
			"download": "/v2/resources/" + fileIDSegment + "/download",
		},
		"message": message,
	})
}

// serveImageServicePicture sends a plane as the image service draws it: the one in the middle, which the viewer shows
// first, if the query names none. The service has no limit for a plane, so the size is checked here.
func (deps ServerDeps) serveImageServicePicture(w http.ResponseWriter, r *http.Request, path string, query url.Values) {
	info, _, _, depth, err := deps.sourceImageServiceViewerInfo(r.Context(), path)
	if err != nil {
		writeImageSourceAuthorityError(w, r, err)
		return
	}
	axes, _ := jsonObject(info["axis_sizes"])
	width, widthKnown := jsonInt(axes["X"])
	height, heightKnown := jsonInt(axes["Y"])
	if !widthKnown || !heightKnown || width < 1 || height < 1 {
		writeImageSourceAuthorityError(w, r, errMalformedImageViewerAxes)
		return
	}
	if !query.Has("z") {
		query.Set("z", strconv.Itoa(depth/2))
	}
	service, size := deps.imageService(), decodedPictureBytes(width, height)
	if !previewInFlightBudget.fits(size) {
		writeImageError(w, r, errImageTooLarge)
		return
	}
	if !parseBoolQuery(r.URL.Query().Get("negative")) {
		service.proxyPicture(w, r, deps.planeCache(), "/slice", query, "", path)
		return
	}
	release, err := previewInFlightBudget.admit(size)
	if err != nil {
		writeImageError(w, r, err)
		return
	}
	defer release()
	query.Set("path", path)
	answer, err := service.get(r.Context(), "/slice", query, pictureLimits)
	if err != nil {
		writeImageError(w, r, err)
		return
	}
	defer answer.Close()
	picture, err := png.Decode(answer)
	if err != nil {
		writeImageError(w, r, service.failed("sent an answer that cannot be used", err))
		return
	}
	sendPNG(w, browserPreviewImage(picture, uploadPreviewTransform{Negative: true}))
}

// injectControlPlaneViewerFields stamps the control-plane-owned fields the image
// service cannot know (resource identity + the V2 service URLs) onto the
// viewer-info object the sidecar produced.
func injectControlPlaneViewerFields(core map[string]any, record resourceRecord) {
	seg := url.PathEscape(record.FileID)
	serviceURLs := map[string]any{
		"preview":       "/v2/uploads/" + seg + "/preview",
		"display":       "/v2/uploads/" + seg + "/display",
		"slice":         "/v2/uploads/" + seg + "/slice",
		"histogram":     "/v2/uploads/" + seg + "/histogram",
		"tile":          "/v2/uploads/" + seg + "/tiles",
		"atlas":         "/v2/uploads/" + seg + "/atlas",
		"scalar_volume": "/v2/uploads/" + seg + "/scalar-volume",
	}
	core["file_id"] = record.FileID
	core["original_name"] = record.OriginalName
	core["service_urls"] = serviceURLs
	if viewer, ok := core["viewer"].(map[string]any); ok {
		viewer["service_urls"] = serviceURLs
	}
	if meta, ok := core["metadata"].(map[string]any); ok {
		meta["content_type"] = record.ContentType
		meta["size_bytes"] = record.SizeBytes
		meta["sha256"] = record.SHA256
	}
	if phys, ok := core["phys"].(map[string]any); ok {
		phys["name"] = record.OriginalName
	}
	source, maskable := maskSourceOf(core, record)
	delete(core, "scalar_mask_capability")
	if maskable {
		core["scalar_mask_capability"] = struct {
			scalarMaskCapability
			SourceSHA256 string `json:"source_sha256"`
		}{source.capability, source.sha256}
		injectViewerCalibrationDefaults(core, record.Metadata["ultra_viewer_calibration_v1"], source)
	}
}

// viewerIsSliceStackVolume reports whether the sidecar viewer-info describes a
// slice_stack (microscopy z-stack) volume, which serves 3D via the texture atlas
// and 2D via per-plane slices rather than a 2D tile pyramid.
func viewerIsSliceStackVolume(core map[string]any) bool {
	viewer, ok := core["viewer"].(map[string]any)
	if !ok {
		return false
	}
	mode, _ := viewer["volume_mode"].(string)
	return mode == "slice_stack"
}

// mergePyramidTileScheme folds a derived pyramid's tile_scheme into a source's
// viewer-info, flipping the delivery mode to multiscale tiles.
func mergePyramidTileScheme(core, pyramid map[string]any) {
	ts := pyramid["tile_scheme"]
	if ts == nil {
		return
	}
	core["tile_scheme"] = ts
	core["backend_mode"] = "pyramid"
	if viewer, ok := core["viewer"].(map[string]any); ok {
		viewer["tile_scheme"] = ts
		viewer["backend_mode"] = "pyramid"
		viewer["delivery_mode"] = "deferred_multiscale"
		if prep, ok := viewer["asset_preparation"].(map[string]any); ok {
			prep["tile_pyramid"] = "ready"
		}
	}
}
