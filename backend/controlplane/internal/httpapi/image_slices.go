package httpapi

import (
	"errors"
	"fmt"
	"math"
	"net/http"
	"net/url"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/nifti"
)

// handleServeUploadSliceService backs /slice with a real libbioimage plane read
// (honoring z/t/level), which is what makes z-scrub scrub actual planes. NIfTI
// and the unconfigured case keep the legacy behavior.
func (deps ServerDeps) handleServeUploadSliceService(w http.ResponseWriter, r *http.Request) {
	authorization, ok := deps.authorizeUploadServingRequest(w, r)
	if !ok {
		return
	}
	record := authorization.record
	// NIfTI owns an exact native MPR contract and must be routed before the
	// generic Z-only parser. Syntax and catalog-authoritative bounds are checked
	// before resolving/statting the source path.
	if isNiftiUpload(record.OriginalName, record.ContentType) {
		selection, selectionErr := parseNiftiMPRSelection(r.URL.Query())
		if selectionErr != nil {
			writeError(w, http.StatusUnprocessableEntity, selectionErr)
			return
		}
		maskRequest, maskErr := parseMaskSliceRequest(r)
		if maskErr != nil {
			writeError(w, http.StatusUnprocessableEntity, maskErr)
			return
		}
		if maskRequest.enabled {
			writeError(w, http.StatusUnprocessableEntity, errors.New("mask slices are unsupported for NIfTI sources"))
			return
		}
		catalogBounds, boundsErr := validateCatalogNiftiMPRBounds(record, selection)
		if boundsErr != nil {
			writeError(w, http.StatusUnprocessableEntity, boundsErr)
			return
		}
		source, resolved := deps.resolveImageSource(w, r, authorization, opSlice)
		if !resolved {
			return
		}
		path := source.path
		if !catalogBounds {
			geometry, geometryErr := nifti.ReadGeometry(path)
			if geometryErr != nil {
				writeImageError(w, r, geometryErr)
				return
			}
			if boundsErr := validateNiftiMPRBounds(
				selection,
				geometry.Width,
				geometry.Height,
				geometry.Depth,
				geometry.TimeCount,
				geometry.ChannelCount,
			); boundsErr != nil {
				writeError(w, http.StatusUnprocessableEntity, boundsErr)
				return
			}
		}
		if err := deps.serveNiftiSliceAsPNG(w, r, path, niftiDecompressedSidecarIdentity{
			root: authorization.root, resourceID: record.FileID, sourceSHA256: record.SHA256,
		}); err != nil {
			writeImageError(w, r, err)
		}
		return
	}
	selectors, selectorErr := parseScientificImageSelectors(r.URL.Query(), record)
	if selectorErr != nil {
		writeError(w, http.StatusUnprocessableEntity, selectorErr)
		return
	}
	sliceOptions, sliceOptionsErr := parseImageSliceOptions(r.URL.Query())
	if sliceOptionsErr != nil {
		writeError(w, http.StatusUnprocessableEntity, sliceOptionsErr)
		return
	}
	maskRequest, maskErr := parseMaskSliceRequest(r)
	if maskErr != nil {
		writeError(w, http.StatusUnprocessableEntity, maskErr)
		return
	}
	source, ok := deps.resolveImageSource(w, r, authorization, opSlice)
	if !ok {
		return
	}
	root, path := authorization.root, source.path
	if source.reader == readerGo {
		if maskRequest.enabled || !legacyDisplayPhotoSliceAllowed(record, selectors, sliceOptions) {
			deps.writeImageSourceError(w, r, fmt.Errorf("slices with selectors %w", errImageServiceNotConfigured))
			return
		}
		serveUploadFile(w, r, record, path)
		return
	}
	// OME-Zarr is rendered natively by the ngff-service from the store (bundle dir path).
	if source.reader == readerNgff {
		if maskRequest.enabled {
			writeError(w, http.StatusUnprocessableEntity, errors.New("mask slices are unsupported for NGFF sources"))
			return
		}
		q := url.Values{}
		for key, values := range sliceOptions {
			q.Set(key, values[0])
		}
		selectors.apply(q)
		copyQueryValueIfPresent(q, r.URL.Query(), "cache_key")
		deps.ngffService().proxyPicture(w, r, deps.imageCache, "/slice", q, "", path)
		return
	}
	maskMode := maskRequest.enabled
	if maskMode {
		sourceInfo, _, _, _, authorityErr := deps.sourceImageServiceViewerInfo(r.Context(), path)
		if authorityErr != nil {
			writeImageSourceAuthorityError(w, r, authorityErr)
			return
		}
		masks, maskable := maskSourceOf(sourceInfo, record)
		if !maskable {
			writeError(w, http.StatusUnprocessableEntity, errors.New("mask slices are unsupported for this source"))
			return
		}
		if maskRequest.channel >= masks.channels || maskRequest.time >= masks.timepoints {
			writeError(w, http.StatusBadRequest, errors.New("mask slice channel/time selection is out of range"))
			return
		}
		maskRequest.threshold = masks.threshold(maskRequest.threshold)
	}
	// Prefer the derived tiled pyramid when one exists: its native level 0 is
	// pixel-identical to the source but a bounded (tiled) read, so a z-scrub plane
	// decodes ~8x faster than re-decoding a full plane from a non-pyramidal source
	// (1.9s -> 0.23s on the 575MB OME-TIFF). -slice works on the derived OME-BigTIFF
	// even though its -tile reader does not (atlas/thumbnail read it the same way).
	derivedPath := ""
	if !maskMode {
		derivedPath, _, _ = deps.compatibleDerivedPyramid(
			r.Context(), root, record, path, nil, derivativeUse{
				capability:      "slice",
				requireT:        selectors.tPresent,
				requireZ:        selectors.zPresent,
				requireChannels: selectors.channelsPresent,
				requireLUT:      selectors.colorsPresent,
			},
		)
	}
	// channels/colors enable additive multi-channel LUT compositing for fluorescence
	// microscopy (libbioimage fuses the selected channels). full_resolution=false serves
	// a bounded pyramid level for fast scrub frames; true reads the native plane.
	query := url.Values{}
	for key, values := range sliceOptions {
		query.Set(key, values[0])
	}
	copyQueryValueIfPresent(query, r.URL.Query(), "cache_key")
	if maskMode {
		query.Set("channels", strconv.Itoa(maskRequest.channel))
		query.Set("t", strconv.Itoa(maskRequest.time))
		query.Set("scalar_render_mode", "mask")
		query.Set("scalar_threshold_value", strconv.FormatFloat(maskRequest.threshold, 'f', -1, 64))
		query.Set("scalar_threshold_foreground", "above")
	} else {
		selectors.apply(query)
	}
	// A failed derived scientific read may retry the authoritative source through the
	// same selector-aware /slice endpoint. It must never degrade to legacy /display,
	// which can flatten T/Z/C and silently return the wrong plane.
	deps.imageService().proxyPicture(w, r, deps.planeCache(), "/slice", query, derivedPath, path)
}

func legacyDisplayPhotoSliceAllowed(
	record resourceRecord,
	selectors scientificImageSelectors,
	sliceOptions url.Values,
) bool {
	if selectors.present() || len(sliceOptions) > 0 || !goNativeThumbnailable(record) {
		return false
	}
	if timeCount, _, depth, authoritative := catalogImageSelectorLimits(record); authoritative {
		return timeCount == 1 && depth == 1
	}
	// Common still-image decoders are intrinsically two-dimensional. Animated GIF
	// is intentionally excluded because serving its first frame is not an exact
	// time-series slice contract.
	return !strings.EqualFold(filepath.Ext(record.OriginalName), ".gif") &&
		!strings.EqualFold(strings.TrimSpace(record.ContentType), "image/gif")
}

type maskSliceRequest struct {
	enabled   bool
	threshold float64
	channel   int
	time      int
}

func parseMaskSliceRequest(r *http.Request) (maskSliceRequest, error) {
	if r == nil {
		return maskSliceRequest{}, nil
	}
	query := r.URL.Query()
	mode, modePresent, err := exactRawQueryValue(
		query,
		[]string{"scalar_render_mode"},
		"scalar render mode",
	)
	if err != nil {
		return maskSliceRequest{}, err
	}
	thresholdRaw, thresholdPresent, thresholdErr := exactRawQueryValue(
		query,
		[]string{"scalar_threshold_value"},
		"scalar threshold value",
	)
	if thresholdErr != nil {
		return maskSliceRequest{}, thresholdErr
	}
	foreground, foregroundPresent, foregroundErr := exactRawQueryValue(
		query,
		[]string{"scalar_threshold_foreground"},
		"scalar threshold foreground",
	)
	if foregroundErr != nil {
		return maskSliceRequest{}, foregroundErr
	}
	if !modePresent {
		if thresholdPresent || foregroundPresent {
			return maskSliceRequest{}, errors.New("mask threshold selectors require scalar_render_mode=mask")
		}
		return maskSliceRequest{}, nil
	}
	if mode == "intensity" {
		if thresholdPresent || foregroundPresent {
			return maskSliceRequest{}, errors.New("intensity slices must not include mask threshold selectors")
		}
		return maskSliceRequest{}, nil
	}
	if mode != "mask" {
		return maskSliceRequest{}, errors.New("scalar_render_mode must be intensity or mask")
	}
	if !thresholdPresent || !foregroundPresent {
		return maskSliceRequest{}, errors.New("mask slices require one raw threshold and foreground selector")
	}
	threshold, err := strconv.ParseFloat(thresholdRaw, 64)
	if err != nil || math.IsNaN(threshold) || math.IsInf(threshold, 0) {
		return maskSliceRequest{}, errors.New("mask slice requires a finite raw threshold")
	}
	if foreground != "above" {
		return maskSliceRequest{}, errors.New("mask slice foreground must be above")
	}
	channelRaw, channelPresent, channelErr := exactRawQueryValue(
		query,
		[]string{"channel", "c", "channels"},
		"mask slice channel selector",
	)
	if channelErr != nil {
		return maskSliceRequest{}, channelErr
	}
	channel := 0
	if channelPresent {
		if strings.Contains(channelRaw, ",") {
			return maskSliceRequest{}, errors.New("mask slice requires exactly one channel")
		}
		channel, err = parseExactNonNegativeDecimal(channelRaw, "mask slice channel index")
		if err != nil {
			return maskSliceRequest{}, err
		}
	}
	timeRaw, timePresent, timeErr := exactRawQueryValue(
		query,
		[]string{"t", "time", "timepoint"},
		"mask slice time selector",
	)
	if timeErr != nil {
		return maskSliceRequest{}, timeErr
	}
	timeIndex := 0
	if timePresent {
		timeIndex, err = parseExactNonNegativeDecimal(timeRaw, "mask slice time index")
		if err != nil {
			return maskSliceRequest{}, err
		}
	}
	return maskSliceRequest{
		enabled:   true,
		threshold: threshold,
		channel:   channel,
		time:      timeIndex,
	}, nil
}
