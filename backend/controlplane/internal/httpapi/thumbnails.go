package httpapi

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image/png"
	"io"
	"math"
	"net/http"
	"net/url"
	"os"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/go-chi/chi/v5"
	"github.com/klauspost/compress/gzip"
)

// The way from an upload to its small picture in the list of files.

// lensThumbnailVersion has to grow whenever the same file gets another small picture. Browsers keep one for an
// hour, and it is part of the address.
const lensThumbnailVersion = 1

// lensThumbnailWork is the memory that it takes to draw one: a few MiB of samples at a time, a slice of up to
// 1,024 by 1,024 values, and the picture.
const lensThumbnailWork = 24 << 20

// resourceThumbnail is what a list says of a small picture.
type resourceThumbnail struct {
	isThere     bool
	interaction string // "static", "z_scrub" or "video_hover"
	// query is that of its address, with the question mark. It is empty if lens_thumbnail.go does not draw it.
	query string
}

func (record *resourceRecord) setThumbnail(thumbnail resourceThumbnail) {
	record.HasThumbnail, record.ThumbnailInteraction = thumbnail.isThere, thumbnail.interaction
	if thumbnail.isThere {
		record.ThumbnailURL = "/v2/resources/" + url.PathEscape(record.FileID) + "/thumbnail" + thumbnail.query
	}
}

// resourceThumbnailCapability says whether a file has a small picture. A list asks that for each of its files, so
// nothing is decoded for it.
func (deps ServerDeps) resourceThumbnailCapability(
	root string, record resourceRecord, path string, stagedLocally bool,
) resourceThumbnail {
	if !stagedLocally || strings.TrimSpace(path) == "" {
		return resourceThumbnail{}
	}
	if resourceIsCifti(record, path) {
		if _, err := ciftiThumbnailPreflight(path); err != nil {
			return resourceThumbnail{}
		}
		return resourceThumbnail{isThere: true, interaction: "static"}
	}
	if scanFormat(record) != "" {
		scan, err := deps.openScan(record, path)
		if err != nil {
			return resourceThumbnail{}
		}
		defer scan.file.Close()
		thumbnail := resourceThumbnail{
			isThere: true, interaction: "static", query: fmt.Sprintf("?v=%d", lensThumbnailVersion),
		}
		if scan.isInLens && (scan.volume.facts.Space.isPatient() || scan.across != 2) {
			// The page puts the side there that somebody has chosen. Without a patient the side changes nothing,
			// but the previous viewer shows another slice, and that needs another address.
			thumbnail.query += "&side=" + string(lensNeurological)
		}
		return thumbnail
	}
	if goNativeThumbnailable(record) {
		if err := boundedRasterThumbnailPreflight(path); err == nil {
			return resourceThumbnail{isThere: true, interaction: "static"}
		}
		if _, committed := committedThumbnailDerivative(root, record, path); deps.imageServiceConfigured() && committed {
			return resourceThumbnail{isThere: true, interaction: "static"}
		}
		return resourceThumbnail{}
	}
	if format := specialFormatForResource(record, path); format != nil && format.Serve == "ngff" {
		if strings.TrimSpace(deps.NgffServiceURL) != "" {
			return resourceThumbnail{isThere: true, interaction: "z_scrub"}
		}
		return resourceThumbnail{}
	}
	if isVideoUpload(record.OriginalName, record.ContentType) {
		if deps.imageServiceConfigured() {
			return resourceThumbnail{isThere: true, interaction: "video_hover"}
		}
		return resourceThumbnail{}
	}
	if isScientificThumbnailCandidate(record) && deps.imageServiceConfigured() {
		if _, committed := committedThumbnailDerivative(root, record, path); committed {
			return resourceThumbnail{isThere: true, interaction: "z_scrub"}
		}
	}
	return resourceThumbnail{}
}

// handleServeResourceThumbnail authenticates and resolves the resource before
// dispatch. Every successful response is a bounded PNG; no failure path serves
// or falls back to the original upload bytes.
func (deps ServerDeps) handleServeResourceThumbnail(w http.ResponseWriter, r *http.Request) {
	resourceID := chi.URLParam(r, "file_id")
	side := lensConvention(r.URL.Query().Get("side"))
	switch side {
	case "":
		side = lensNeurological
	case lensNeurological, lensRadiological, lensAsStored:
	default:
		writeError(w, http.StatusBadRequest, errors.New("side must be neurological, radiological or as-stored"))
		return
	}
	root, err := deps.resolvedUploadRoot()
	if err != nil {
		writeResourceThumbnailError(w, resourceID, "resource_resolution", http.StatusServiceUnavailable, err)
		return
	}
	record, path, err := deps.findUploadResourceForRequest(r.Context(), root, deps.principalFromRequest(r, ""), resourceID)
	if err != nil {
		if errors.Is(err, store.ErrNotFound) {
			writeError(w, http.StatusNotFound, errors.New("resource not found"))
			return
		}
		writeResourceThumbnailError(w, resourceID, "resource_resolution", http.StatusServiceUnavailable, err)
		return
	}
	if resourceIsCifti(record, path) {
		body, err := renderCiftiThumbnailPNG(path)
		if err != nil {
			writeResourceThumbnailError(w, record.FileID, "cifti", http.StatusUnsupportedMediaType, err)
			return
		}
		writeRenderedThumbnailPNG(w, record.FileID, "cifti", body)
		return
	}
	if scanFormat(record) != "" {
		body, err := deps.scanThumbnail(r.Context(), record, path, side)
		writeDrawnThumbnail(w, r, record.FileID, "scan", body, err)
		return
	}
	if goNativeThumbnailable(record) {
		body, err := renderBoundedRasterThumbnailPNG(path, thumbnailInFlightBudget)
		if err == nil {
			writeRenderedThumbnailPNG(w, record.FileID, "native_raster", body)
			return
		}
		if deps.imageServiceConfigured() {
			if derivative, committed := committedThumbnailDerivative(root, record, path); committed {
				deps.proxyBoundedThumbnailPNG(w, r, record.FileID, "derived_raster", "/thumbnail", url.Values{"path": {derivative}, "max_size": {"512"}})
				return
			}
		}
		status := http.StatusUnsupportedMediaType
		if errors.Is(err, errThumbnailAdmission) {
			status = http.StatusServiceUnavailable
		}
		writeResourceThumbnailError(w, record.FileID, "native_raster", status, err)
		return
	}
	if isVideoUpload(record.OriginalName, record.ContentType) {
		if !deps.imageServiceConfigured() {
			writeResourceThumbnailError(w, record.FileID, "video_poster", http.StatusServiceUnavailable, errors.New("video thumbnail service is not configured"))
			return
		}
		deps.proxyBoundedThumbnailPNG(w, r, record.FileID, "video_poster", "/video-poster", url.Values{"path": {path}, "max_size": {"512"}})
		return
	}
	// OME-Zarr thumbnails come from the ngff-service (smallest multiscale level).
	if deps.servesViaNgff(record, path) {
		picture := deps.firstPictureOfStore(r.Context(), record, path)
		deps.ngffDeps().proxyBoundedThumbnailPNG(w, r, record.FileID, "ngff", "/thumbnail", url.Values{"path": {picture}, "max_size": {"512"}})
		return
	}
	if deps.ngffServiceUnavailable(record, path) {
		writeResourceThumbnailError(w, record.FileID, "ngff", http.StatusServiceUnavailable, errNgffServiceNotConfigured)
		return
	}
	if !isScientificThumbnailCandidate(record) {
		writeResourceThumbnailError(w, record.FileID, "unsupported", http.StatusUnsupportedMediaType, errors.New("resource format does not support thumbnails"))
		return
	}
	if !deps.imageServiceConfigured() {
		writeResourceThumbnailError(w, record.FileID, "derived_scientific", http.StatusServiceUnavailable, errors.New("scientific thumbnail service is not configured"))
		return
	}
	servePath, committed := committedThumbnailDerivative(root, record, path)
	if !committed {
		writeResourceThumbnailError(w, record.FileID, "derived_scientific", http.StatusUnsupportedMediaType, errors.New("scientific thumbnail derivative is not ready"))
		return
	}
	deps.proxyBoundedThumbnailPNG(w, r, record.FileID, "derived_scientific", "/thumbnail", url.Values{"path": {servePath}, "max_size": {"512"}})
}

// writeDrawnThumbnail sends a small picture that the control plane has drawn itself, or says why there is none.
func writeDrawnThumbnail(w http.ResponseWriter, r *http.Request, resourceID, renderer string, body []byte, err error) {
	switch {
	case err == nil:
		sendThumbnailPNG(w, body)
	case r.Context().Err() != nil:
		writeLensGivenUp(w)
	case errors.Is(err, errLensBusy):
		writeResourceThumbnailError(w, resourceID, renderer, http.StatusServiceUnavailable, err)
	default:
		writeResourceThumbnailError(w, resourceID, renderer, http.StatusUnsupportedMediaType, lensPlainError(err))
	}
}

// scanFormat is the format of a volume that the control plane draws itself. It is empty for any other file.
func scanFormat(record resourceRecord) string {
	switch {
	case isNiftiUpload(record.OriginalName, record.ContentType):
		return lensFormatNIfTI
	case isFreeSurferUpload(record.OriginalName):
		return lensFormatFreeSurfer
	}
	return ""
}

// lensScan is an open file with a volume, and the slice of it that its small picture shows.
type lensScan struct {
	file     *os.File
	version  string
	isPacked bool
	// most is how far the file is read, unpacked.
	most   int64
	volume lensVolume
	// isInLens says that the new viewer opens the file. Its small picture then lies as it does there, and
	// otherwise as it is stored.
	isInLens bool
	across   int
}

// scanThumbnail draws the slice with which the new viewer opens a volume, with the side on the left that
// somebody has chosen there. The previous viewer has neither: it shows the slices as they are stored.
func (deps ServerDeps) scanThumbnail(
	ctx context.Context, record resourceRecord, path string, side lensConvention,
) ([]byte, error) {
	scan, err := deps.openScan(record, path)
	if err != nil {
		return nil, err
	}
	defer scan.file.Close()
	name := string(side)
	if !scan.isInLens {
		side, name = lensAsStored, "stored"
	}
	return deps.lens.drawThumbnail(ctx, scan.version, name, func(ctx context.Context) ([]byte, error) {
		return deps.lens.withProcessor(ctx, lensThumbnailWork, func(ctx context.Context) ([]byte, error) {
			samples, err := scan.samples(ctx)
			if err != nil {
				return nil, err
			}
			picture := scan.volume.asPicture(samples)
			picture.facts.Channels = []lensChannel{scan.volume.channel}
			return picture.thumbnailPNG(ctx, scan.across, side)
		})
	})
}

// openScan finds out what the small picture of a volume shows. The error says that it cannot have one.
func (deps ServerDeps) openScan(record resourceRecord, path string) (*lensScan, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	scan := &lensScan{file: file, most: lensThumbnailBytes}
	if deps.lens != nil { // Files can be listed without it.
		scan.most = deps.lens.packedReach
	}
	if err := scan.choose(deps, record, path); err != nil {
		_ = file.Close()
		return nil, err
	}
	return scan, nil
}

// choose reads the header of the file and says which slice is shown.
func (scan *lensScan) choose(deps ServerDeps, record resourceRecord, path string) error {
	info, err := scan.file.Stat()
	if err != nil {
		return err
	}
	scan.version = lensVersion(record.SHA256, info, false)
	if scan.isPacked, err = lensIsCompressed(scan.file); err != nil {
		return err
	}
	if !scan.isPacked {
		scan.most = info.Size()
	}
	samples, err := scan.samples(context.Background())
	if err != nil {
		return err
	}
	format := scanFormat(record)
	volume, refusal := readLensVolume(format, io.NewSectionReader(samples, 0, math.MaxInt64))
	if volume.end == 0 {
		return refusal // Nothing says where the samples are.
	}
	if format == lensFormatFreeSurfer && isMghOfLabels(record.OriginalName, volume.number) {
		volume.facts.Semantics = lensLabels
	}
	scan.volume = volume
	picture := volume.asPicture(nil)
	// The viewer shows a packed file from its unpacked copy, and any other one only if it is whole.
	isShown := volume.end <= info.Size()
	if scan.isPacked {
		isShown = niftiDecompressCacheEnabled()
	}
	scan.isInLens = refusal == nil && isShown && deps.opensInLens(record, path, picture)
	if format == lensFormatFreeSurfer && !scan.isInLens {
		return lensUnsupported(lensReasonFormat) // The previous viewer does not read it.
	}
	scan.across = 2
	if scan.isInLens {
		scan.across = picture.firstAxis()
	}
	err = scan.reach()
	if err != nil && scan.across != 2 {
		scan.across = 2 // The slices as they are stored may be smaller, and lie further in front in a packed file.
		err = scan.reach()
	}
	return err
}

// reach finds out whether the slice in the middle can be read.
func (scan *lensScan) reach() error {
	if scan.volume.middleEnd(scan.across) > scan.most {
		return errors.New("the slice in the middle lies behind what is read of the file")
	}
	_, _, err := scan.volume.asPicture(nil).thumbnailLevel(scan.across)
	return err
}

// samples reads the file, or what is packed in it. Nothing is unpacked to the disk for a small picture.
func (scan *lensScan) samples(ctx context.Context) (io.ReaderAt, error) {
	if !scan.isPacked {
		return scan.file, nil
	}
	unpacked, err := gzip.NewReader(io.NewSectionReader(scan.file, 0, math.MaxInt64))
	if err != nil {
		return nil, lensContentError(err, lensReasonDamaged)
	}
	return &lensForward{ctx: ctx, stream: unpacked, most: scan.most}, nil
}

// opensInLens reports whether the new viewer shows a volume.
func (deps ServerDeps) opensInLens(record resourceRecord, path string, picture *lensPicture) bool {
	return deps.lensSupport(record, path).Supported && picture.check() == nil
}

// middleEnd is where the slice in the middle across an axis ends in the file.
func (volume lensVolume) middleEnd(across int) int64 {
	if across != 2 {
		return volume.start + volume.volumeBytes // It has a part of every plane.
	}
	planes := volume.shape[2]
	return volume.start + (planes/2+1)*(volume.volumeBytes/planes)
}

// drawThumbnail draws once for all who ask, and keeps the PNG. A list has many small pictures, and only a few of
// them are drawn at a time, so that nobody who is looking at a volume has to wait for them.
func (engine *lensEngine) drawThumbnail(
	ctx context.Context, version, name string, draw func(context.Context) ([]byte, error),
) ([]byte, error) {
	key := lensPartKey{version: version, path: "thumbnail/" + name}
	return engine.kept(ctx, key, 0, func(ctx context.Context) ([]byte, error) {
		if err := engine.thumbnails.Acquire(ctx, 1); err != nil {
			return nil, err
		}
		defer engine.thumbnails.Release(1)
		return draw(ctx)
	})
}

func (picture *lensPicture) thumbnailPNG(ctx context.Context, across int, side lensConvention) ([]byte, error) {
	shown, err := picture.thumbnail(ctx, across, side)
	if err != nil {
		return nil, err
	}
	var encoded bytes.Buffer
	if err := png.Encode(&encoded, shown); err != nil {
		return nil, err
	}
	body := bytes.Clone(encoded.Bytes()) // The buffer may have twice as much room, which would count as well.
	return body, validateThumbnailPNG("image/png", body)
}
