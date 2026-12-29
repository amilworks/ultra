package httpapi

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"image/png"
	"io"
	"math"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/raster"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/go-chi/chi/v5"
	"github.com/klauspost/compress/gzip"
)

// The way from an upload to its small picture in the list of files.

// lensFramesHeader has the number of frames of a file, see lensFrames. Whoever has the small picture learns
// from it whether there are others.
const lensFramesHeader = "X-Ultra-Frames"

var errLensFrame = errors.New("the file has no such frame")

// lensThumbnailVersion has to grow whenever the same file gets another small picture. Browsers keep one for an
// hour, and it is part of the address.
const lensThumbnailVersion = 2

// lensThumbnailWork is the memory that it takes to draw one: a few MiB of samples at a time, a slice of up to
// 1,024 by 1,024 values for each of three channels, and the picture.
const lensThumbnailWork = 32 << 20

// resourceThumbnail is what a list says of a small picture.
type resourceThumbnail struct {
	isThere     bool
	interaction string // "static", "frames", "z_scrub" or "video_hover"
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
	static := resourceThumbnail{isThere: true, interaction: "static"}
	drawn := static
	drawn.query = fmt.Sprintf("?v=%d", lensThumbnailVersion)
	if resourceIsCifti(record, path) {
		if _, err := ciftiThumbnailPreflight(path); err != nil {
			return resourceThumbnail{}
		}
		return static
	}
	if scanFormat(record) != "" {
		scan, err := deps.openScan(record, path)
		if err != nil {
			return resourceThumbnail{}
		}
		defer scan.file.Close()
		if scan.isInLens && (scan.volume.facts.Space.isPatient() || scan.across != 2) {
			// The page puts the side there that somebody has chosen. Without a patient the side changes nothing,
			// but the previous viewer shows another slice, and that needs another address.
			drawn.query += "&side=" + string(lensNeurological)
			if !opensInPrevious(path) {
				drawn.query += "&viewer=lens" // It opens there, whichever viewer somebody prefers.
			}
		}
		return drawn
	}
	if goNativeThumbnailable(record) {
		if photo, err := deps.openPhoto(root, record, path); err == nil {
			_ = photo.file.Close()
			return drawn
		}
		switch {
		case boundedRasterThumbnailPreflight(path) == nil, deps.servedCopy(root, record, path) != "":
			return static
		case deps.opensForPhoto(root, record, path):
			return drawn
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
	if !isScientificThumbnailCandidate(record) {
		return resourceThumbnail{}
	}
	if deps.servedCopy(root, record, path) != "" {
		return resourceThumbnail{isThere: true, interaction: "z_scrub"}
	}
	format := lensFormatOf(record, path)
	if format != "" && deps.LensEngineEnabled && deps.opensLensFormat(format) ||
		(format == "" || isLensMicroscope(format)) && deps.opensCopy(root, record, path) {
		// That goes by the name. If the file cannot be drawn after all, the page shows an icon.
		drawn.interaction = "frames"
		return drawn
	}
	return resourceThumbnail{}
}

// servedCopy is the copy of a file from which the image service draws its small picture, or nothing if it does
// not. To find a copy, both files may have to be read, so the settings come first, here and in opensCopy.
func (deps ServerDeps) servedCopy(root string, record resourceRecord, path string) string {
	if !deps.imageServiceConfigured() {
		return ""
	}
	copied, _ := committedThumbnailDerivative(root, record, path)
	return copied
}

// opensCopy reports whether there is a copy of a file that the new viewer opens.
func (deps ServerDeps) opensCopy(root string, record resourceRecord, path string) bool {
	if !deps.showsLensCopies() {
		return false
	}
	hasCopy, err := lensHasCopy(root, record, path)
	return err == nil && hasCopy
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
		body, err := deps.photoThumbnail(r.Context(), root, record, path)
		if err == nil || errors.Is(err, errLensBusy) || r.Context().Err() != nil {
			writeDrawnThumbnail(w, r, record.FileID, "photo", body, err)
			return
		}
		body, err = renderBoundedRasterThumbnailPNG(path, thumbnailInFlightBudget)
		if err == nil {
			writeRenderedThumbnailPNG(w, record.FileID, "native_raster", body)
			return
		}
		if copied := deps.servedCopy(root, record, path); copied != "" {
			deps.proxyBoundedThumbnailPNG(w, r, record.FileID, "derived_raster", "/thumbnail", url.Values{"path": {copied}, "max_size": {"512"}})
			return
		}
		if deps.opensForPhoto(root, record, path) {
			body, _, err := deps.fileThumbnail(r.Context(), record, path, lensFirstFrame)
			writeDrawnThumbnail(w, r, record.FileID, "file", body, err)
			return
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
	copied := deps.servedCopy(root, record, path)
	switch {
	case copied != "":
		deps.proxyBoundedThumbnailPNG(w, r, record.FileID, "derived_scientific", "/thumbnail", url.Values{"path": {copied}, "max_size": {"512"}})
	case deps.drawsFile(record, path):
		deps.serveFrame(w, r, record, path)
	case !deps.imageServiceConfigured():
		writeResourceThumbnailError(w, record.FileID, "derived_scientific", http.StatusServiceUnavailable, errors.New("scientific thumbnail service is not configured"))
	default:
		writeResourceThumbnailError(w, record.FileID, "derived_scientific", http.StatusUnsupportedMediaType, errors.New("scientific thumbnail derivative is not ready"))
	}
}

// drawsFile reports whether the new viewer opens files like this one. What is in it turns out when it is drawn.
func (deps ServerDeps) drawsFile(record resourceRecord, path string) bool {
	source, err := deps.lensSourceOf(record, path)
	if err != nil {
		return false
	}
	source.close()
	return true
}

// serveFrame answers with the small picture of a file, or with the frame of it that ?frame= asks for.
func (deps ServerDeps) serveFrame(w http.ResponseWriter, r *http.Request, record resourceRecord, path string) {
	frame := int64(lensFirstFrame)
	if text := r.URL.Query().Get("frame"); text != "" {
		var err error
		if frame, err = strconv.ParseInt(text, 10, 64); err != nil || frame < 0 {
			writeError(w, http.StatusBadRequest, errors.New("frame must be a whole number from 0 on"))
			return
		}
	}
	body, count, err := deps.fileThumbnail(r.Context(), record, path, frame)
	if errors.Is(err, errLensFrame) {
		writeError(w, http.StatusUnprocessableEntity, err)
		return
	}
	if err == nil {
		w.Header().Set(lensFramesHeader, strconv.FormatInt(count, 10))
	}
	writeDrawnThumbnail(w, r, record.FileID, "file", body, err)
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
			return scan.firstChannel(samples).thumbnailPNG(ctx, scan.across, side)
		})
	})
}

// firstChannel is all that is shown of a volume.
func (scan *lensScan) firstChannel(samples io.ReaderAt) *lensPicture {
	picture := scan.volume.asPicture(samples)
	picture.grids[0].shape[1] = 1
	picture.facts.Channels = []lensChannel{scan.volume.channel}
	return picture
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
	_, _, err := scan.firstChannel(nil).thumbnailLevel(scan.across)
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

// opensInPrevious reports whether the previous viewer shows a volume. It does not know FreeSurfer, nor every type
// of number that a NIfTI file can have.
func opensInPrevious(path string) bool {
	geometry, err := readNiftiHeaderGeometry(path)
	return err == nil && guardNiftiVolumeBytes(geometry.volumeBytes()) == nil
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

// lensPhoto is an open PNG or JPEG of which the header has been read.
type lensPhoto struct {
	file    *os.File
	version string
	content *raster.Picture
}

// openPhoto finds out whether the control plane draws a PNG or JPEG itself. The error says that it does not.
// A very large one is left to the image service, which has a pyramid of it.
func (deps ServerDeps) openPhoto(root string, record resourceRecord, path string) (*lensPhoto, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	photo := &lensPhoto{file: file}
	if err := photo.readHeader(record); err != nil {
		_ = file.Close()
		return nil, err
	}
	if isLensPoster(photo.content) && deps.servedCopy(root, record, path) != "" {
		_ = file.Close()
		return nil, errors.New("the image service draws it")
	}
	return photo, nil
}

func (photo *lensPhoto) readHeader(record resourceRecord) error {
	info, err := photo.file.Stat()
	if err != nil {
		return err
	}
	photo.version = lensVersion(record.SHA256, info, false)
	photo.content, err = readLensRasterHeader(photo.file, info.Size())
	return err
}

// photoThumbnail draws a PNG or JPEG. It decodes the photo for this alone and keeps nothing of it: fifty
// photos in a list would push out everything that is kept for the people who look at pictures.
func (deps ServerDeps) photoThumbnail(
	ctx context.Context, root string, record resourceRecord, path string,
) ([]byte, error) {
	photo, err := deps.openPhoto(root, record, path)
	if err != nil {
		return nil, err
	}
	defer photo.file.Close()
	keep := func(draw func(context.Context) ([]byte, error)) ([]byte, error) {
		return deps.lens.drawThumbnail(ctx, photo.version, "photo", func(ctx context.Context) ([]byte, error) {
			share := min(photo.content.Work(), lensThumbnailRasterBytes)
			if share > lensSmallRasterBytes { // Those that need less do not stand in front of a photo.
				if err := deps.lens.thumbnailRasterWork.Acquire(ctx, share); err != nil {
					return nil, err
				}
				defer deps.lens.thumbnailRasterWork.Release(share)
			}
			return draw(ctx)
		})
	}
	draw := func(ctx context.Context, all []byte) ([]byte, error) {
		picture := lensRasterPicture(photo.content)
		picture.setSamples(all)
		return picture.thumbnailPNG(ctx, 2, lensAsStored)
	}
	return deps.lens.withRaster(photo.version, photo.content, lensThumbnailWork, keep, draw)
}

// opensForPhoto reports whether the new viewer opens something else in place of a photo that is not drawn
// itself: a TIFF with the name of one, or its copy.
func (deps ServerDeps) opensForPhoto(root string, record resourceRecord, path string) bool {
	support := deps.lensSupport(record, path)
	return support.Format == lensFormatTIFF || support.Supported && deps.opensCopy(root, record, path)
}

// lensFirstFrame stands for the small picture itself: the slice that is there before somebody asks for another.
const lensFirstFrame = -1

// fileThumbnail draws the first picture of a file that the new viewer opens, or a frame of it, and says how many
// frames there are.
func (deps ServerDeps) fileThumbnail(
	ctx context.Context, record resourceRecord, path string, frame int64,
) (body []byte, count int64, err error) {
	source, err := deps.lensSourceOf(record, path)
	if err != nil {
		return nil, 0, err
	}
	defer source.close()
	if source.format == lensFormatPNG || source.format == lensFormatJPEG {
		var refusal lensRefusal
		if body, err := deps.photoThumbnail(ctx, source.uploadRoot, record, path); !errors.As(err, &refusal) {
			return body, 1, err
		}
	}
	version, err := source.shownVersion()
	if err != nil {
		return nil, 0, err
	}
	draw := func(name string, isForList bool, draw func(context.Context, *lensPicture) ([]byte, error)) ([]byte, error) {
		return deps.lens.drawThumbnail(ctx, version, name, func(ctx context.Context) ([]byte, error) {
			source.isForList = isForList
			// The pages of a long series take a while to go through, so that has to wait for its turn as well.
			file, err := deps.lens.openFile(ctx, source)
			if err != nil {
				return nil, err
			}
			defer file.close()
			picture, err := file.picture(ctx, 0)
			if err != nil {
				return nil, err
			}
			return deps.lens.withProcessor(ctx, lensThumbnailWork, func(ctx context.Context) ([]byte, error) {
				return draw(ctx, picture)
			})
		})
	}
	first, err := draw("first", true, func(ctx context.Context, picture *lensPicture) ([]byte, error) {
		shown, frames, err := picture.thumbnail(ctx, picture.firstAxis(), lensAsStored)
		if err != nil {
			return nil, err
		}
		body, err := encodeThumbnail(shown)
		if err != nil {
			return nil, err
		}
		return frames.keepBehind(body)
	})
	if err != nil {
		return nil, 0, err
	}
	body, frames, err := lensFramesBehind(first)
	if err != nil || frame == lensFirstFrame {
		return body, frames.Count, err
	}
	if frame >= frames.Count {
		return nil, 0, errLensFrame
	}
	// Whoever moves through the frames looks at the file, and wants the next one soon.
	body, err = draw(fmt.Sprintf("frame/%d", frame), false, func(ctx context.Context, picture *lensPicture) ([]byte, error) {
		shown, err := picture.frame(ctx, frame, frames)
		if err != nil {
			return nil, err
		}
		return encodeThumbnail(shown)
	})
	return body, frames.Count, err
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
	shown, _, err := picture.thumbnail(ctx, across, side)
	if err != nil {
		return nil, err
	}
	return encodeThumbnail(shown)
}

func encodeThumbnail(shown image.Image) ([]byte, error) {
	var encoded bytes.Buffer
	if err := png.Encode(&encoded, shown); err != nil {
		return nil, err
	}
	body := bytes.Clone(encoded.Bytes()) // The buffer may have twice as much room, which would count as well.
	return body, validateThumbnailPNG("image/png", body)
}
