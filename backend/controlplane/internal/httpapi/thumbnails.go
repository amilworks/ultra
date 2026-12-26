package httpapi

import (
	"bytes"
	"errors"
	"fmt"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	"image/png"
	"io"
	"log/slog"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/cifti"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/nifti"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/rasterhead"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/go-chi/chi/v5"
	_ "golang.org/x/image/bmp"
	xdraw "golang.org/x/image/draw"
	_ "golang.org/x/image/webp"
)

const (
	thumbnailMaxDimension    = 512
	thumbnailMaxEncodedBytes = int64(8 << 20)

	niftiThumbnailMaxPlaneBytes   = int64(24 << 20)
	niftiThumbnailMaxAxis         = 16_384
	niftiThumbnailMaxGzipWork     = int64(256 << 20)
	defaultThumbnailInFlightBytes = int64(256 << 20)
)

var errThumbnailAdmission = errors.New("thumbnail in-flight byte budget is exhausted")

var thumbnailInFlightBudget = byteAdmissionBudgetFromEnv("ULTRA_CONTROL_THUMBNAIL_INFLIGHT_BYTES", defaultThumbnailInFlightBytes)

// committedThumbnailDerivative performs the source-bound manifest admission needed
// to advertise or serve a thumbnail without doing a sidecar metadata read.
func committedThumbnailDerivative(
	root string,
	record resourceRecord,
	sourcePath string,
) (string, bool) {
	manifest, artifactPath, admitted := readDerivativeManifest(root, record, sourcePath)
	if !admitted || !manifest.Capabilities.Thumbnail {
		return "", false
	}
	if prefersBioioReader(record.OriginalName) && manifest.Producer.Reader != "bioio" {
		return "", false
	}
	return artifactPath, true
}

// goNativeThumbnailable reports whether the native Go image decoder can render a
// thumbnail for this resource (the common web formats). Scientific containers —
// BigTIFF, OME-TIFF, CZI, ND2, LSM, … — are NOT in Go's stdlib decoders, so they
// route to the libbioimage thumbnail instead (this is what fixed the broken
// thumbnails for those formats while they still rendered in the viewer).
func goNativeThumbnailable(record resourceRecord) bool {
	switch strings.ToLower(strings.TrimSpace(record.ContentType)) {
	case "image/png", "image/jpeg", "image/jpg", "image/gif", "image/webp", "image/bmp":
		return true
	}
	switch strings.ToLower(filepath.Ext(record.OriginalName)) {
	case ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp":
		return true
	}
	return false
}

func writeThumbnailPNG(w http.ResponseWriter, body []byte) error {
	if err := validateThumbnailPNG(body); err != nil {
		return err
	}
	w.Header().Set("Content-Type", "image/png")
	w.Header().Set("Cache-Control", "private, max-age=3600")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(body)
	return nil
}

func renderBoundedRasterThumbnailPNG(path string, budget *byteAdmissionBudget) ([]byte, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = file.Close() }()
	config, format, err := rasterhead.Read(file)
	if err != nil {
		return nil, err
	}
	reservation := int64(config.Width) * int64(config.Height) * decodedBytesPerPixel
	if !budget.tryAcquire(reservation) {
		return nil, errThumbnailAdmission
	}
	defer budget.release(reservation)
	if _, err := file.Seek(0, io.SeekStart); err != nil {
		return nil, err
	}
	source, decodedFormat, err := image.Decode(io.LimitReader(file, rasterhead.MaxFileBytes+1))
	if err != nil {
		return nil, fmt.Errorf("raster thumbnail pixels could not be decoded: %w", err)
	}
	if decodedFormat != format {
		return nil, errors.New("raster thumbnail format changed between header and pixel decode")
	}
	bounds := source.Bounds()
	width, height := bounds.Dx(), bounds.Dy()
	if width <= 0 || height <= 0 || width > config.Width || height > config.Height {
		return nil, errors.New("decoded raster thumbnail dimensions are invalid")
	}
	targetWidth, targetHeight := boundedThumbnailDimensions(width, height)
	target := image.NewRGBA(image.Rect(0, 0, targetWidth, targetHeight))
	xdraw.ApproxBiLinear.Scale(target, target.Bounds(), source, bounds, xdraw.Src, nil)
	var encoded bytes.Buffer
	if err := png.Encode(&encoded, uprightPhoto(target, path)); err != nil {
		return nil, err
	}
	body := encoded.Bytes()
	if err := validateThumbnailPNG(body); err != nil {
		return nil, err
	}
	return body, nil
}

func boundedThumbnailDimensions(width, height int) (int, int) {
	if width <= 0 || height <= 0 {
		return 0, 0
	}
	if width <= thumbnailMaxDimension && height <= thumbnailMaxDimension {
		return width, height
	}
	if width >= height {
		return thumbnailMaxDimension, max(1, int(int64(height)*thumbnailMaxDimension/int64(width)))
	}
	return max(1, int(int64(width)*thumbnailMaxDimension/int64(height))), thumbnailMaxDimension
}

// niftiThumbnailPlan is what the thumbnail of a NIfTI file costs. It shows the plane in the middle, and in a packed file
// all that comes before it has to be unpacked.
type niftiThumbnailPlan struct {
	planeBytes        int64
	decompressionWork int64
	reservation       int64
}

func niftiThumbnailPreflight(path string) (niftiThumbnailPlan, error) {
	geometry, err := nifti.ReadGeometry(path)
	if err != nil {
		return niftiThumbnailPlan{}, err
	}
	return planNiftiThumbnail(path, geometry)
}

func planNiftiThumbnail(path string, geometry nifti.Geometry) (niftiThumbnailPlan, error) {
	pixels := int64(geometry.Width) * int64(geometry.Height)
	plan := niftiThumbnailPlan{planeBytes: pixels * int64(geometry.BytesPerVoxel)}
	if max(geometry.Width, geometry.Height) > niftiThumbnailMaxAxis || plan.planeBytes > niftiThumbnailMaxPlaneBytes {
		return niftiThumbnailPlan{}, errors.New("NIfTI thumbnail plane exceeds the limit")
	}
	planeEnd := geometry.VoxelOffset + int64(geometry.Depth/2+1)*plan.planeBytes
	if nifti.IsGzip(path) {
		if planeEnd > niftiThumbnailMaxGzipWork {
			return niftiThumbnailPlan{}, errors.New("NIfTI thumbnail gzip work exceeds the limit")
		}
		plan.decompressionWork = planeEnd
	} else if info, err := os.Stat(path); err != nil {
		return niftiThumbnailPlan{}, err
	} else if planeEnd > info.Size() {
		return niftiThumbnailPlan{}, errors.New("NIfTI thumbnail plane is truncated")
	}
	plan.reservation = pixels*decodedBytesPerPixel + plan.planeBytes + plan.decompressionWork
	return plan, nil
}

func renderNiftiThumbnailPNG(path string, request *http.Request, budget *byteAdmissionBudget) ([]byte, error) {
	volume, err := nifti.OpenVolume(path, 0, 0)
	if err != nil {
		return nil, err
	}
	defer func() { _ = volume.Close() }()
	plan, err := planNiftiThumbnail(path, volume.Geometry)
	if err != nil {
		return nil, err
	}
	if !budget.tryAcquire(plan.reservation) {
		return nil, errThumbnailAdmission
	}
	defer budget.release(plan.reservation)
	plane, err := volume.Plane("z", volume.Depth/2)
	if err != nil {
		return nil, err
	}
	codes := plane.Range()
	transform := uploadPreviewTransformFromRequest(request)
	if !transform.WindowActive && !transform.FullRange && volume.Physical(codes).LooksLikeCT() {
		transform.WindowMin, transform.WindowMax = 0, 80 // the brain window, as in the viewer
		transform.WindowActive, transform.WindowIsPhysical = true, true
	}
	window, err := niftiWindow(volume.Geometry, transform, func() (nifti.Range, error) { return codes, nil })
	if err != nil {
		return nil, err
	}
	picture := plane.Draw(window, transform.Gamma, transform.Negative)
	targetWidth, targetHeight := boundedThumbnailDimensions(plane.Width, plane.Height)
	if targetWidth != plane.Width || targetHeight != plane.Height {
		target := image.NewGray(image.Rect(0, 0, targetWidth, targetHeight))
		xdraw.ApproxBiLinear.Scale(target, target.Bounds(), picture, picture.Bounds(), xdraw.Src, nil)
		picture = target
	}
	var encoded bytes.Buffer
	if err := png.Encode(&encoded, picture); err != nil {
		return nil, err
	}
	body := encoded.Bytes()
	if err := validateThumbnailPNG(body); err != nil {
		return nil, err
	}
	return body, nil
}

func validateThumbnailPNG(body []byte) error {
	if len(body) == 0 || int64(len(body)) > thumbnailMaxEncodedBytes {
		return errors.New("thumbnail exceeds the 8 MiB encoded limit")
	}
	config, err := png.DecodeConfig(bytes.NewReader(body))
	if err != nil {
		return errors.New("thumbnail service returned malformed PNG data")
	}
	if config.Width <= 0 || config.Height <= 0 || config.Width > thumbnailMaxDimension || config.Height > thumbnailMaxDimension {
		return errors.New("thumbnail service returned out-of-bounds PNG dimensions")
	}
	if _, err := png.Decode(bytes.NewReader(body)); err != nil {
		return errors.New("thumbnail service returned malformed PNG data")
	}
	return nil
}

func writeResourceThumbnailError(w http.ResponseWriter, resourceID, renderer string, status int, err error) {
	slog.Error("resource thumbnail render failed", "resource_id", resourceID, "renderer", renderer, "status", status, "error", err)
	if errors.Is(err, errThumbnailAdmission) {
		w.Header().Set("Retry-After", "1")
	}
	message := "thumbnail is unavailable for this resource"
	if status == http.StatusServiceUnavailable {
		message = "thumbnail rendering is temporarily unavailable"
	}
	writeError(w, status, errors.New(message))
}

func writeRenderedThumbnailPNG(w http.ResponseWriter, resourceID, renderer string, body []byte) bool {
	if err := writeThumbnailPNG(w, body); err != nil {
		writeResourceThumbnailError(w, resourceID, renderer, http.StatusServiceUnavailable, err)
		return false
	}
	return true
}

// proxyThumbnail answers with a small picture that a service draws.
func (deps ServerDeps) proxyThumbnail(w http.ResponseWriter, r *http.Request, service imageServiceClient, resourceID, renderer, endpoint, path string) {
	query := url.Values{"path": {path}, "max_size": {strconv.Itoa(thumbnailMaxDimension)}}
	if err := service.proxy(w, r, deps.imageCache, endpoint, query, thumbnailLimits); err != nil {
		status := http.StatusServiceUnavailable
		if imageServiceUndecodable(err) {
			status = http.StatusUnsupportedMediaType
		}
		writeResourceThumbnailError(w, resourceID, renderer, status, err)
	}
}

// handleServeResourceThumbnail authenticates and resolves the resource before
// dispatch. Every successful response is a bounded PNG; no failure path serves
// or falls back to the original upload bytes.
func (deps ServerDeps) handleServeResourceThumbnail(w http.ResponseWriter, r *http.Request) {
	resourceID := chi.URLParam(r, "file_id")
	root, err := deps.resolvedUploadRoot()
	if err != nil {
		writeResourceThumbnailError(w, resourceID, "resource_resolution", http.StatusServiceUnavailable, err)
		return
	}
	record, path, err := deps.findUploadResourceForRequest(r.Context(), root, principalFromRequest(r), resourceID)
	if err != nil {
		if errors.Is(err, store.ErrNotFound) {
			writeError(w, http.StatusNotFound, errors.New("resource not found"))
			return
		}
		writeResourceThumbnailError(w, resourceID, "resource_resolution", http.StatusServiceUnavailable, err)
		return
	}
	source, err := deps.imageSource(record, path, opThumbnail)
	if err != nil {
		status := http.StatusServiceUnavailable
		if errors.Is(err, errNoImageReader) {
			status = http.StatusUnsupportedMediaType
		}
		writeResourceThumbnailError(w, record.FileID, "none", status, err)
		return
	}
	switch source.format {
	case formatCifti:
		body, err := cifti.RenderThumbnail(path)
		if err != nil {
			writeResourceThumbnailError(w, record.FileID, "cifti", http.StatusUnsupportedMediaType, err)
			return
		}
		writeRenderedThumbnailPNG(w, record.FileID, "cifti", body)
	case formatNifti:
		body, err := renderNiftiThumbnailPNG(path, r, thumbnailInFlightBudget)
		if err != nil {
			status := http.StatusUnsupportedMediaType
			if errors.Is(err, errThumbnailAdmission) {
				status = http.StatusServiceUnavailable
			}
			writeResourceThumbnailError(w, record.FileID, "nifti", status, err)
			return
		}
		writeRenderedThumbnailPNG(w, record.FileID, "nifti", body)
	case formatPhoto:
		body, err := renderBoundedRasterThumbnailPNG(path, thumbnailInFlightBudget)
		if err == nil {
			writeRenderedThumbnailPNG(w, record.FileID, "native_raster", body)
			return
		}
		if source.standIn == readerImage {
			if derivative, committed := committedThumbnailDerivative(root, record, path); committed {
				deps.proxyThumbnail(w, r, deps.imageService(), record.FileID, "derived_raster", "/thumbnail", derivative)
				return
			}
		}
		status := http.StatusUnsupportedMediaType
		if errors.Is(err, errThumbnailAdmission) {
			status = http.StatusServiceUnavailable
		}
		writeResourceThumbnailError(w, record.FileID, "native_raster", status, err)
	case formatOMEZarr:
		// OME-Zarr thumbnails come from the ngff-service (smallest multiscale level).
		deps.proxyThumbnail(w, r, deps.ngffService(), record.FileID, "ngff", "/thumbnail", path)
	case formatVideo:
		deps.proxyThumbnail(w, r, deps.imageService(), record.FileID, "video_poster", "/video-poster", path)
	default:
		servePath, committed := committedThumbnailDerivative(root, record, path)
		if !committed {
			writeResourceThumbnailError(w, record.FileID, "derived_scientific", http.StatusUnsupportedMediaType, errors.New("scientific thumbnail derivative is not ready"))
			return
		}
		deps.proxyThumbnail(w, r, deps.imageService(), record.FileID, "derived_scientific", "/thumbnail", servePath)
	}
}
