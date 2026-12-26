package httpapi

import (
	"errors"
	"fmt"
	"image"
	"image/color"
	_ "image/gif"
	_ "image/jpeg"
	"image/png"
	"io"
	"math"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/cifti"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/rasterhead"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/tiffmeta"
)

func (deps ServerDeps) handleServeUpload(w http.ResponseWriter, r *http.Request) {
	authorization, ok := deps.authorizeUploadServingRequest(w, r)
	if !ok {
		return
	}
	source, ok := deps.resolveImageSource(w, r, authorization, opPreview)
	if !ok {
		return
	}
	record, path := source.record, source.path
	// A browser shows neither a TIFF file nor the folder of an OME-Zarr store. The service that reads it draws a plane.
	if source.reader != readerGo {
		q := url.Values{}
		for _, key := range []string{"t", "z", "channels"} {
			if v := strings.TrimSpace(r.URL.Query().Get(key)); v != "" {
				q.Set(key, v)
			}
		}
		if source.reader == readerImage {
			deps.serveImageServicePicture(w, r, path, q)
			return
		}
		deps.ngffService().proxyPicture(w, r, deps.imageCache, "/slice", q, "", path)
		return
	}
	if source.format == formatNifti {
		if err := deps.serveNiftiSliceAsPNG(w, r, path, niftiDecompressedSidecarIdentity{
			root: authorization.root, resourceID: record.FileID, sourceSHA256: record.SHA256,
		}); err != nil {
			writeImageError(w, r, err)
		}
		return
	}
	serveUploadFile(w, r, record, path)
}

// writeNativeUploadViewer describes a photo, which the browser shows itself. When Go cannot read the file, it writes
// nothing and returns false.
func (deps ServerDeps) writeNativeUploadViewer(w http.ResponseWriter, record resourceRecord, path string) bool {
	imageInfo, err := uploadImageDescriptorForPath(path, record.ContentType)
	if err != nil {
		return false
	}
	fileIDSegment := url.PathEscape(record.FileID)
	channelCount := imageInfo.ChannelCount
	serviceURLs := map[string]any{
		"preview":   "/v2/uploads/" + fileIDSegment + "/preview",
		"display":   "/v2/uploads/" + fileIDSegment + "/display",
		"slice":     "/v2/uploads/" + fileIDSegment + "/slice",
		"histogram": "/v2/uploads/" + fileIDSegment + "/histogram",
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"kind":          "image",
		"file_id":       record.FileID,
		"original_name": record.OriginalName,
		"modality":      "image",
		"backend_mode":  "direct",
		"dims_order":    imageInfo.DimsOrder,
		"axis_sizes": map[string]int{
			"T": 1,
			"C": channelCount,
			"Z": 1,
			"Y": imageInfo.Height,
			"X": imageInfo.Width,
		},
		"selected_indices": map[string]int{"T": 0, "C": 0, "Z": 0},
		"is_volume":        false,
		"is_timeseries":    false,
		"is_multichannel":  channelCount > 1,
		"service_urls":     serviceURLs,
		"metadata": map[string]any{
			"reader":       "go-image",
			"dims_order":   imageInfo.DimsOrder,
			"array_shape":  imageInfo.ArrayShape,
			"array_dtype":  imageInfo.ArrayDType,
			"scene_count":  1,
			"warnings":     []string{},
			"content_type": record.ContentType,
			"size_bytes":   record.SizeBytes,
			"sha256":       record.SHA256,
		},
		"viewer": map[string]any{
			"status":             "ready",
			"warmup_mode":        "lazy",
			"backend_mode":       "direct",
			"default_surface":    "2d",
			"available_surfaces": []string{"2d", "metadata"},
			"service_urls":       serviceURLs,
			"asset_preparation": map[string]any{
				"status":                "ready",
				"native_supported":      true,
				"tile_pyramid":          "none",
				"volume_representation": "none",
			},
		},
	})
	return true
}

// resourceThumbnailCapability reports whether handleServeResourceThumbnail can draw the file now, and what the thumbnail
// does under the pointer.
func (deps ServerDeps) resourceThumbnailCapability(root string, record resourceRecord, path string, stagedLocally bool) (bool, string) {
	if !stagedLocally || strings.TrimSpace(path) == "" {
		return false, ""
	}
	source, err := deps.imageSource(record, path, opThumbnail)
	if err != nil {
		return false, ""
	}
	derived := func() bool {
		_, committed := committedThumbnailDerivative(root, record, path)
		return committed
	}
	ready, interaction := true, "static"
	switch source.format {
	case formatCifti:
		ready = cifti.CheckThumbnail(path) == nil
	case formatNifti:
		_, err := niftiThumbnailPreflight(path)
		ready = err == nil
	case formatPhoto:
		ready = rasterhead.Check(path) == nil || source.standIn == readerImage && derived()
	case formatOMEZarr:
		interaction = "z_scrub"
	case formatVideo:
		interaction = "video_hover"
	default:
		ready, interaction = derived(), "z_scrub"
	}
	if !ready {
		return false, ""
	}
	return true, interaction
}

type uploadImageDescriptor struct {
	Width        int
	Height       int
	Depth        int
	TimeCount    int
	ChannelCount int
	DimsOrder    string
	ArrayShape   []int
	ArrayDType   string
	OME          *tiffmeta.OME
}

// uploadImageDescriptorForPath says what the header of an image tells. The OME text of a TIFF file comes first: it
// counts the planes, and it also describes samples that Go does not read. It is an error if the size is not known.
func uploadImageDescriptorForPath(path string, contentType string) (uploadImageDescriptor, error) {
	if meta, err := tiffmeta.ReadOME(path); err == nil {
		dimsOrder := meta.DimsOrder()
		return uploadImageDescriptor{
			Width:        meta.SizeX,
			Height:       meta.SizeY,
			Depth:        meta.SizeZ,
			TimeCount:    meta.SizeT,
			ChannelCount: meta.SizeC,
			DimsOrder:    dimsOrder,
			ArrayShape:   meta.Shape(dimsOrder),
			ArrayDType:   meta.DType(),
			OME:          meta,
		}, nil
	}
	file, err := os.Open(path)
	if err != nil {
		return uploadImageDescriptor{}, err
	}
	defer func() {
		_ = file.Close()
	}()
	config, err := pictureConfig(file)
	if err != nil {
		return uploadImageDescriptor{}, err
	}
	if config.Width < 1 || config.Height < 1 {
		return uploadImageDescriptor{}, errors.New("the header of the image does not say its size")
	}
	channelCount, dtype := uploadImageProfileFromConfig(config, contentType)
	dimsOrder, shape := uploadArrayLayout(config.Height, config.Width, channelCount)
	return uploadImageDescriptor{
		Width:        config.Width,
		Height:       config.Height,
		Depth:        1,
		TimeCount:    1,
		ChannelCount: channelCount,
		DimsOrder:    dimsOrder,
		ArrayShape:   shape,
		ArrayDType:   dtype,
	}, nil
}

func uploadImageProfileFromConfig(config image.Config, contentType string) (int, string) {
	channelCount := uploadChannelCount(contentType)
	arrayDType := "uint8"
	if config.ColorModel == nil {
		return channelCount, arrayDType
	}
	sample := config.ColorModel.Convert(color.RGBA{R: 17, G: 31, B: 47, A: 255})
	switch sample.(type) {
	case color.Gray:
		return 1, "uint8"
	case color.Gray16:
		return 1, "uint16"
	case color.Alpha:
		return 1, "uint8"
	case color.Alpha16:
		return 1, "uint16"
	case color.RGBA64, color.NRGBA64:
		if channelCount < 3 {
			channelCount = 3
		}
		return channelCount, "uint16"
	case color.CMYK:
		return 4, "uint8"
	case color.YCbCr:
		return 3, "uint8"
	default:
		return channelCount, arrayDType
	}
}

func uploadArrayLayout(height int, width int, channelCount int) (string, []int) {
	if channelCount <= 1 {
		return "YX", []int{height, width}
	}
	return "YXC", []int{height, width, channelCount}
}

type uploadPreviewTransform struct {
	WindowMin    float64
	WindowMax    float64
	WindowActive bool
	// WindowIsPhysical marks the window as expressed in physical units (e.g.
	// Hounsfield from a "hounsfield:WC:WW" preset); it is converted back to stored
	// codes before comparison against raw voxel samples.
	WindowIsPhysical  bool
	Gamma             float64
	Negative          bool
	FullRange         bool
	Channels          []int
	ChannelsRequested bool
}

func serveUploadAsPNG(w http.ResponseWriter, path string, transform uploadPreviewTransform) error {
	img, release, err := decodeUploadImage(path)
	if err != nil {
		return err
	}
	defer release()
	sendPNG(w, browserPreviewImage(uprightPhoto(img, path), transform))
	return nil
}

// sendPNG answers with a picture. That only fails when the browser has gone away, which says nothing about the picture.
func sendPNG(w http.ResponseWriter, picture image.Image) {
	w.Header().Set("Content-Type", "image/png")
	w.Header().Set("Cache-Control", "private, max-age=3600")
	_ = png.Encode(w, picture)
}

func decodeUploadImage(path string) (image.Image, func(), error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer func() {
		_ = file.Close()
	}()
	return decodeOpenImage(file)
}

// decodeOpenImage decodes a photo, if its pixels fit beside those that are in use. The caller releases them when it is
// done. Only the image service draws TIFF files, also those with the name of a photo.
func decodeOpenImage(file *os.File) (image.Image, func(), error) {
	if tiffmeta.IsTIFF(file) {
		return nil, nil, errors.New("image could not be decoded: it is a TIFF file")
	}
	config, _, err := image.DecodeConfig(file)
	if err != nil {
		return nil, nil, fmt.Errorf("image could not be decoded: %w", err)
	}
	if config.Width < 1 || config.Height < 1 {
		return nil, nil, errors.New("image has no pixels")
	}
	if _, err := file.Seek(0, io.SeekStart); err != nil {
		return nil, nil, err
	}
	release, err := previewInFlightBudget.admit(decodedPictureBytes(config.Width, config.Height))
	if err != nil {
		return nil, nil, err
	}
	img, _, err := image.Decode(file)
	if err != nil {
		release()
		return nil, nil, fmt.Errorf("image could not be decoded: %w", err)
	}
	return img, release, nil
}

// pictureConfig reads the size and the color model of a photo or a TIFF file, without the pixels.
func pictureConfig(file *os.File) (image.Config, error) {
	if tiffmeta.IsTIFF(file) {
		return tiffmeta.DecodeConfig(file)
	}
	config, _, err := image.DecodeConfig(file)
	return config, err
}

func uploadPreviewTransformFromRequest(r *http.Request) uploadPreviewTransform {
	transform := uploadPreviewTransform{Gamma: 1}
	if r == nil {
		return transform
	}
	query := r.URL.Query()
	enhancement := strings.TrimSpace(query.Get("enhancement"))
	if strings.HasPrefix(enhancement, "hounsfield:") {
		parts := strings.Split(enhancement, ":")
		if len(parts) >= 3 {
			center, centerErr := strconv.ParseFloat(strings.TrimSpace(parts[1]), 64)
			width, widthErr := strconv.ParseFloat(strings.TrimSpace(parts[2]), 64)
			if centerErr == nil && widthErr == nil && width > 0 {
				transform.WindowMin = center - width/2
				transform.WindowMax = center + width/2
				transform.WindowActive = true
				transform.WindowIsPhysical = true
			}
		}
	} else if strings.EqualFold(enhancement, "f") || strings.EqualFold(enhancement, "full") {
		transform.FullRange = true
	}
	if minRaw := strings.TrimSpace(query.Get("window_min")); minRaw != "" {
		if maxRaw := strings.TrimSpace(query.Get("window_max")); maxRaw != "" {
			minValue, minErr := strconv.ParseFloat(minRaw, 64)
			maxValue, maxErr := strconv.ParseFloat(maxRaw, 64)
			if minErr == nil && maxErr == nil && maxValue > minValue {
				transform.WindowMin = minValue
				transform.WindowMax = maxValue
				transform.WindowActive = true
				// Explicit window_min/window_max are raw sample values, not HU.
				transform.WindowIsPhysical = false
			}
		}
	}
	if gammaRaw := strings.TrimSpace(query.Get("gamma")); gammaRaw != "" {
		if gamma, err := strconv.ParseFloat(gammaRaw, 64); err == nil && gamma > 0 {
			transform.Gamma = math.Max(0.05, math.Min(8, gamma))
		}
	}
	transform.Channels, transform.ChannelsRequested = parseUploadHistogramChannels(query.Get("channels"), []int{})
	transform.Negative = parseBoolQuery(query.Get("negative"))
	return transform
}

func browserPreviewImage(img image.Image, transform uploadPreviewTransform) image.Image {
	if img == nil {
		return img
	}
	if gray16, ok := img.(*image.Gray16); ok {
		return windowGray16Like(gray16, resolveGray16Window(gray16, transform), transform)
	}
	if img.ColorModel() == color.Gray16Model {
		return windowGray16Like(img, resolveGray16Window(img, transform), transform)
	}
	if transform.ChannelsRequested || transform.Negative {
		return channelFilteredPreviewImage(img, transform)
	}
	return img
}

func channelFilteredPreviewImage(img image.Image, transform uploadPreviewTransform) image.Image {
	bounds := img.Bounds()
	output := image.NewRGBA(bounds)
	selected := map[int]bool{}
	for _, channel := range transform.Channels {
		if channel >= 0 && channel < 3 {
			selected[channel] = true
		}
	}
	if !transform.ChannelsRequested || len(selected) == 0 {
		selected = map[int]bool{0: true, 1: true, 2: true}
	}
	soloChannel := -1
	if len(selected) == 1 {
		for channel := range selected {
			soloChannel = channel
		}
	}
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			r16, g16, b16, a16 := img.At(x, y).RGBA()
			components := [3]uint8{uint8(r16 >> 8), uint8(g16 >> 8), uint8(b16 >> 8)}
			alpha := uint8(a16 >> 8)
			if soloChannel >= 0 {
				value := components[soloChannel]
				if transform.Negative {
					value = 255 - value
				}
				output.SetRGBA(x, y, color.RGBA{R: value, G: value, B: value, A: alpha})
				continue
			}
			pixel := color.RGBA{A: alpha}
			if selected[0] {
				pixel.R = components[0]
			}
			if selected[1] {
				pixel.G = components[1]
			}
			if selected[2] {
				pixel.B = components[2]
			}
			if transform.Negative {
				if selected[0] {
					pixel.R = 255 - pixel.R
				}
				if selected[1] {
					pixel.G = 255 - pixel.G
				}
				if selected[2] {
					pixel.B = 255 - pixel.B
				}
			}
			output.SetRGBA(x, y, pixel)
		}
	}
	return output
}

type gray16Window struct {
	Min uint16
	Max uint16
}

func resolveGray16Window(img image.Image, transform uploadPreviewTransform) gray16Window {
	bounds := img.Bounds()
	if bounds.Empty() {
		return gray16Window{}
	}
	if transform.FullRange {
		return gray16Window{Min: 0, Max: math.MaxUint16}
	}
	if transform.WindowActive && transform.WindowMax > transform.WindowMin {
		return gray16Window{
			Min: clampFloatToUint16(transform.WindowMin),
			Max: clampFloatToUint16(transform.WindowMax),
		}
	}
	minValue := uint16(math.MaxUint16)
	maxValue := uint16(0)
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			value := color.Gray16Model.Convert(img.At(x, y)).(color.Gray16).Y
			if value < minValue {
				minValue = value
			}
			if value > maxValue {
				maxValue = value
			}
		}
	}
	return gray16Window{Min: minValue, Max: maxValue}
}

func clampFloatToUint16(value float64) uint16 {
	if !numberIsFinite(value) || value <= 0 {
		return 0
	}
	if value >= math.MaxUint16 {
		return math.MaxUint16
	}
	return uint16(math.Round(value))
}

func numberIsFinite(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0)
}

func windowGray16Like(img image.Image, window gray16Window, transform uploadPreviewTransform) image.Image {
	bounds := img.Bounds()
	out := image.NewGray(bounds)
	if bounds.Empty() {
		return out
	}
	if window.Max <= window.Min {
		fill := uint8(window.Max >> 8)
		if transform.Negative {
			fill = 255 - fill
		}
		for index := range out.Pix {
			out.Pix[index] = fill
		}
		return out
	}
	scale := float64(window.Max - window.Min)
	gamma := transform.Gamma
	if gamma <= 0 {
		gamma = 1
	}
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			value := color.Gray16Model.Convert(img.At(x, y)).(color.Gray16).Y
			normalized := (float64(value) - float64(window.Min)) / scale
			if normalized < 0 {
				normalized = 0
			} else if normalized > 1 {
				normalized = 1
			}
			if gamma != 1 {
				normalized = math.Pow(normalized, 1/gamma)
			}
			windowed := uint8(math.Round(normalized * 255))
			if transform.Negative {
				windowed = 255 - windowed
			}
			out.SetGray(x, y, color.Gray{Y: windowed})
		}
	}
	return out
}
