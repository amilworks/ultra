package httpapi

import (
	"errors"
	"fmt"
	"net/http"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/cifti"
)

// imageFormat groups the files that the same programs can read.
type imageFormat int

const (
	formatPhoto      imageFormat = iota // PNG, JPEG, GIF, WebP, BMP
	formatTIFF                          // also OME-TIFF
	formatMicroscope                    // CZI, ND2, LIF, DeltaVision: the image service reads the copy that bioio makes
	formatNifti
	formatCifti
	formatOMEZarr
	formatScene // point clouds, splats, COLMAP models
	formatVideo
	formatOther // SVS, HDF5, DICOM or a name that says nothing: the image service finds out
	formatNone  // text, tables, documents, sound, archives
	imageFormatCount
)

// imageOperation is what a request wants of an image.
type imageOperation int

const (
	opViewer imageOperation = iota
	opSlice
	opTile
	opAtlas
	opVolume
	opHistogram       // of the plane that is shown
	opVolumeHistogram // of all planes, as evidence for a threshold
	opThumbnail
	opPreview // also display. Go sends the file itself if it cannot draw it
	opVideo
	opHDF5
	imageOperationCount
)

var imageOperationNames = [imageOperationCount]string{
	opViewer: "views", opSlice: "slices", opTile: "tiles", opAtlas: "atlases", opVolume: "scalar volumes",
	opHistogram: "histograms", opVolumeHistogram: "histograms of the whole volume", opThumbnail: "thumbnails",
	opPreview: "previews", opVideo: "video exports", opHDF5: "HDF5 previews",
}

const (
	readerGo    = 'G'
	readerImage = 'S' // the image service (libbioimage)
	readerNgff  = 'N' // the ngff-service
)

// imageReaders says who answers what. The first reader that this deployment has does. A second one stands in when the
// first is missing, in the viewer and for thumbnails also when it fails. Nobody answers a blank entry.
var imageReaders = [imageFormatCount][imageOperationCount]string{
	//                 view  slice tile  atlas vol.  histogram   thumb pre-  video HDF5
	//                                               plane whole nail  view
	formatPhoto:      {"SG", "SG", "S ", "S ", "S ", "G ", "S ", "GS", "G ", "S ", "  "},
	formatTIFF:       {"S ", "S ", "S ", "S ", "S ", "S ", "S ", "S ", "S ", "S ", "  "},
	formatMicroscope: {"S ", "S ", "S ", "S ", "S ", "S ", "S ", "S ", "G ", "S ", "  "},
	formatNifti:      {"G ", "G ", "S ", "S ", "G ", "G ", "  ", "G ", "G ", "G ", "  "},
	formatCifti:      {"G ", "  ", "  ", "  ", "  ", "  ", "  ", "G ", "  ", "  ", "  "},
	formatOMEZarr:    {"N ", "N ", "N ", "  ", "  ", "  ", "  ", "N ", "N ", "N ", "  "},
	formatScene:      {"G ", "  ", "  ", "  ", "  ", "  ", "  ", "  ", "G ", "  ", "  "},
	formatVideo:      {"S ", "S ", "S ", "S ", "S ", "S ", "S ", "S ", "G ", "S ", "  "},
	formatOther:      {"S ", "S ", "S ", "S ", "S ", "S ", "S ", "S ", "G ", "S ", "S "},
	formatNone:       {"  ", "  ", "  ", "  ", "  ", "  ", "  ", "  ", "G ", "  ", "  "},
}

var (
	errNoImageReader             = errors.New("are not available for this kind of file")
	errImageServiceNotConfigured = errors.New("require the image service (set ULTRA_CONTROL_IMAGE_SERVICE_URL)")
	errNgffServiceNotConfigured  = errors.New("of OME-Zarr files require the ngff-service (set ULTRA_CONTROL_NGFF_SERVICE_URL)")
)

// imageSource is a file that a request may read, and who reads it.
type imageSource struct {
	record  resourceRecord
	path    string
	format  imageFormat
	reader  rune
	standIn rune // 0 when there is none
}

// imageSource finds out who answers for a file. The error is one of the three above.
func (deps ServerDeps) imageSource(record resourceRecord, path string, operation imageOperation) (imageSource, error) {
	source := imageSource{record: record, path: path, format: imageFormatOf(record, path)}
	cause := errNoImageReader
	for _, reader := range strings.TrimSpace(imageReaders[source.format][operation]) {
		switch {
		case reader == readerImage && !deps.imageService().configured():
			cause = errImageServiceNotConfigured
		case reader == readerNgff && !deps.ngffService().configured():
			cause = errNgffServiceNotConfigured
		case source.reader == 0:
			source.reader = reader
		default:
			source.standIn = reader
		}
	}
	if source.reader == 0 {
		return source, fmt.Errorf("%s %w", imageOperationNames[operation], cause)
	}
	return source, nil
}

// resolveImageSource finds the file of an authorized request and who reads it. When it returns false, it has answered.
func (deps ServerDeps) resolveImageSource(
	w http.ResponseWriter, r *http.Request, authorization uploadServingAuthorization, operation imageOperation,
) (imageSource, bool) {
	path, ok := resolveAuthorizedUploadStorage(w, authorization)
	if !ok {
		return imageSource{}, false
	}
	source, err := deps.imageSource(authorization.record, path, operation)
	if err != nil {
		deps.writeImageSourceError(w, r, err)
		return imageSource{}, false
	}
	return source, true
}

func (deps ServerDeps) writeImageSourceError(w http.ResponseWriter, r *http.Request, err error) {
	switch {
	case errors.Is(err, errImageServiceNotConfigured):
		deps.handleNotConfigured(err.Error())(w, r)
	case errors.Is(err, errNgffServiceNotConfigured):
		writeError(w, http.StatusServiceUnavailable, err)
	default:
		writeError(w, http.StatusUnsupportedMediaType, err)
	}
}

// imageFormatOf goes by the name and the media type. It looks at the file where these do not tell enough.
func imageFormatOf(record resourceRecord, path string) imageFormat {
	name, contentType := record.OriginalName, record.ContentType
	special := specialFormatForResource(record, path)
	switch {
	case special != nil && special.Serve == "ngff":
		return formatOMEZarr
	case isNiftiUpload(name, contentType) && cifti.Detect(path, name):
		return formatCifti
	case isNiftiUpload(name, contentType):
		return formatNifti
	case prefersBioioReader(name): // before videos: some systems take .dv for one
		return formatMicroscope
	case isTIFFUpload(name, contentType):
		return formatTIFF
	case hasPyramidMicroscopyExtension(name):
		return formatOther
	case goNativeThumbnailable(record):
		return formatPhoto
	case isVideoUpload(name, contentType):
		return formatVideo
	case resourceIsScene3d(record, path):
		return formatScene
	case mayHoldImage(name, contentType):
		return formatOther
	default:
		return formatNone
	}
}
