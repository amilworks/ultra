package httpapi

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"path/filepath"
	"slices"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// The Lens engine draws in the browser. For it the control plane describes a file and
// hands out the stored numbers, both as OME-Zarr. The contract is engine/docs/wire.md.

// Formats the engine opens, as ULTRA_CONTROL_LENS_ENGINE_FORMATS names them.
const (
	lensFormatOMEZarr = "ome-zarr"
	lensFormatNIfTI   = "nifti"
	// lensFormatFreeSurfer stands for the volumes of FreeSurfer, .mgh and .mgz.
	lensFormatFreeSurfer = "freesurfer"
	lensFormatTIFF       = "tiff"
	lensFormatPNG        = "png"
	lensFormatJPEG       = "jpeg"
	// The files of microscopes from Zeiss, Nikon and Leica. LSM is what Zeiss had before CZI, and a TIFF.
	lensFormatCZI = "czi"
	lensFormatLSM = "lsm"
	lensFormatND2 = "nd2"
	lensFormatLIF = "lif"
	// lensFormatIMS is for the files of Imaris, a program for microscopy.
	lensFormatIMS = "ims"
	// lensFormatHDF5 is for files that hold arrays, of which some may be volumes or pictures.
	lensFormatHDF5 = "hdf5"
	// lensFormatVideo stands for MP4, MOV, WebM, Matroska and AVI.
	lensFormatVideo = "video"
	// lensFormatConverted stands for the copies that the platform makes. They are shown in place of
	// files that the engine does not read, such as those of other microscopes, and of those in the
	// formats above that it refuses.
	lensFormatConverted = "converted"
)

// lensFormats are all of them. The settings open them all as long as nobody changes the list.
var lensFormats = []string{
	lensFormatOMEZarr, lensFormatNIfTI, lensFormatFreeSurfer, lensFormatTIFF, lensFormatPNG, lensFormatJPEG,
	lensFormatCZI, lensFormatLSM, lensFormatND2, lensFormatLIF, lensFormatIMS, lensFormatHDF5,
	lensFormatVideo, lensFormatConverted,
}

// lensSignatures are how the files begin that often have the name of another format.
var lensSignatures = []struct{ start, format string }{
	{"II*\x00", lensFormatTIFF}, {"MM\x00*", lensFormatTIFF},
	{"II+\x00", lensFormatTIFF}, {"MM\x00+", lensFormatTIFF}, // BigTIFF
	{"\x89PNG\r\n\x1a\n", lensFormatPNG},
	{"\xff\xd8\xff", lensFormatJPEG},
}

// lensFormatByStart returns the format that the first bytes of a file stand for, or nothing if it is another one.
func lensFormatByStart(start []byte) string {
	for _, signature := range lensSignatures {
		if strings.HasPrefix(string(start), signature.start) {
			return signature.format
		}
	}
	return ""
}

// Reasons why the engine does not open a file. The interface then opens the previous
// viewer.
const (
	lensReasonDisabled      = "disabled"
	lensReasonFormat        = "format"
	lensReasonDataType      = "data_type"
	lensReasonNoCoarseLevel = "no_coarse_level"
)

// lensSupport is the "lens" field of the /viewer answer.
type lensSupport struct {
	Supported bool   `json:"supported"`
	Reason    string `json:"reason,omitempty"`
	// Format is what the engine opens the file as. A store is a folder, which is downloaded as one ZIP file.
	Format string `json:"format,omitempty"`
	// HasSound means that somebody may want to hear the file, which Lens does not play.
	HasSound bool `json:"has_sound,omitempty"`
	// Only means that the rest of the answer is not enough for the previous viewer.
	Only bool `json:"only,omitempty"`
}

// lensSupport says whether the engine opens a file. If the disk cannot be read at the moment, the
// interface has to open the previous viewer, which will say so.
func (deps ServerDeps) lensSupport(record resourceRecord, path string) lensSupport {
	source, err := deps.lensSourceOf(record, path)
	support := lensSupport{Supported: true}
	if err == nil {
		switch support.Format = source.format; source.format {
		case lensFormatVideo:
			support.HasSound, err = deps.lens.lookAtVideo(source, lensVideoPatience)
		case lensFormatHDF5:
			// Only what is in the file tells whether there is anything to see. It is read in a moment, and
			// kept for the requests that follow. So it does not end with this one.
			err = deps.lens.checkHDF5(context.Background(), source)
			source.close()
		default:
			source.close()
		}
	}
	if err == nil {
		return support
	}
	var refusal lensRefusal
	isRefused := errors.As(err, &refusal)
	if isRefused && support.Format == lensFormatVideo && deps.opensLensFormat(lensFormatConverted) {
		// The engine shows the copy in place of what it refuses.
		if hasCopy, copyErr := lensHasCopy(source.uploadRoot, record, path); hasCopy && copyErr == nil {
			return lensSupport{Supported: true, Format: lensFormatConverted}
		}
	}
	if !isRefused {
		slog.Error("lens could not look into the uploads",
			"resource_id", record.FileID, "error", lensPlainError(err))
		refusal.reason = lensReasonFormat
	}
	return lensSupport{Reason: refusal.reason}
}

// firstPictureOfStore is the folder of the picture in an OME-Zarr store with which Lens begins. A plate and
// a collection hold several, and the ngff-service draws one. If Lens does not open it, it is the store.
func (deps ServerDeps) firstPictureOfStore(ctx context.Context, record resourceRecord, path string) string {
	source, err := deps.lensSourceOf(record, path)
	if err != nil {
		return path
	}
	defer source.close()
	document, err := deps.lens.describeBundle(ctx, source, "", "")
	if err != nil {
		return path
	}
	return filepath.Join(path, filepath.FromSlash(document.Image))
}

// lensFormat names the format the engine opens an upload as. The error is a lensRefusal if it does not.
// It goes by the name and the type of the file. Pictures often have the name of another format, so
// whether one is a TIFF, a PNG or a JPEG its first bytes decide. Only if none of that means anything to it
// does it look for a copy, for which both files are read once, to compare their digests. It also does if
// the file is one of a microscope and its format is switched off: all of these have a copy, and were shown
// through it before.
func (deps ServerDeps) lensFormat(source *lensSource) (string, error) {
	path := source.filePath()
	named := lensFormatOf(source.record, path)
	format := named
	switch named {
	case lensFormatTIFF, lensFormatPNG, lensFormatJPEG, lensFormatLSM:
		format = source.look(named)
	}
	if named == lensFormatLSM && format == lensFormatTIFF {
		format = named // These files are TIFFs.
	}
	if format == "" || isLensMicroscope(format) && !deps.opensLensFormat(format) {
		hasCopy, err := lensHasCopy(source.uploadRoot, source.record, path)
		if err != nil {
			return "", err
		}
		switch {
		case hasCopy:
			format = lensFormatConverted
		case format == "":
			return "", lensUnsupported(lensReasonFormat)
		}
	}
	// A packed volume is read from its unpacked copy.
	isPacked := format == lensFormatNIfTI && isGzipPath(path) ||
		format == lensFormatFreeSurfer && !strings.EqualFold(filepath.Ext(path), ".mgh")
	if !deps.opensLensFormat(format) || isPacked && !niftiDecompressCacheEnabled() {
		return "", lensUnsupported(lensReasonDisabled)
	}
	return format, nil
}

func isLensMicroscope(format string) bool {
	switch format {
	case lensFormatCZI, lensFormatLSM, lensFormatND2, lensFormatLIF, lensFormatIMS:
		return true
	}
	return false
}

func (deps ServerDeps) opensLensFormat(format string) bool {
	return slices.ContainsFunc(deps.LensEngineFormats, func(enabled string) bool {
		return strings.EqualFold(enabled, format)
	})
}

// unknownLensFormats are the names in the settings that stand for nothing. With "tif" in place of "tiff"
// the files would go to the previous viewer, and nobody would know why.
func (deps ServerDeps) unknownLensFormats() (unknown []string) {
	for _, name := range deps.LensEngineFormats {
		if !slices.Contains(lensFormats, strings.ToLower(name)) {
			unknown = append(unknown, name)
		}
	}
	return unknown
}

func lensFormatOf(record resourceRecord, path string) string {
	// The digest is part of every address below the store. Bundles from the time before
	// tree manifests have none.
	if !isSHA256Hex(record.SHA256) {
		return ""
	}
	stored := domain.ResourceRecord{ResourceID: record.FileID, StoragePath: path}
	if directory, ok := catalogResourceBundleDirectoryPath(stored); ok {
		// Owners can rename a resource, but not its directory.
		special := detectSpecialFormatByName(filepath.Base(directory))
		if special != nil && special.ID == lensFormatOMEZarr {
			return lensFormatOMEZarr
		}
		return ""
	}
	name, kind := record.OriginalName, record.ContentType
	switch strings.ToLower(filepath.Ext(strings.TrimSpace(name))) { // Browsers know no types for these.
	case ".czi":
		return lensFormatCZI
	case ".lsm":
		return lensFormatLSM
	case ".nd2":
		return lensFormatND2
	case ".lif":
		return lensFormatLIF
	case ".ims":
		return lensFormatIMS
	}
	switch {
	case lensHDF5Name.MatchString(name):
		return lensFormatHDF5
	case isCiftiName(name):
	case isNiftiUpload(name, kind):
		return lensFormatNIfTI
	case isFreeSurferUpload(name):
		return lensFormatFreeSurfer
	case isTIFFUpload(name, kind):
		return lensFormatTIFF
	case lensIsNamed(name, kind, "image/png", ".png"):
		return lensFormatPNG
	case lensIsNamed(name, kind, "image/jpeg", ".jpg", ".jpeg"):
		return lensFormatJPEG
	case isVideoUpload(name, kind):
		return lensFormatVideo
	}
	return ""
}

func lensIsNamed(name, kind, wanted string, endings ...string) bool {
	return strings.EqualFold(strings.TrimSpace(kind), wanted) ||
		slices.ContainsFunc(endings, func(ending string) bool {
			return strings.EqualFold(filepath.Ext(strings.TrimSpace(name)), ending)
		})
}

// writeViewerDescriptor answers /viewer. The interface asks this route first, so every
// descriptor says whether the Lens engine opens the file.
func (deps ServerDeps) writeViewerDescriptor(
	w http.ResponseWriter, record resourceRecord, path string, descriptor map[string]any,
) {
	descriptor["lens"] = deps.lensSupport(record, path)
	writeJSON(w, http.StatusOK, descriptor)
}

// writeViewerError answers /viewer for a file the previous viewer cannot open. If the
// Lens engine can, the interface has to learn that, which an error would not tell it. If the
// engine then refuses the file too, the user reads the message.
func (deps ServerDeps) writeViewerError(
	w http.ResponseWriter, record resourceRecord, path string, status int, err error,
) {
	if !deps.lensSupport(record, path).Supported {
		writeError(w, status, err)
		return
	}
	message := fmt.Sprintf("This file could not be opened: %v.", lensPlainError(err))
	if status >= http.StatusInternalServerError {
		// A service failed. What it says is for the log, and not for the user.
		slog.Warn("the previous viewer failed", "resource_id", record.FileID, "status", status, "error", err)
		message = "The server could not open this file."
	}
	deps.writeUndecodableViewer(w, record, path, message)
}

// writeFreeSurferViewer answers /viewer for a file of FreeSurfer. Only the Lens engine reads these, so no
// service is asked, and nothing is converted in vain.
func (deps ServerDeps) writeFreeSurferViewer(w http.ResponseWriter, record resourceRecord, path string) {
	if !deps.lensSupport(record, path).Supported {
		deps.writeUnsupportedFormatViewer(w, record, path, "")
		return
	}
	// This is read if the engine refuses the file.
	deps.writeUndecodableViewer(w, record, path, "This file could not be shown. It may be damaged, or hold "+
		"something other than a picture, such as values on a surface. Download the original to open it in FreeSurfer.")
}
