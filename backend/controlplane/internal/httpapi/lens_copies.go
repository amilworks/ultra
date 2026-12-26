package httpapi

import (
	"context"
	"net/http"
)

// The previous viewer shows many files through a copy that the platform makes after the upload. That takes a
// processor for seconds or minutes, and up to as much space on the disk as the file itself. The engine opens
// most of these files without it.

// What ?copy= says to /viewer. Without it the answer is for the previous viewer, and a copy is made if that
// needs one and there is none.
const (
	// lensCopyOptional means that whoever asks can show the file with the engine.
	lensCopyOptional = "optional"
	// lensCopyAwaited means that they have asked before, and want to know whether the copy is ready.
	lensCopyAwaited = "awaited"
)

// What "preparing" says in the answer: who will show the copy that can be expected.
const (
	// copyForPrevious is shown by the engine as well if it does not open the file itself.
	copyForPrevious = "previous"
	// copyForLens is of a file that the image service cannot decode. So nobody can tell the previous viewer
	// whether the copy has everything that is in the file.
	copyForLens = "lens"
)

// lensAlone reports whether the engine shows a file as well without a copy, and what it opens it as. shape is
// that of its first picture. If the settings say so, the platform makes no copy of such a file until somebody
// wants to see it in the previous viewer.
func (deps ServerDeps) lensAlone(
	ctx context.Context, record resourceRecord, path string,
) (format string, shape [5]int64, ok bool) {
	if !deps.LensEngineReplacesCopies || !shouldDerivePyramid(record) {
		return "", shape, false
	}
	source, err := deps.lensSourceOf(record, path)
	if err != nil {
		return "", shape, false
	}
	defer source.close()
	shape, err = deps.lens.lookAlone(ctx, source)
	return source.format, shape, err == nil
}

// lookAlone opens a file without its copy, and returns the shape of its first picture. There is an error if it
// cannot be shown so, or if its copy would be shown in its place.
func (engine *lensEngine) lookAlone(ctx context.Context, source *lensSource) (shape [5]int64, err error) {
	switch source.format {
	case lensFormatConverted, lensFormatHDF5:
		// The one is a copy, and of the other the previous viewer shows more than the pictures.
		return shape, lensUnsupported(lensReasonFormat)
	case lensFormatPNG, lensFormatJPEG:
		// It is not decoded, which takes a second for a large one. If it turns out to be damaged when somebody
		// opens it, they have to wait for the copy.
		file, info, err := source.open()
		if err != nil {
			return shape, err
		}
		defer file.Close()
		content, err := readLensRasterHeader(file, info.Size())
		if err != nil {
			return shape, err
		}
		if isLensPoster(content) {
			return shape, lensUnsupported(lensReasonNoCoarseLevel)
		}
		picture := lensRasterPicture(content)
		return picture.grids[0].shape, picture.check()
	}
	file, err := engine.openFormat(ctx, source)
	if err != nil {
		return shape, err
	}
	defer file.close()
	picture, err := file.picture(ctx, 0)
	if err != nil {
		return shape, err
	}
	return picture.grids[0].shape, nil
}

// lensNeedsNoCopy reports whether another copy would be of no use to the engine: it opens the file itself, or
// has a copy already.
func (deps ServerDeps) lensNeedsNoCopy(ctx context.Context, root string, record resourceRecord, path string) bool {
	if _, _, isAlone := deps.lensAlone(ctx, record, path); isAlone {
		return true
	}
	if !deps.showsLensCopies() {
		return false
	}
	hasCopy, err := lensHasCopy(root, record, path)
	return err == nil && hasCopy
}

// showsLensCopies reports whether the engine shows copies in place of files that it does not read.
func (deps ServerDeps) showsLensCopies() bool {
	return deps.LensEngineEnabled && deps.opensLensFormat(lensFormatConverted)
}

// prepareCopy asks for a copy of a file, and reports whether it can be waited for. Whoever waits already asks
// every few seconds. If each time began a conversion, one that takes long would soon have others behind it.
func (deps ServerDeps) prepareCopy(
	ctx context.Context, root string, record resourceRecord, path, trigger string, isAwaited bool,
) (isComing bool) {
	if isAwaited {
		isComing = deps.canDerivePyramid(ctx, root, record, trigger) && !pyramidDerivationThrottle.hasFailed(record.FileID)
	} else {
		isComing = deps.enqueuePyramidDerivation(ctx, root, record, path, trigger)
	}
	if !isComing {
		return false
	}
	// If there is one already, the viewer could not use it.
	hasCopy, err := lensHasCopy(root, record, path)
	return err == nil && !hasCopy
}

// writeLensOnlyViewer answers /viewer for a file that needs no copy. The image service is not asked about it,
// which may take half a minute for a large file that it has not seen before. So the answer is not enough for
// the previous viewer, and says that. "decodable" tells whether it is of any use to ask again for that one.
func (deps ServerDeps) writeLensOnlyViewer(
	ctx context.Context, w http.ResponseWriter, root string, record resourceRecord, format string, shape [5]int64,
) {
	descriptor := undecodableViewer(record, unsupportedFormatMessage(record))
	if deps.canUsePrevious(ctx, root, record) {
		descriptor["kind"], descriptor["decodable"] = "image", true
		delete(descriptor, "message")
	}
	descriptor["axis_sizes"] = map[string]int64{"T": shape[0], "C": shape[1], "Z": shape[2], "Y": shape[3], "X": shape[4]}
	descriptor["dims_order"] = "TCZYX"
	descriptor["lens"] = lensSupport{Supported: true, Format: format, Only: true}
	writeJSON(w, http.StatusOK, descriptor)
}

// canUsePrevious reports whether it is of any use to ask the previous viewer for a file: it shows it now, or as
// soon as a copy is made. Of a few files only the image service knows whether it can decode them. If it cannot,
// whoever asks for that viewer learns so then.
func (deps ServerDeps) canUsePrevious(ctx context.Context, root string, record resourceRecord) bool {
	if !prefersBioioReader(record.OriginalName) {
		return true // The copy only makes it faster.
	}
	_, err := regularFileInfo(derivedPyramidManifestPath(root, record.FileID))
	return err == nil || deps.canDerivePyramid(ctx, root, record, "view")
}
