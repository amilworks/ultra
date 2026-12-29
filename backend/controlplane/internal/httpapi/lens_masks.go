package httpapi

import (
	"cmp"
	"context"
	"errors"
	"io/fs"
	"maps"
	"math"
	"net/http"
	"slices"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// A threshold is saved with a file so that everybody sees the same mask. Both viewers read and write
// it. An entry is about one channel at one time point of one picture.

// maskPicture is what an entry has to fit.
type maskPicture struct {
	channels, times int
	// number is the type of the samples in the words of Zarr v3, such as "uint16".
	number string
	// isField means that it is one of many in a plate, where channels of the same name have one threshold.
	isField bool
}

// maskLargest is the largest whole number up to which a float64 holds all of them.
const maskLargest = 1<<53 - 1

// maskLimits are the thresholds that make a difference: from one below the smallest number of a type,
// so that everything can lie above.
var maskLimits = map[string][2]float64{
	"bool":   {-1, 1},
	"int8":   {math.MinInt8 - 1, math.MaxInt8},
	"int16":  {math.MinInt16 - 1, math.MaxInt16},
	"int32":  {math.MinInt32 - 1, math.MaxInt32},
	"int64":  {-maskLargest, maskLargest},
	"uint8":  {-1, math.MaxUint8},
	"uint16": {-1, math.MaxUint16},
	"uint32": {-1, math.MaxUint32},
	"uint64": {-1, maskLargest},
}

// canonicalMaskThreshold is the number that samples are compared with. The same numbers lie above a
// threshold and above the whole number below it.
func canonicalMaskThreshold(value float64, number string) (float64, bool) {
	if !numberIsFinite(value) {
		return 0, false
	}
	switch number {
	case "float16", "float32":
		value = float64(float32(value))
		return value, numberIsFinite(value)
	case "float64":
		return value, true
	}
	limits, ok := maskLimits[number]
	if !ok {
		return 0, false
	}
	return min(limits[1], max(limits[0], math.Floor(value))), true
}

// lensMasks are the thresholds that are saved for the picture of a document.
type lensMasks struct {
	// SourceSHA256 has to be sent along with a threshold that is to be saved.
	SourceSHA256 string `json:"source_sha256"`
	// MaySave means that the file belongs to the caller.
	MaySave bool             `json:"may_save"`
	Saved   []map[string]any `json:"saved"`
}

// masksOf is nil if nothing is saved and the caller cannot save anything either.
func masksOf(record resourceRecord, document lensDocument, maySave bool) *lensMasks {
	masks := &lensMasks{SourceSHA256: record.SHA256, MaySave: maySave, Saved: []map[string]any{}}
	saved := savedCalibrations(record, document.savedAs, document.picture)
	for _, key := range slices.Sorted(maps.Keys(saved)) {
		masks.Saved = append(masks.Saved, saved[key])
	}
	if strings.TrimSpace(record.SHA256) == "" || len(masks.Saved) == 0 && !maySave {
		return nil
	}
	slices.SortStableFunc(masks.Saved, func(a, b map[string]any) int {
		return cmp.Or(cmp.Compare(a["channel"].(int), b["channel"].(int)), cmp.Compare(a["t"].(int), b["t"].(int)))
	})
	return masks
}

// savedCalibrations are the entries that are saved for a picture of the file as it is now. The first
// picture has no name there. What does not fit the picture is left out.
func savedCalibrations(record resourceRecord, image string, picture maskPicture) map[string]map[string]any {
	raw, _ := jsonObject(record.Metadata[viewerCalibrationKey])
	version, versionOK := jsonInt(raw["version"])
	digest, _ := raw["source_sha256"].(string)
	if !hasOnlyJSONKeys(raw, "version", "source_sha256", "selections") ||
		!versionOK || version != 1 || strings.TrimSpace(digest) == "" || digest != record.SHA256 {
		return nil
	}
	selections, _ := jsonObject(raw["selections"])
	saved := make(map[string]map[string]any, len(selections))
	for key, value := range selections {
		if entry, ok := sanitizeViewerCalibrationSelection(key, value, image, picture, digest, false); ok {
			saved[key] = entry
		}
	}
	return saved
}

// calibratedPicture is the picture that a patch is about, "" for the first one of a file. A plate has one
// threshold for all of its fields, and there it is the field that the last of the time points is from: it
// has the others as well. If the entries name different pictures, those that do not fit are refused later.
func calibratedPicture(value any) (image, field string) {
	calibration, _ := jsonObject(value)
	selections, _ := jsonObject(calibration["selections"])
	last := -1
	for _, key := range slices.Sorted(maps.Keys(selections)) {
		selection, _ := jsonObject(selections[key])
		if time, _ := jsonInt(selection["t"]); time > last {
			provenance, _ := jsonObject(selection["threshold_provenance"])
			image, _ = selection["image"].(string)
			field, _ = provenance["image"].(string)
			last = time
		}
	}
	return image, field
}

// checkCalibration checks the entries of a patch against the file itself. If they cannot be saved, it
// answers. The engine knows the files that it opens. For all others, which open in the previous viewer,
// the image service is asked.
func (deps ServerDeps) checkCalibration(
	w http.ResponseWriter, r *http.Request, root string, resource domain.ResourceRecord, value any,
) (checked map[string]any, expected map[string]int, ok bool) {
	path, err := resolveCatalogResourcePath(root, resource)
	if err != nil {
		writeStoreError(w, err)
		return nil, nil, false
	}
	record := deps.resourceRecordFromCatalog(root, resource)
	image, field := calibratedPicture(value)
	picture, err := deps.lensMaskPicture(r.Context(), record, path, image, field)
	var refusal lensRefusal
	if errors.As(err, &refusal) {
		image = ""
		if picture, ok = deps.imageServiceMaskPicture(w, r, record, path); !ok {
			return nil, nil, false
		}
	} else if err != nil {
		writeCalibrationSourceError(w, r, err)
		return nil, nil, false
	}
	checked, expected, err = validateViewerCalibrationMetadata(value, image, picture, resource.SHA256)
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return nil, nil, false
	}
	return checked, expected, true
}

// lensMaskPicture describes a picture, or a field of a plate, as the document does. No entry fits one that
// the file does not have.
func (deps ServerDeps) lensMaskPicture(
	ctx context.Context, record resourceRecord, path, image, field string,
) (maskPicture, error) {
	source, err := deps.lensSourceOf(record, path)
	if err != nil {
		return maskPicture{}, err
	}
	defer source.close()
	asked := cmp.Or(image, field)
	document, err := deps.lens.describe(ctx, source, asked, "")
	isUnknown := errors.Is(err, errLensPath) || errors.Is(err, fs.ErrNotExist)
	if asked != "" && isUnknown || err == nil && document.savedAs != image {
		return maskPicture{}, nil
	}
	return document.picture, err
}

// imageServiceMaskPicture asks the image service, and answers itself if the previous viewer cannot show
// the file as a mask.
func (deps ServerDeps) imageServiceMaskPicture(
	w http.ResponseWriter, r *http.Request, record resourceRecord, path string,
) (maskPicture, bool) {
	info, times, channels, _, err := deps.sourceImageServiceViewerInfo(r.Context(), path)
	if err != nil {
		writeImageSourceAuthorityError(w, err)
		return maskPicture{}, false
	}
	sanitizeScalarMaskCapability(info, record)
	if _, capable := jsonObject(info["scalar_mask_capability"]); !capable {
		writeError(w, http.StatusUnprocessableEntity, errors.New("mask calibration is unsupported for this source"))
		return maskPicture{}, false
	}
	return maskPicture{channels: channels, times: times, number: capabilityDtype(info)}, true
}

// writeCalibrationSourceError answers if a file that the engine opens cannot be looked at now.
func writeCalibrationSourceError(w http.ResponseWriter, r *http.Request, err error) {
	var preparing lensPreparing
	if errors.As(err, &preparing) {
		writeLensBusy(w, errors.New("the file is still being prepared"))
		return
	}
	writeLensDocumentError(w, r, err)
}
