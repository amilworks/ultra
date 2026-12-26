package httpapi

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"slices"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// scalarMaskCapability is the promise of the image service that a mask of a file selects the same voxels in a slice, in
// the volume and in the browser. There is only one kind that the page can use.
type scalarMaskCapability struct {
	Version             int      `json:"version"`
	SourceAuthority     string   `json:"source_authority"`
	SourceFormat        string   `json:"source_format"`
	DType               string   `json:"dtype"`
	ThresholdDomain     string   `json:"threshold_domain"`
	ThresholdForeground string   `json:"threshold_foreground"`
	SliceDelivery       string   `json:"slice_delivery"`
	VolumeDelivery      string   `json:"volume_delivery"`
	VolumeSampling      string   `json:"volume_sampling"`
	ChannelSelection    string   `json:"channel_selection"`
	TimeSelection       string   `json:"time_selection"`
	Surfaces            []string `json:"surfaces"`
}

// maskSource is a file whose voxels can be shown as a mask: those above a threshold.
type maskSource struct {
	capability           scalarMaskCapability
	sha256               string
	channels, timepoints int
}

// maskDTypes gives the lowest and the highest value of the number types that a mask is exact for.
var maskDTypes = map[string][2]float64{
	"uint8":  {0, math.MaxUint8},
	"uint16": {0, math.MaxUint16},
	"int16":  {math.MinInt16, math.MaxInt16},
}

// maskSourceOf reads what the image service says about a file.
func maskSourceOf(info map[string]any, record resourceRecord) (maskSource, bool) {
	timepoints, channels, _, ok := sourceViewerAxes(info)
	source := maskSource{sha256: strings.TrimSpace(record.SHA256), channels: channels, timepoints: timepoints}
	if !ok || source.sha256 == "" || !isTIFFUpload(record.OriginalName, record.ContentType) ||
		!readExactJSONObject(info["scalar_mask_capability"], &source.capability) {
		return maskSource{}, false
	}
	var described struct {
		Metadata struct {
			ArrayDType string `json:"array_dtype"`
		} `json:"metadata"`
		Viewer struct {
			RenderPolicy      string   `json:"render_policy"`
			AvailableSurfaces []string `json:"available_surfaces"`
		} `json:"viewer"`
	}
	if _, err := readJSONObject(info, &described); err != nil {
		return maskSource{}, false
	}
	usable := scalarMaskCapability{
		Version:             1,
		SourceAuthority:     "original",
		SourceFormat:        source.capability.SourceFormat,
		DType:               described.Metadata.ArrayDType,
		ThresholdDomain:     "raw",
		ThresholdForeground: "above",
		SliceDelivery:       "thresholded_png",
		VolumeDelivery:      "raw_scalar",
		VolumeSampling:      "nearest",
		ChannelSelection:    "single",
		TimeSelection:       "single",
		Surfaces:            []string{"2d", "mpr", "volume"},
	}
	_, exact := maskDTypes[usable.DType]
	offered := slices.DeleteFunc(described.Viewer.AvailableSurfaces, func(surface string) bool {
		return !slices.Contains(usable.Surfaces, surface)
	})
	return source, exact && reflect.DeepEqual(source.capability, usable) &&
		(usable.SourceFormat == "tiff" || usable.SourceFormat == "ome-tiff") &&
		described.Viewer.RenderPolicy == "scalar" && slices.Equal(offered, usable.Surfaces)
}

// threshold rounds a limit to the whole number that selects the same voxels, and keeps it in the range of the source.
func (source maskSource) threshold(value float64) float64 {
	limits := maskDTypes[source.capability.DType]
	return math.Min(limits[1], math.Max(limits[0]-1, math.Floor(value)))
}

// viewerCalibration is what a person saved about the masks of a file. It holds only thresholds: no camera, projection,
// clipping or navigation.
type viewerCalibration struct {
	Version      int            `json:"version"`
	SourceSHA256 string         `json:"source_sha256"`
	Selections   map[string]any `json:"selections"`
}

// calibrationSelection is the mask of one channel at one timepoint. A client names the revision that it replaces; the
// server keeps the number of the new one.
type calibrationSelection struct {
	Channel             int                 `json:"channel"`
	T                   int                 `json:"t"`
	RenderMode          string              `json:"render_mode"`
	ThresholdMethod     string              `json:"threshold_method"`
	ThresholdValue      float64             `json:"threshold_value"`
	ThresholdForeground string              `json:"threshold_foreground"`
	ThresholdProvenance thresholdProvenance `json:"threshold_provenance"`
	ExpectedRevision    *int                `json:"expected_revision,omitempty"`
	Revision            *int                `json:"revision,omitempty"`
}

func viewerCalibrationSelectionKey(channel, timeIndex int) string {
	return fmt.Sprintf("c%d:t%d", channel, timeIndex)
}

// calibration accepts what was saved only for the file that it was made for.
func (source maskSource) calibration(value any) (viewerCalibration, error) {
	var calibration viewerCalibration
	if !readExactJSONObject(value, &calibration) {
		return viewerCalibration{}, errors.New("viewer calibration metadata is malformed")
	}
	if calibration.Version != 1 || calibration.SourceSHA256 != source.sha256 || len(calibration.Selections) == 0 {
		return viewerCalibration{}, errors.New("viewer calibration metadata is invalid for this source")
	}
	return calibration, nil
}

// selection accepts the mask of a channel and timepoint that the source has, with the evidence for its threshold.
func (source maskSource) selection(key string, value any) (calibrationSelection, bool) {
	var selection calibrationSelection
	if !readExactJSONObject(value, &selection) {
		return calibrationSelection{}, false
	}
	found := &selection.ThresholdProvenance
	found.Value = source.threshold(found.Value)
	selection.ThresholdValue = source.threshold(selection.ThresholdValue)
	return selection, key == viewerCalibrationSelectionKey(selection.Channel, selection.T) &&
		selection.Channel >= 0 && selection.Channel < source.channels &&
		selection.T >= 0 && selection.T < source.timepoints &&
		slices.Contains([]string{"auto", "intensity", "mask"}, selection.RenderMode) &&
		selection.ThresholdForeground == "above" &&
		(selection.ThresholdMethod == "manual" ||
			selection.ThresholdMethod == otsuMethod && selection.ThresholdValue == found.Value) &&
		found.isFor(selection.Channel, selection.T) && found.SourceSHA256 == source.sha256 &&
		found.Bins >= uploadHistogramMinBins && found.Bins <= uploadHistogramMaxBins
}

// injectViewerCalibrationDefaults adds the masks that were saved for this file to its description. Those that do not
// fit the file are left out.
func injectViewerCalibrationDefaults(core map[string]any, saved any, source maskSource) {
	calibration, err := source.calibration(saved)
	if err != nil {
		return
	}
	selections := make(map[string]any, len(calibration.Selections))
	for key, value := range calibration.Selections {
		selection, ok := source.selection(key, value)
		if !ok || selection.Revision == nil || *selection.Revision < 1 {
			continue
		}
		selection.ExpectedRevision = nil
		selections[key] = selection
	}
	if len(selections) == 0 {
		return
	}
	core["viewer_calibrations"] = map[string]any{
		"version":       1,
		"source_sha256": source.sha256,
		"selections":    selections,
	}

	// The page takes the mask that it opens with from the display defaults.
	defaults, ok := jsonObject(core["display_defaults"])
	if !ok {
		return
	}
	channel, _ := jsonInt(defaults["volume_channel"])
	timeIndex, _ := jsonInt(defaults["time_index"])
	if current, ok := selections[viewerCalibrationSelectionKey(channel, timeIndex)].(calibrationSelection); ok {
		defaults["scalar_render_mode"] = current.RenderMode
		defaults["scalar_threshold_method"] = current.ThresholdMethod
		defaults["scalar_threshold_value"] = current.ThresholdValue
		defaults["scalar_threshold_foreground"] = current.ThresholdForeground
	}
}

// validateViewerCalibrationMetadata returns what to store for the masks that a client sent, and the revisions that they
// replace.
func validateViewerCalibrationMetadata(value any, source maskSource) (domain.JSONMap, map[string]int, error) {
	calibration, err := source.calibration(value)
	if err != nil {
		return nil, nil, err
	}
	replaced := make(map[string]int, len(calibration.Selections))
	for key, value := range calibration.Selections {
		selection, ok := source.selection(key, value)
		if !ok || selection.ExpectedRevision == nil || *selection.ExpectedRevision < 0 {
			return nil, nil, fmt.Errorf("viewer calibration selection %q is invalid", key)
		}
		replaced[key] = *selection.ExpectedRevision
		next := replaced[key] + 1
		selection.ExpectedRevision, selection.Revision = nil, &next
		calibration.Selections[key] = selection
	}
	stored, err := storedJSON(calibration)
	return stored, replaced, err
}
