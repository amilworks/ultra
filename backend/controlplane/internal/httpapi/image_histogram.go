package httpapi

import (
	"errors"
	"fmt"
	"image"
	"image/color"
	"math"
	"net/http"
	"net/url"
	"reflect"
	"slices"
	"strconv"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/nifti"
)

type uploadHistogramResponse struct {
	FileID      string                 `json:"file_id"`
	Bins        int                    `json:"bins"`
	DType       string                 `json:"dtype"`
	Channels    []int                  `json:"channels"`
	Source      string                 `json:"source"`
	SampleCount int                    `json:"sample_count"`
	Histogram   uploadHistogramPayload `json:"histogram"`
}

type uploadHistogramPayload struct {
	Bins           []int                `json:"bins"`
	Edges          []float64            `json:"edges"`
	Min            float64              `json:"min"`
	Max            float64              `json:"max"`
	ChannelIndices []int                `json:"channel_indices"`
	TimeIndex      int                  `json:"time_index"`
	Sampling       *histogramSampling   `json:"sampling,omitempty"`
	Threshold      *thresholdProvenance `json:"threshold,omitempty"`
}

// volumeHistogramResponse describes one channel of a whole volume at one timepoint. It comes with evidence: how the
// volume was sampled, and the threshold for a mask that follows from the counts.
type volumeHistogramResponse struct {
	uploadHistogramResponse
	Channel       int                 `json:"channel"`
	T             int                 `json:"t"`
	Scope         string              `json:"scope"`
	Sampling      histogramSampling   `json:"sampling"`
	Threshold     thresholdProvenance `json:"threshold"`
	DataSemantics *volumeSemantics    `json:"data_semantics"`
}

type histogramSampling struct {
	Algorithm   string `json:"algorithm"`
	Scope       string `json:"scope"`
	Strategy    string `json:"strategy"`
	SampleCount int    `json:"sample_count"`
	ZSamples    []int  `json:"z_samples"`
}

// thresholdEvidence says how the image service found a threshold.
type thresholdEvidence struct {
	Method            string  `json:"method"`
	Value             float64 `json:"value"`
	Domain            string  `json:"domain"`
	Foreground        string  `json:"foreground"`
	Channel           int     `json:"channel"`
	T                 int     `json:"t"`
	SampleScope       string  `json:"sample_scope"`
	SampleCount       int     `json:"sample_count"`
	SamplingAlgorithm string  `json:"sampling_algorithm"`
	ZSamples          []int   `json:"z_samples"`
}

// thresholdProvenance also names the file and the histogram that a threshold was found in. The page sends it back with
// a mask that it saves.
type thresholdProvenance struct {
	thresholdEvidence
	SamplingStrategy string `json:"sampling_strategy"`
	SourceSHA256     string `json:"source_sha256"`
	Bins             int    `json:"bins"`
}

const otsuMethod = "otsu-256-v1"

// sampleScopes gives the scope of a threshold for each way to take samples from a volume.
var sampleScopes = map[string]string{"exact": "volume", "stratified-z-spatial": "stratified_z"}

// isFor accepts a threshold only with complete evidence that it was found for a channel at a timepoint.
func (threshold thresholdProvenance) isFor(channel, timeIndex int) bool {
	scope, known := sampleScopes[threshold.SamplingStrategy]
	return threshold.Method == otsuMethod && threshold.Domain == "raw" && threshold.Foreground == "above" &&
		threshold.Channel == channel && threshold.T == timeIndex &&
		known && threshold.SampleScope == scope && threshold.SampleCount > 0 &&
		strings.TrimSpace(threshold.SamplingAlgorithm) != "" &&
		len(threshold.ZSamples) > 0 && threshold.ZSamples[0] >= 0 && rising(threshold.ZSamples)
}

func rising[Number int | float64](numbers []Number) bool {
	for index := 1; index < len(numbers); index++ {
		if numbers[index] <= numbers[index-1] {
			return false
		}
	}
	return true
}

// histogramChannel holds the counts of one channel as the image service sends them.
type histogramChannel struct {
	Index  int       `json:"index"`
	Counts []int     `json:"counts"`
	Edges  []float64 `json:"edges"`
	Min    float64   `json:"min"`
	Max    float64   `json:"max"`
}

func (channel histogramChannel) check(bins, samples int) error {
	if len(channel.Counts) != bins || len(channel.Edges) != bins+1 {
		return errors.New("bins or edges are malformed")
	}
	left := samples
	for _, count := range channel.Counts {
		if count < 0 || count > left {
			return errors.New("counts do not match sample_count")
		}
		left -= count
	}
	if left != 0 {
		return errors.New("counts do not match sample_count")
	}
	if !rising(channel.Edges) {
		return errors.New("edges must be strictly increasing")
	}
	if channel.Max < channel.Min {
		return errors.New("extrema are invalid")
	}
	return nil
}

// mapImageServiceDisplayHistogram adds up the channels that a picture is made of. They must be the requested ones, in
// the same bins.
func mapImageServiceDisplayHistogram(
	core map[string]any,
	fileID string,
	bins int,
	channels []int,
	timeIndex int,
) (uploadHistogramResponse, error) {
	var sent struct {
		Bins     int    `json:"bins"`
		DType    string `json:"dtype"`
		T        int    `json:"t"`
		Scope    string `json:"scope"`
		Channels []any  `json:"channels"`
	}
	if _, err := readJSONObject(core, &sent); err != nil {
		return uploadHistogramResponse{}, fmt.Errorf("display histogram: %w", err)
	}
	if sent.Bins != bins || sent.T != timeIndex || sent.Scope != "display" || strings.TrimSpace(sent.DType) == "" ||
		len(channels) == 0 || len(sent.Channels) != len(channels) {
		return uploadHistogramResponse{}, errors.New("display histogram is not the requested one")
	}
	histogram := uploadHistogramPayload{
		Bins: make([]int, bins), Min: math.Inf(1), Max: math.Inf(-1), ChannelIndices: channels, TimeIndex: timeIndex,
	}
	samples := 0
	for position, value := range sent.Channels {
		var channel struct {
			histogramChannel
			SampleCount int `json:"sample_count"`
		}
		if _, err := readJSONObject(value, &channel); err != nil {
			return uploadHistogramResponse{}, fmt.Errorf("display histogram channel: %w", err)
		}
		if err := channel.check(bins, channel.SampleCount); err != nil {
			return uploadHistogramResponse{}, fmt.Errorf("display histogram channel: %w", err)
		}
		if position == 0 {
			histogram.Edges = channel.Edges
		}
		if channel.Index != channels[position] || !slices.Equal(channel.Edges, histogram.Edges) {
			return uploadHistogramResponse{}, errors.New("display histogram channels are not the requested ones in the same bins")
		}
		for bin, count := range channel.Counts {
			histogram.Bins[bin] += count
		}
		samples += channel.SampleCount
		histogram.Min = math.Min(histogram.Min, channel.Min)
		histogram.Max = math.Max(histogram.Max, channel.Max)
	}
	return uploadHistogramResponse{
		FileID: fileID, Bins: bins, DType: sent.DType, Channels: channels, Source: "image-service-display",
		SampleCount: samples, Histogram: histogram,
	}, nil
}

// mapImageServiceHistogram passes on the histogram of a volume only when it is about the requested channel and
// timepoint and when its threshold follows from its own samples.
func mapImageServiceHistogram(
	core map[string]any,
	fileID, sourceSHA string,
	channel, timeIndex, bins int,
) (volumeHistogramResponse, error) {
	var sent struct {
		Bins        int               `json:"bins"`
		DType       string            `json:"dtype"`
		Channel     int               `json:"channel"`
		T           int               `json:"t"`
		Scope       string            `json:"scope"`
		SampleCount int               `json:"sample_count"`
		Channels    []any             `json:"channels"`
		Sampling    histogramSampling `json:"sampling"`
		Threshold   thresholdEvidence `json:"threshold"`
	}
	if _, err := readJSONObject(core, &sent); err != nil {
		return volumeHistogramResponse{}, fmt.Errorf("volume histogram: %w", err)
	}
	if sent.Bins != bins || sent.Channel != channel || sent.T != timeIndex || sent.Scope != "volume" ||
		strings.TrimSpace(sent.DType) == "" {
		return volumeHistogramResponse{}, errors.New("volume histogram is not the requested one")
	}
	position := slices.IndexFunc(sent.Channels, func(value any) bool {
		entry, _ := jsonObject(value)
		index, ok := jsonInt(entry["index"])
		return ok && index == channel
	})
	if position < 0 {
		return volumeHistogramResponse{}, errors.New("volume histogram omits the requested channel")
	}
	var counted histogramChannel
	if _, err := readJSONObject(sent.Channels[position], &counted); err != nil {
		return volumeHistogramResponse{}, fmt.Errorf("volume histogram channel: %w", err)
	}
	if err := counted.check(bins, sent.SampleCount); err != nil {
		return volumeHistogramResponse{}, fmt.Errorf("volume histogram channel: %w", err)
	}
	sampling := sent.Sampling
	threshold := thresholdProvenance{
		thresholdEvidence: sent.Threshold, SamplingStrategy: sampling.Strategy, SourceSHA256: sourceSHA, Bins: bins,
	}
	if sampling.Scope != "volume" || sampling.SampleCount != sent.SampleCount || threshold.SampleCount != sent.SampleCount ||
		threshold.SamplingAlgorithm != sampling.Algorithm || !slices.Equal(threshold.ZSamples, sampling.ZSamples) ||
		!threshold.isFor(channel, timeIndex) {
		return volumeHistogramResponse{}, errors.New("volume histogram has no valid evidence for its threshold")
	}
	return volumeHistogramResponse{
		uploadHistogramResponse: uploadHistogramResponse{
			FileID: fileID, Bins: bins, DType: sent.DType, Channels: []int{channel}, Source: "image-service-source",
			SampleCount: sent.SampleCount,
			Histogram: uploadHistogramPayload{
				Bins: counted.Counts, Edges: counted.Edges, Min: counted.Min, Max: counted.Max,
				ChannelIndices: []int{channel}, TimeIndex: timeIndex, Sampling: &sampling, Threshold: &threshold,
			},
		},
		Channel: channel, T: timeIndex, Scope: "volume", Sampling: sampling, Threshold: threshold,
		DataSemantics: volumeSemanticsFor(threshold, core["data_semantics"]),
	}, nil
}

// dataSemantics is what the image service takes the values of a volume for.
type dataSemantics struct {
	Kind            string   `json:"kind"`
	Basis           string   `json:"basis"`
	Strength        string   `json:"strength"`
	SupportedModes  []string `json:"supported_modes"`
	RecommendedView string   `json:"recommended_view"`
}

type volumeSemantics struct {
	dataSemantics
	Threshold thresholdProvenance `json:"threshold"`
}

// volumeSemanticsFor returns nil for semantics that are malformed or belong to another threshold.
func volumeSemanticsFor(threshold thresholdProvenance, value any) *volumeSemantics {
	var sent struct {
		dataSemantics
		Threshold thresholdEvidence `json:"threshold"`
	}
	if _, err := readJSONObject(value, &sent); err != nil || strings.TrimSpace(sent.Basis) == "" ||
		!slices.Contains([]string{"intensity", "binary_mask", "probability_mask"}, sent.Kind) ||
		!slices.Contains([]string{"authoritative", "exact", "suggested", "unknown"}, sent.Strength) ||
		len(sent.SupportedModes) == 0 || !reflect.DeepEqual(sent.Threshold, threshold.thresholdEvidence) {
		return nil
	}
	for _, view := range append([]string{sent.RecommendedView}, sent.SupportedModes...) {
		if view != "intensity" && view != "mask" {
			return nil
		}
	}
	return &volumeSemantics{sent.dataSemantics, threshold}
}

// writeNativeUploadHistogram counts what Go itself decodes: one volume of a NIfTI file or the picture of a photo or TIFF.
func (deps ServerDeps) writeNativeUploadHistogram(w http.ResponseWriter, r *http.Request, root string, source imageSource) {
	record, path := source.record, source.path
	if source.format == formatNifti {
		volume, err := openNiftiVolume(path, parseUploadHistogramTimeIndex(r), parseUploadScalarChannelIndex(r), niftiDecompressedSidecarIdentity{
			root: root, resourceID: record.FileID, sourceSHA256: record.SHA256,
		})
		if err != nil {
			writeImageError(w, r, err)
			return
		}
		defer func() { _ = volume.Close() }()
		codes, err := deps.niftiRange(path, volume)
		if err != nil {
			writeImageError(w, r, err)
			return
		}
		result, err := histogramForNiftiVolume(volume, codes, parseUploadHistogramBins(r))
		if err != nil {
			writeImageError(w, r, err)
			return
		}
		result.FileID = record.FileID
		writeJSON(w, http.StatusOK, result)
		return
	}
	img, release, err := decodeUploadImage(path, 0)
	if err != nil {
		writeImageError(w, r, err)
		return
	}
	defer release()
	binCount := parseUploadHistogramBins(r)
	channelIndices, channelsRequested := parseUploadHistogramChannels(r.URL.Query().Get("channels"), uploadHistogramDefaultChannels(img))
	timeIndex := parseUploadHistogramTimeIndex(r)
	result, err := histogramForUploadImage(img, binCount, channelIndices, channelsRequested, timeIndex)
	if err != nil {
		writeImageError(w, r, err)
		return
	}
	result.FileID = record.FileID
	writeJSON(w, http.StatusOK, result)
}

const (
	uploadHistogramDefaultBins = 256
	uploadHistogramMinBins     = 8
	uploadHistogramMaxBins     = 4096
	uploadHistogramMaxSamples  = 5_000_000
)

func histogramForUploadImage(img image.Image, binCount int, channelIndices []int, channelsRequested bool, timeIndex int) (uploadHistogramResponse, error) {
	if img == nil {
		return uploadHistogramResponse{}, errors.New("image histogram source is empty")
	}
	if binCount < uploadHistogramMinBins {
		binCount = uploadHistogramMinBins
	}
	if binCount > uploadHistogramMaxBins {
		binCount = uploadHistogramMaxBins
	}
	bounds := img.Bounds()
	if bounds.Empty() {
		return uploadHistogramResponse{}, errors.New("image histogram source has no pixels")
	}
	scalar := uploadHistogramScalarImage(img)
	if scalar {
		channelIndices = []int{0}
		channelsRequested = false
	} else if len(channelIndices) == 0 {
		channelIndices = uploadHistogramDefaultChannels(img)
	}
	dtype := uploadHistogramDType(img)
	stride := uploadHistogramStride(bounds)
	minValue := 0.0
	maxValue := 0.0
	sampleCount := 0
	for y := bounds.Min.Y; y < bounds.Max.Y; y += stride {
		for x := bounds.Min.X; x < bounds.Max.X; x += stride {
			value := uploadHistogramSampleValue(img, x, y, dtype, channelIndices, channelsRequested)
			if sampleCount == 0 || value < minValue {
				minValue = value
			}
			if sampleCount == 0 || value > maxValue {
				maxValue = value
			}
			sampleCount++
		}
	}
	if sampleCount == 0 {
		return uploadHistogramResponse{}, errors.New("image histogram source has no sampled pixels")
	}
	counts := make([]int, binCount)
	valueRange := maxValue - minValue
	for y := bounds.Min.Y; y < bounds.Max.Y; y += stride {
		for x := bounds.Min.X; x < bounds.Max.X; x += stride {
			binIndex := 0
			if valueRange > 0 {
				value := uploadHistogramSampleValue(img, x, y, dtype, channelIndices, channelsRequested)
				binIndex = int(math.Floor(((value - minValue) / valueRange) * float64(binCount)))
				if binIndex < 0 {
					binIndex = 0
				} else if binIndex >= binCount {
					binIndex = binCount - 1
				}
			}
			counts[binIndex]++
		}
	}
	return uploadHistogramResponse{
		Bins:        binCount,
		DType:       dtype,
		Channels:    append([]int(nil), channelIndices...),
		Source:      "decoded-image",
		SampleCount: sampleCount,
		Histogram: uploadHistogramPayload{
			Bins:           counts,
			Edges:          uploadHistogramEdges(minValue, maxValue, binCount),
			Min:            minValue,
			Max:            maxValue,
			ChannelIndices: append([]int(nil), channelIndices...),
			TimeIndex:      timeIndex,
		},
	}, nil
}

// histogramForNiftiVolume counts the codes of a volume, of a large one evenly spread samples.
func histogramForNiftiVolume(volume *nifti.Volume, codes nifti.Range, binCount int) (uploadHistogramResponse, error) {
	counts, sampleCount := make([]int, binCount), 0
	stride := int64(uploadScalarVolumeHistogramStride(int(volume.VolumeBytes() / int64(volume.BytesPerVoxel))))
	next := int64(0)
	err := volume.Codes(func(first int64, values []float64) {
		for ; next < first+int64(len(values)); next += stride {
			value := values[next-first]
			if !numberIsFinite(value) {
				continue
			}
			bin := 0
			if codes.Max > codes.Min {
				bin = clampInt(int((value-codes.Min)/(codes.Max-codes.Min)*float64(binCount)), 0, binCount-1)
			}
			counts[bin]++
			sampleCount++
		}
	})
	if err != nil {
		return uploadHistogramResponse{}, err
	}
	if sampleCount == 0 {
		return uploadHistogramResponse{}, errors.New("scalar volume histogram source has no sampled voxels")
	}
	channels := []int{volume.Channel}
	return uploadHistogramResponse{
		Bins:        binCount,
		DType:       volume.DType,
		Channels:    channels,
		Source:      "scalar-volume",
		SampleCount: sampleCount,
		Histogram: uploadHistogramPayload{
			Bins:           counts,
			Edges:          uploadHistogramEdges(codes.Min, codes.Max, binCount),
			Min:            codes.Min,
			Max:            codes.Max,
			ChannelIndices: channels,
			TimeIndex:      volume.Time,
		},
	}, nil
}

func uploadScalarVolumeHistogramStride(voxelCount int) int {
	if voxelCount <= uploadHistogramMaxSamples {
		return 1
	}
	stride := int(math.Ceil(float64(voxelCount) / float64(uploadHistogramMaxSamples)))
	if stride < 1 {
		return 1
	}
	return stride
}

func uploadHistogramStride(bounds image.Rectangle) int {
	pixelCount := int64(bounds.Dx()) * int64(bounds.Dy())
	if pixelCount <= uploadHistogramMaxSamples {
		return 1
	}
	stride := int(math.Ceil(math.Sqrt(float64(pixelCount) / float64(uploadHistogramMaxSamples))))
	if stride < 1 {
		return 1
	}
	return stride
}

func uploadHistogramEdges(minValue float64, maxValue float64, binCount int) []float64 {
	edges := make([]float64, binCount+1)
	rangeMax := maxValue
	if rangeMax <= minValue {
		rangeMax = minValue + 1
	}
	for index := range edges {
		edges[index] = minValue + (rangeMax-minValue)*float64(index)/float64(binCount)
	}
	return edges
}

func uploadHistogramSampleValue(img image.Image, x int, y int, dtype string, channelIndices []int, channelsRequested bool) float64 {
	model := img.ColorModel()
	switch model {
	case color.Gray16Model:
		return float64(color.Gray16Model.Convert(img.At(x, y)).(color.Gray16).Y)
	case color.Alpha16Model:
		return float64(color.Alpha16Model.Convert(img.At(x, y)).(color.Alpha16).A)
	case color.GrayModel:
		return float64(color.GrayModel.Convert(img.At(x, y)).(color.Gray).Y)
	case color.AlphaModel:
		return float64(color.AlphaModel.Convert(img.At(x, y)).(color.Alpha).A)
	}
	r, g, b, _ := img.At(x, y).RGBA()
	scale := 1.0
	if dtype != "uint16" {
		scale = 1.0 / 257.0
	}
	components := [3]float64{float64(r) * scale, float64(g) * scale, float64(b) * scale}
	if channelsRequested && len(channelIndices) > 0 {
		total := 0.0
		used := 0
		for _, channel := range channelIndices {
			if channel >= 0 && channel < len(components) {
				total += components[channel]
				used++
			}
		}
		if used > 0 {
			return total / float64(used)
		}
	}
	return components[0]*0.299 + components[1]*0.587 + components[2]*0.114
}

func uploadHistogramDefaultChannels(img image.Image) []int {
	if uploadHistogramScalarImage(img) {
		return []int{0}
	}
	return []int{0, 1, 2}
}

func uploadHistogramScalarImage(img image.Image) bool {
	if img == nil || img.ColorModel() == nil {
		return false
	}
	switch img.ColorModel() {
	case color.GrayModel, color.Gray16Model, color.AlphaModel, color.Alpha16Model:
		return true
	default:
		return false
	}
}

func uploadHistogramDType(img image.Image) string {
	if img == nil || img.ColorModel() == nil {
		return "uint8"
	}
	switch img.ColorModel() {
	case color.Gray16Model, color.Alpha16Model, color.RGBA64Model, color.NRGBA64Model:
		return "uint16"
	default:
		return "uint8"
	}
}

// handleGetUploadHistogramService obtains volume calibration from the original
// source. A display pyramid or Go's first-page decoder cannot be semantic
// authority for C/T/Z selection.
func (deps ServerDeps) handleGetUploadHistogramService(w http.ResponseWriter, r *http.Request) {
	authorization, ok := deps.authorizeUploadServingRequest(w, r)
	if !ok {
		return
	}
	scope, scopePresent, scopeErr := exactRawQueryValue(
		r.URL.Query(),
		[]string{"scope"},
		"histogram scope",
	)
	if scopeErr != nil {
		writeError(w, http.StatusBadRequest, scopeErr)
		return
	}
	operation := opHistogram
	if scopePresent {
		if scope != "volume" {
			writeError(w, http.StatusBadRequest, errors.New("histogram scope must be volume when supplied"))
			return
		}
		operation = opVolumeHistogram
	}
	source, ok := deps.resolveImageSource(w, r, authorization, operation)
	if !ok {
		return
	}
	service, record, path := deps.imageService(), source.record, source.path
	if !scopePresent {
		if source.reader == readerGo {
			deps.writeNativeUploadHistogram(w, r, authorization.root, source)
			return
		}
		sourceInfo, timeCount, channelCount, depth, authorityErr :=
			deps.sourceImageServiceViewerInfo(r.Context(), path)
		if authorityErr != nil {
			writeImageSourceAuthorityError(w, r, authorityErr)
			return
		}
		viewer, _ := jsonObject(sourceInfo["viewer"])
		renderPolicy, _ := viewer["render_policy"].(string)
		if source.format == formatTIFF &&
			timeCount == 1 && channelCount <= 4 && depth == 1 && renderPolicy == "display" {
			deps.writeNativeUploadHistogram(w, r, authorization.root, source)
			return
		}
		selectedChannels, timeIndex, selectionErr :=
			parseExactDisplayHistogramSelection(r, channelCount, timeCount)
		if selectionErr != nil {
			writeError(w, http.StatusBadRequest, selectionErr)
			return
		}
		bins := parseUploadHistogramBins(r)
		query := url.Values{
			"path":     {path},
			"bins":     {strconv.Itoa(bins)},
			"scope":    {"display"},
			"channels": {joinIntCSV(selectedChannels)},
			"t":        {strconv.Itoa(timeIndex)},
		}
		core, err := service.getJSON(r.Context(), "/histogram", query)
		if err != nil {
			writeImageSourceAuthorityError(w, r, err)
			return
		}
		mapped, err := mapImageServiceDisplayHistogram(
			core,
			record.FileID,
			bins,
			selectedChannels,
			timeIndex,
		)
		if err != nil {
			writeImageSourceAuthorityError(w, r, service.failed("sent an answer that cannot be used", err))
			return
		}
		writeJSON(w, http.StatusOK, mapped)
		return
	}
	bins := parseUploadHistogramBins(r)
	channelIdx, err := parseExactHistogramChannel(r)
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	timeIdx, err := parseExactScalarIndex(r, []string{"t", "time", "timepoint"})
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	_, timeCount, channelCount, _, authorityErr := deps.sourceImageServiceViewerInfo(
		r.Context(),
		path,
	)
	if authorityErr != nil {
		writeImageSourceAuthorityError(w, r, authorityErr)
		return
	}
	if channelIdx >= channelCount || timeIdx >= timeCount {
		writeError(w, http.StatusBadRequest, errors.New("histogram channel/time selection is out of range"))
		return
	}
	core, err := service.getJSON(r.Context(), "/histogram", url.Values{
		"path":    {path},
		"bins":    {strconv.Itoa(bins)},
		"channel": {strconv.Itoa(channelIdx)},
		"t":       {strconv.Itoa(timeIdx)},
		"scope":   {"volume"},
	})
	if err != nil {
		writeImageSourceAuthorityError(w, r, err)
		return
	}
	mapped, err := mapImageServiceHistogram(
		core,
		record.FileID,
		strings.TrimSpace(record.SHA256),
		channelIdx,
		timeIdx,
		bins,
	)
	if err != nil {
		writeImageSourceAuthorityError(w, r, service.failed("sent an answer that cannot be used", err))
		return
	}
	writeJSON(w, http.StatusOK, mapped)
}

func parseExactDisplayHistogramSelection(
	r *http.Request,
	channelCount int,
	timeCount int,
) ([]int, int, error) {
	if r == nil || channelCount <= 0 || timeCount <= 0 {
		return nil, 0, errors.New("display histogram source axes are invalid")
	}
	rawChannels, channelsPresent, err := exactRawQueryValue(
		r.URL.Query(),
		[]string{"channels"},
		"histogram channels selector",
	)
	if err != nil {
		return nil, 0, err
	}
	channels := make([]int, 0, channelCount)
	if !channelsPresent {
		for channel := 0; channel < channelCount; channel++ {
			channels = append(channels, channel)
		}
	} else {
		seen := make(map[int]struct{}, channelCount)
		for _, part := range strings.Split(rawChannels, ",") {
			channel, parseErr := parseExactNonNegativeDecimal(
				strings.TrimSpace(part),
				"histogram channel index",
			)
			if parseErr != nil || channel >= channelCount {
				return nil, 0, errors.New("histogram channel selection is out of range")
			}
			if _, duplicate := seen[channel]; duplicate {
				return nil, 0, errors.New("duplicate histogram channel index")
			}
			seen[channel] = struct{}{}
			channels = append(channels, channel)
		}
		if len(channels) == 0 {
			return nil, 0, errors.New("histogram channel selection is empty")
		}
	}
	timeIndex, err := parseExactScalarIndex(r, []string{"t", "time", "timepoint"})
	if err != nil || timeIndex >= timeCount {
		return nil, 0, errors.New("histogram time selection is out of range")
	}
	return channels, timeIndex, nil
}

func joinIntCSV(values []int) string {
	parts := make([]string, len(values))
	for index, value := range values {
		parts[index] = strconv.Itoa(value)
	}
	return strings.Join(parts, ",")
}

func parseExactHistogramChannel(r *http.Request) (int, error) {
	value, err := parseExactScalarIndex(r, []string{"channel", "c"})
	if err != nil {
		return 0, err
	}
	if r == nil {
		return value, nil
	}
	rawChannels, channelsPresent, channelsErr := exactRawQueryValue(
		r.URL.Query(),
		[]string{"channels"},
		"histogram channels selector",
	)
	if channelsErr != nil {
		return 0, channelsErr
	}
	if !channelsPresent {
		return value, nil
	}
	if _, present, aliasErr := exactRawQueryValue(
		r.URL.Query(),
		[]string{"channel", "c"},
		"histogram channel index",
	); aliasErr != nil || present {
		if aliasErr != nil {
			return 0, aliasErr
		}
		return 0, errors.New("histogram channel must use one unambiguous selector")
	}
	if strings.Contains(rawChannels, ",") {
		return 0, errors.New("volume histogram requires exactly one channel")
	}
	return parseExactNonNegativeDecimal(rawChannels, "histogram channel index")
}
