package httpapi

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"slices"
	"strings"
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
