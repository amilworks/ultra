package httpapi

import (
	"net/http"
	"strconv"
	"strings"
)

func parseUploadScalarChannelIndex(r *http.Request) int {
	if r == nil {
		return 0
	}
	query := r.URL.Query()
	for _, key := range []string{"channel", "c"} {
		raw := strings.TrimSpace(query.Get(key))
		if raw == "" {
			continue
		}
		value, err := strconv.Atoi(raw)
		if err == nil && value >= 0 {
			return value
		}
	}
	for _, part := range strings.Split(query.Get("channels"), ",") {
		value, err := strconv.Atoi(strings.TrimSpace(part))
		if err == nil && value >= 0 {
			return value
		}
	}
	return 0
}

// parseUploadScalarTimeIndex reads the requested 4D timepoint (the NIfTI 4th
// dimension). Out-of-range values are clamped by the loader against the actual
// time count.
func parseUploadScalarTimeIndex(r *http.Request) int {
	if r == nil {
		return 0
	}
	query := r.URL.Query()
	for _, key := range []string{"t", "time", "timepoint"} {
		raw := strings.TrimSpace(query.Get(key))
		if raw == "" {
			continue
		}
		value, err := strconv.Atoi(raw)
		if err == nil && value >= 0 {
			return value
		}
	}
	return 0
}

func parseUploadHistogramBins(r *http.Request) int {
	raw := strings.TrimSpace(r.URL.Query().Get("bins"))
	if raw == "" {
		return uploadHistogramDefaultBins
	}
	bins, err := strconv.Atoi(raw)
	if err != nil {
		return uploadHistogramDefaultBins
	}
	if bins < uploadHistogramMinBins {
		return uploadHistogramMinBins
	}
	if bins > uploadHistogramMaxBins {
		return uploadHistogramMaxBins
	}
	return bins
}

func parseUploadHistogramChannels(raw string, fallback []int) ([]int, bool) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return append([]int(nil), fallback...), false
	}
	seen := map[int]bool{}
	channels := []int{}
	for _, part := range strings.Split(raw, ",") {
		channel, err := strconv.Atoi(strings.TrimSpace(part))
		if err != nil || channel < 0 || channel > 3 || seen[channel] {
			continue
		}
		seen[channel] = true
		channels = append(channels, channel)
	}
	if len(channels) == 0 {
		return append([]int(nil), fallback...), false
	}
	return channels, true
}

func parseUploadHistogramTimeIndex(r *http.Request) int {
	raw := strings.TrimSpace(r.URL.Query().Get("t"))
	if raw == "" {
		return 0
	}
	value, err := strconv.Atoi(raw)
	if err != nil || value < 0 {
		return 0
	}
	return value
}
