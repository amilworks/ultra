package httpapi

import (
	"fmt"
	"net/http"
	"net/url"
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

func exactRawQueryValue(
	query url.Values,
	aliases []string,
	label string,
) (raw string, present bool, err error) {
	for _, alias := range aliases {
		values, exists := query[alias]
		if !exists {
			continue
		}
		if present || len(values) != 1 {
			return "", false, fmt.Errorf("%s must be supplied exactly once", label)
		}
		present = true
		raw = strings.TrimSpace(values[0])
		if raw == "" {
			return "", false, fmt.Errorf("%s must not be empty", label)
		}
	}
	return raw, present, nil
}

func parseExactNonNegativeDecimal(raw, label string) (int, error) {
	if raw == "" {
		return 0, fmt.Errorf("%s must be a non-negative integer", label)
	}
	for _, char := range raw {
		if char < '0' || char > '9' {
			return 0, fmt.Errorf("%s must be a non-negative integer", label)
		}
	}
	value, err := strconv.ParseUint(raw, 10, 64)
	maxInt := uint64(^uint(0) >> 1)
	if err != nil || value > maxInt {
		return 0, fmt.Errorf("%s must be a non-negative integer", label)
	}
	return int(value), nil
}

func parseExactScalarIndex(r *http.Request, aliases []string) (int, error) {
	if r == nil {
		return 0, nil
	}
	label := "scalar volume " + strings.Join(aliases, "/") + " index"
	raw, present, err := exactRawQueryValue(r.URL.Query(), aliases, label)
	if err != nil || !present {
		return 0, err
	}
	return parseExactNonNegativeDecimal(raw, label)
}
