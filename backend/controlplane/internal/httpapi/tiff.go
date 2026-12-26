package httpapi

import (
	"net/http"
	"strconv"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/tiffmeta"
)

func selectOMEPlane(meta *tiffmeta.OME, transform uploadPreviewTransform, request ...*http.Request) tiffmeta.Plane {
	selection := tiffmeta.Plane{
		T: 0,
		Z: positiveIntOr(meta.SizeZ, 1) / 2,
		C: meta.DefaultChannel(),
	}
	if len(transform.Channels) > 0 {
		selection.C = transform.Channels[0]
	}
	if len(request) > 0 && request[0] != nil {
		query := request[0].URL.Query()
		selection.T = parseNonNegativeInt(query.Get("t"), selection.T)
		selection.Z = parseNonNegativeInt(query.Get("z"), selection.Z)
		if raw := strings.TrimSpace(query.Get("channel")); raw != "" {
			selection.C = parseNonNegativeInt(raw, selection.C)
		} else if raw := strings.TrimSpace(query.Get("c")); raw != "" {
			selection.C = parseNonNegativeInt(raw, selection.C)
		}
	}
	selection.T = clampInt(selection.T, 0, positiveIntOr(meta.SizeT, 1)-1)
	selection.Z = clampInt(selection.Z, 0, positiveIntOr(meta.SizeZ, 1)-1)
	selection.C = clampInt(selection.C, 0, positiveIntOr(meta.SizeC, 1)-1)
	return selection
}

func omeChannelColorPayload(colors []string) []map[string]any {
	payload := make([]map[string]any, len(colors))
	for index, hex := range colors {
		payload[index] = map[string]any{
			"index": index,
			"hex":   hex,
			"rgb":   hexToRGBTriplet(hex),
		}
	}
	return payload
}

func hexToRGBTriplet(hex string) []int {
	normalized := strings.TrimPrefix(strings.TrimSpace(hex), "#")
	if len(normalized) != 6 {
		return []int{255, 255, 255}
	}
	value, err := strconv.ParseUint(normalized, 16, 32)
	if err != nil {
		return []int{255, 255, 255}
	}
	return []int{int((value >> 16) & 0xff), int((value >> 8) & 0xff), int(value & 0xff)}
}
