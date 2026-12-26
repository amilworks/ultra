package store

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func mergeResourceMetadata(existing domain.JSONMap, patch domain.JSONMap) domain.JSONMap {
	merged := domain.JSONMap{}
	if existing != nil {
		merged = cloneResourceMetadataValue(existing).(domain.JSONMap)
	}
	for key, value := range patch {
		// Scene frame calibration is one exact source-bound snapshot. Deep-merging a
		// newer calibration into an older one could retain a stale axis or scale, so
		// this reserved record is always replaced atomically.
		if key == "ultra_scene3d_calibration_v1" {
			merged[key] = cloneResourceMetadataValue(value)
			continue
		}
		// Viewer calibration is a versioned, SHA-bound snapshot, not an open-ended
		// metadata namespace. Preserve independently saved C/T entries only when
		// the patch names the same exact source SHA; each patched selection replaces
		// its prior snapshot atomically, while stale root/entry keys are discarded.
		if key == "ultra_viewer_calibration_v1" {
			merged[key] = mergeViewerCalibrationMetadata(merged[key], value)
			continue
		}
		patchMap, patchIsMap := resourceMetadataMap(value)
		if patchIsMap {
			if existingMap, existingIsMap := resourceMetadataMap(merged[key]); existingIsMap {
				merged[key] = mergeResourceMetadata(existingMap, patchMap)
			} else {
				merged[key] = cloneResourceMetadataValue(patchMap)
			}
			continue
		}
		merged[key] = cloneResourceMetadataValue(value)
	}
	return merged
}

func mergeViewerCalibrationMetadata(existing any, patch any) any {
	patchMap, patchOK := resourceMetadataMap(patch)
	if !patchOK {
		return cloneResourceMetadataValue(patch)
	}
	existingMap, existingOK := resourceMetadataMap(existing)
	patchSHA, patchSHAOK := patchMap["source_sha256"].(string)
	existingSHA, existingSHAOK := existingMap["source_sha256"].(string)
	if !existingOK || !patchSHAOK || !existingSHAOK || patchSHA == "" || patchSHA != existingSHA {
		return cloneResourceMetadataValue(patchMap)
	}
	patchSelections, patchSelectionsOK := resourceMetadataMap(patchMap["selections"])
	existingSelections, existingSelectionsOK := resourceMetadataMap(existingMap["selections"])
	if !patchSelectionsOK || !existingSelectionsOK {
		return cloneResourceMetadataValue(patchMap)
	}
	mergedSelections := cloneResourceMetadataValue(existingSelections).(domain.JSONMap)
	for key, value := range patchSelections {
		mergedSelections[key] = cloneResourceMetadataValue(value)
	}
	result := cloneResourceMetadataValue(patchMap).(domain.JSONMap)
	result["selections"] = mergedSelections
	return result
}

func validateViewerCalibrationPrecondition(
	resource domain.ResourceRecord,
	input domain.MergeResourceMetadataInput,
) error {
	if input.SelectionExpectedRevisions == nil {
		return nil
	}
	expectedSHA := strings.TrimSpace(input.ExpectedSourceSHA256)
	if expectedSHA == "" ||
		strings.TrimSpace(resource.SHA256) == "" ||
		expectedSHA != strings.TrimSpace(resource.SHA256) ||
		strings.TrimSpace(resource.Status) != "active" ||
		!resource.DeletedAt.IsZero() {
		return ErrConflict
	}
	patchCalibration, patchOK := resourceMetadataMap(
		input.Patch["ultra_viewer_calibration_v1"],
	)
	patchSHA, patchSHAOK := patchCalibration["source_sha256"].(string)
	if !patchOK || !patchSHAOK || strings.TrimSpace(patchSHA) != expectedSHA {
		return ErrConflict
	}
	existingCalibration, existingOK := resourceMetadataMap(
		resource.Metadata["ultra_viewer_calibration_v1"],
	)
	if existingOK {
		existingSHA, _ := existingCalibration["source_sha256"].(string)
		if strings.TrimSpace(existingSHA) != expectedSHA {
			return ErrConflict
		}
	}
	existingSelections, _ := resourceMetadataMap(existingCalibration["selections"])
	patchSelections, patchSelectionsOK := resourceMetadataMap(patchCalibration["selections"])
	if !patchSelectionsOK || len(input.SelectionExpectedRevisions) != len(patchSelections) {
		return ErrConflict
	}
	for selectionKey, expectedRevision := range input.SelectionExpectedRevisions {
		if expectedRevision < 0 {
			return ErrConflict
		}
		if _, patched := patchSelections[selectionKey]; !patched {
			return ErrConflict
		}
		revision := 0
		if existingSelection, ok := resourceMetadataMap(existingSelections[selectionKey]); ok {
			parsed, valid := resourceMetadataInteger(existingSelection["revision"])
			if !valid || parsed <= 0 {
				return ErrConflict
			}
			revision = parsed
		}
		if revision != expectedRevision {
			return ErrConflict
		}
	}
	return nil
}

func validateScene3dCalibrationPrecondition(
	resource domain.ResourceRecord,
	input domain.MergeResourceMetadataInput,
) error {
	if input.Scene3dExpectedRevision == nil {
		return nil
	}
	expectedRevision := *input.Scene3dExpectedRevision
	expectedSHA := strings.TrimSpace(input.ExpectedSourceSHA256)
	if expectedRevision < 0 ||
		expectedSHA == "" ||
		expectedSHA != strings.TrimSpace(resource.SHA256) ||
		strings.TrimSpace(resource.Status) != "active" ||
		!resource.DeletedAt.IsZero() {
		return ErrConflict
	}
	patch, patchOK := resourceMetadataMap(input.Patch["ultra_scene3d_calibration_v1"])
	patchSHA, patchSHAOK := patch["source_sha256"].(string)
	if !patchOK || !patchSHAOK || strings.TrimSpace(patchSHA) != expectedSHA {
		return ErrConflict
	}
	revision := 0
	if existing, ok := resourceMetadataMap(resource.Metadata["ultra_scene3d_calibration_v1"]); ok {
		existingSHA, _ := existing["source_sha256"].(string)
		parsed, valid := resourceMetadataInteger(existing["revision"])
		if strings.TrimSpace(existingSHA) != expectedSHA || !valid || parsed <= 0 {
			return ErrConflict
		}
		revision = parsed
	}
	if revision != expectedRevision {
		return ErrConflict
	}
	return nil
}

func resourceMetadataInteger(value any) (int, bool) {
	switch typed := value.(type) {
	case int:
		return typed, true
	case int64:
		if typed < int64(-int(^uint(0)>>1)-1) || typed > int64(int(^uint(0)>>1)) {
			return 0, false
		}
		return int(typed), true
	case float64:
		if typed != float64(int(typed)) {
			return 0, false
		}
		return int(typed), true
	default:
		return 0, false
	}
}

func resourceMetadataMap(value any) (domain.JSONMap, bool) {
	switch typed := value.(type) {
	case domain.JSONMap:
		return typed, true
	case map[string]any:
		out := make(domain.JSONMap, len(typed))
		for key, item := range typed {
			out[key] = item
		}
		return out, true
	default:
		return nil, false
	}
}

func cloneResourceMetadataValue(value any) any {
	switch typed := value.(type) {
	case nil:
		return nil
	case domain.JSONMap:
		out := make(domain.JSONMap, len(typed))
		for key, item := range typed {
			out[key] = cloneResourceMetadataValue(item)
		}
		return out
	case map[string]any:
		out := make(domain.JSONMap, len(typed))
		for key, item := range typed {
			out[key] = cloneResourceMetadataValue(item)
		}
		return out
	case []any:
		out := make([]any, len(typed))
		for index, item := range typed {
			out[index] = cloneResourceMetadataValue(item)
		}
		return out
	default:
		return typed
	}
}

func normalizeResourceTags(tags []string) []string {
	out := make([]string, 0, len(tags))
	seen := map[string]bool{}
	for _, tag := range tags {
		trimmed := strings.TrimSpace(tag)
		if trimmed == "" {
			continue
		}
		key := strings.ToLower(trimmed)
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, trimmed)
	}
	return out
}

func resourceTagKeys(tags []string) []string {
	normalized := normalizeResourceTags(tags)
	keys := make([]string, 0, len(normalized))
	for _, tag := range normalized {
		keys = append(keys, strings.ToLower(tag))
	}
	return keys
}

func resourceTagsFromMetadata(metadata domain.JSONMap) []string {
	if metadata == nil {
		return nil
	}
	switch tags := metadata["tags"].(type) {
	case []string:
		return normalizeResourceTags(tags)
	case []any:
		values := make([]string, 0, len(tags))
		for _, item := range tags {
			if text, ok := item.(string); ok {
				values = append(values, text)
			}
		}
		return normalizeResourceTags(values)
	case string:
		return normalizeResourceTags([]string{tags})
	default:
		return nil
	}
}

func resourceMetadataWithTags(metadata domain.JSONMap, tags []string) domain.JSONMap {
	normalized := normalizeResourceTags(tags)
	out := domain.JSONMap{}
	if metadata != nil {
		out = cloneResourceMetadataValue(metadata).(domain.JSONMap)
	}
	if len(normalized) == 0 {
		delete(out, "tags")
		delete(out, "tag_keys")
		return out
	}
	out["tags"] = append([]string(nil), normalized...)
	tagKeys := make([]string, 0, len(normalized))
	tagKeys = append(tagKeys, resourceTagKeys(normalized)...)
	out["tag_keys"] = tagKeys
	return out
}

func tagsForResource(resource domain.ResourceRecord) []string {
	if len(resource.Tags) > 0 {
		return normalizeResourceTags(resource.Tags)
	}
	return resourceTagsFromMetadata(resource.Metadata)
}

func resourceWithNormalizedTags(resource domain.ResourceRecord) domain.ResourceRecord {
	tags := tagsForResource(resource)
	resource.Tags = append([]string(nil), tags...)
	resource.Metadata = resourceMetadataWithTags(resource.Metadata, tags)
	return resource
}

func mergeResourceTags(existing []string, added []string) []string {
	merged := append([]string(nil), existing...)
	seen := map[string]bool{}
	for _, tag := range normalizeResourceTags(merged) {
		seen[strings.ToLower(tag)] = true
	}
	for _, tag := range normalizeResourceTags(added) {
		key := strings.ToLower(tag)
		if seen[key] {
			continue
		}
		seen[key] = true
		merged = append(merged, tag)
	}
	return normalizeResourceTags(merged)
}

func resourceSearchDocument(resource domain.ResourceRecord) string {
	parts := make([]string, 0, 16)
	appendSearchPart := func(value string) {
		trimmed := strings.TrimSpace(value)
		if trimmed != "" {
			parts = append(parts, strings.ToLower(trimmed))
		}
	}
	appendSearchPart(resource.ResourceID)
	appendSearchPart(resource.OriginalName)
	appendSearchPart(resource.SourceURI)
	appendSearchPart(resource.ContentType)
	appendSearchPart(resource.ResourceKind)
	appendSearchPart(resource.SourceType)
	appendSearchPart(resource.ProjectID)
	appendSearchPart(resource.SHA256)
	appendResourceMetadataSearchValues(resource.Metadata, appendSearchPart)
	return strings.Join(parts, "\n")
}

func appendResourceMetadataSearchValues(value any, appendSearchPart func(string)) {
	switch typed := value.(type) {
	case nil:
		return
	case string:
		appendSearchPart(typed)
	case bool:
		appendSearchPart(strconv.FormatBool(typed))
	case int:
		appendSearchPart(strconv.Itoa(typed))
	case int8:
		appendSearchPart(strconv.FormatInt(int64(typed), 10))
	case int16:
		appendSearchPart(strconv.FormatInt(int64(typed), 10))
	case int32:
		appendSearchPart(strconv.FormatInt(int64(typed), 10))
	case int64:
		appendSearchPart(strconv.FormatInt(typed, 10))
	case uint:
		appendSearchPart(strconv.FormatUint(uint64(typed), 10))
	case uint8:
		appendSearchPart(strconv.FormatUint(uint64(typed), 10))
	case uint16:
		appendSearchPart(strconv.FormatUint(uint64(typed), 10))
	case uint32:
		appendSearchPart(strconv.FormatUint(uint64(typed), 10))
	case uint64:
		appendSearchPart(strconv.FormatUint(typed, 10))
	case float32:
		appendSearchPart(strconv.FormatFloat(float64(typed), 'f', -1, 32))
	case float64:
		appendSearchPart(strconv.FormatFloat(typed, 'f', -1, 64))
	case domain.JSONMap:
		for _, item := range typed {
			appendResourceMetadataSearchValues(item, appendSearchPart)
		}
	case map[string]any:
		for _, item := range typed {
			appendResourceMetadataSearchValues(item, appendSearchPart)
		}
	case []string:
		for _, item := range typed {
			appendSearchPart(item)
		}
	case []any:
		for _, item := range typed {
			appendResourceMetadataSearchValues(item, appendSearchPart)
		}
	default:
		appendSearchPart(fmt.Sprint(typed))
	}
}

func normalizeResourceDescriptors(descriptors []string) []string {
	out := make([]string, 0, len(descriptors))
	seen := map[string]bool{}
	for _, descriptor := range descriptors {
		trimmed := strings.TrimSpace(descriptor)
		if trimmed == "" {
			continue
		}
		key := strings.ToLower(trimmed)
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, trimmed)
	}
	return out
}

func resourceMetadataFilterSpecs(filters []domain.ResourceMetadataFilter) []string {
	specs := make([]string, 0, len(filters))
	for _, filter := range filters {
		path := strings.TrimSpace(filter.Path)
		operator := strings.ToLower(strings.TrimSpace(filter.Operator))
		value := strings.TrimSpace(filter.Value)
		if path == "" || operator == "" {
			continue
		}
		specs = append(specs, path+":"+operator+":"+value)
	}
	return specs
}
