package httpapi

import (
	"mime"
	"net/http"
	"path/filepath"
	"strings"
)

func uploadChannelCount(contentType string) int {
	normalized := strings.ToLower(strings.TrimSpace(contentType))
	switch normalized {
	case "image/gif", "image/jpeg", "image/png", "image/webp", "image/bmp":
		return 3
	default:
		if strings.HasPrefix(normalized, "image/") {
			return 3
		}
		return 1
	}
}

func uploadNeedsBrowserPNG(originalName string, contentType string) bool {
	return isTIFFUpload(originalName, contentType)
}

func uploadRequestNeedsBrowserPNG(originalName string, contentType string, r *http.Request) bool {
	if uploadNeedsBrowserPNG(originalName, contentType) {
		return true
	}
	if r == nil {
		return false
	}
	query := r.URL.Query()
	if strings.TrimSpace(query.Get("channels")) != "" ||
		strings.TrimSpace(query.Get("window_min")) != "" ||
		strings.TrimSpace(query.Get("window_max")) != "" ||
		strings.TrimSpace(query.Get("gamma")) != "" {
		return true
	}
	if parseBoolQuery(query.Get("negative")) {
		return true
	}
	enhancement := strings.TrimSpace(query.Get("enhancement"))
	return enhancement != "" && !strings.EqualFold(enhancement, "d") && !strings.EqualFold(enhancement, "dynamic")
}

func uploadNameParts(base string) (string, string) {
	if fileID, originalName, ok := strings.Cut(base, "__"); ok {
		return fileID, originalName
	}
	ext := filepath.Ext(base)
	return strings.TrimSuffix(base, ext), base
}

func contentTypeForUpload(originalName string, hint string) string {
	if isTIFFUpload(originalName, hint) {
		return "image/tiff"
	}
	if isNiftiUpload(originalName, hint) {
		return "application/x-nifti"
	}
	extensionType := mime.TypeByExtension(strings.ToLower(filepath.Ext(originalName)))
	hint = strings.TrimSpace(hint)
	if hint == "" || hint == "application/octet-stream" {
		if extensionType != "" {
			return extensionType
		}
	}
	if hint != "" {
		return hint
	}
	return "application/octet-stream"
}

// mayHoldImage reports whether it is worth asking the image service about a file. Drawings (SVG) are images without
// pixels.
func mayHoldImage(originalName string, contentType string) bool {
	kind, known := uploadContent(originalName, contentType)
	return !known || kind == "image" && !strings.HasPrefix(contentType, "image/svg")
}

// isPlainFileUpload reports whether the file holds something that only other programs open: a spreadsheet, packed
// files, sound, a mesh or a font.
func isPlainFileUpload(originalName string, contentType string) bool {
	normalizedType := strings.ToLower(strings.TrimSpace(strings.Split(contentType, ";")[0]))
	switch normalizedType {
	case "application/vnd.ms-excel", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
		"application/zip", "application/gzip", "application/x-gzip", "application/x-tar", "application/x-bzip2",
		"application/x-xz", "application/zstd", "application/x-7z-compressed", "application/vnd.rar":
		return true
	}
	if family, _, _ := strings.Cut(normalizedType, "/"); family == "audio" || family == "model" || family == "font" {
		return true
	}
	switch strings.ToLower(filepath.Ext(strings.TrimSpace(originalName))) {
	case ".xls", ".xlsx", ".ods",
		".zip", ".gz", ".tgz", ".tar", ".bz2", ".xz", ".zst", ".7z", ".rar",
		".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".aif", ".aiff",
		".stl", ".obj", ".ply", ".glb", ".gltf", ".3mf", ".fbx",
		".ttf", ".otf", ".woff", ".woff2":
		return true
	}
	return false
}

func isBinaryDocumentUpload(originalName string, contentType string) bool {
	normalizedType := strings.ToLower(strings.TrimSpace(strings.Split(contentType, ";")[0]))
	switch normalizedType {
	case "application/pdf",
		"application/msword",
		"application/vnd.openxmlformats-officedocument.wordprocessingml.document",
		"application/vnd.ms-powerpoint",
		"application/vnd.openxmlformats-officedocument.presentationml.presentation":
		return true
	}
	switch strings.ToLower(filepath.Ext(strings.TrimSpace(originalName))) {
	case ".pdf", ".ppt", ".pptx", ".doc", ".docx":
		return true
	}
	return false
}

// isTabularUpload reports whether the file is a delimited table (CSV/TSV) that
// the text/data viewer should open as a table.
func isTabularUpload(originalName string, contentType string) bool {
	if strings.Contains(strings.ToLower(contentType), "csv") || strings.Contains(strings.ToLower(contentType), "tab-separated") {
		return true
	}
	switch strings.ToLower(filepath.Ext(originalName)) {
	case ".csv", ".tsv":
		return true
	}
	return false
}

// isTextDocumentUpload reports whether the file is a human-readable text/data
// document (JSON/YAML/XML/Markdown/plain text/logs) that the text viewer renders.
// Detection leans on the extension first because chunked uploads frequently
// persist "application/octet-stream" as the content type.
func isTextDocumentUpload(originalName string, contentType string) bool {
	normalizedType := strings.ToLower(strings.TrimSpace(contentType))
	switch {
	case strings.HasPrefix(normalizedType, "text/"):
		return true
	case normalizedType == "application/json" || strings.HasSuffix(normalizedType, "+json"):
		return true
	case normalizedType == "application/xml" || strings.HasSuffix(normalizedType, "+xml"):
		return true
	case normalizedType == "application/x-yaml" || normalizedType == "application/yaml":
		return true
	}
	switch strings.ToLower(filepath.Ext(originalName)) {
	case ".json", ".jsonl", ".ndjson", ".geojson",
		".yaml", ".yml",
		".xml", ".xsd", ".xslt",
		".md", ".markdown", ".mdx",
		".txt", ".text", ".log",
		".ini", ".toml", ".cfg", ".conf", ".properties", ".env":
		return true
	}
	return false
}

func isOmeTIFFName(originalName string) bool {
	lowerName := strings.ToLower(strings.TrimSpace(originalName))
	return strings.HasSuffix(lowerName, ".ome.tif") || strings.HasSuffix(lowerName, ".ome.tiff")
}

func isTIFFUpload(originalName string, contentType string) bool {
	normalizedType := strings.ToLower(strings.TrimSpace(contentType))
	if normalizedType == "image/tiff" || normalizedType == "image/tif" {
		return true
	}
	lowerName := strings.ToLower(strings.TrimSpace(originalName))
	return strings.HasSuffix(lowerName, ".tif") || strings.HasSuffix(lowerName, ".tiff")
}

func isNiftiUpload(originalName string, contentType string) bool {
	normalizedType := strings.ToLower(strings.TrimSpace(contentType))
	if normalizedType == "application/x-nifti" || normalizedType == "image/x-nifti" {
		return true
	}
	lowerName := strings.ToLower(strings.TrimSpace(originalName))
	return strings.HasSuffix(lowerName, ".nii") || strings.HasSuffix(lowerName, ".nii.gz") || strings.HasSuffix(lowerName, ".nifti")
}

// isVideoUpload reports whether a resource is a video (rendered client-side with
// a <video> poster, not a server-side still).
func isVideoUpload(originalName string, contentType string) bool {
	if strings.HasPrefix(strings.ToLower(strings.TrimSpace(contentType)), "video/") {
		return true
	}
	switch strings.ToLower(filepath.Ext(originalName)) {
	case ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv", ".flv", ".ogv":
		return true
	}
	return false
}
