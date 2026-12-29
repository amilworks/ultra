package httpapi

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
)

// Special-format registry (Go side). Mirrors backend/shared/special_formats.json and
// the Python registry (imaging/special_formats.py); special_formats_parity_test.go
// asserts this matches the shared JSON. These are formats that are directory/archive
// shaped or need a non-default serving backend.
//
// TEMPLATE — to add a special format: append a row here, mirror it in the shared JSON +
// the Python registry, and wire its serve backend. Detection is by extension (incl.
// series-suffixed names like "scan.zarr_3") OR, for directory formats, by marker files.
type specialFormat struct {
	ID           string
	Extensions   []string      // lowercase, with leading dot
	Shape        string        // "file" | "directory" | "archive"
	DirMarkers   [][]dirMarker // for directory formats: all files of any one set must be there
	Serve        string        // "ngff" | "libbioimage" | "transcode"
	ResourceKind string        // "image" | ...
}

// dirMarker is a file of a directory format, named from the root. If it has NeedsListAt, its name does not
// say enough: it must be JSON of at most MaxBytes with a non-empty list at one of these key paths.
type dirMarker struct {
	File        string
	NeedsListAt []string
	MaxBytes    int64
}

var specialFormats = []specialFormat{
	{
		ID:         "ome-zarr",
		Extensions: []string{".ome.zarr", ".zarr"},
		Shape:      "directory",
		DirMarkers: [][]dirMarker{
			{{File: ".zattrs"}, {File: ".zgroup"}},
			// Zarr v3: every group and array has a zarr.json, but only an image lists multiscales, and
			// only a plate wells.
			{{
				File: "zarr.json",
				NeedsListAt: []string{
					"attributes.ome.multiscales", "attributes.multiscales",
					"attributes.ome.plate.wells", "attributes.plate.wells",
				},
				MaxBytes: 8 << 20,
			}},
			// A file with several pictures, as bioformats2raw writes it.
			{{File: "zarr.json"}, {
				File:        "OME/zarr.json",
				NeedsListAt: []string{"attributes.ome.series", "attributes.series"},
				MaxBytes:    8 << 20,
			}},
		},
		Serve:        "ngff",
		ResourceKind: "image",
	},
}

// detectSpecialFormatByName matches a resource's name against the registry's extensions,
// tolerating a series/page suffix (e.g. "img.zarr_3").
func detectSpecialFormatByName(name string) *specialFormat {
	lower := strings.ToLower(strings.TrimSpace(name))
	for i := range specialFormats {
		for _, ext := range specialFormats[i].Extensions {
			if strings.HasSuffix(lower, ext) || strings.Contains(lower, ext+"_") {
				return &specialFormats[i]
			}
		}
	}
	return nil
}

// detectSpecialFormatByDir matches a directory against directory-format marker files
// (e.g. an OME-Zarr group has .zattrs + .zgroup at its root, or a zarr.json in Zarr v3).
func detectSpecialFormatByDir(path string) *specialFormat {
	info, err := os.Stat(path)
	if err != nil || !info.IsDir() {
		return nil
	}
	for i := range specialFormats {
		sf := &specialFormats[i]
		if sf.Shape != "directory" {
			continue
		}
		for _, markers := range sf.DirMarkers {
			all := true
			for _, marker := range markers {
				if !marker.isIn(path) {
					all = false
					break
				}
			}
			if all {
				return sf
			}
		}
	}
	return nil
}

// pythonNumbers matches the bare NaN and Infinity that Python's json module, and so zarr-python,
// writes although JSON has neither. It also matches whole strings, to leave such words in them alone.
var pythonNumbers = regexp.MustCompile(`"(?:[^"\\]|\\.)*"|-?Infinity|NaN`)

// dirMarkerAnswers keeps what a file answered until it changes: a list of resources asks for
// every row, and whoever uploaded the file decides how much there is to read.
var dirMarkerAnswers = newBoundedDerivativeCache[bool](maxDerivativeCacheEntries)

// isIn reports whether directory has the marker. A file with NeedsListAt is read as
// what it is, part of an upload: no link is followed, and nothing is read past MaxBytes.
func (marker dirMarker) isIn(directory string) bool {
	path := filepath.Join(directory, marker.File)
	if len(marker.NeedsListAt) == 0 {
		_, err := os.Stat(path)
		return err == nil
	}
	file, generation, err := openRegularNoFollow(path)
	if err != nil {
		return false
	}
	defer file.Close()
	if generation.SizeBytes > marker.MaxBytes {
		return false
	}
	key := fmt.Sprint(marker.NeedsListAt, generationCacheKey(path, generation))
	if answer, known := dirMarkerAnswers.get(key); known {
		return answer
	}
	text, err := io.ReadAll(io.LimitReader(file, marker.MaxBytes))
	if err != nil {
		return false
	}
	if !json.Valid(text) {
		text = pythonNumbers.ReplaceAllFunc(text, func(found []byte) []byte {
			if found[0] == '"' {
				return found
			}
			return []byte("null")
		})
	}
	answer := slices.ContainsFunc(marker.NeedsListAt, func(keys string) bool {
		return jsonHasListAt(text, strings.Split(keys, "."))
	})
	dirMarkerAnswers.put(key, answer)
	return answer
}

// jsonHasListAt takes objects apart as maps, because struct fields also match keys in another case.
func jsonHasListAt(document json.RawMessage, keys []string) bool {
	for _, key := range keys {
		var object map[string]json.RawMessage
		if json.Unmarshal(document, &object) != nil {
			return false
		}
		document = object[key]
	}
	var list []json.RawMessage
	return json.Unmarshal(document, &list) == nil && len(list) > 0
}

// specialFormatForResource resolves the special format of a resource by name first, then
// (for unresolved names) by probing the on-disk directory markers.
func specialFormatForResource(record resourceRecord, path string) *specialFormat {
	if sf := detectSpecialFormatByName(record.OriginalName); sf != nil {
		return sf
	}
	return detectSpecialFormatByDir(path)
}

// servesViaNgff reports whether a resource should be served by the ngff-service.
func (deps ServerDeps) servesViaNgff(record resourceRecord, path string) bool {
	if strings.TrimSpace(deps.NgffServiceURL) == "" {
		return false
	}
	sf := specialFormatForResource(record, path)
	return sf != nil && sf.Serve == "ngff"
}

// ngffServiceUnavailable reports whether a resource REQUIRES the ngff-service — it is an
// ngff-served special format (e.g. an OME-Zarr directory bundle) — but the service is not
// configured for this control plane. Such a resource must NOT fall through to libbioimage,
// which can only return a confusing empty (0,0,0) region for a directory store; callers should
// surface a clear, actionable error instead.
func (deps ServerDeps) ngffServiceUnavailable(record resourceRecord, path string) bool {
	if strings.TrimSpace(deps.NgffServiceURL) != "" {
		return false
	}
	sf := specialFormatForResource(record, path)
	return sf != nil && sf.Serve == "ngff"
}

var errNgffServiceNotConfigured = errors.New(
	"this resource is an OME-Zarr served by the ngff-service, which is not configured for this " +
		"control plane (set ULTRA_CONTROL_NGFF_SERVICE_URL); it cannot be rendered via libbioimage",
)

// ngffDeps returns a copy of deps with ImageServiceURL pointed at the ngff-service, so
// the existing proxy helpers (cache, backpressure, fallback) route to it unchanged.
func (deps ServerDeps) ngffDeps() ServerDeps {
	d := deps
	d.ImageServiceURL = deps.NgffServiceURL
	return d
}
