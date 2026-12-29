package httpapi

import (
	"encoding/binary"
	"encoding/json"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/coarse"
)

const lensGroupFile = "zarr.json"

// metadataFile is the text of a metadata file, or empty if the path leads to something else.
func (picture *lensPicture) metadataFile(path string) (string, error) {
	if path != lensGroupFile && !strings.HasSuffix(path, "/"+lensGroupFile) {
		return "", nil
	}
	own := lensRuleFor(picture.facts.Semantics)
	for _, rule := range [...]coarse.Rule{own, coarse.Average, coarse.MostFrequent} {
		files, err := picture.metadata(rule)
		if text := files[path]; err != nil || text != "" {
			return text, err
		}
	}
	return "", nil
}

// metadata describes the picture as OME-Zarr 0.5, with the coarser levels for one rule. It says how
// they were made and where they lie if that is known, which it is not for most files that have
// their own.
func (picture *lensPicture) metadata(rule coarse.Rule) (map[string]string, error) {
	type object = map[string]any
	axes := []object{
		{"name": "t", "type": "time"},
		{"name": "c", "type": "channel"},
		{"name": "z", "type": "space"},
		{"name": "y", "type": "space"},
		{"name": "x", "type": "space"},
	}
	step := 1.0
	if time := picture.facts.Time; time != nil {
		step = time.Step
		axes[0]["unit"] = time.Unit
	}
	for axis, unit := range picture.units {
		if unit != "" {
			axes[4-axis]["unit"] = unit
		}
	}
	levels := picture.levels(rule)
	files := make(map[string]string, len(levels)+1)
	datasets := make([]object, len(levels))
	isKnown := !picture.hasLevels(rule) || picture.isAveraged
	for i, level := range levels {
		scale, shift := [5]float64{step, 1}, [5]float64{}
		for axis, distance := range picture.spacing {
			scale[4-axis] = distance * level.scale[axis]
			shift[4-axis] = distance * (level.scale[axis] - 1) / 2
		}
		transforms := []object{{"type": "scale", "scale": scale}}
		if i > 0 && isKnown {
			transforms = append(transforms, object{"type": "translation", "translation": shift})
		}
		datasets[i] = object{"path": level.path, "coordinateTransformations": transforms}
		array, err := json.Marshal(picture.arrayMetadata(level))
		if err != nil {
			return nil, err
		}
		files[level.path+"/"+lensGroupFile] = string(array)
	}
	for _, level := range picture.across() {
		array, err := json.Marshal(picture.arrayMetadata(level))
		if err != nil {
			return nil, err
		}
		files[level.path+"/"+lensGroupFile] = string(array)
	}
	multiscale := object{"axes": axes, "datasets": datasets}
	if len(levels) > 1 && isKnown {
		if picture.hasLevels(rule) {
			rule = coarse.Average
		}
		multiscale["type"] = lensRules[rule]
	}
	// What the file says of its channels is in the document. OME-Zarr has "omero" for it, but asks there for a
	// window and a colour of each channel, which nobody knows of most files.
	group, err := json.Marshal(object{
		"zarr_format": 3, "node_type": "group",
		"attributes": object{"ome": object{"version": "0.5", "multiscales": []object{multiscale}}},
	})
	files[lensGroupFile] = string(group)
	return files, err
}

func (picture *lensPicture) arrayMetadata(level lensLevel) map[string]any {
	type object = map[string]any
	endian := "little"
	if level.factor == nil && picture.order == binary.BigEndian {
		endian = "big"
	}
	return object{
		"zarr_format":        3,
		"node_type":          "array",
		"shape":              level.shape,
		"data_type":          picture.number.String(),
		"chunk_grid":         object{"name": "regular", "configuration": object{"chunk_shape": level.chunk}},
		"chunk_key_encoding": object{"name": "default", "configuration": object{"separator": "/"}},
		"codecs":             []object{{"name": "bytes", "configuration": object{"endian": endian}}},
		"fill_value":         0,
		"dimension_names":    []string{"t", "c", "z", "y", "x"},
		"attributes":         object{},
	}
}
