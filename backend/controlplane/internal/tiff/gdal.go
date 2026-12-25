package tiff

import (
	"io"
	"strconv"
)

// gdalScale returns what a sample stands for if GDAL has written it down, a library for maps. It is nil
// if the samples stand for themselves. The library has items for each sample of a pixel, such as
//
//	<GDALMetadata><Item name="SCALE" sample="0" role="scale">0.1</Item></GDALMetadata>
//
// The error is errMetadata if not all of them stand for the same.
func (parser *parser) gdalScale(metadata entry, channels int64) (*Scale, error) {
	// As with the descriptions of arrays, a small file must not have the same text read many times.
	if parser.texts += metadata.count; parser.texts > parser.file.size {
		return nil, errMetadata
	}
	items := newElements(io.NewSectionReader(parser.source, metadata.at, metadata.count))
	scales := make([]Scale, channels)
	for i := range scales {
		scales[i].Slope = 1
	}
	items.child(0)
	for items.child(1) {
		role := items.attribute("role")
		channel, err := strconv.Atoi(items.attribute("sample"))
		if err != nil || channel < 0 || channel >= len(scales) {
			continue // It is about the whole file, or about the opacity.
		}
		switch value := items.content(); role {
		case "scale":
			scales[channel].Slope, err = strconv.ParseFloat(value, 64)
		case "offset":
			scales[channel].Intercept, err = strconv.ParseFloat(value, 64)
		case "unittype":
			scales[channel].Unit = value
		}
		if err != nil {
			return nil, errMetadata
		}
	}
	if items.err != nil && items.err != errXML {
		return nil, items.err
	}
	scale := scales[0]
	for _, other := range scales {
		if items.err != nil || other != scale || other.Slope == 0 || !isFinite(other.Slope) || !isFinite(other.Intercept) {
			return nil, errMetadata
		}
	}
	if len(scale.Unit) > maxUnit {
		scale.Unit = ""
	}
	if scale == (Scale{Slope: 1}) {
		return nil, nil
	}
	return &scale, nil
}
