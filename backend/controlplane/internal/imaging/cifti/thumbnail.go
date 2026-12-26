package cifti

import (
	"bytes"
	"errors"
	"image"
	"image/color"
	"image/png"
	"math"
)

const (
	thumbnailWidth       = 512
	thumbnailHeight      = 288
	thumbnailMaxRows     = 192
	thumbnailMaxValues   = 256
	thumbnailWindowCount = 8
	thumbnailWindowWidth = 32
)

type thumbnailWindow struct {
	start int
	count int
}

func thumbnailWindows(cols int) []thumbnailWindow {
	if cols <= thumbnailMaxValues {
		return []thumbnailWindow{{count: cols}}
	}
	windows := make([]thumbnailWindow, thumbnailWindowCount)
	span := cols - thumbnailWindowWidth
	for i := range windows {
		windows[i] = thumbnailWindow{
			start: i * span / (thumbnailWindowCount - 1),
			count: thumbnailWindowWidth,
		}
	}
	return windows
}

func validateThumbnailMeta(meta Meta) error {
	if !meta.hasXML || meta.Kind != "timeseries" {
		return errors.New("CIFTI thumbnail requires a time-series matrix")
	}
	if meta.dimCount != 6 {
		return errors.New("CIFTI thumbnail requires a six-dimensional NIfTI payload")
	}
	for _, dimension := range meta.prefixDims {
		if dimension != 1 {
			return errors.New("CIFTI thumbnail requires singleton NIfTI dimensions 1 through 4")
		}
	}
	if !isLocationRole(meta.physRowsAxis.Role) || meta.physColsAxis.Role != "series" {
		return errors.New("CIFTI thumbnail requires physical location rows and series columns")
	}
	if meta.physColsAxis.declaredSize != meta.physCols {
		return errors.New("CIFTI series point count does not match the physical series dimension")
	}
	if meta.physRowsAxis.Role == "brain_models" {
		brainModelCount := int64(0)
		for _, structure := range meta.physRowsAxis.Structures {
			if structure.Count <= 0 || brainModelCount > math.MaxInt64-int64(structure.Count) {
				return errors.New("invalid CIFTI brain-model index count")
			}
			brainModelCount += int64(structure.Count)
		}
		if brainModelCount != int64(meta.physRows) {
			return errors.New("CIFTI brain-model index counts do not match the physical location dimension")
		}
	}
	if meta.extraDim7 != 1 {
		return errors.New("CIFTI thumbnail does not support an extra payload axis")
	}
	return nil
}

// CheckThumbnail fails for a file that cannot have a thumbnail. It reads the header and the XML only.
func CheckThumbnail(path string) (Meta, error) {
	meta, err := ReadMeta(path)
	if err != nil {
		return Meta{}, err
	}
	return meta, validateThumbnailMeta(meta)
}

// RenderThumbnail renders a deterministic, metadata-free carpet plot.
// It never reads a full matrix row: at most 192 rows and 256 values per row are
// fetched through small contiguous ReadAt windows, independent of declared size.
func RenderThumbnail(path string) ([]byte, error) {
	meta, err := CheckThumbnail(path)
	if err != nil {
		return nil, err
	}
	mat, err := OpenMatrix(path, meta)
	if err != nil {
		return nil, err
	}
	defer mat.Close()

	rowIndices := evenIndices(meta.physRows, thumbnailMaxRows)
	windows := thumbnailWindows(meta.physCols)
	sampledCols := 0
	for _, window := range windows {
		sampledCols += window.count
	}

	sampled := image.NewRGBA(image.Rect(0, 0, sampledCols, len(rowIndices)))
	neutral := color.RGBA{R: 0xf7, G: 0xf7, B: 0xf7, A: 0xff}
	for sampledRow, physicalRow := range rowIndices {
		rowValues := make([]float64, 0, sampledCols)
		for _, window := range windows {
			if rowValues, err = mat.part(rowValues, physicalRow, window.start, window.count); err != nil {
				return nil, err
			}
		}

		mean, m2, finiteCount := 0.0, 0.0, 0
		for _, value := range rowValues {
			if math.IsNaN(value) || math.IsInf(value, 0) {
				continue
			}
			finiteCount++
			delta := value - mean
			mean += delta / float64(finiteCount)
			m2 += delta * (value - mean)
		}
		std := 0.0
		if finiteCount > 0 && !math.IsNaN(m2) && !math.IsInf(m2, 0) {
			std = math.Sqrt(math.Max(m2/float64(finiteCount), 0))
		}
		for sampledCol, value := range rowValues {
			pixel := neutral
			if finiteCount > 0 && std > 1e-12 && !math.IsNaN(value) && !math.IsInf(value, 0) {
				z := math.Max(-carpetClipZ, math.Min(carpetClipZ, (value-mean)/std))
				index := int(math.Round((z + carpetClipZ) * 255 / (2 * carpetClipZ)))
				pixel = redBlue[index]
			}
			sampled.SetRGBA(sampledCol, sampledRow, pixel)
		}
	}

	output := image.NewRGBA(image.Rect(0, 0, thumbnailWidth, thumbnailHeight))
	for y := 0; y < thumbnailHeight; y++ {
		sourceY := y * len(rowIndices) / thumbnailHeight
		for x := 0; x < thumbnailWidth; x++ {
			sourceX := x * sampledCols / thumbnailWidth
			output.SetRGBA(x, y, sampled.RGBAAt(sourceX, sourceY))
		}
	}
	var encoded bytes.Buffer
	if err := png.Encode(&encoded, output); err != nil {
		return nil, err
	}
	return encoded.Bytes(), nil
}

var redBlue = func() [256]color.RGBA {
	stops := [...]color.RGBA{
		{R: 0x05, G: 0x30, B: 0x61, A: 0xff}, {R: 0x21, G: 0x66, B: 0xac, A: 0xff},
		{R: 0x43, G: 0x93, B: 0xc3, A: 0xff}, {R: 0x92, G: 0xc5, B: 0xde, A: 0xff},
		{R: 0xd1, G: 0xe5, B: 0xf0, A: 0xff}, {R: 0xf7, G: 0xf7, B: 0xf7, A: 0xff},
		{R: 0xfd, G: 0xdb, B: 0xc7, A: 0xff}, {R: 0xf4, G: 0xa5, B: 0x82, A: 0xff},
		{R: 0xd6, G: 0x60, B: 0x4d, A: 0xff}, {R: 0xb2, G: 0x18, B: 0x2b, A: 0xff},
		{R: 0x67, G: 0x00, B: 0x1f, A: 0xff},
	}
	var lut [256]color.RGBA
	for i := range lut {
		position := float64(i) * float64(len(stops)-1) / 255
		left := int(math.Floor(position))
		right := min(left+1, len(stops)-1)
		fraction := position - float64(left)
		blend := func(a, b uint8) uint8 {
			return uint8(math.Round(float64(a) + (float64(b)-float64(a))*fraction))
		}
		lut[i] = color.RGBA{
			R: blend(stops[left].R, stops[right].R),
			G: blend(stops[left].G, stops[right].G),
			B: blend(stops[left].B, stops[right].B), A: 0xff,
		}
	}
	return lut
}()
