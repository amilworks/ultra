package tiffmeta

import (
	"encoding/xml"
	"errors"
	"fmt"
	"math"
	"strings"
)

// OME is what the description in an OME-TIFF file says about its first image. All sizes are at least 1.
type OME struct {
	DimensionOrder string
	SizeT          int
	SizeC          int
	SizeZ          int
	SizeY          int
	SizeX          int
	PixelType      string
	PhysicalSizeX  float64
	PhysicalSizeY  float64
	PhysicalSizeZ  float64
	SceneName      string
	SceneCount     int
	ChannelNames   []string
}

type xmlDocument struct {
	Images []xmlImage `xml:"Image"`
}

type xmlImage struct {
	Name   string    `xml:"Name,attr"`
	Pixels xmlPixels `xml:"Pixels"`
}

type xmlPixels struct {
	DimensionOrder string       `xml:"DimensionOrder,attr"`
	Type           string       `xml:"Type,attr"`
	SizeT          int          `xml:"SizeT,attr"`
	SizeC          int          `xml:"SizeC,attr"`
	SizeZ          int          `xml:"SizeZ,attr"`
	SizeY          int          `xml:"SizeY,attr"`
	SizeX          int          `xml:"SizeX,attr"`
	PhysicalSizeX  float64      `xml:"PhysicalSizeX,attr"`
	PhysicalSizeY  float64      `xml:"PhysicalSizeY,attr"`
	PhysicalSizeZ  float64      `xml:"PhysicalSizeZ,attr"`
	Channels       []xmlChannel `xml:"Channel"`
}

type xmlChannel struct {
	Name  string `xml:"Name,attr"`
	Fluor string `xml:"Fluor,attr"`
}

// maxChannels is more than any real file has. A description claims any number with a few characters, and the name of
// each channel takes memory.
const maxChannels = 1 << 16

// ReadOME reads the OME description of a TIFF file. A file without one is an error.
func ReadOME(path string) (*OME, error) {
	description, err := imageDescription(path)
	if err != nil {
		return nil, err
	}
	if !strings.Contains(description, "<OME") || !strings.Contains(description, "<Pixels") {
		return nil, errors.New("OME metadata is not present")
	}
	var document xmlDocument
	if err := xml.Unmarshal([]byte(description), &document); err != nil {
		return nil, fmt.Errorf("OME metadata could not be parsed: %w", err)
	}
	if len(document.Images) == 0 {
		return nil, errors.New("OME metadata has no images")
	}
	imageMeta := document.Images[0]
	pixels := imageMeta.Pixels
	if pixels.SizeX <= 0 || pixels.SizeY <= 0 {
		return nil, errors.New("OME metadata has invalid pixel dimensions")
	}
	if pixels.SizeC > maxChannels {
		return nil, errors.New("OME metadata claims too many channels")
	}
	meta := &OME{
		DimensionOrder: strings.ToUpper(strings.TrimSpace(pixels.DimensionOrder)),
		SizeT:          max(pixels.SizeT, 1),
		SizeC:          max(pixels.SizeC, 1),
		SizeZ:          max(pixels.SizeZ, 1),
		SizeY:          max(pixels.SizeY, 1),
		SizeX:          max(pixels.SizeX, 1),
		PixelType:      strings.TrimSpace(pixels.Type),
		PhysicalSizeX:  pixels.PhysicalSizeX,
		PhysicalSizeY:  pixels.PhysicalSizeY,
		PhysicalSizeZ:  pixels.PhysicalSizeZ,
		SceneName:      strings.TrimSpace(imageMeta.Name),
		SceneCount:     len(document.Images),
	}
	if meta.DimensionOrder == "" {
		meta.DimensionOrder = "XYCZT"
	}
	for index, channel := range pixels.Channels {
		name := strings.TrimSpace(channel.Name)
		if name == "" {
			name = strings.TrimSpace(channel.Fluor)
		}
		if name == "" {
			name = fmt.Sprintf("Channel %d", index+1)
		}
		meta.ChannelNames = append(meta.ChannelNames, name)
	}
	for len(meta.ChannelNames) < meta.SizeC {
		meta.ChannelNames = append(meta.ChannelNames, fmt.Sprintf("Channel %d", len(meta.ChannelNames)+1))
	}
	return meta, nil
}

// DimsOrder names the axes that are longer than 1, the slowest first, and Y and X.
func (meta *OME) DimsOrder() string {
	order := strings.ToUpper(strings.TrimSpace(meta.DimensionOrder))
	if order == "" {
		order = "XYCZT"
	}
	var axes []string
	for index := len(order) - 1; index >= 0; index-- {
		axis := order[index]
		if axis == 'X' || axis == 'Y' {
			continue
		}
		if meta.axisSize(axis) > 1 {
			axes = append(axes, string(axis))
		}
	}
	axes = append(axes, "Y", "X")
	return strings.Join(axes, "")
}

func (meta *OME) Shape(dimsOrder string) []int {
	shape := make([]int, 0, len(dimsOrder))
	for _, axis := range strings.ToUpper(dimsOrder) {
		shape = append(shape, meta.axisSize(byte(axis)))
	}
	return shape
}

func (meta *OME) axisSize(axis byte) int {
	switch axis {
	case 'T':
		return max(meta.SizeT, 1)
	case 'C':
		return max(meta.SizeC, 1)
	case 'Z':
		return max(meta.SizeZ, 1)
	case 'Y':
		return max(meta.SizeY, 1)
	case 'X':
		return max(meta.SizeX, 1)
	default:
		return 1
	}
}

// DType names the type of the samples like numpy does.
func (meta *OME) DType() string {
	normalized := strings.ToLower(strings.TrimSpace(meta.PixelType))
	switch normalized {
	case "uint8", "uint16", "uint32", "int8", "int16", "int32", "float", "float32", "double", "float64":
		if normalized == "float" {
			return "float32"
		}
		if normalized == "double" {
			return "float64"
		}
		return normalized
	default:
		return "unknown"
	}
}

// Spacing is the size of a pixel in the units of the file, 1 where the file does not say it.
func (meta *OME) Spacing() map[string]float64 {
	return map[string]float64{
		"x": positiveOrOne(meta.PhysicalSizeX),
		"y": positiveOrOne(meta.PhysicalSizeY),
		"z": positiveOrOne(meta.PhysicalSizeZ),
	}
}

func positiveOrOne(value float64) float64 {
	if value > 0 && !math.IsInf(value, 1) {
		return value
	}
	return 1
}
