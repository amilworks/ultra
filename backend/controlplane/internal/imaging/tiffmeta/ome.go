package tiffmeta

import (
	"encoding/xml"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
)

// OME is what the description in an OME-TIFF file says about its first image. All sizes are at least 1.
type OME struct {
	DimensionOrder  string
	SizeT           int
	SizeC           int
	SizeZ           int
	SizeY           int
	SizeX           int
	PixelType       string
	SignificantBits int
	PhysicalSizeX   float64
	PhysicalSizeY   float64
	PhysicalSizeZ   float64
	PhysicalUnitX   string
	PhysicalUnitY   string
	PhysicalUnitZ   string
	SceneName       string
	SceneCount      int
	ChannelNames    []string
	ChannelColors   []string
	Channels        []Channel
	TiffData        map[Plane]int
}

type Channel struct {
	Name             string
	Fluor            string
	Color            string
	IlluminationType string
	AcquisitionMode  string
}

// Plane is one picture of the stack.
type Plane struct {
	T int
	Z int
	C int
}

type xmlDocument struct {
	Images []xmlImage `xml:"Image"`
}

type xmlImage struct {
	ID              string    `xml:"ID,attr"`
	Name            string    `xml:"Name,attr"`
	AcquisitionDate string    `xml:"AcquisitionDate"`
	Pixels          xmlPixels `xml:"Pixels"`
}

type xmlPixels struct {
	DimensionOrder    string        `xml:"DimensionOrder,attr"`
	Type              string        `xml:"Type,attr"`
	SignificantBits   int           `xml:"SignificantBits,attr"`
	SizeT             int           `xml:"SizeT,attr"`
	SizeC             int           `xml:"SizeC,attr"`
	SizeZ             int           `xml:"SizeZ,attr"`
	SizeY             int           `xml:"SizeY,attr"`
	SizeX             int           `xml:"SizeX,attr"`
	PhysicalSizeX     float64       `xml:"PhysicalSizeX,attr"`
	PhysicalSizeY     float64       `xml:"PhysicalSizeY,attr"`
	PhysicalSizeZ     float64       `xml:"PhysicalSizeZ,attr"`
	PhysicalSizeXUnit string        `xml:"PhysicalSizeXUnit,attr"`
	PhysicalSizeYUnit string        `xml:"PhysicalSizeYUnit,attr"`
	PhysicalSizeZUnit string        `xml:"PhysicalSizeZUnit,attr"`
	Channels          []xmlChannel  `xml:"Channel"`
	TiffData          []xmlTiffData `xml:"TiffData"`
}

type xmlChannel struct {
	Name             string `xml:"Name,attr"`
	Fluor            string `xml:"Fluor,attr"`
	Color            string `xml:"Color,attr"`
	IlluminationType string `xml:"IlluminationType,attr"`
	AcquisitionMode  string `xml:"AcquisitionMode,attr"`
}

type xmlTiffData struct {
	IFD        int `xml:"IFD,attr"`
	FirstT     int `xml:"FirstT,attr"`
	FirstZ     int `xml:"FirstZ,attr"`
	FirstC     int `xml:"FirstC,attr"`
	PlaneCount int `xml:"PlaneCount,attr"`
}

// A description claims any size with a few characters, and each channel and each plane takes memory here.
// No real file has so many channels. The planes above the limit are found by the order of the axes, see
// OME.Page.
const (
	maxChannels = 1 << 16
	maxPlanes   = 1 << 20
)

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
		DimensionOrder:  strings.ToUpper(strings.TrimSpace(pixels.DimensionOrder)),
		SizeT:           max(pixels.SizeT, 1),
		SizeC:           max(pixels.SizeC, 1),
		SizeZ:           max(pixels.SizeZ, 1),
		SizeY:           max(pixels.SizeY, 1),
		SizeX:           max(pixels.SizeX, 1),
		PixelType:       strings.TrimSpace(pixels.Type),
		SignificantBits: pixels.SignificantBits,
		PhysicalSizeX:   pixels.PhysicalSizeX,
		PhysicalSizeY:   pixels.PhysicalSizeY,
		PhysicalSizeZ:   pixels.PhysicalSizeZ,
		PhysicalUnitX:   strings.TrimSpace(pixels.PhysicalSizeXUnit),
		PhysicalUnitY:   strings.TrimSpace(pixels.PhysicalSizeYUnit),
		PhysicalUnitZ:   strings.TrimSpace(pixels.PhysicalSizeZUnit),
		SceneName:       strings.TrimSpace(imageMeta.Name),
		SceneCount:      len(document.Images),
		TiffData:        map[Plane]int{},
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
		color := colorHex(channel.Color, index)
		meta.ChannelNames = append(meta.ChannelNames, name)
		meta.ChannelColors = append(meta.ChannelColors, color)
		meta.Channels = append(meta.Channels, Channel{
			Name:             name,
			Fluor:            strings.TrimSpace(channel.Fluor),
			Color:            color,
			IlluminationType: strings.TrimSpace(channel.IlluminationType),
			AcquisitionMode:  strings.TrimSpace(channel.AcquisitionMode),
		})
	}
	for len(meta.ChannelNames) < meta.SizeC {
		index := len(meta.ChannelNames)
		meta.ChannelNames = append(meta.ChannelNames, fmt.Sprintf("Channel %d", index+1))
		meta.ChannelColors = append(meta.ChannelColors, colorHex("", index))
		meta.Channels = append(meta.Channels, Channel{
			Name:  fmt.Sprintf("Channel %d", index+1),
			Color: colorHex("", index),
		})
	}
	planes := 0
	for _, entry := range pixels.TiffData {
		planeCount := min(max(entry.PlaneCount, 1), maxPlanes-planes)
		planes += planeCount
		for offset := 0; offset < planeCount; offset++ {
			t, z, c := meta.planeAt(entry.FirstT, entry.FirstZ, entry.FirstC, offset)
			if t >= 0 && t < meta.SizeT && z >= 0 && z < meta.SizeZ && c >= 0 && c < meta.SizeC {
				meta.TiffData[Plane{T: t, Z: z, C: c}] = entry.IFD + offset
			}
		}
	}
	return meta, nil
}

func (meta *OME) planeAt(firstT int, firstZ int, firstC int, offset int) (int, int, int) {
	t, z, c := firstT, firstZ, firstC
	order := strings.ToUpper(strings.TrimSpace(meta.DimensionOrder))
	if order == "" {
		order = "XYCZT"
	}
	for _, axis := range order {
		if axis == 'X' || axis == 'Y' {
			continue
		}
		switch axis {
		case 'C':
			c += offset
			offset = c / meta.SizeC
			c %= meta.SizeC
		case 'Z':
			z += offset
			offset = z / meta.SizeZ
			z %= meta.SizeZ
		case 'T':
			t += offset
			offset = t / meta.SizeT
			t %= meta.SizeT
		}
		if offset == 0 {
			break
		}
	}
	return t, z, c
}

// Page finds the page of the file that holds a plane.
func (meta *OME) Page(selection Plane) int {
	if meta.TiffData != nil {
		if ifdIndex, ok := meta.TiffData[selection]; ok && ifdIndex >= 0 {
			return ifdIndex
		}
	}
	return meta.pageInOrder(selection)
}

func (meta *OME) pageInOrder(selection Plane) int {
	order := strings.ToUpper(strings.TrimSpace(meta.DimensionOrder))
	if order == "" {
		order = "XYCZT"
	}
	stride := 1
	ifdIndex := 0
	for _, axis := range order {
		if axis == 'X' || axis == 'Y' {
			continue
		}
		switch axis {
		case 'C':
			ifdIndex += selection.C * stride
			stride *= max(meta.SizeC, 1)
		case 'Z':
			ifdIndex += selection.Z * stride
			stride *= max(meta.SizeZ, 1)
		case 'T':
			ifdIndex += selection.T * stride
			stride *= max(meta.SizeT, 1)
		}
	}
	return ifdIndex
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

// PixelDepth counts the bits of a sample.
func (meta *OME) PixelDepth() int {
	if meta.SignificantBits > 0 {
		return meta.SignificantBits
	}
	switch meta.DType() {
	case "uint8", "int8":
		return 8
	case "uint16", "int16":
		return 16
	case "uint32", "int32", "float32":
		return 32
	case "float64":
		return 64
	default:
		return 16
	}
}

// PixelFormat is "u" for unsigned samples, "s" for signed ones and "f" for floating point numbers.
func (meta *OME) PixelFormat() string {
	switch meta.DType() {
	case "int8", "int16", "int32":
		return "s"
	case "float32", "float64":
		return "f"
	default:
		return "u"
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

func (meta *OME) HasSpacing() bool {
	return meta.PhysicalSizeX > 0 || meta.PhysicalSizeY > 0 || meta.PhysicalSizeZ > 0
}

func positiveOrOne(value float64) float64 {
	if value > 0 && !math.IsInf(value, 1) {
		return value
	}
	return 1
}

// DefaultChannel is the channel to show first: transmitted light if there is any.
func (meta *OME) DefaultChannel() int {
	for index, channel := range meta.Channels {
		haystack := strings.ToLower(strings.Join([]string{
			channel.Name,
			channel.Fluor,
			channel.IlluminationType,
			channel.AcquisitionMode,
		}, " "))
		if strings.Contains(haystack, "bright") || strings.Contains(haystack, "transmitted") {
			return min(index, meta.SizeC-1)
		}
	}
	return 0
}

// Colors gives every channel a color, as #rrggbb.
func (meta *OME) Colors() []string {
	colors := make([]string, meta.SizeC)
	for index := range colors {
		if index < len(meta.ChannelColors) && strings.TrimSpace(meta.ChannelColors[index]) != "" {
			colors[index] = meta.ChannelColors[index]
		} else {
			colors[index] = colorHex("", index)
		}
	}
	return colors
}

func colorHex(raw string, index int) string {
	if value, err := strconv.ParseInt(strings.TrimSpace(raw), 10, 32); err == nil {
		bits := uint32(int32(value))
		return fmt.Sprintf("#%06x", bits&0x00ffffff)
	}
	palette := []string{"#ffffff", "#00ff00", "#ff00ff", "#00ffff", "#ffcc00", "#ff4d4d", "#8fc8ff"}
	return palette[index%len(palette)]
}
