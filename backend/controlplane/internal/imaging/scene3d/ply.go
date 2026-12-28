package scene3d

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"
)

// plyHeaderMaxBytes bounds the header sniff. A PLY header is ASCII and ends at
// "end_header"; the largest real one (degree-3 SH, 62 properties) is ~1.5 KiB, so
// 64 KiB is generous and still O(1) against a 3.4 GB source.
const plyHeaderMaxBytes = int64(64 << 10)

// plyProperty is one fixed-width scalar property of an element. List properties
// are not representable here: an element containing one has no fixed stride.
type plyProperty struct {
	name string
	size int
}

type plyElement struct {
	name          string
	count         int64
	propertyNames []string
	strideBytes   int64
	hasList       bool
}

// Ply is everything the bounded header peek can PROVE about a PLY file.
// DeclaredSHDegree is what the header allocates, never what the data contains —
// the measured degree is scanned by the derive job and reported in the manifest
// (the reference splat file declares degree 3 and measures degree 0).
type Ply struct {
	Species          string // "splat" | "pointcloud"
	ByteOrder        string // "binary_little_endian" | "binary_big_endian" | "ascii"
	VertexCount      int64
	StrideBytes      int // 0 for ascii, which has no fixed stride
	DataOffset       int64
	DeclaredSHDegree int
	PropertyCount    int
	PropertyNames    []string
	Writer           string // parsed from PLY comments when recognizable
}

var (
	errPlyASCII              = errors.New("ASCII PLY is not supported; re-export it as binary_little_endian or binary_big_endian PLY")
	errPlyIncompleteSplat    = errors.New("incomplete Gaussian-splat schema")
	errPlyVariablePrefix     = errors.New("variable-width element precedes the vertex element")
	errPlyUnsupportedPayload = errors.New("PLY header or payload cannot be addressed safely")
)

// scalarSizes is the PLY scalar type table (both the modern and legacy names).
var scalarSizes = map[string]int{
	"char": 1, "int8": 1,
	"uchar": 1, "uint8": 1,
	"short": 2, "int16": 2,
	"ushort": 2, "uint16": 2,
	"int": 4, "int32": 4,
	"uint": 4, "uint32": 4,
	"float": 4, "float32": 4,
	"double": 8, "float64": 8,
}

// knownWriters maps a marker found in a PLY comment to the writer name the
// manifest reports. Postshot's own marker is "postshot.anti_aliasing=1"; nothing
// is inferred from a comment we do not recognize (an unknown writer stays empty
// rather than becoming a guess presented as provenance).
var knownWriters = []struct {
	marker string
	writer string
}{
	{marker: "postshot", writer: "postshot"},
	{marker: "supersplat", writer: "supersplat"},
	{marker: "playcanvas", writer: "playcanvas"},
	{marker: "nerfstudio", writer: "nerfstudio"},
	{marker: "opensplat", writer: "opensplat"},
	{marker: "colmap", writer: "colmap"},
	{marker: "meshlab", writer: "meshlab"},
	{marker: "open3d", writer: "open3d"},
}

// parsePly reads the ASCII header out of the peeked prefix and derives the
// vertex element's stride and data offset FROM THE HEADER. Its errors carry a
// stable reason to the viewer when a named PLY is unsupported.
func parsePly(head []byte) (Ply, error) {
	if !bytes.HasPrefix(head, []byte("ply")) {
		return Ply{}, fmt.Errorf("%w: missing PLY magic", errPlyUnsupportedPayload)
	}
	info := Ply{}
	var elements []plyElement
	currentElement := -1
	vertexElementIndex := -1
	var properties []plyProperty
	sawMagic := false
	offset := 0
	for offset < len(head) {
		newline := bytes.IndexByte(head[offset:], '\n')
		if newline < 0 {
			return Ply{}, fmt.Errorf("%w: header exceeds the bounded peek", errPlyUnsupportedPayload)
		}
		line := strings.TrimRight(string(head[offset:offset+newline]), "\r")
		offset += newline + 1
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}
		switch fields[0] {
		case "ply":
			if sawMagic || len(fields) != 1 {
				return Ply{}, fmt.Errorf("%w: malformed PLY magic", errPlyUnsupportedPayload)
			}
			sawMagic = true
		case "format":
			if len(fields) != 3 || fields[2] != "1.0" {
				return Ply{}, fmt.Errorf("%w: unsupported PLY format declaration", errPlyUnsupportedPayload)
			}
			info.ByteOrder = fields[1]
		case "comment":
			if writer := writerFromComment(line); writer != "" && info.Writer == "" {
				info.Writer = writer
			}
		case "element":
			if len(fields) != 3 {
				return Ply{}, fmt.Errorf("%w: malformed element declaration", errPlyUnsupportedPayload)
			}
			if info.ByteOrder == "" {
				return Ply{}, fmt.Errorf("%w: element declared before format", errPlyUnsupportedPayload)
			}
			count, err := strconv.ParseInt(fields[2], 10, 64)
			if err != nil || count < 0 {
				return Ply{}, fmt.Errorf("%w: invalid element count", errPlyUnsupportedPayload)
			}
			elements = append(elements, plyElement{name: fields[1], count: count})
			currentElement = len(elements) - 1
			if fields[1] == "vertex" {
				if vertexElementIndex >= 0 {
					return Ply{}, fmt.Errorf("%w: duplicate vertex element", errPlyUnsupportedPayload)
				}
				vertexElementIndex = currentElement
				info.VertexCount = count
			}
		case "property":
			if currentElement < 0 {
				return Ply{}, fmt.Errorf("%w: property declared before an element", errPlyUnsupportedPayload)
			}
			element := &elements[currentElement]
			if len(fields) >= 2 && fields[1] == "list" {
				if len(fields) != 5 {
					return Ply{}, fmt.Errorf("%w: malformed list property", errPlyUnsupportedPayload)
				}
				if _, known := scalarSizes[fields[2]]; !known {
					return Ply{}, fmt.Errorf("%w: unknown list-count scalar type", errPlyUnsupportedPayload)
				}
				if _, known := scalarSizes[fields[3]]; !known {
					return Ply{}, fmt.Errorf("%w: unknown list-item scalar type", errPlyUnsupportedPayload)
				}
				for _, existing := range element.propertyNames {
					if existing == fields[4] {
						return Ply{}, fmt.Errorf("%w: duplicate property %q", errPlyUnsupportedPayload, fields[4])
					}
				}
				element.hasList = true
				element.propertyNames = append(element.propertyNames, fields[4])
				if element.name == "vertex" {
					return Ply{}, fmt.Errorf("%w: variable-width vertex records", errPlyUnsupportedPayload)
				}
				continue
			}
			if len(fields) != 3 {
				return Ply{}, fmt.Errorf("%w: malformed scalar property", errPlyUnsupportedPayload)
			}
			size, known := scalarSizes[fields[1]]
			if !known {
				return Ply{}, fmt.Errorf("%w: unknown scalar type", errPlyUnsupportedPayload)
			}
			for _, existing := range element.propertyNames {
				if existing == fields[2] {
					return Ply{}, fmt.Errorf("%w: duplicate property %q", errPlyUnsupportedPayload, fields[2])
				}
			}
			element.propertyNames = append(element.propertyNames, fields[2])
			element.strideBytes += int64(size)
			if element.name == "vertex" {
				properties = append(properties, plyProperty{name: fields[2], size: size})
			}
		case "end_header":
			if !sawMagic || vertexElementIndex < 0 || len(properties) == 0 {
				return Ply{}, fmt.Errorf("%w: no fixed-width vertex element", errPlyUnsupportedPayload)
			}
			if info.ByteOrder == "ascii" {
				return Ply{}, errPlyASCII
			}
			if info.ByteOrder != "binary_little_endian" && info.ByteOrder != "binary_big_endian" {
				return Ply{}, fmt.Errorf("%w: unsupported byte order", errPlyUnsupportedPayload)
			}
			dataOffset := int64(offset)
			for index := 0; index < vertexElementIndex; index++ {
				prefix := elements[index]
				if prefix.hasList {
					return Ply{}, errPlyVariablePrefix
				}
				if prefix.strideBytes > 0 && prefix.count > (math.MaxInt64-dataOffset)/prefix.strideBytes {
					return Ply{}, fmt.Errorf("%w: element offsets overflow", errPlyUnsupportedPayload)
				}
				dataOffset += prefix.count * prefix.strideBytes
			}
			info.DataOffset = dataOffset
			info.PropertyCount = len(properties)
			for _, property := range properties {
				info.StrideBytes += property.size
				info.PropertyNames = append(info.PropertyNames, property.name)
			}
			species, err := classifyPly(properties)
			if err != nil {
				return Ply{}, err
			}
			info.Species = species
			info.DeclaredSHDegree = declaredSHDegree(properties)
			return info, nil
		}
	}
	return Ply{}, fmt.Errorf("%w: missing end_header", errPlyUnsupportedPayload)
}

// classifyPly names the species from the property set. Splats carry the INRIA
// parameter block (DC colour, opacity, log scales, rotation quat); anything else
// with coordinates is a point cloud.
func classifyPly(properties []plyProperty) (string, error) {
	present := make(map[string]bool, len(properties))
	for _, property := range properties {
		present[property.name] = true
	}
	if !present["x"] || !present["y"] || !present["z"] {
		return "", fmt.Errorf("%w: missing x/y/z coordinates", errPlyUnsupportedPayload)
	}
	required := []string{
		"x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
		"scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
	}
	completeSplat := true
	for _, name := range required {
		completeSplat = completeSplat && present[name]
	}
	if completeSplat {
		return "splat", nil
	}
	for name := range present {
		if name == "opacity" || strings.HasPrefix(name, "f_dc_") || strings.HasPrefix(name, "f_rest_") ||
			strings.HasPrefix(name, "scale_") || strings.HasPrefix(name, "rot_") {
			return "", errPlyIncompleteSplat
		}
	}
	return "pointcloud", nil
}

// declaredSHDegree derives the DECLARED spherical-harmonic degree from the
// f_rest_* allocation: 3 channels × ((degree+1)² − 1) coefficients. A count that
// does not fit that identity leaves the degree at 0 rather than rounding to a
// number the file does not actually describe.
func declaredSHDegree(properties []plyProperty) int {
	restCount := 0
	for _, property := range properties {
		if strings.HasPrefix(property.name, "f_rest_") {
			restCount++
		}
	}
	if restCount == 0 || restCount%3 != 0 {
		return 0
	}
	perChannel := restCount / 3
	for candidate := 1; candidate <= 8; candidate++ {
		if (candidate+1)*(candidate+1)-1 == perChannel {
			return candidate
		}
	}
	return 0
}

func writerFromComment(line string) string {
	lower := strings.ToLower(line)
	for _, known := range knownWriters {
		if strings.Contains(lower, known.marker) {
			return known.writer
		}
	}
	return ""
}

// peekPly reads at most plyHeaderMaxBytes and reports what the header proves.
// It also verifies the payload is actually present (size ≥ offset + count×stride):
// a truncated splat file must not be advertised as renderable.
func peekPly(path string) (Ply, error) {
	file, err := os.Open(path)
	if err != nil {
		return Ply{}, err
	}
	defer func() { _ = file.Close() }()
	stat, err := file.Stat()
	if err != nil || !stat.Mode().IsRegular() {
		return Ply{}, fmt.Errorf("%w: PLY is not a regular file", errPlyUnsupportedPayload)
	}
	head := make([]byte, plyHeaderMaxBytes)
	read, err := io.ReadFull(file, head)
	if read == 0 || (err != nil && err != io.ErrUnexpectedEOF && err != io.EOF) {
		return Ply{}, fmt.Errorf("%w: PLY header cannot be read", errPlyUnsupportedPayload)
	}
	info, err := parsePly(head[:read])
	if err != nil {
		return Ply{}, err
	}
	if info.DataOffset > stat.Size() || info.VertexCount > (stat.Size()-info.DataOffset)/int64(info.StrideBytes) {
		return Ply{}, fmt.Errorf("%w: truncated vertex payload", errPlyUnsupportedPayload)
	}
	return info, nil
}
