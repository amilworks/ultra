package imagingtest

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// CiftiOptions say what the axes of a CIFTI-2 matrix are, as the XML names them in lower case.
type CiftiOptions struct {
	RowRole                string
	ColRole                string
	Dim7                   int
	UnrelatedExtensionSize int // bytes of an extension in front of the XML
}

// WriteCifti writes a dense time series: a row for every brain location. It returns the path and what the file holds.
func WriteCifti(t *testing.T, name string, rows, cols int, value func(row, col int) float32) (string, []byte) {
	t.Helper()
	return WriteCiftiWithOptions(t, name, rows, cols, CiftiOptions{
		RowRole: "brain_models",
		ColRole: "series",
		Dim7:    1,
	}, value)
}

func WriteCiftiWithOptions(t *testing.T, name string, rows, cols int, options CiftiOptions, value func(row, col int) float32) (string, []byte) {
	t.Helper()
	if options.Dim7 <= 0 {
		options.Dim7 = 1
	}
	axisXML := func(dimension int, role string, size int) string {
		prefix := `<MatrixIndicesMap AppliesToMatrixDimension="` + strconv.Itoa(dimension) + `" IndicesMapToDataType="CIFTI_INDEX_TYPE_` + strings.ToUpper(role) + `"`
		switch role {
		case "series":
			return prefix + ` NumberOfSeriesPoints="` + strconv.Itoa(size) + `" SeriesStep="0.72" SeriesUnit="SECOND"/>`
		case "brain_models":
			return prefix + `><BrainModel IndexOffset="0" IndexCount="` + strconv.Itoa(size) + `" BrainStructure="CIFTI_STRUCTURE_CORTEX_LEFT"/></MatrixIndicesMap>`
		case "parcels":
			return prefix + `><Parcel Name="parcel"/></MatrixIndicesMap>`
		default:
			return prefix + `/>`
		}
	}
	xml := []byte(`<CIFTI Version="2.0"><Matrix>` +
		axisXML(0, options.ColRole, cols) +
		axisXML(1, options.RowRole, rows) +
		`</Matrix></CIFTI>`)
	esize := (8 + len(xml) + 1 + 15) / 16 * 16
	unrelatedSize := options.UnrelatedExtensionSize
	if unrelatedSize > 0 {
		unrelatedSize = max(16, (unrelatedSize+15)/16*16)
	}
	voxOffset := 544 + unrelatedSize + esize
	payload := make([]byte, voxOffset+rows*cols*options.Dim7*4)
	binary.LittleEndian.PutUint32(payload[0:4], 540)
	copy(payload[4:8], []byte("n+2\x00"))
	binary.LittleEndian.PutUint16(payload[12:14], 16)
	binary.LittleEndian.PutUint16(payload[14:16], 32)
	dimensionCount := int64(6)
	if options.Dim7 > 1 {
		dimensionCount = 7
	}
	for index, dimension := range []int64{dimensionCount, 1, 1, 1, 1, int64(cols), int64(rows), int64(options.Dim7)} {
		binary.LittleEndian.PutUint64(payload[16+index*8:24+index*8], uint64(dimension))
	}
	binary.LittleEndian.PutUint64(payload[168:176], uint64(voxOffset))
	binary.LittleEndian.PutUint64(payload[176:184], math.Float64bits(1))
	binary.LittleEndian.PutUint32(payload[504:508], 3002)
	payload[540] = 1
	extensionOffset := 544
	if unrelatedSize > 0 {
		binary.LittleEndian.PutUint32(payload[extensionOffset:extensionOffset+4], uint32(unrelatedSize))
		binary.LittleEndian.PutUint32(payload[extensionOffset+4:extensionOffset+8], 6)
		extensionOffset += unrelatedSize
	}
	binary.LittleEndian.PutUint32(payload[extensionOffset:extensionOffset+4], uint32(esize))
	binary.LittleEndian.PutUint32(payload[extensionOffset+4:extensionOffset+8], 32)
	copy(payload[extensionOffset+8:voxOffset], xml)
	for row := 0; row < rows; row++ {
		for col := 0; col < cols; col++ {
			offset := voxOffset + (row*cols+col)*4
			binary.LittleEndian.PutUint32(payload[offset:offset+4], math.Float32bits(value(row, col)))
		}
	}
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, payload, 0o600); err != nil {
		t.Fatalf("write CIFTI fixture: %v", err)
	}
	return path, payload
}
