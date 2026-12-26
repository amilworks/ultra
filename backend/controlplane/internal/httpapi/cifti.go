package httpapi

import (
	"bytes"
	"compress/gzip"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"math"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"strconv"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/nifti"
)

// CIFTI grayordinate viewer: carpet plot + connectivity matrix.
//
// A CIFTI file (.dtseries.nii etc.) is a NIfTI-2 container whose payload is a 2-D
// MATRIX over brain locations (grayordinates or parcels) and a second axis
// (time, scalars, or a second set of locations) — not a spatial image. It cannot
// be shown as slices without surface meshes, but the matrix itself is exactly
// what Connectome Workbench shows on the right of its window, and it needs no
// surfaces. This serves two standard views of it:
//
//   - CARPET (grayplot): rows = brain locations grouped by structure, columns =
//     time/scalar index, colour = signal z-scored per row.
//   - CONNECTIVITY matrix: for a *conn file the stored matrix directly; for a
//     timeseries, the correlation of a bounded set of downsampled node signals.
//
// Reads are BOUNDED: the matrix is stored grayordinate-contiguous
// (data[row*cols + col]) at vox_offset, so a strided subset of rows is a handful
// of small ReadAts regardless of the file's size (a real dtseries is ~400 MB).

const (
	ciftiCarpetMaxRows  = 1200 // rows sampled for the carpet (viewport-bounded)
	ciftiCarpetMaxCols  = 1200 // columns kept for the carpet
	ciftiConnMaxNodes   = 240  // N for the N×N connectivity matrix
	ciftiCarpetClipZ    = 3.0
	ciftiMaxParcelNames = 512

	ciftiThumbnailWidth       = 512
	ciftiThumbnailHeight      = 288
	ciftiThumbnailMaxRows     = 192
	ciftiThumbnailMaxValues   = 256
	ciftiThumbnailWindowCount = 8
	ciftiThumbnailWindowWidth = 32

	ciftiExtensionScanMaxBytes = int64(64 << 20)
	ciftiXMLMaxBytes           = int64(8 << 20)
	ciftiExtensionMaxCount     = 64
)

var (
	reMatrixMap    = regexp.MustCompile(`(?s)<MatrixIndicesMap\b[^>]*>`)
	reAppliesToDim = regexp.MustCompile(`AppliesToMatrixDimension="([^"]+)"`)
	reMapDataType  = regexp.MustCompile(`IndicesMapToDataType="([^"]+)"`)
	reSeriesPoints = regexp.MustCompile(`NumberOfSeriesPoints="([^"]+)"`)
	reSeriesStep   = regexp.MustCompile(`SeriesStep="([^"]+)"`)
	reSeriesUnit   = regexp.MustCompile(`SeriesUnit="([^"]+)"`)
	reBrainModel   = regexp.MustCompile(`(?s)<BrainModel\b[^>]*>`)
	reBrainStruct  = regexp.MustCompile(`BrainStructure="([^"]+)"`)
	reIndexCount   = regexp.MustCompile(`IndexCount="([^"]+)"`)
	reParcelName   = regexp.MustCompile(`<Parcel\b[^>]*Name="([^"]+)"`)
)

var errCompressedCifti = errors.New("compressed CIFTI files cannot be shown; unpack the file and upload it again")

type ciftiBrainModel struct {
	Name  string
	Count int
}

type ciftiAxis struct {
	role         string // "series" | "brain_models" | "parcels" | "scalars" | "labels" | "unknown"
	size         int
	declaredSize int
	step         float64 // SERIES step (seconds); 0 otherwise
	structures   []ciftiBrainModel
	names        []string
}

type ciftiMeta struct {
	kind         string // "timeseries" | "connectivity" | "scalar" | "matrix"
	label        string // human, e.g. "dense timeseries"
	rows         ciftiAxis
	cols         ciftiAxis
	voxOffset    int64
	order        binary.ByteOrder
	dtype        string
	bytesPer     int
	slope        float64
	inter        float64
	physRows     int
	physCols     int
	physRowsAxis ciftiAxis
	physColsAxis ciftiAxis
	dimCount     int
	prefixDims   [4]int
	extraDim7    int
	hasXML       bool
}

// niftiCiftiExtension pulls the CIFTI XML out of the NIfTI-2 extension list.
func niftiCiftiExtension(f io.ReadSeeker, order binary.ByteOrder, voxOffset int64) (string, error) {
	if voxOffset < nifti.Header2ReadSize {
		return "", errors.New("CIFTI voxel offset precedes the extension area")
	}
	if _, err := f.Seek(nifti.Header2Size, io.SeekStart); err != nil {
		return "", err
	}
	var flag [4]byte
	if _, err := io.ReadFull(f, flag[:]); err != nil {
		return "", err
	}
	if flag[0] == 0 {
		return "", errors.New("no NIfTI extension present")
	}
	// Walk extensions: [int32 esize][int32 ecode][esize-8 bytes]; CIFTI ecode = 32.
	position := int64(nifti.Header2ReadSize)
	scanned := int64(0)
	for i := 0; i < ciftiExtensionMaxCount; i++ {
		if position+8 > voxOffset {
			break
		}
		var hdr [8]byte
		if _, err := io.ReadFull(f, hdr[:]); err != nil {
			return "", err
		}
		esize := int64(int32(order.Uint32(hdr[0:4])))
		ecode := int32(order.Uint32(hdr[4:8]))
		if esize < 16 || esize%16 != 0 || esize > voxOffset-position {
			return "", errors.New("invalid NIfTI extension size")
		}
		if esize > ciftiExtensionScanMaxBytes-scanned {
			return "", errors.New("CIFTI extension scan exceeds the aggregate limit")
		}
		scanned += esize
		bodyBytes := esize - 8
		if ecode == 32 {
			if bodyBytes > ciftiXMLMaxBytes {
				return "", errors.New("CIFTI XML extension exceeds the size limit")
			}
			body := make([]byte, int(bodyBytes))
			if _, err := io.ReadFull(f, body); err != nil {
				return "", err
			}
			if idx := indexOfZero(body); idx >= 0 {
				body = body[:idx]
			}
			return string(body), nil
		}
		if _, err := f.Seek(bodyBytes, io.SeekCurrent); err != nil {
			return "", err
		}
		position += esize
	}
	return "", errors.New("no CIFTI extension found")
}

// niftiCiftiExtensions are the double-extension names CIFTI uses. Used as a
// fallback when the header is unavailable; the intent code is authoritative.
var niftiCiftiExtensions = []string{
	".dtseries.nii", ".dscalar.nii", ".dlabel.nii", ".dconn.nii",
	".pconn.nii", ".ptseries.nii", ".pscalar.nii", ".plabel.nii",
	".pdconn.nii", ".dpconn.nii", ".pconnseries.nii", ".pconnscalar.nii",
}

func isCiftiName(name string) bool {
	lower := strings.ToLower(strings.TrimSpace(name))
	lower = strings.TrimSuffix(lower, ".gz")
	for _, ext := range niftiCiftiExtensions {
		if strings.HasSuffix(lower, ext) {
			return true
		}
	}
	return false
}

// niftiCiftiFromHeader reports whether a NIfTI-2 header carries a CIFTI connectivity
// intent code (or, as a fallback, the name matches a CIFTI double extension).
func niftiCiftiFromHeader(order binary.ByteOrder, header []byte, name string) bool {
	if len(header) >= nifti.Header2Size {
		if intent := int32(order.Uint32(header[504:508])); intent >= 3000 && intent < 3100 {
			return true
		}
	}
	return isCiftiName(name)
}

// niftiCiftiPeek opens the file, reads its header, and reports whether it is a CIFTI
// file. Errors (unreadable, not NIfTI-2) give false so the caller falls through to
// the normal NIfTI-1/2 volume path.
func niftiCiftiPeek(path string, originalName string) bool {
	file, err := os.Open(path)
	if err != nil {
		return false
	}
	defer func() { _ = file.Close() }()
	var reader io.Reader = file
	if nifti.IsGzip(path) {
		gzr, gerr := gzip.NewReader(file)
		if gerr != nil {
			return false
		}
		defer func() { _ = gzr.Close() }()
		reader = gzr
	}
	header, _, err := nifti.ReadHeader(reader)
	if err != nil {
		return false
	}
	order, version, err := nifti.HeaderVersion(header)
	return err == nil && version == 2 && niftiCiftiFromHeader(order, header, originalName)
}

func indexOfZero(b []byte) int {
	for i, c := range b {
		if c == 0 {
			return i
		}
	}
	return -1
}

// parseCiftiAxes maps each CIFTI matrix dimension to a role from the XML. CIFTI
// matrix dimension i corresponds to NIfTI dim[5+i]; on disk NIfTI dim[5] is the
// fast (column) axis and dim[6] the slow (row) axis, so dim-0 → cols, dim-1 →
// rows. Defensive: an unparseable map leaves the axis role "unknown".
func parseCiftiAxes(xml string, dim5, dim6 int) (rows, cols ciftiAxis) {
	cols = ciftiAxis{role: "unknown", size: dim5}
	rows = ciftiAxis{role: "unknown", size: dim6}
	for _, mm := range reMatrixMap.FindAllString(xml, -1) {
		applies := ""
		if m := reAppliesToDim.FindStringSubmatch(mm); m != nil {
			applies = m[1]
		}
		role := "unknown"
		if m := reMapDataType.FindStringSubmatch(mm); m != nil {
			role = strings.ToLower(strings.TrimPrefix(m[1], "CIFTI_INDEX_TYPE_"))
		}
		// Slice the XML region belonging to this map (up to the next map).
		region := regionAfter(xml, mm)
		axis := ciftiAxis{role: role}
		switch role {
		case "series":
			if m := reSeriesPoints.FindStringSubmatch(mm); m != nil {
				points, err := strconv.Atoi(m[1])
				if err == nil && points > 0 {
					axis.declaredSize = points
				}
			}
			if m := reSeriesStep.FindStringSubmatch(mm); m != nil {
				step, _ := strconv.ParseFloat(m[1], 64)
				axis.step = step
			}
			if m := reSeriesUnit.FindStringSubmatch(mm); m != nil && strings.EqualFold(m[1], "HZ") {
				axis.step = 0 // spectral axis; leave as index
			}
		case "brain_models":
			for _, bm := range reBrainModel.FindAllString(region, -1) {
				name, count := "", 0
				if s := reBrainStruct.FindStringSubmatch(bm); s != nil {
					name = prettyBrainStructure(s[1])
				}
				if s := reIndexCount.FindStringSubmatch(bm); s != nil {
					count, _ = strconv.Atoi(s[1])
				}
				if count > 0 {
					axis.structures = append(axis.structures, ciftiBrainModel{Name: name, Count: count})
				}
			}
		case "parcels":
			names := reParcelName.FindAllStringSubmatch(region, -1)
			for i, n := range names {
				if i >= ciftiMaxParcelNames {
					break
				}
				axis.names = append(axis.names, n[1])
			}
		}
		// "0,1" applies to BOTH dims (a symmetric connectivity map).
		for _, d := range strings.Split(applies, ",") {
			switch strings.TrimSpace(d) {
			case "0":
				axis.size = dim5
				cols = axis
			case "1":
				axis.size = dim6
				rows = axis
			}
		}
	}
	return rows, cols
}

// regionAfter returns the XML slice from the start of match `mm` up to the next
// MatrixIndicesMap open tag, so BrainModel/Parcel children are attributed to the
// right axis.
func regionAfter(xml, mm string) string {
	start := strings.Index(xml, mm)
	if start < 0 {
		return xml
	}
	rest := xml[start+len(mm):]
	if next := reMatrixMap.FindStringIndex(rest); next != nil {
		return rest[:next[0]]
	}
	return rest
}

func prettyBrainStructure(name string) string {
	n := strings.TrimPrefix(strings.ToUpper(name), "CIFTI_STRUCTURE_")
	return strings.Title(strings.ToLower(strings.ReplaceAll(n, "_", " ")))
}

// classifyCifti names the file's kind + label from its two axis roles.
func classifyCifti(rows, cols ciftiAxis) (kind, label string) {
	a, b := cols.role, rows.role
	has := func(x, y string) bool { return (a == x && b == y) || (a == y && b == x) }
	switch {
	case has("series", "brain_models"):
		return "timeseries", "dense timeseries"
	case has("series", "parcels"):
		return "timeseries", "parcellated timeseries"
	case a == "brain_models" && b == "brain_models":
		return "connectivity", "dense connectivity"
	case a == "parcels" && b == "parcels":
		return "connectivity", "parcellated connectivity"
	case has("scalars", "brain_models"):
		return "scalar", "dense scalar"
	case has("labels", "brain_models"):
		return "scalar", "dense label"
	case has("scalars", "parcels"):
		return "scalar", "parcellated scalar"
	}
	return "matrix", "connectivity"
}

// parseCiftiMeta reads the NIfTI-2 header + CIFTI XML and assembles the matrix
// metadata that drives the views. Rows are the on-disk outer axis (dim[6]),
// columns the inner axis (dim[5]).
func parseCiftiMeta(path string) (ciftiMeta, error) {
	f, err := os.Open(path)
	if err != nil {
		return ciftiMeta{}, err
	}
	defer func() { _ = f.Close() }()
	if nifti.IsGzip(path) {
		return ciftiMeta{}, errCompressedCifti
	}
	header, _, err := nifti.ReadHeader(f)
	if err != nil {
		return ciftiMeta{}, err
	}
	order, version, err := nifti.HeaderVersion(header)
	if err != nil || version != 2 {
		return ciftiMeta{}, errors.New("not a NIfTI-2/CIFTI file")
	}
	dimCount := nifti.Dimension2(order, header, 0)
	var prefixDims [4]int
	for index := range prefixDims {
		prefixDims[index] = nifti.Dimension2(order, header, index+1)
	}
	dim5 := nifti.Dimension2(order, header, 5)
	dim6 := nifti.Dimension2(order, header, 6)
	dim7 := nifti.Dimension2(order, header, 7)
	if dim5 <= 0 || dim6 <= 0 {
		return ciftiMeta{}, fmt.Errorf("CIFTI has no 2-D matrix (dims %d × %d)", dim6, dim5)
	}
	datatype := int(int16(order.Uint16(header[12:14])))
	dtype, bytesPer, err := ciftiScalarType(datatype)
	if err != nil {
		return ciftiMeta{}, err
	}
	voxOffset := int64(order.Uint64(header[168:176]))
	if voxOffset < nifti.Header2ReadSize {
		return ciftiMeta{}, errors.New("CIFTI voxel offset precedes the extension area")
	}
	slope, inter := nifti.Rescale2(order, header)
	xml, xerr := niftiCiftiExtension(f, order, voxOffset)
	physicalRows, physicalCols := ciftiAxis{role: "unknown", size: dim6}, ciftiAxis{role: "unknown", size: dim5}
	if xerr == nil {
		physicalRows, physicalCols = parseCiftiAxes(xml, dim5, dim6)
	}
	kind, label := classifyCifti(physicalRows, physicalCols)
	rows, cols := physicalRows, physicalCols
	// Carpet convention: brain locations on rows. If the XML put the location
	// axis on columns (scalars/series on rows), swap so the reader is uniform.
	if isLocationRole(cols.role) && !isLocationRole(rows.role) {
		rows, cols = cols, rows
		// NOTE: after a swap the on-disk (row,col) indexing no longer matches;
		// only symmetric or location-on-rows files reach the views, so we keep the
		// physical layout and treat "rows" as display rows below.
	}
	return ciftiMeta{
		kind: kind, label: label, rows: rows, cols: cols,
		voxOffset: voxOffset, order: order, dtype: dtype, bytesPer: bytesPer,
		slope: slope, inter: inter, physRows: dim6, physCols: dim5,
		physRowsAxis: physicalRows, physColsAxis: physicalCols,
		dimCount: dimCount, prefixDims: prefixDims, extraDim7: dim7,
		hasXML: xerr == nil,
	}, nil
}

func isLocationRole(role string) bool { return role == "brain_models" || role == "parcels" }

func ciftiScalarType(datatype int) (string, int, error) {
	switch datatype {
	case 16:
		return "float32", 4, nil
	case 64:
		return "float64", 8, nil
	case 8:
		return "int32", 4, nil
	default:
		return "", 0, fmt.Errorf("unsupported CIFTI datatype %d", datatype)
	}
}

// ciftiMatrix is a bounded reader over the on-disk matrix: a row is one ReadAt.
// The physical layout is data[row*physCols + col].
type ciftiMatrix struct {
	f        *os.File
	base     int64 // vox_offset
	physRows int
	physCols int
	bytesPer int
	dtype    string
	order    binary.ByteOrder
	slope    float64
	inter    float64
}

func openCiftiMatrix(path string, m ciftiMeta) (*ciftiMatrix, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	// Physical (on-disk) rows/cols follow dim[6] (outer) × dim[5] (inner). The
	// display "rows/cols" in meta may be swapped for scalar files, but the
	// endpoints below only serve timeseries (location-on-rows) and symmetric
	// connectivity, where physical rows == display rows.
	return &ciftiMatrix{
		f: f, base: m.voxOffset, physRows: m.physRows, physCols: m.physCols,
		bytesPer: m.bytesPer, dtype: m.dtype, order: m.order, slope: m.slope, inter: m.inter,
	}, nil
}

func (m *ciftiMatrix) close() { _ = m.f.Close() }

// row reads physical row r (physCols values) as float64, applying the rescale.
func (m *ciftiMatrix) row(r int) ([]float64, error) {
	if r < 0 || r >= m.physRows {
		return nil, fmt.Errorf("row %d out of range", r)
	}
	rowBytes := m.physCols * m.bytesPer
	raw := make([]byte, rowBytes)
	if _, err := m.f.ReadAt(raw, m.base+int64(r)*int64(rowBytes)); err != nil && err != io.EOF {
		return nil, err
	}
	out := make([]float64, m.physCols)
	for c := 0; c < m.physCols; c++ {
		out[c] = m.slope*m.decode(raw[c*m.bytesPer:]) + m.inter
	}
	return out, nil
}

func (m *ciftiMatrix) decode(b []byte) float64 {
	switch m.dtype {
	case "float64":
		return math.Float64frombits(m.order.Uint64(b))
	case "int32":
		return float64(int32(m.order.Uint32(b)))
	default: // float32
		return float64(math.Float32frombits(m.order.Uint32(b)))
	}
}

type ciftiThumbnailWindow struct {
	start int
	count int
}

func ciftiThumbnailWindows(cols int) []ciftiThumbnailWindow {
	if cols <= ciftiThumbnailMaxValues {
		return []ciftiThumbnailWindow{{count: cols}}
	}
	windows := make([]ciftiThumbnailWindow, ciftiThumbnailWindowCount)
	span := cols - ciftiThumbnailWindowWidth
	for i := range windows {
		windows[i] = ciftiThumbnailWindow{
			start: i * span / (ciftiThumbnailWindowCount - 1),
			count: ciftiThumbnailWindowWidth,
		}
	}
	return windows
}

func checkedNonNegativeProduct(a, b int64) (int64, bool) {
	if a < 0 || b < 0 {
		return 0, false
	}
	if a == 0 || b == 0 {
		return 0, true
	}
	if a > math.MaxInt64/b {
		return 0, false
	}
	return a * b, true
}

func validateCiftiThumbnailMeta(meta ciftiMeta) error {
	if !meta.hasXML || meta.kind != "timeseries" {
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
	if !isLocationRole(meta.physRowsAxis.role) || meta.physColsAxis.role != "series" {
		return errors.New("CIFTI thumbnail requires physical location rows and series columns")
	}
	if meta.physColsAxis.declaredSize != meta.physCols {
		return errors.New("CIFTI series point count does not match the physical series dimension")
	}
	if meta.physRowsAxis.role == "brain_models" {
		brainModelCount := int64(0)
		for _, structure := range meta.physRowsAxis.structures {
			if structure.Count <= 0 || brainModelCount > math.MaxInt64-int64(structure.Count) {
				return errors.New("invalid CIFTI brain-model index count")
			}
			brainModelCount += int64(structure.Count)
		}
		if brainModelCount != int64(meta.physRows) {
			return errors.New("CIFTI brain-model index counts do not match the physical location dimension")
		}
	}
	if meta.extraDim7 > 1 {
		return errors.New("CIFTI thumbnail does not support an extra payload axis")
	}
	if meta.extraDim7 <= 0 || meta.physRows <= 0 || meta.physCols <= 0 || meta.bytesPer <= 0 {
		return errors.New("invalid CIFTI matrix geometry")
	}
	return nil
}

func ciftiThumbnailPreflight(path string) (ciftiMeta, error) {
	meta, err := parseCiftiMeta(path)
	if err != nil {
		return ciftiMeta{}, err
	}
	if err := validateCiftiThumbnailMeta(meta); err != nil {
		return ciftiMeta{}, err
	}
	info, err := os.Stat(path)
	if err != nil {
		return ciftiMeta{}, err
	}
	if !info.Mode().IsRegular() || meta.voxOffset < nifti.Header2ReadSize || meta.voxOffset > info.Size() {
		return ciftiMeta{}, errors.New("invalid CIFTI matrix offset")
	}
	values, ok := checkedNonNegativeProduct(int64(meta.physRows), int64(meta.physCols))
	if !ok {
		return ciftiMeta{}, errors.New("CIFTI matrix dimensions overflow")
	}
	matrixBytes, ok := checkedNonNegativeProduct(values, int64(meta.bytesPer))
	if !ok || matrixBytes > info.Size()-meta.voxOffset {
		return ciftiMeta{}, errors.New("CIFTI matrix is truncated")
	}
	return meta, nil
}

// renderCiftiThumbnailPNG renders a deterministic, metadata-free carpet plot.
// It never reads a full matrix row: at most 192 rows and 256 values per row are
// fetched through small contiguous ReadAt windows, independent of declared size.
func renderCiftiThumbnailPNG(path string) ([]byte, error) {
	meta, err := ciftiThumbnailPreflight(path)
	if err != nil {
		return nil, err
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = file.Close() }()
	info, err := file.Stat()
	if err != nil {
		return nil, err
	}

	rowIndices := evenIndices(meta.physRows, ciftiThumbnailMaxRows)
	windows := ciftiThumbnailWindows(meta.physCols)
	sampledCols := 0
	for _, window := range windows {
		if window.start < 0 || window.count <= 0 || window.start > meta.physCols-window.count {
			return nil, errors.New("invalid CIFTI thumbnail sample window")
		}
		sampledCols += window.count
	}
	if sampledCols <= 0 || sampledCols > ciftiThumbnailMaxValues {
		return nil, errors.New("invalid CIFTI thumbnail sample width")
	}

	sampled := image.NewRGBA(image.Rect(0, 0, sampledCols, len(rowIndices)))
	neutral := color.RGBA{R: 0xf7, G: 0xf7, B: 0xf7, A: 0xff}
	for sampledRow, physicalRow := range rowIndices {
		rowValues := make([]float64, 0, sampledCols)
		for _, window := range windows {
			rowBase, ok := checkedNonNegativeProduct(int64(physicalRow), int64(meta.physCols))
			if !ok {
				return nil, errors.New("CIFTI row offset overflow")
			}
			valueIndex := rowBase + int64(window.start)
			if valueIndex < rowBase {
				return nil, errors.New("CIFTI sample offset overflow")
			}
			byteIndex, ok := checkedNonNegativeProduct(valueIndex, int64(meta.bytesPer))
			if !ok {
				return nil, errors.New("CIFTI sample offset overflow")
			}
			readBytes, ok := checkedNonNegativeProduct(int64(window.count), int64(meta.bytesPer))
			if !ok || byteIndex > math.MaxInt64-meta.voxOffset {
				return nil, errors.New("CIFTI sample bounds overflow")
			}
			offset := meta.voxOffset + byteIndex
			if offset < meta.voxOffset || readBytes > info.Size()-offset {
				return nil, errors.New("CIFTI sample exceeds file bounds")
			}
			raw := make([]byte, int(readBytes))
			n, readErr := file.ReadAt(raw, offset)
			if readErr != nil && readErr != io.EOF {
				return nil, readErr
			}
			if n != len(raw) {
				return nil, io.ErrUnexpectedEOF
			}
			decoder := ciftiMatrix{
				bytesPer: meta.bytesPer, dtype: meta.dtype, order: meta.order,
				slope: meta.slope, inter: meta.inter,
			}
			for i := 0; i < window.count; i++ {
				value := decoder.slope*decoder.decode(raw[i*meta.bytesPer:]) + decoder.inter
				rowValues = append(rowValues, value)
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
				z := math.Max(-ciftiCarpetClipZ, math.Min(ciftiCarpetClipZ, (value-mean)/std))
				index := int(math.Round((z + ciftiCarpetClipZ) * 255 / (2 * ciftiCarpetClipZ)))
				pixel = ciftiThumbnailRdBuLUT[index]
			}
			sampled.SetRGBA(sampledCol, sampledRow, pixel)
		}
	}

	output := image.NewRGBA(image.Rect(0, 0, ciftiThumbnailWidth, ciftiThumbnailHeight))
	for y := 0; y < ciftiThumbnailHeight; y++ {
		sourceY := y * len(rowIndices) / ciftiThumbnailHeight
		for x := 0; x < ciftiThumbnailWidth; x++ {
			sourceX := x * sampledCols / ciftiThumbnailWidth
			output.SetRGBA(x, y, sampled.RGBAAt(sourceX, sourceY))
		}
	}
	var encoded bytes.Buffer
	if err := png.Encode(&encoded, output); err != nil {
		return nil, err
	}
	return encoded.Bytes(), nil
}

var ciftiThumbnailRdBuLUT = func() [256]color.RGBA {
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

// evenIndices returns up to `count` evenly spaced indices in [0, n).
func evenIndices(n, count int) []int {
	if n <= count {
		out := make([]int, n)
		for i := range out {
			out[i] = i
		}
		return out
	}
	out := make([]int, count)
	for i := 0; i < count; i++ {
		out[i] = int(int64(i) * int64(n) / int64(count))
	}
	return out
}

type ciftiStructureBand struct {
	Name  string `json:"name"`
	Start int    `json:"start"`
	End   int    `json:"end"`
}

// buildCarpet samples up to maxRows rows and maxCols columns, z-scores each row,
// clips to ±clipZ, and packs to uint8. Structure bands are remapped into the
// sampled-row space so the frontend can group and label them.
func buildCarpet(mat *ciftiMatrix, m ciftiMeta, maxRows, maxCols int) (map[string]any, error) {
	rowIdx := evenIndices(mat.physRows, maxRows)
	colIdx := evenIndices(mat.physCols, maxCols)
	R, C := len(rowIdx), len(colIdx)
	u8 := make([]byte, R*C)
	for ri, r := range rowIdx {
		full, err := mat.row(r)
		if err != nil {
			return nil, err
		}
		// mean/std over the SAMPLED columns.
		var sum, sumsq float64
		for _, c := range colIdx {
			v := full[c]
			sum += v
			sumsq += v * v
		}
		mean := sum / float64(C)
		std := math.Sqrt(math.Max(sumsq/float64(C)-mean*mean, 0))
		if std < 1e-9 {
			std = 1
		}
		for ci, c := range colIdx {
			z := (full[c] - mean) / std
			z = math.Max(-ciftiCarpetClipZ, math.Min(ciftiCarpetClipZ, z))
			u8[ri*C+ci] = byte((z + ciftiCarpetClipZ) / (2 * ciftiCarpetClipZ) * 255)
		}
	}
	bands := remapStructures(m.rows.structures, mat.physRows, R)
	colAxis := map[string]any{"role": m.cols.role, "size": m.cols.size, "sampled": C}
	if m.cols.step > 0 {
		colAxis["step"] = m.cols.step
		colAxis["unit"] = "s"
	}
	return map[string]any{
		"rows": R, "cols": C, "clip_z": ciftiCarpetClipZ,
		"source_rows": mat.physRows, "structures": bands, "column_axis": colAxis,
		"data": base64.StdEncoding.EncodeToString(u8),
	}, nil
}

func remapStructures(src []ciftiBrainModel, physRows, sampledRows int) []ciftiStructureBand {
	if len(src) == 0 || physRows <= 0 {
		return []ciftiStructureBand{}
	}
	out := make([]ciftiStructureBand, 0, len(src))
	acc := 0
	for _, s := range src {
		start := acc * sampledRows / physRows
		end := (acc + s.Count) * sampledRows / physRows
		if end > sampledRows {
			end = sampledRows
		}
		if end > start {
			out = append(out, ciftiStructureBand{Name: s.Name, Start: start, End: end})
		}
		acc += s.Count
	}
	return out
}

// buildConnectivity produces an N×N matrix. For a *conn file it samples the
// stored matrix directly; for a timeseries it correlates N downsampled node
// signals. Values are returned as float32 with their range for the colour scale.
func buildConnectivity(mat *ciftiMatrix, m ciftiMeta, nodes int) (map[string]any, error) {
	var conn []float32
	var n int
	var labels []string
	if m.kind == "connectivity" {
		idx := evenIndices(mat.physRows, nodes)
		colSel := evenIndices(mat.physCols, nodes)
		n = len(idx)
		nc := len(colSel)
		conn = make([]float32, n*nc)
		for ri, r := range idx {
			full, err := mat.row(r)
			if err != nil {
				return nil, err
			}
			for ci, c := range colSel {
				conn[ri*nc+ci] = float32(full[c])
			}
		}
		labels = sampleNames(m.rows.names, idx)
		n = nc // square display
	} else {
		// Timeseries → correlation of N evenly-spaced node signals (z-scored).
		idx := evenIndices(mat.physRows, nodes)
		n = len(idx)
		sig := make([][]float64, n)
		for i, r := range idx {
			full, err := mat.row(r)
			if err != nil {
				return nil, err
			}
			sig[i] = zscore(full)
		}
		conn = make([]float32, n*n)
		T := float64(mat.physCols)
		for i := 0; i < n; i++ {
			conn[i*n+i] = 1
			for j := i + 1; j < n; j++ {
				var dot float64
				for t := 0; t < mat.physCols; t++ {
					dot += sig[i][t] * sig[j][t]
				}
				r := float32(dot / T)
				conn[i*n+j], conn[j*n+i] = r, r
			}
		}
		labels = structureLabelsForRows(m.rows.structures, mat.physRows, idx)
	}
	lo, hi := float32(math.Inf(1)), float32(math.Inf(-1))
	for _, v := range conn {
		if v < lo {
			lo = v
		}
		if v > hi {
			hi = v
		}
	}
	buf := make([]byte, len(conn)*4)
	for i, v := range conn {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	out := map[string]any{
		"n": n, "min": lo, "max": hi, "dtype": "float32",
		"computed": m.kind != "connectivity",
		"data":     base64.StdEncoding.EncodeToString(buf),
	}
	if len(labels) > 0 {
		out["labels"] = labels
	}
	return out, nil
}

func zscore(v []float64) []float64 {
	var sum, sumsq float64
	for _, x := range v {
		sum += x
		sumsq += x * x
	}
	mean := sum / float64(len(v))
	std := math.Sqrt(math.Max(sumsq/float64(len(v))-mean*mean, 0))
	if std < 1e-9 {
		std = 1
	}
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = (x - mean) / std
	}
	return out
}

func sampleNames(names []string, idx []int) []string {
	if len(names) == 0 {
		return nil
	}
	out := make([]string, 0, len(idx))
	for _, i := range idx {
		if i < len(names) {
			out = append(out, names[i])
		}
	}
	return out
}

// structureLabelsForRows tags each sampled node with the structure it falls in.
func structureLabelsForRows(src []ciftiBrainModel, physRows int, idx []int) []string {
	if len(src) == 0 {
		return nil
	}
	bounds := make([]int, 0, len(src)+1)
	acc := 0
	for _, s := range src {
		bounds = append(bounds, acc)
		acc += s.Count
	}
	bounds = append(bounds, acc)
	out := make([]string, len(idx))
	for i, r := range idx {
		out[i] = src[len(src)-1].Name
		for k := 0; k < len(src); k++ {
			if r >= bounds[k] && r < bounds[k+1] {
				out[i] = src[k].Name
				break
			}
		}
	}
	return out
}

// --- HTTP -------------------------------------------------------------------

func (deps ServerDeps) resolveCiftiRequest(w http.ResponseWriter, r *http.Request) (resourceRecord, string, ciftiMeta, bool) {
	_, record, path, ok := deps.resolveUploadServingRequest(w, r)
	if !ok {
		return resourceRecord{}, "", ciftiMeta{}, false
	}
	if imageFormatOf(record, path) != formatCifti {
		writeError(w, http.StatusUnsupportedMediaType, errors.New("not a CIFTI file"))
		return resourceRecord{}, "", ciftiMeta{}, false
	}
	meta, err := parseCiftiMeta(path)
	if err != nil {
		writeImageError(w, r, err)
		return resourceRecord{}, "", ciftiMeta{}, false
	}
	return record, path, meta, true
}

func (deps ServerDeps) handleGetUploadCiftiCarpet(w http.ResponseWriter, r *http.Request) {
	_, path, meta, ok := deps.resolveCiftiRequest(w, r)
	if !ok {
		return
	}
	maxRows := int(clampInt64(parseInt64Query(r, "max_rows", ciftiCarpetMaxRows), 16, ciftiCarpetMaxRows))
	maxCols := int(clampInt64(parseInt64Query(r, "max_cols", ciftiCarpetMaxCols), 8, ciftiCarpetMaxCols))
	mat, err := openCiftiMatrix(path, meta)
	if err != nil {
		writeImageError(w, r, err)
		return
	}
	defer mat.close()
	payload, err := buildCarpet(mat, meta, maxRows, maxCols)
	if err != nil {
		writeImageError(w, r, err)
		return
	}
	payload["cifti_type"] = meta.label
	writeJSON(w, http.StatusOK, payload)
}

func (deps ServerDeps) handleGetUploadCiftiConnectivity(w http.ResponseWriter, r *http.Request) {
	_, path, meta, ok := deps.resolveCiftiRequest(w, r)
	if !ok {
		return
	}
	nodes := int(clampInt64(parseInt64Query(r, "nodes", ciftiConnMaxNodes), 8, ciftiConnMaxNodes))
	mat, err := openCiftiMatrix(path, meta)
	if err != nil {
		writeImageError(w, r, err)
		return
	}
	defer mat.close()
	payload, err := buildConnectivity(mat, meta, nodes)
	if err != nil {
		writeImageError(w, r, err)
		return
	}
	payload["cifti_type"] = meta.label
	writeJSON(w, http.StatusOK, payload)
}

// writeCiftiViewer returns the kind:"cifti" descriptor: what the file is, its
// matrix shape and structures, and which views (carpet / connectivity) apply.
func (deps ServerDeps) writeCiftiViewer(w http.ResponseWriter, record resourceRecord, path string) {
	meta, err := parseCiftiMeta(path)
	if errors.Is(err, errCompressedCifti) {
		deps.writeUndecodableViewer(w, record, "Compressed CIFTI files can't be shown. Unpack the file and upload it again to see its matrix.")
		return
	}
	if err != nil {
		deps.writeUndecodableViewer(w, record, "The matrix of this CIFTI file can't be read. Download the original to open it in a desktop tool.")
		return
	}
	fileIDSegment := url.PathEscape(record.FileID)
	views := []string{"carpet"}
	switch meta.kind {
	case "timeseries":
		views = []string{"carpet", "connectivity"}
	case "connectivity":
		views = []string{"connectivity"}
	}
	structures := []map[string]any{}
	for _, s := range meta.rows.structures {
		structures = append(structures, map[string]any{"name": s.Name, "count": s.Count})
	}
	colAxis := map[string]any{"role": meta.cols.role, "size": meta.cols.size}
	if meta.cols.step > 0 {
		colAxis["step"] = meta.cols.step
		colAxis["unit"] = "s"
	}
	message := fmt.Sprintf(
		"CIFTI-2 %s — brain data on grayordinates (cortical-surface vertices + subcortical "+
			"voxels). Shown as its data matrix; the anatomical surface render needs Connectome "+
			"Workbench.", meta.label,
	)
	writeJSON(w, http.StatusOK, map[string]any{
		"kind":          "cifti",
		"decodable":     true,
		"file_id":       record.FileID,
		"original_name": record.OriginalName,
		"format":        "cifti",
		"modality":      "connectivity",
		"cifti_type":    meta.label,
		"views":         views,
		"rows":          meta.rows.size,
		"cols":          meta.cols.size,
		"structures":    structures,
		"column_axis":   colAxis,
		"service_urls": map[string]any{
			"carpet":       "/v2/uploads/" + fileIDSegment + "/cifti/carpet",
			"connectivity": "/v2/uploads/" + fileIDSegment + "/cifti/connectivity",
			"download":     "/v2/resources/" + fileIDSegment + "/download",
		},
		"message": message,
	})
}
