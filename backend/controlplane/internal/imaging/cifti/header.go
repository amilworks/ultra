// Package cifti reads CIFTI-2 files and draws their matrix: a carpet plot, a connectivity matrix and a thumbnail.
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
package cifti

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"regexp"
	"strconv"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/nifti"
)

const (
	maxParcelNames = 512

	// The four bytes behind the header of a NIfTI-2 file say whether extensions follow.
	extensionFlagOffset   = 540
	extensionOffset       = extensionFlagOffset + 4
	extensionScanMaxBytes = int64(64 << 20)
	xmlMaxBytes           = int64(8 << 20)
	extensionMaxCount     = 64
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

var ErrCompressed = errors.New("compressed CIFTI files cannot be shown; unpack the file and upload it again")

type BrainModel struct {
	Name  string
	Count int
}

type Axis struct {
	Role         string // "series" | "brain_models" | "parcels" | "scalars" | "labels" | "unknown"
	Size         int
	declaredSize int
	Step         float64 // SERIES step (seconds); 0 otherwise
	Structures   []BrainModel
	names        []string
}

type Meta struct {
	Kind         string // "timeseries" | "connectivity" | "scalar" | "matrix"
	Label        string // human, e.g. "dense timeseries"
	Rows         Axis
	Cols         Axis
	voxOffset    int64
	order        binary.ByteOrder
	dtype        string
	bytesPer     int
	slope        float64
	inter        float64
	physRows     int
	physCols     int
	physRowsAxis Axis
	physColsAxis Axis
	dimCount     int
	prefixDims   [4]int
	extraDim7    int
	hasXML       bool
}

// readXML pulls the CIFTI XML out of the NIfTI-2 extension list.
func readXML(f io.ReadSeeker, order binary.ByteOrder, voxOffset int64) (string, error) {
	if voxOffset < extensionOffset {
		return "", errors.New("CIFTI voxel offset precedes the extension area")
	}
	if _, err := f.Seek(extensionFlagOffset, io.SeekStart); err != nil {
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
	position := int64(extensionOffset)
	scanned := int64(0)
	for i := 0; i < extensionMaxCount; i++ {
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
		if esize > extensionScanMaxBytes-scanned {
			return "", errors.New("CIFTI extension scan exceeds the aggregate limit")
		}
		scanned += esize
		bodyBytes := esize - 8
		if ecode == 32 {
			if bodyBytes > xmlMaxBytes {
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

// nameEndings are the double-extension names CIFTI uses. Used as a
// fallback when the header is unavailable; the intent code is authoritative.
var nameEndings = []string{
	".dtseries.nii", ".dscalar.nii", ".dlabel.nii", ".dconn.nii",
	".pconn.nii", ".ptseries.nii", ".pscalar.nii", ".plabel.nii",
	".pdconn.nii", ".dpconn.nii", ".pconnseries.nii", ".pconnscalar.nii",
}

func hasCiftiName(name string) bool {
	lower := strings.ToLower(strings.TrimSpace(name))
	lower = strings.TrimSuffix(lower, ".gz")
	for _, ext := range nameEndings {
		if strings.HasSuffix(lower, ext) {
			return true
		}
	}
	return false
}

// Detect reports whether a file is a CIFTI file. Errors (unreadable, not NIfTI-2) give false so
// the caller falls through to the normal NIfTI-1/2 volume path.
func Detect(path string, originalName string) bool {
	header, err := nifti.HeaderOf(path)
	return err == nil && isCifti(header, originalName)
}

// isCifti reports whether a NIfTI-2 header carries a CIFTI connectivity
// intent code (or, as a fallback, the name matches a CIFTI double extension).
func isCifti(header nifti.Header, name string) bool {
	return header.Version == 2 && (header.IntentCode >= 3000 && header.IntentCode < 3100 || hasCiftiName(name))
}

func indexOfZero(b []byte) int {
	for i, c := range b {
		if c == 0 {
			return i
		}
	}
	return -1
}

// parseAxes maps each CIFTI matrix dimension to a role from the XML. CIFTI
// matrix dimension i corresponds to NIfTI dim[5+i]; on disk NIfTI dim[5] is the
// fast (column) axis and dim[6] the slow (row) axis, so dim-0 → cols, dim-1 →
// rows. Defensive: an unparseable map leaves the axis role "unknown".
func parseAxes(xml string, dim5, dim6 int) (rows, cols Axis) {
	cols = Axis{Role: "unknown", Size: dim5}
	rows = Axis{Role: "unknown", Size: dim6}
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
		axis := Axis{Role: role}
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
				axis.Step = step
			}
			if m := reSeriesUnit.FindStringSubmatch(mm); m != nil && strings.EqualFold(m[1], "HZ") {
				axis.Step = 0 // spectral axis; leave as index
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
					axis.Structures = append(axis.Structures, BrainModel{Name: name, Count: count})
				}
			}
		case "parcels":
			names := reParcelName.FindAllStringSubmatch(region, -1)
			for i, n := range names {
				if i >= maxParcelNames {
					break
				}
				axis.names = append(axis.names, n[1])
			}
		}
		// "0,1" applies to BOTH dims (a symmetric connectivity map).
		for _, d := range strings.Split(applies, ",") {
			switch strings.TrimSpace(d) {
			case "0":
				axis.Size = dim5
				cols = axis
			case "1":
				axis.Size = dim6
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

// classify names the file's kind + label from its two axis roles.
func classify(rows, cols Axis) (kind, label string) {
	a, b := cols.Role, rows.Role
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

// ReadMeta reads the NIfTI-2 header + CIFTI XML and assembles the matrix
// metadata that drives the views. Rows are the on-disk outer axis (dim[6]),
// columns the inner axis (dim[5]). The file holds all of the matrix it returns.
func ReadMeta(path string) (Meta, error) {
	f, err := os.Open(path)
	if err != nil {
		return Meta{}, err
	}
	defer func() { _ = f.Close() }()
	if nifti.IsGzip(path) {
		return Meta{}, ErrCompressed
	}
	header, err := nifti.ReadHeader(f)
	if err != nil {
		return Meta{}, err
	}
	if header.Version != 2 {
		return Meta{}, errors.New("not a NIfTI-2/CIFTI file")
	}
	dimCount := header.Dimension(0)
	var prefixDims [4]int
	for index := range prefixDims {
		prefixDims[index] = header.Dimension(index + 1)
	}
	dim5 := header.Dimension(5)
	dim6 := header.Dimension(6)
	dim7 := header.Dimension(7)
	if dim5 <= 0 || dim6 <= 0 {
		return Meta{}, fmt.Errorf("CIFTI has no 2-D matrix (dims %d × %d)", dim6, dim5)
	}
	dtype, bytesPer, err := scalarType(header.DataType)
	if err != nil {
		return Meta{}, err
	}
	if header.VoxOffset < header.Size() {
		return Meta{}, errors.New("CIFTI voxel offset precedes the extension area")
	}
	info, err := f.Stat()
	if err != nil {
		return Meta{}, err
	}
	if rows := (info.Size() - header.VoxOffset) / int64(bytesPer) / int64(dim5); rows < int64(dim6) {
		return Meta{}, errors.New("CIFTI matrix is truncated")
	}
	slope, inter := header.Rescale()
	xml, xerr := readXML(f, header.Order, header.VoxOffset)
	physicalRows, physicalCols := Axis{Role: "unknown", Size: dim6}, Axis{Role: "unknown", Size: dim5}
	if xerr == nil {
		physicalRows, physicalCols = parseAxes(xml, dim5, dim6)
	}
	kind, label := classify(physicalRows, physicalCols)
	rows, cols := physicalRows, physicalCols
	// Carpet convention: brain locations on rows. If the XML put the location
	// axis on columns (scalars/series on rows), swap so the reader is uniform.
	if isLocationRole(cols.Role) && !isLocationRole(rows.Role) {
		rows, cols = cols, rows
		// NOTE: after a swap the on-disk (row,col) indexing no longer matches;
		// only symmetric or location-on-rows files reach the views, so we keep the
		// physical layout and treat "rows" as display rows below.
	}
	return Meta{
		Kind: kind, Label: label, Rows: rows, Cols: cols,
		voxOffset: header.VoxOffset, order: header.Order, dtype: dtype, bytesPer: bytesPer,
		slope: slope, inter: inter, physRows: dim6, physCols: dim5,
		physRowsAxis: physicalRows, physColsAxis: physicalCols,
		dimCount: dimCount, prefixDims: prefixDims, extraDim7: dim7,
		hasXML: xerr == nil,
	}, nil
}

func isLocationRole(role string) bool { return role == "brain_models" || role == "parcels" }

func scalarType(datatype int16) (string, int, error) {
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
