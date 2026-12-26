package cifti

import (
	"encoding/base64"
	"encoding/binary"
	"math"
	"os"
)

const (
	CarpetMaxRows        = 1200 // rows sampled for the carpet (viewport-bounded)
	CarpetMaxCols        = 1200 // columns kept for the carpet
	ConnectivityMaxNodes = 240  // N for the N×N connectivity matrix
	carpetClipZ          = 3.0
)

// Matrix is a bounded reader over the on-disk matrix: neighbours in a row are one ReadAt.
// The physical layout is data[row*physCols + col].
type Matrix struct {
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

func OpenMatrix(path string, m Meta) (*Matrix, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	// Physical (on-disk) rows/cols follow dim[6] (outer) × dim[5] (inner). The
	// display "rows/cols" in meta may be swapped for scalar files, but the
	// endpoints below only serve timeseries (location-on-rows) and symmetric
	// connectivity, where physical rows == display rows.
	return &Matrix{
		f: f, base: m.voxOffset, physRows: m.physRows, physCols: m.physCols,
		bytesPer: m.bytesPer, dtype: m.dtype, order: m.order, slope: m.slope, inter: m.inter,
	}, nil
}

func (m *Matrix) Close() { _ = m.f.Close() }

// row reads physical row r (physCols values) as float64, applying the rescale.
func (m *Matrix) row(r int) ([]float64, error) {
	return m.part(make([]float64, 0, m.physCols), r, 0, m.physCols)
}

// part appends count values of a physical row, the first of them in column first.
func (m *Matrix) part(values []float64, row, first, count int) ([]float64, error) {
	raw := make([]byte, count*m.bytesPer)
	if _, err := m.f.ReadAt(raw, m.base+(int64(row)*int64(m.physCols)+int64(first))*int64(m.bytesPer)); err != nil {
		return nil, err
	}
	for ; len(raw) > 0; raw = raw[m.bytesPer:] {
		values = append(values, m.slope*m.decode(raw)+m.inter)
	}
	return values, nil
}

func (m *Matrix) decode(b []byte) float64 {
	switch m.dtype {
	case "float64":
		return math.Float64frombits(m.order.Uint64(b))
	case "int32":
		return float64(int32(m.order.Uint32(b)))
	default: // float32
		return float64(math.Float32frombits(m.order.Uint32(b)))
	}
}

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

type structureBand struct {
	Name  string `json:"name"`
	Start int    `json:"start"`
	End   int    `json:"end"`
}

// Carpet samples up to maxRows rows and maxCols columns, z-scores each row,
// clips to ±clipZ, and packs to uint8. Structure bands are remapped into the
// sampled-row space so the frontend can group and label them.
func Carpet(mat *Matrix, m Meta, maxRows, maxCols int) (map[string]any, error) {
	rowIdx := evenIndices(mat.physRows, maxRows)
	colIdx := evenIndices(mat.physCols, maxCols)
	R, C := len(rowIdx), len(colIdx)
	u8 := make([]byte, R*C)
	for ri, r := range rowIdx {
		full, err := mat.row(r)
		if err != nil {
			return nil, err
		}
		sampled := make([]float64, C)
		for ci, c := range colIdx {
			sampled[ci] = full[c]
		}
		scores, _ := zScores(sampled)
		for ci, z := range scores {
			if math.IsNaN(z) {
				z = 0
			}
			z = math.Max(-carpetClipZ, math.Min(carpetClipZ, z))
			u8[ri*C+ci] = byte((z + carpetClipZ) / (2 * carpetClipZ) * 255)
		}
	}
	bands := remapStructures(m.Rows.Structures, mat.physRows, R)
	colAxis := map[string]any{"role": m.Cols.Role, "size": m.Cols.Size, "sampled": C}
	if m.Cols.Step > 0 {
		colAxis["step"] = m.Cols.Step
		colAxis["unit"] = "s"
	}
	return map[string]any{
		"rows": R, "cols": C, "clip_z": carpetClipZ,
		"source_rows": mat.physRows, "structures": bands, "column_axis": colAxis,
		"data": base64.StdEncoding.EncodeToString(u8),
	}, nil
}

func remapStructures(src []BrainModel, physRows, sampledRows int) []structureBand {
	if len(src) == 0 || physRows <= 0 {
		return []structureBand{}
	}
	out := make([]structureBand, 0, len(src))
	acc := 0
	for _, s := range src {
		start := acc * sampledRows / physRows
		end := (acc + s.Count) * sampledRows / physRows
		if end > sampledRows {
			end = sampledRows
		}
		if end > start {
			out = append(out, structureBand{Name: s.Name, Start: start, End: end})
		}
		acc += s.Count
	}
	return out
}

// Connectivity produces an N×N matrix. For a *conn file it samples the
// stored matrix directly; for a timeseries it correlates N downsampled node
// signals. Values are returned as float32 with their range for the colour scale.
func Connectivity(mat *Matrix, m Meta, nodes int) (map[string]any, error) {
	var conn []float32
	var n int
	var labels []string
	if m.Kind == "connectivity" {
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
		labels = sampleNames(m.Rows.names, idx)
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
			sig[i], _ = zScores(full)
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
		labels = structureLabelsForRows(m.Rows.Structures, mat.physRows, idx)
	}
	lo, hi := float32(math.MaxFloat32), float32(-math.MaxFloat32)
	for _, v := range conn {
		if v >= -math.MaxFloat32 && v <= math.MaxFloat32 {
			lo, hi = min(lo, v), max(hi, v)
		}
	}
	if lo > hi { // JSON has no infinity to say that there is no finite value
		lo, hi = 0, 0
	}
	buf := make([]byte, len(conn)*4)
	for i, v := range conn {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	out := map[string]any{
		"n": n, "min": lo, "max": hi, "dtype": "float32",
		"computed": m.Kind != "connectivity",
		"data":     base64.StdEncoding.EncodeToString(buf),
	}
	if len(labels) > 0 {
		out["labels"] = labels
	}
	return out, nil
}

// zScores puts a row on a common scale, on which its mean is 0 and one standard deviation is 1. Values that are
// not finite do not count and have no score (NaN). Without any spread all scores are 0.
func zScores(row []float64) (scores []float64, spread bool) {
	finite := func(value float64) bool { return !math.IsNaN(value) && !math.IsInf(value, 0) }
	// Welford's running mean and sum of squares: exact for a constant row, and no digits are lost where the values
	// are far from 0 and close to each other.
	mean, squares, count := 0.0, 0.0, 0.0
	for _, value := range row {
		if finite(value) {
			count++
			delta := value - mean
			mean += delta / count
			squares += delta * (value - mean)
		}
	}
	deviation := math.Sqrt(squares / count)
	spread = deviation > 1e-12 && finite(deviation)
	scores = make([]float64, len(row))
	for i, value := range row {
		if !finite(value) {
			scores[i] = math.NaN()
		} else if spread {
			scores[i] = (value - mean) / deviation
		}
	}
	return scores, spread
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
func structureLabelsForRows(src []BrainModel, physRows int, idx []int) []string {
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
