package cifti

import (
	"bytes"
	"compress/gzip"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"image/color"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/imagingtest"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/imaging/nifti"
)

func TestRenderThumbnailIsDeterministic(t *testing.T) {
	t.Parallel()
	path, _ := imagingtest.WriteCifti(t, "rest.dtseries.nii", 240, 300, func(row, col int) float32 {
		return float32(math.Sin(float64(col)/13) + math.Cos(float64(row)/17))
	})
	first, err := RenderThumbnail(path)
	if err != nil {
		t.Fatalf("render CIFTI thumbnail: %v", err)
	}
	second, err := RenderThumbnail(path)
	if err != nil {
		t.Fatalf("render repeated CIFTI thumbnail: %v", err)
	}
	if !bytes.Equal(first, second) {
		t.Fatal("repeated CIFTI thumbnails are not byte-identical")
	}
	config, err := png.DecodeConfig(bytes.NewReader(first))
	if err != nil {
		t.Fatalf("decode thumbnail config: %v", err)
	}
	if config.Width != thumbnailWidth || config.Height != thumbnailHeight {
		t.Fatalf("thumbnail dimensions = %dx%d, want %dx%d", config.Width, config.Height, thumbnailWidth, thumbnailHeight)
	}
	decoded, err := png.Decode(bytes.NewReader(first))
	if err != nil {
		t.Fatalf("decode thumbnail: %v", err)
	}
	firstPixel := color.RGBAModel.Convert(decoded.At(0, 0)).(color.RGBA)
	nonuniform := false
	for y := 0; y < decoded.Bounds().Dy() && !nonuniform; y++ {
		for x := 0; x < decoded.Bounds().Dx(); x++ {
			if color.RGBAModel.Convert(decoded.At(x, y)).(color.RGBA) != firstPixel {
				nonuniform = true
				break
			}
		}
	}
	if !nonuniform {
		t.Fatal("CIFTI thumbnail pixels are uniform")
	}
}

func TestRenderThumbnailIsNeutralForConstantAndNonfiniteRows(t *testing.T) {
	t.Parallel()
	path, _ := imagingtest.WriteCifti(t, "neutral.dtseries.nii", 3, 300, func(row, col int) float32 {
		switch row {
		case 0:
			return 7
		case 1:
			return float32(math.NaN())
		default:
			if col%2 == 0 {
				return float32(math.Inf(1))
			}
			return float32(math.Inf(-1))
		}
	})
	body, err := RenderThumbnail(path)
	if err != nil {
		t.Fatalf("render neutral CIFTI thumbnail: %v", err)
	}
	decoded, err := png.Decode(bytes.NewReader(body))
	if err != nil {
		t.Fatalf("decode neutral thumbnail: %v", err)
	}
	want := color.RGBA{R: 0xf7, G: 0xf7, B: 0xf7, A: 0xff}
	for y := 0; y < decoded.Bounds().Dy(); y++ {
		for x := 0; x < decoded.Bounds().Dx(); x++ {
			if got := color.RGBAModel.Convert(decoded.At(x, y)).(color.RGBA); got != want {
				t.Fatalf("neutral thumbnail pixel (%d,%d) = %#v, want %#v", x, y, got, want)
			}
		}
	}
}

func TestRenderThumbnailRejectsMalformedTruncatedAndGzip(t *testing.T) {
	t.Parallel()
	path, payload := imagingtest.WriteCifti(t, "matrix.dtseries.nii", 4, 300, func(row, col int) float32 {
		return float32(row + col)
	})
	truncated := filepath.Join(t.TempDir(), "truncated.dtseries.nii")
	if err := os.WriteFile(truncated, payload[:len(payload)-4], 0o600); err != nil {
		t.Fatalf("write truncated fixture: %v", err)
	}
	malformedBytes := append([]byte(nil), payload...)
	binary.LittleEndian.PutUint32(malformedBytes[extensionOffset:extensionOffset+4], 15)
	malformed := filepath.Join(t.TempDir(), "malformed.dtseries.nii")
	if err := os.WriteFile(malformed, malformedBytes, 0o600); err != nil {
		t.Fatalf("write malformed fixture: %v", err)
	}
	gzipPath := filepath.Join(t.TempDir(), "matrix.dtseries.nii.gz")
	gzipFile, err := os.Create(gzipPath)
	if err != nil {
		t.Fatalf("create gzip fixture: %v", err)
	}
	gzipWriter := gzip.NewWriter(gzipFile)
	if _, err := gzipWriter.Write(payload); err != nil {
		t.Fatalf("write gzip fixture: %v", err)
	}
	if err := gzipWriter.Close(); err != nil {
		t.Fatalf("close gzip writer: %v", err)
	}
	if err := gzipFile.Close(); err != nil {
		t.Fatalf("close gzip fixture: %v", err)
	}
	for _, candidate := range []string{truncated, malformed, gzipPath} {
		if _, err := RenderThumbnail(candidate); err == nil {
			t.Fatalf("RenderThumbnail(%q) succeeded, want clean failure", candidate)
		}
	}
	if _, err := RenderThumbnail(path); err != nil {
		t.Fatalf("valid control fixture failed: %v", err)
	}
}

func TestRenderThumbnailRejectsNonTimeseriesAndExtraPayloadAxis(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name    string
		rowRole string
		colRole string
		dim7    int
	}{
		{name: "dscalar", rowRole: "brain_models", colRole: "scalars", dim7: 1},
		{name: "dlabel", rowRole: "brain_models", colRole: "labels", dim7: 1},
		{name: "connectivity", rowRole: "brain_models", colRole: "brain_models", dim7: 1},
		{name: "transposed-timeseries", rowRole: "series", colRole: "brain_models", dim7: 1},
		{name: "extra-dim", rowRole: "brain_models", colRole: "series", dim7: 2},
	}
	for _, test := range tests {
		test := test
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			path, _ := imagingtest.WriteCiftiWithOptions(t, test.name+".nii", 4, 8, imagingtest.CiftiOptions{
				RowRole: test.rowRole,
				ColRole: test.colRole,
				Dim7:    test.dim7,
			}, func(row, col int) float32 {
				return float32(row + col)
			})
			if _, err := RenderThumbnail(path); err == nil {
				t.Fatal("RenderThumbnail succeeded for unsupported matrix semantics")
			}
		})
	}
}

func TestRenderThumbnailRejectsIncompatibleNiftiDimensions(t *testing.T) {
	t.Parallel()
	_, payload := imagingtest.WriteCifti(t, "dimensions.dtseries.nii", 4, 8, func(row, col int) float32 {
		return float32(row + col)
	})
	tests := []struct {
		name  string
		index int
		value uint64
	}{
		{name: "dimension-count", index: 0, value: 5},
		{name: "non-singleton-prefix", index: 3, value: 2},
	}
	for _, test := range tests {
		test := test
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			malformed := append([]byte(nil), payload...)
			offset := 16 + test.index*8
			binary.LittleEndian.PutUint64(malformed[offset:offset+8], test.value)
			path := filepath.Join(t.TempDir(), test.name+".dtseries.nii")
			if err := os.WriteFile(path, malformed, 0o600); err != nil {
				t.Fatalf("write incompatible CIFTI fixture: %v", err)
			}
			if _, err := RenderThumbnail(path); err == nil {
				t.Fatal("RenderThumbnail accepted incompatible NIfTI dimensions")
			}
		})
	}
}

func TestRenderThumbnailRejectsXMLDimensionCountMismatch(t *testing.T) {
	t.Parallel()
	_, payload := imagingtest.WriteCifti(t, "counts.dtseries.nii", 4, 300, func(row, col int) float32 {
		return float32(row + col)
	})
	tests := []struct {
		name string
		old  string
		new  string
	}{
		{name: "series-points", old: `NumberOfSeriesPoints="300"`, new: `NumberOfSeriesPoints="299"`},
		{name: "brain-model-count", old: `IndexCount="4"`, new: `IndexCount="3"`},
	}
	for _, test := range tests {
		test := test
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			malformed := bytes.Replace(payload, []byte(test.old), []byte(test.new), 1)
			if bytes.Equal(malformed, payload) {
				t.Fatalf("fixture marker %q was not found", test.old)
			}
			path := filepath.Join(t.TempDir(), test.name+".dtseries.nii")
			if err := os.WriteFile(path, malformed, 0o600); err != nil {
				t.Fatalf("write mismatched CIFTI fixture: %v", err)
			}
			if _, err := RenderThumbnail(path); err == nil {
				t.Fatal("RenderThumbnail accepted mismatched XML dimensions")
			}
		})
	}
}

type countingReadSeeker struct {
	*bytes.Reader
	readBytes int64
}

func (reader *countingReadSeeker) Read(body []byte) (int, error) {
	read, err := reader.Reader.Read(body)
	reader.readBytes += int64(read)
	return read, err
}

func TestReadXMLSeeksPastLargeUnrelatedExtension(t *testing.T) {
	t.Parallel()
	_, payload := imagingtest.WriteCiftiWithOptions(t, "large-extension.dtseries.nii", 2, 3, imagingtest.CiftiOptions{
		RowRole:                "brain_models",
		ColRole:                "series",
		Dim7:                   1,
		UnrelatedExtensionSize: 20 << 20,
	}, func(row, col int) float32 {
		return float32(row + col)
	})
	reader := &countingReadSeeker{Reader: bytes.NewReader(payload)}
	voxOffset := int64(binary.LittleEndian.Uint64(payload[168:176]))
	xml, err := readXML(reader, binary.LittleEndian, voxOffset)
	if err != nil {
		t.Fatalf("readXML: %v", err)
	}
	if !strings.Contains(xml, "CIFTI_INDEX_TYPE_SERIES") {
		t.Fatalf("unexpected CIFTI XML: %q", xml)
	}
	if reader.readBytes >= int64(1<<20) {
		t.Fatalf("extension scanner read %d bytes; large unrelated body was not seek-skipped", reader.readBytes)
	}
}

// The next four tests check the reader against files that nibabel wrote (ground truth for the byte layout + XML).
// They are skipped unless the variables point at them:
//
//	ULTRA_CIFTI_DTSERIES_FIXTURE  a dense timeseries, 2240 places in 4 structures × 300 points of 0.72 s
//	ULTRA_CIFTI_PCONN_FIXTURE     a parcellated connectivity, 100 × 100 correlations

func TestReadMetaOfADenseTimeseries(t *testing.T) {
	path := os.Getenv("ULTRA_CIFTI_DTSERIES_FIXTURE")
	if path == "" {
		t.Skip("set ULTRA_CIFTI_DTSERIES_FIXTURE")
	}
	meta, err := ReadMeta(path)
	if err != nil {
		t.Fatalf("ReadMeta: %v", err)
	}
	if meta.Kind != "timeseries" {
		t.Fatalf("kind = %q, want timeseries", meta.Kind)
	}
	if meta.Rows.Role != "brain_models" || meta.Cols.Role != "series" {
		t.Fatalf("axes = rows:%q cols:%q, want brain_models/series", meta.Rows.Role, meta.Cols.Role)
	}
	if meta.Rows.Size != 2240 || meta.Cols.Size != 300 {
		t.Fatalf("dims = %d rows × %d cols, want 2240 × 300", meta.Rows.Size, meta.Cols.Size)
	}
	if meta.Cols.Step != 0.72 {
		t.Fatalf("TR = %v, want 0.72", meta.Cols.Step)
	}
	got := 0
	for _, s := range meta.Rows.Structures {
		got += s.Count
	}
	if len(meta.Rows.Structures) != 4 || got != 2240 {
		t.Fatalf("structures = %+v (sum %d), want 4 summing to 2240", meta.Rows.Structures, got)
	}
	if meta.Rows.Structures[0].Name != "Cortex Left" {
		t.Fatalf("first structure = %q, want Cortex Left", meta.Rows.Structures[0].Name)
	}
}

func TestCarpetOfADenseTimeseries(t *testing.T) {
	path := os.Getenv("ULTRA_CIFTI_DTSERIES_FIXTURE")
	if path == "" {
		t.Skip("set ULTRA_CIFTI_DTSERIES_FIXTURE")
	}
	meta, err := ReadMeta(path)
	if err != nil {
		t.Fatalf("ReadMeta: %v", err)
	}
	mat, err := OpenMatrix(path, meta)
	if err != nil {
		t.Fatalf("OpenMatrix: %v", err)
	}
	defer mat.Close()
	payload, err := Carpet(mat, meta, 800, 300)
	if err != nil {
		t.Fatalf("Carpet: %v", err)
	}
	rows := payload["rows"].(int)
	cols := payload["cols"].(int)
	if rows != 800 || cols != 300 {
		t.Fatalf("carpet %d×%d, want 800×300", rows, cols)
	}
	raw, err := base64.StdEncoding.DecodeString(payload["data"].(string))
	if err != nil || len(raw) != rows*cols {
		t.Fatalf("carpet data length %d, want %d", len(raw), rows*cols)
	}
	bands := payload["structures"].([]structureBand)
	if len(bands) != 4 || bands[0].Start != 0 || bands[3].End != rows {
		t.Fatalf("structure bands wrong: %+v", bands)
	}
}

func TestConnectivityComputedFromTimeseries(t *testing.T) {
	path := os.Getenv("ULTRA_CIFTI_DTSERIES_FIXTURE")
	if path == "" {
		t.Skip("set ULTRA_CIFTI_DTSERIES_FIXTURE")
	}
	meta, _ := ReadMeta(path)
	mat, err := OpenMatrix(path, meta)
	if err != nil {
		t.Fatalf("OpenMatrix: %v", err)
	}
	defer mat.Close()
	payload, err := Connectivity(mat, meta, 120)
	if err != nil {
		t.Fatalf("Connectivity: %v", err)
	}
	n := payload["n"].(int)
	if n != 120 || payload["computed"] != true {
		t.Fatalf("connectivity n=%d computed=%v, want 120/true", n, payload["computed"])
	}
	vals := decodeFloat32(t, payload["data"].(string), n*n)
	// Diagonal is exactly 1; matrix symmetric; values in [-1, 1].
	for i := 0; i < n; i++ {
		if math.Abs(float64(vals[i*n+i])-1) > 1e-5 {
			t.Fatalf("diagonal[%d] = %v, want 1", i, vals[i*n+i])
		}
		for j := 0; j < n; j++ {
			if vals[i*n+j] < -1.001 || vals[i*n+j] > 1.001 {
				t.Fatalf("corr out of range at %d,%d: %v", i, j, vals[i*n+j])
			}
			if math.Abs(float64(vals[i*n+j]-vals[j*n+i])) > 1e-5 {
				t.Fatalf("not symmetric at %d,%d", i, j)
			}
		}
	}
}

func TestConnectivityStoredInTheFile(t *testing.T) {
	path := os.Getenv("ULTRA_CIFTI_PCONN_FIXTURE")
	if path == "" {
		t.Skip("set ULTRA_CIFTI_PCONN_FIXTURE")
	}
	meta, err := ReadMeta(path)
	if err != nil {
		t.Fatalf("ReadMeta: %v", err)
	}
	if meta.Kind != "connectivity" || meta.Label != "parcellated connectivity" {
		t.Fatalf("kind/label = %q/%q, want connectivity/parcellated connectivity", meta.Kind, meta.Label)
	}
	if meta.Rows.Size != 100 || meta.Cols.Size != 100 {
		t.Fatalf("dims = %d × %d, want 100 × 100", meta.Rows.Size, meta.Cols.Size)
	}
	mat, _ := OpenMatrix(path, meta)
	defer mat.Close()
	payload, err := Connectivity(mat, meta, 100)
	if err != nil {
		t.Fatalf("Connectivity: %v", err)
	}
	if payload["computed"] != false {
		t.Fatalf("pconn should serve the stored matrix directly (computed=false)")
	}
	vals := decodeFloat32(t, payload["data"].(string), 100*100)
	// It's a correlation matrix → unit diagonal.
	if math.Abs(float64(vals[0])-1) > 1e-4 {
		t.Fatalf("pconn[0,0] = %v, want ~1", vals[0])
	}
}

func decodeFloat32(t *testing.T, b64 string, n int) []float32 {
	t.Helper()
	raw, err := base64.StdEncoding.DecodeString(b64)
	if err != nil || len(raw) != n*4 {
		t.Fatalf("bad float payload: len %d want %d (err %v)", len(raw), n*4, err)
	}
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return out
}

func TestZScores(t *testing.T) {
	t.Parallel()
	nan, scores := math.NaN(), []float64{-3 / math.Sqrt(5), -1 / math.Sqrt(5), 1 / math.Sqrt(5), 3 / math.Sqrt(5)}
	for name, test := range map[string]struct {
		row, want []float64
		spread    bool
	}{
		"a row":                {[]float64{2, 4, 6, 8}, scores, true},
		"far from 0":           {[]float64{1e9 + 2, 1e9 + 4, 1e9 + 6, 1e9 + 8}, scores, true},
		"with missing values":  {[]float64{2, 4, nan, 6, 8, math.Inf(1)}, []float64{scores[0], scores[1], nan, scores[2], scores[3], nan}, true},
		"always the same":      {[]float64{0.1, 0.1, nan, 0.1}, []float64{0, 0, nan, 0}, false},
		"without a real value": {[]float64{nan, math.Inf(-1)}, []float64{nan, nan}, false},
	} {
		got, spread := zScores(test.row)
		if len(got) != len(test.want) || spread != test.spread {
			t.Fatalf("%s: scores = %v, spread = %v", name, got, spread)
		}
		for i, want := range test.want {
			if math.IsNaN(got[i]) != math.IsNaN(want) || math.Abs(got[i]-want) > 1e-12 {
				t.Errorf("%s: scores = %v, want %v", name, got, test.want)
			}
		}
	}
}

// One value that is missing leaves the rest of its row readable, and its correlations unknown.
func TestCarpetAndConnectivityWithAMissingValue(t *testing.T) {
	t.Parallel()
	nan := float32(math.NaN())
	values := [][]float32{{2, 4, 6, 8, 5}, {8, 6, 4, 2, 5}, {2, 4, 6, 8, nan}}
	path, _ := imagingtest.WriteCifti(t, "missing.dtseries.nii", 3, 5, func(row, col int) float32 { return values[row][col] })
	meta, err := ReadMeta(path)
	if err != nil {
		t.Fatal(err)
	}
	mat, err := OpenMatrix(path, meta)
	if err != nil {
		t.Fatal(err)
	}
	defer mat.Close()
	carpet, err := Carpet(mat, meta, CarpetMaxRows, CarpetMaxCols)
	if err != nil {
		t.Fatal(err)
	}
	// -3 to 3 standard deviations are 0 to 255, so 127 is the mean of the row. It also stands for no value.
	want := []byte{63, 106, 148, 191, 127, 191, 148, 106, 63, 127, 70, 108, 146, 184, 127}
	if got, err := base64.StdEncoding.DecodeString(carpet["data"].(string)); err != nil || !bytes.Equal(got, want) {
		t.Errorf("carpet = %v, want %v", got, want)
	}
	connectivity, err := Connectivity(mat, meta, ConnectivityMaxNodes)
	if err != nil {
		t.Fatal(err)
	}
	r := decodeFloat32(t, connectivity["data"].(string), 9)
	if r[0] != 1 || math.Abs(float64(r[1])+1) > 1e-6 || r[2] == r[2] || r[5] == r[5] || r[8] != 1 {
		t.Errorf("correlations = %v", r)
	}
}

// Correlations on Fisher's scale are infinite on the diagonal.
func TestConnectivityWithInfiniteValues(t *testing.T) {
	t.Parallel()
	inf := float32(math.Inf(1))
	for name, test := range map[string]struct {
		values   [2][2]float32
		min, max float32
	}{
		"diagonal": {[2][2]float32{{inf, 0.5}, {-0.25, inf}}, -0.25, 0.5},
		"all":      {[2][2]float32{{inf, inf}, {inf, inf}}, 0, 0},
	} {
		path, _ := imagingtest.WriteCiftiWithOptions(t, "z.pconn.nii", 2, 2, imagingtest.CiftiOptions{RowRole: "parcels", ColRole: "parcels"},
			func(row, col int) float32 { return test.values[row][col] })
		meta, err := ReadMeta(path)
		if err != nil {
			t.Fatal(err)
		}
		mat, err := OpenMatrix(path, meta)
		if err != nil {
			t.Fatal(err)
		}
		connectivity, err := Connectivity(mat, meta, ConnectivityMaxNodes)
		mat.Close()
		if err != nil {
			t.Fatal(err)
		}
		if _, err := json.Marshal(connectivity); err != nil || connectivity["min"] != test.min || connectivity["max"] != test.max {
			t.Errorf("%s: min = %v, max = %v, error %v", name, connectivity["min"], connectivity["max"], err)
		}
		if r := decodeFloat32(t, connectivity["data"].(string), 4); r[0] != inf || r[1] != test.values[0][1] {
			t.Errorf("%s: values = %v", name, r)
		}
	}
}

func TestIsCifti(t *testing.T) {
	t.Parallel()
	for name, test := range map[string]struct {
		file imagingtest.Nifti2
		want bool
	}{
		// A CIFTI dense timeseries: intent code 3002, trivial spatial dims, matrix in
		// the last dims.
		"matrix.nii": {imagingtest.Nifti2{Dim: []int64{1, 1, 1, 1, 1200, 91282}, IntentCode: 3002}, true},
		// Filename fallback (no intent code) still catches it.
		"scan.dscalar.nii": {imagingtest.Nifti2{Dim: []int64{1, 1, 1, 1, 5, 7}}, true},
		// A real NIfTI-2 spatial volume is NOT CIFTI.
		"brain.nii": {imagingtest.Nifti2{Dim: []int64{40, 48, 32}}, false},
	} {
		header, err := nifti.ReadHeader(bytes.NewReader(test.file.Bytes()))
		if err != nil {
			t.Fatal(err)
		}
		if got := isCifti(header, name); got != test.want {
			t.Errorf("%s: CIFTI = %v, want %v", name, got, test.want)
		}
	}
}
