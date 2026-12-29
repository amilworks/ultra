package tiff

import (
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// written has the files that testdata/make.py writes with the Python library tifffile.
var written = map[string]struct {
	number samples.Number
	levels [][5]int64
	count  func(t, c, z, y, x int64) int64 // varied, unless something else is said
	// tolerance is how far a sample may be off, because JPEG does not keep it as it was.
	tolerance int
}{
	"strips-i2-big":        {number: samples.Int16, levels: [][5]int64{{1, 1, 2, 7, 5}}},
	"strips-u1-lzw-2":      {number: samples.Uint8, levels: [][5]int64{{1, 1, 2, 7, 5}}},
	"strips-u2-packbits":   {number: samples.Uint16, levels: [][5]int64{{1, 1, 2, 7, 5}}},
	"strips-i8-zstd":       {number: samples.Int64, levels: [][5]int64{{1, 1, 2, 7, 5}}},
	"strips-f4-deflate-3":  {number: samples.Float32, levels: [][5]int64{{1, 1, 2, 7, 5}}},
	"strips-bool":          {number: samples.Uint8, levels: [][5]int64{{1, 1, 1, 7, 21}}, count: oneBit},
	"strips-bool-lzw":      {number: samples.Uint8, levels: [][5]int64{{1, 1, 1, 7, 21}}, count: oneBit},
	"tiles-i1":             {number: samples.Int8, levels: [][5]int64{{1, 1, 2, 18, 35}}},
	"tiles-i2-lzw-2":       {number: samples.Int16, levels: [][5]int64{{1, 1, 2, 18, 35}}},
	"tiles-u4-deflate-2":   {number: samples.Uint32, levels: [][5]int64{{1, 1, 2, 18, 35}}},
	"tiles-f8-lzw-3":       {number: samples.Float64, levels: [][5]int64{{1, 1, 1, 18, 35}}},
	"tiles-u8-old-deflate": {number: samples.Uint64, levels: [][5]int64{{1, 1, 1, 18, 35}}},
	"strip-u8-lzw":         {number: samples.Uint64, levels: [][5]int64{{1, 1, 1, 30, 20}}},
	"strips-f2-big":        {number: samples.Float32, levels: [][5]int64{{1, 1, 2, 7, 5}}, count: fewDigits},
	"tiles-f2-lzw-3":       {number: samples.Float32, levels: [][5]int64{{1, 1, 1, 18, 35}}, count: fewDigits},
	"rgb":                  {number: samples.Uint8, levels: [][5]int64{{1, 3, 1, 18, 35}}},
	"rgb-apart":            {number: samples.Uint16, levels: [][5]int64{{1, 3, 1, 7, 5}}},
	"rgba":                 {number: samples.Uint8, levels: [][5]int64{{1, 3, 1, 7, 5}}},
	"rgba-u2":              {number: samples.Uint16, levels: [][5]int64{{1, 3, 1, 7, 5}}},
	"five":                 {number: samples.Float32, levels: [][5]int64{{1, 5, 1, 7, 5}}},
	"five-f2":              {number: samples.Float32, levels: [][5]int64{{1, 5, 1, 7, 5}}, count: fewDigits},
	"five-f2-apart":        {number: samples.Float32, levels: [][5]int64{{1, 5, 1, 7, 5}}, count: fewDigits},
	"tiles-bool":           {number: samples.Uint8, levels: [][5]int64{{1, 1, 1, 17, 19}}, count: oneBit},
	"tiles-u1-deflate":     {number: samples.Uint8, levels: [][5]int64{{1, 1, 1, 17, 19}}},
	"tiles-u1-zstd-big":    {number: samples.Uint8, levels: [][5]int64{{1, 1, 1, 17, 19}}},
	"tiles-palette":        {number: samples.Uint8, levels: [][5]int64{{1, 3, 1, 17, 19}}, count: inColours},
	"rgb-u2":               {number: samples.Uint16, levels: [][5]int64{{1, 3, 1, 17, 19}}},
	"ome":                  {number: samples.Uint16, levels: [][5]int64{{2, 3, 4, 7, 5}}},
	"imagej":               {number: samples.Uint16, levels: [][5]int64{{2, 3, 4, 7, 5}}},
	"imagej-first-page":    {number: samples.Float32, levels: [][5]int64{{1, 2, 3, 7, 5}}},
	"imagej-unnamed":       {number: samples.Uint16, levels: [][5]int64{{1, 1, 9, 7, 5}}},
	"imagej-display":       {number: samples.Uint16, levels: [][5]int64{{1, 4, 2, 7, 5}}},
	"palettes":             {number: samples.Uint8, levels: [][5]int64{{1, 2, 2, 7, 5}}},
	"fluoview":             {number: samples.Uint16, levels: [][5]int64{{1, 2, 3, 7, 5}}},
	"lsm":                  {number: samples.Uint16, levels: [][5]int64{{2, 2, 3, 7, 5}}},
	"shaped":               {number: samples.Uint8, levels: [][5]int64{{1, 2, 3, 7, 5}}},
	"shaped-f2-first-page": {number: samples.Float32, levels: [][5]int64{{1, 2, 3, 7, 5}}, count: fewDigits},
	"levels":               {number: samples.Uint16, levels: [][5]int64{{1, 2, 1, 20, 36}, {1, 2, 1, 10, 18}, {1, 2, 1, 5, 9}}},
	"jpeg-ycbcr":           {number: samples.Uint8, levels: [][5]int64{{1, 3, 1, 32, 32}}, count: gentle, tolerance: 2},
	"jpeg-rgb":             {number: samples.Uint8, levels: [][5]int64{{1, 3, 1, 20, 30}}, count: gentle, tolerance: 1},
	"jpeg-progressive":     {number: samples.Uint8, levels: [][5]int64{{1, 1, 1, 16, 16}}, count: gentle, tolerance: 1},
	"jpeg-rgba":            {number: samples.Uint8, levels: [][5]int64{{1, 3, 1, 20, 30}}, count: gentle, tolerance: 1},
}

// varied gives every sample a number of its own. The larger ones fill 64 bits.
func varied(t, c, z, y, x int64) int64 {
	return (x + 50*y + 3000*z + 20000*c + 90000*t) * 0x1e3779b97f4a7c15
}

// fewDigits is for floating point numbers of 16 bits, which have room for no more.
func fewDigits(t, c, z, y, x int64) int64 { return varied(t, c, z, y, x) >> 53 }

func oneBit(t, c, z, y, x int64) int64 { return varied(t, c, z, y, x) >> 7 & 1 }

func gentle(_, c, _, y, x int64) int64 { return 20 + 3*x + 2*y + 15*c }

// inColours has the palette of testdata/make.py.
func inColours(t, c, z, y, x int64) int64 {
	number := varied(t, 0, z, y, x) & 0xff
	return []int64{number ^ 85, 255 - number, number * 7}[c]
}

func testFile(t testing.TB, name string) []byte {
	t.Helper()
	file, err := os.ReadFile(filepath.Join("testdata", name+".tif"))
	if err != nil {
		t.Fatal(err)
	}
	return file
}

func TestFilesOfTifffileHaveTheSamplesThatWereWritten(t *testing.T) {
	names, err := filepath.Glob("testdata/*.tif")
	if err != nil || len(names) != len(written)+len(compared) {
		t.Fatalf("there are %d files, and %d are known", len(names), len(written)+len(compared))
	}
	for name, want := range written {
		t.Run(name, func(t *testing.T) {
			pictures := opened(t, testFile(t, name)).Pictures
			if len(pictures) != 1 || pictures[0].Size != want.levels[0] || pictures[0].Number != want.number ||
				len(pictures[0].Levels) != len(want.levels) {
				t.Fatalf("%d pictures, the first of %v %v", len(pictures), pictures[0].Size, pictures[0].Number)
			}
			if want.count == nil {
				want.count = varied
			}
			for level, size := range want.levels {
				if all := pictures[0].Levels[level]; all.Height != size[3] || all.Width != size[4] {
					t.Fatalf("level %d is %v", level, all)
				}
				compare := func(first, size [5]int64) {
					t.Helper()
					got, err := box(pictures[0], level, first, size)
					if err != nil {
						t.Fatal(err)
					}
					if worst := apart(got, expected(want.number, first, size, want.count)); worst > want.tolerance {
						t.Fatalf("level %d, %v of %v: a byte is off by %d", level, size, first, worst)
					}
				}
				compare([5]int64{}, size)
				random := rand.New(rand.NewPCG(1, 2))
				for range 50 {
					var first, some [5]int64
					for axis, length := range size {
						first[axis] = random.Int64N(length)
						some[axis] = 1 + random.Int64N(length-first[axis])
					}
					compare(first, some)
				}
			}
		})
	}
}

// expected returns a box of numbers as Read should give it.
func expected(number samples.Number, first, size [5]int64, count func(t, c, z, y, x int64) int64) []byte {
	var box []byte
	for t := range size[0] {
		for c := range size[1] {
			for z := range size[2] {
				for y := range size[3] {
					for x := range size[4] {
						box = appendSample(box, number, count(first[0]+t, first[1]+c, first[2]+z, first[3]+y, first[4]+x))
					}
				}
			}
		}
	}
	return box
}

func appendSample(box []byte, number samples.Number, count int64) []byte {
	switch number {
	case samples.Float32:
		return little.AppendUint32(box, math.Float32bits(float32(float64(count)/4)))
	case samples.Float64:
		return little.AppendUint64(box, math.Float64bits(float64(count)/4))
	}
	return append(box, little.AppendUint64(nil, uint64(count))[:number.Bytes()]...)
}

// apart returns the largest difference between two bytes at the same place.
func apart(got, want []byte) int {
	worst := 256 * max(len(got)-len(want), len(want)-len(got))
	for i := range min(len(got), len(want)) {
		worst = max(worst, int(got[i])-int(want[i]), int(want[i])-int(got[i]))
	}
	return worst
}
