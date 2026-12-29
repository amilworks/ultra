package httpapi

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/coarse"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

func TestLensLevelsEndWithASmallOne(t *testing.T) {
	for name, test := range map[string]struct {
		shape   [5]int64
		spacing [3]float64
		number  samples.Number
		levels  int
		chunk   [5]int64 // of the first coarser level
	}{
		"a small volume needs none":  {[5]int64{1, 1, 100, 128, 128}, [3]float64{1, 1, 1}, samples.Int16, 1, [5]int64{}},
		"a small picture needs none": {[5]int64{1, 1, 1, 512, 512}, [3]float64{1, 1, 1}, samples.Uint8, 1, [5]int64{}},
		"a head":                     {[5]int64{1, 1, 300, 512, 512}, [3]float64{0.5, 0.5, 1}, samples.Int16, 4, [5]int64{1, 1, 30, 128, 128}},
		"floating point numbers":     {[5]int64{1, 1, 300, 512, 512}, [3]float64{0.5, 0.5, 1}, samples.Float32, 4, [5]int64{1, 1, 16, 128, 128}},
		"a wide picture":             {[5]int64{1, 1, 1, 3000, 9000}, [3]float64{1, 1, 1}, samples.Uint8, 6, [5]int64{1, 1, 1, 512, 512}},
	} {
		picture := &lensPicture{
			number: test.number, spacing: test.spacing, together: 1,
			grids: []lensGrid{{shape: test.shape, chunk: test.shape}},
		}
		levels := picture.levels(0)
		if len(levels) != test.levels {
			t.Errorf("%s: %d levels, want %d", name, len(levels), test.levels)
			continue
		}
		if len(levels) > 1 && levels[1].chunk != test.chunk {
			t.Errorf("%s: chunks of %v, want %v", name, levels[1].chunk, test.chunk)
		}
	}
}

func TestLensCutsAnAxisIntoEqualParts(t *testing.T) {
	for _, limit := range []int64{1, 8, 32, 500} {
		for length := int64(1); length < 2000; length++ {
			part := lensEqualPart(length, limit)
			if parts := lensCeil(length, part); part > limit || parts != lensCeil(length, limit) {
				t.Fatalf("%d in parts of %d are %d, with a limit of %d", length, part, parts, limit)
			}
			// Shorter parts would be more.
			if part > 1 && lensCeil(length, part-1) == lensCeil(length, part) {
				t.Fatalf("%d in parts of %d leave less for the last one than necessary", length, part)
			}
		}
	}
}

// The reader holds flat pictures in squares of 256 samples. If a square lies in several tiles, it has to
// wait for each of them.
func TestLensCutsFlatPicturesWhereTheReaderDoes(t *testing.T) {
	for _, number := range []samples.Number{samples.Uint8, samples.Uint16, samples.Float64} {
		for _, together := range []int64{1, 3} {
			for _, size := range [][2]int64{{300, 90_000}, {1023, 1025}, {1776, 1736}, {6000, 4000}} {
				shape := [5]int64{1, together, 1, size[0], size[1]}
				picture := &lensPicture{number: number, together: together}
				for level, chunk := range map[string][5]int64{
					"of strips": picture.finestChunk(shape, lensBlock{width: size[1], height: 1}),
					"computed":  picture.coarseChunk(shape),
				} {
					for axis := 3; axis < 5; axis++ {
						part := chunk[axis]
						if part != shape[axis] && part%256 != 0 && 256%part != 0 {
							t.Errorf("%v %v: a level %s in parts of %v", shape, number, level, chunk)
						}
					}
				}
			}
		}
	}
}

// lensTestShapes are volumes and planes of all proportions that may have their levels computed.
func lensTestShapes(number samples.Number, together int64) (shapes [][5]int64) {
	lengths := []int64{1, 2, 3, 65, 600, 4096, 33_000, 262_145, 1 << 20, 1<<24 - 1, 1 << 24}
	for _, z := range lengths {
		for _, y := range lengths {
			for _, x := range lengths {
				if bytes, ok := lensProduct(z, y, x, number.Bytes()); ok && bytes <= lensMaxVolumeBytes {
					shapes = append(shapes, [5]int64{1, together, z, y, x})
				}
			}
		}
	}
	return shapes
}

// If a chunk of a level needed more memory than there is, or the reader did not take it, a picture
// would never come into sight, although its document says that it can be shown.
func TestLensOffersOnlyLevelsThatItCanCompute(t *testing.T) {
	for _, number := range []samples.Number{samples.Uint8, samples.Uint16, samples.Float32, samples.Float64} {
		for _, together := range []int64{1, 3} {
			for _, shape := range lensTestShapes(number, together) {
				picture := &lensPicture{number: number, together: together, spacing: [3]float64{1, 1, 1}}
				picture.grids = []lensGrid{{shape, picture.finestChunk(shape, lensBlock{256, 256, 1, 1 << 16})}}
				if err := picture.check(); err != nil {
					t.Fatalf("%v %v: %v", shape, number, err)
				}
				for _, rule := range []coarse.Rule{coarse.Average, coarse.MostFrequent} {
					levels := picture.levels(rule)
					for i, level := range levels {
						if i > 0 && level.path != fmt.Sprintf("%s/%d", lensRules[rule], i) {
							t.Errorf("%v: level %d is at %s", shape, i, level.path)
						}
					}
					for _, level := range append(levels, picture.across()...) {
						if bytes := picture.chunkBytes(level.lensGrid); bytes > lensChunkBytes {
							t.Errorf("%v %v: a chunk of %s has %d bytes", shape, number, level.path, bytes)
						}
						// Two people should be able to look at such a file.
						if bytes := picture.memory(level); bytes > lensMemoryBytes/2 {
							t.Errorf("%v %v: a chunk of %s needs %d MiB", shape, number, level.path, bytes>>20)
						}
					}
					if len(levels) > lensMaxLevels {
						t.Errorf("%v: %d levels", shape, len(levels))
					}
					last := levels[len(levels)-1]
					if bytes := lensBoxSize(last.shape) * number.Bytes(); bytes > 32*lensChunkBytes {
						t.Errorf("%v %v: the smallest level is %v", shape, number, last.shape)
					}
					small := int64(lensSmallestVolume)
					if shape[2] == 1 {
						small = lensSmallestPlane
					}
					// To make averages never needs so much that the levels have to end earlier.
					if rule == coarse.Average && len(levels) < lensMaxLevels && slices.Max(last.shape[2:]) > small {
						t.Errorf("%v %v: the levels end with %v", shape, number, last.shape)
					}
				}
			}
		}
	}
}

// The levels depend on the proportions of a sample, not on the units that they are given in.
func TestLensLevelsDoNotDependOnTheUnit(t *testing.T) {
	shapes := func(steps [3]float64, units ...string) (shapes [][5]int64) {
		picture := &lensPicture{number: samples.Uint8, together: 1}
		picture.grids = []lensGrid{{shape: [5]int64{1, 1, 200, 2200, 2400}, chunk: [5]int64{1, 1, 1, 550, 600}}}
		picture.setSpacing(&tiff.Spacing{Step: steps, Unit: [3]string(units)})
		for _, level := range picture.levels(coarse.Average) {
			shapes = append(shapes, level.shape)
		}
		return shapes
	}
	want := shapes([3]float64{100, 100, 300}, "nanometer", "nanometer", "nanometer")
	if want[1] != [5]int64{1, 1, 200, 1100, 1200} {
		t.Fatalf("planes that lie three times as far apart were made one: %v", want)
	}
	for name, got := range map[string][][5]int64{
		"planes in another unit":  shapes([3]float64{100, 100, 0.3}, "nanometer", "nanometer", "micrometer"),
		"columns in another unit": shapes([3]float64{0.1, 100, 300}, "micrometer", "nanometer", "nanometer"),
		"proportions":             shapes([3]float64{1, 1, 3}, "", "", ""),
		// The reader takes a number without a unit for one of the first axis that has a unit.
		"planes without a unit": shapes([3]float64{100, 100, 300}, "nanometer", "nanometer", ""),
	} {
		if !slices.Equal(got, want) {
			t.Errorf("%s: %v, want %v", name, got, want)
		}
	}
	// Planes at a distance that nobody knows are taken to be as close as the samples in them.
	cube := shapes([3]float64{100, 100, 100}, "nanometer", "nanometer", "nanometer")
	for _, got := range [][][5]int64{
		shapes([3]float64{0.1, 100, 0}, "micrometer", "nanometer", ""),
		shapes([3]float64{100, 0.1, 0}, "nanometer", "micrometer", ""),
	} {
		if !slices.Equal(got, cube) {
			t.Errorf("without a distance: %v, want %v", got, cube)
		}
	}
	narrow := shapes([3]float64{50, 100, 50}, "nanometer", "nanometer", "nanometer")
	if got := shapes([3]float64{50, 100, 0}, "nanometer", "nanometer", ""); !slices.Equal(got, narrow) {
		t.Errorf("without a distance between narrow pixels: %v, want %v", got, narrow)
	}
}

// Files only give the sizes of their levels, which programs round up or down.
func TestLensKnowsHowManySamplesALevelCovers(t *testing.T) {
	random := rand.New(rand.NewPCG(1, 2))
	for range 3000 {
		base := [5]int64{1, 1, 1, 100 + random.Int64N(20000), 100 + random.Int64N(20000)}
		for _, step := range []int64{2, 4} {
			for name, divide := range map[string]func(size, by int64) int64{
				"up": lensCeil, "down": func(size, by int64) int64 { return max(size/by, 1) },
			} {
				before := [3]float64{1, 1, 1}
				for factor := step; max(base[3], base[4]) >= 64*factor; factor *= step {
					shape := [5]int64{1, 1, 1, divide(base[3], factor), divide(base[4], factor)}
					got, want := lensStoredScale(base, shape, before), [3]float64{float64(factor), float64(factor), 1}
					if got != want {
						t.Fatalf("%v, rounded %s to %v: one sample for %v, want %v", base, name, shape, got, want)
					}
					before = want
				}
			}
		}
	}
	for name, test := range map[string]struct {
		width, height, reducedWidth, reducedHeight int64
		before                                     float64
		x, y                                       float64
	}{
		"300 become 18":                {300, 300, 18, 18, 8, 16, 16},
		"300 become 19":                {300, 300, 19, 19, 8, 16, 16},
		"one for eight at once":        {4000, 3000, 500, 375, 1, 8, 8},
		"thirds":                       {900, 1200, 300, 400, 1, 3, 3},
		"thirds of thirds":             {900, 1200, 100, 133, 3, 9, 9},
		"thirds, halved five times":    {1000, 800, 11, 9, 48, 96, 96},
		"sevenths":                     {55, 100, 7, 14, 1, 7, 7},
		"one for fifty, but narrow":    {2, 900, 1, 18, 1, 50, 50},
		"sixths, as the height shows":  {31, 30, 6, 5, 1, 6, 6},
		"fifths, as the height shows":  {34, 30, 6, 6, 1, 5, 5},
		"two thirds":                   {1000, 500, 667, 333, 1, 1000.0 / 667, 500.0 / 333},
		"only x":                       {2001, 700, 1001, 700, 1, 2, 1},
		"a line, of which one is left": {5, 1, 1, 1, 1, 4, 4},
	} {
		got := lensStoredScale(
			[5]int64{1, 1, 1, test.height, test.width}, [5]int64{1, 1, 1, test.reducedHeight, test.reducedWidth},
			[3]float64{test.before, test.before, 1},
		)
		if want := [3]float64{test.x, test.y, 1}; got != want {
			t.Errorf("%s: one sample for %v, want %v", name, got, want)
		}
	}
}

func TestLensRefusesPicturesWithoutASmallLevel(t *testing.T) {
	const format = `the Lens engine does not show the file: format`
	const noCoarse = `the Lens engine does not show the file: no_coarse_level`
	tiles := &lensBlock{256, 256, 1, 256 * 256}
	for name, test := range map[string]struct {
		shape    [5]int64
		coarsest [3]int64 // z y x of a coarser level in the file, if it has any
		packed   *lensBlock
		want     string
	}{
		"4 GiB":                          {[5]int64{1, 1, 4096, 1024, 1024}, [3]int64{}, nil, ""},
		"more":                           {[5]int64{1, 1, 4097, 1024, 1024}, [3]int64{}, nil, noCoarse},
		"more, in many volumes":          {[5]int64{50, 4, 512, 1024, 1024}, [3]int64{}, nil, ""},
		"1 GiB to unpack":                {[5]int64{1, 1, 1024, 1024, 1024}, [3]int64{}, tiles, ""},
		"more to unpack":                 {[5]int64{1, 1, 1025, 1024, 1024}, [3]int64{}, tiles, noCoarse},
		"a slide with a small level":     {[5]int64{1, 3, 1, 200000, 200000}, [3]int64{1, 1000, 1000}, tiles, ""},
		"a level of 512 MiB":             {[5]int64{1, 1, 512, 9000, 9000}, [3]int64{512, 1024, 1024}, tiles, ""},
		"a level of more":                {[5]int64{1, 1, 513, 9000, 9000}, [3]int64{513, 1024, 1024}, tiles, noCoarse},
		"the longest axis":               {[5]int64{1, 1, 1, 1, 1 << 24}, [3]int64{}, nil, ""},
		"a longer one":                   {[5]int64{1, 1, 1, 1, 1<<24 + 1}, [3]int64{}, nil, format},
		"more time points than an axis":  {[5]int64{1<<24 + 1, 1, 1, 1, 1}, [3]int64{}, nil, format},
		"as many channels as the reader": {[5]int64{1, 4096, 1, 8, 8}, [3]int64{}, nil, ""},
		"one more":                       {[5]int64{1, 4097, 1, 8, 8}, [3]int64{}, nil, format},
		"sizes whose product is too large": {
			[5]int64{1, 1, 1 << 24, 1 << 24, 1 << 24}, [3]int64{}, nil, noCoarse},
	} {
		picture := &lensPicture{number: samples.Uint8, together: 1, spacing: [3]float64{1, 1, 1}, packed: test.packed}
		picture.grids = []lensGrid{{test.shape, picture.finestChunk(test.shape, *tiles)}}
		if test.coarsest != ([3]int64{}) {
			shape := [5]int64{test.shape[0], test.shape[1], test.coarsest[0], test.coarsest[1], test.coarsest[2]}
			picture.grids = append(picture.grids, lensGrid{shape, shape})
		}
		got := ""
		if err := picture.check(); err != nil {
			got = err.Error()
		}
		if got != test.want {
			t.Errorf("%s: %q, want %q", name, got, test.want)
		}
	}
}

// For the next few rows of a level mostly the same strips or tiles are needed. If they are not kept until
// then, each of them is unpacked many times, and the first picture takes minutes.
func TestLensRefusesStacksThatItWouldUnpackAgainAndAgain(t *testing.T) {
	wide, high := [5]int64{1, 1, 32, 4096, 4096}, [5]int64{1, 1, 2000, 512, 512}
	for name, test := range map[string]struct {
		shape [5]int64
		block lensBlock
		can   bool
	}{
		"tiles":               {wide, lensBlock{512, 512, 1, 512 * 512 * 2}, true},
		"short strips":        {wide, lensBlock{4096, 8, 1, 4096 * 8 * 2}, true},
		"a strip for a plane": {wide, lensBlock{4096, 4096, 1, 4096 * 4096 * 2}, false},
		"a block for all":     {wide, lensBlock{4096, 4096, 32, 4096 * 4096 * 32 * 2}, false},
		"cubes":               {high, lensBlock{64, 64, 64, 64 * 64 * 64 * 2}, true},
		"columns":             {high, lensBlock{16, 16, 2000, 16 * 16 * 2000 * 2}, false},
		"columns in a small volume": {
			[5]int64{1, 1, 128, 128, 128}, lensBlock{16, 16, 50000, 16 * 16 * 50000 * 2}, false},
	} {
		shape := test.shape
		picture := &lensPicture{number: samples.Uint16, together: 1, spacing: [3]float64{1, 1, 1}, packed: &test.block}
		picture.grids = []lensGrid{{shape, picture.finestChunk(shape, test.block)}}
		if err := picture.check(); (err == nil) != test.can {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestLensCountsTheBlocksThatALevelNeeds(t *testing.T) {
	for _, step := range []int64{1, 2, 5, 8, 64, 96} {
		for _, length := range []int64{1, 7, 64, 100} {
			for _, block := range []int64{1, 3, 8, 64, 100} {
				const size = 19200 // of which all steps and blocks are parts
				most := int64(0)
				for start := int64(0); start+length <= size; start += step {
					most = max(most, (start+length-1)/block-start/block+1)
				}
				if got := lensTouched(step, length, block, size); got != most {
					t.Errorf("%d from each multiple of %d on: %d blocks of %d, want %d", length, step, got, block, most)
				}
			}
		}
	}

	// No range has more blocks than there are.
	if got := lensTouched(1, 100, 64, 100); got != 2 {
		t.Errorf("all of an axis with two blocks: %d", got)
	}

	// And for pictures: what the bands beside each other read.
	for _, block := range []lensBlock{
		{256, 256, 1, 1}, {1500, 7, 1, 1}, {300, 5000, 1, 1}, {17, 90, 1, 1}, {64, 64, 16, 1}, {90, 17, 5, 1}, {200, 300, 50, 1},
	} {
		picture := &lensPicture{number: samples.Uint16, together: 1, spacing: [3]float64{1, 1, 1}, packed: &block}
		picture.grids = []lensGrid{{shape: [5]int64{1, 1, 37, 1300, 1500}, chunk: [5]int64{1, 1, 1, 500, 500}}}
		for _, level := range picture.computed(coarse.Average) {
			most := picture.blocks(level)
			for index := range lensTestIndices(level.shape, level.chunk) {
				var first, size [5]int64
				for axis, chunk := range level.chunk {
					first[axis] = index[axis] * chunk
					size[axis] = min(chunk, level.shape[axis]-first[axis])
				}
				needed := map[[2]int64]map[[3]int64]bool{} // of the bands of a plane and row
				for _, band := range picture.bands(level, first, size) {
					row := [2]int64{band.place[2], band.place[3]}
					if needed[row] == nil {
						needed[row] = map[[3]int64]bool{}
					}
					from, count := band.first, band.covered
					for z := from[2] / block.depth; z*block.depth < from[2]+count[2]; z++ {
						for y := from[3] / block.height; y*block.height < from[3]+count[3]; y++ {
							for x := from[4] / block.width; x*block.width < from[4]+count[4]; x++ {
								needed[row][[3]int64{z, y, x}] = true
							}
						}
					}
				}
				for _, blocks := range needed {
					if int64(len(blocks)) > most {
						t.Fatalf("%v, %s: %d blocks are needed at once, not %d", block, level.path, len(blocks), most)
					}
				}
			}
		}
	}
}

func TestLensKeepsTheLevelsOfATIFF(t *testing.T) {
	picture, err := lensTIFFPicture(&tiff.Picture{
		Size: [5]int64{1, 1, 5, 1001, 900}, Number: samples.Uint8,
		Levels: []tiff.Level{
			{Width: 900, Height: 1001, BlockWidth: 256, BlockHeight: 256},
			{Width: 450, Height: 500, BlockWidth: 256, BlockHeight: 256}, // rounded down
			{Width: 225, Height: 251, BlockWidth: 256, BlockHeight: 256}, // rounded up
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	var paths []string
	var scales [][3]float64
	for _, level := range picture.levels(coarse.Average) {
		paths, scales = append(paths, level.path), append(scales, level.scale)
	}
	if want := []string{"0", "1", "2"}; !slices.Equal(paths, want) {
		t.Errorf("levels = %q, want %q", paths, want)
	}
	if want := [][3]float64{{1, 1, 1}, {2, 2, 1}, {4, 4, 1}}; !slices.Equal(scales, want) {
		t.Errorf("scales = %v, want %v", scales, want)
	}
}

// For a part of the last one the server reads the whole volume. The reader shows a slice sooner if it
// knows that.
func TestLensSaysWhichLevelsAreComputed(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormats...))
	picture, smaller := newLensTestPage(1100, 900), newLensTestPage(550, 450)
	smaller.isReduced = true
	scan := lensTestNifti{datatype: 2, dims: []int64{200, 100, 9}, samples: lensTestSamples(200 * 100 * 9)}
	withLevels := server.upload("cells.tif", lensTestTIFF(picture, smaller))
	for name, test := range map[string]struct {
		id, path string
		want     int
	}{
		"a volume":           {server.upload("scan.nii", scan.write(t, 1)), "lens", 1},
		"a TIFF":             {server.upload("cells.tif", lensTestTIFF(picture)), "lens", 1},
		"a TIFF with levels": {withLevels, "lens", 0},
		"labels":             {withLevels, "lens?semantics=labels", 1},
		"a small TIFF":       {server.upload("cell.tif", lensTestTIFF(newLensTestPage(40, 30))), "lens", 0},
		"a store":            {server.uploadBundle("cells.ome.zarr", lensTestStore()), "lens", 0},
	} {
		if got := server.picture(test.id, test.path).Ultra.ComputedFrom; got != test.want {
			t.Errorf("%s has levels that are computed from number %d on, want %d", name, got, test.want)
		}
	}
}

// Tiles of the file are not cut if they fit, because each of them has to be unpacked as a whole.
func TestLensMakesTilesOfWholeTiles(t *testing.T) {
	for name, test := range map[string]struct {
		number        samples.Number
		together      int64
		width, height int64 // of a tile or strip of the file
		want          [2]int64
	}{
		"tiles":                    {samples.Uint8, 1, 256, 128, [2]int64{512, 512}},
		"narrow tiles":             {samples.Uint8, 1, 96, 240, [2]int64{480, 480}},
		"colours":                  {samples.Uint8, 3, 256, 240, [2]int64{512, 480}},
		"colours of 16 bits":       {samples.Uint16, 3, 256, 240, [2]int64{512, 240}},
		"colours of 64 bits":       {samples.Float64, 3, 16, 16, [2]int64{256, 128}},
		"strips":                   {samples.Uint8, 1, 6000, 7, [2]int64{512, 511}},
		"tiles larger than a tile": {samples.Uint8, 1, 1024, 2000, [2]int64{512, 512}},
	} {
		picture := &lensPicture{number: test.number, together: test.together}
		chunk := picture.finestChunk([5]int64{1, test.together, 4, 4000, 6000}, lensBlock{width: test.width, height: test.height})
		if want := [5]int64{1, test.together, 1, test.want[1], test.want[0]}; chunk != want {
			t.Errorf("%s: %v, want %v", name, chunk, want)
		}
	}
	picture, err := lensTIFFPicture(&tiff.Picture{
		Number: samples.Uint8, Size: [5]int64{1, 1, 1, 4000, 6000},
		Levels: []tiff.Level{{Width: 6000, Height: 4000, BlockWidth: 96, BlockHeight: 256, BlockBytes: 96 * 256}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if want := [5]int64{1, 1, 1, 512, 480}; picture.grids[0].chunk != want {
		t.Errorf("the narrow tiles of a TIFF: %v, want %v", picture.grids[0].chunk, want)
	}
	// Small planes come together, as long as they do not delay the first one.
	for name, test := range map[string]struct {
		together, planes, want int64
	}{"planes": {1, 100, 3}, "planes of colours": {3, 100, 1}, "few planes": {1, 2, 2}} {
		picture := &lensPicture{number: samples.Uint8, together: test.together}
		chunk := picture.finestChunk([5]int64{1, test.together, test.planes, 250, 300}, lensBlock{width: 300, height: 10})
		if want := [5]int64{1, test.together, test.want, 250, 300}; chunk != want {
			t.Errorf("%s: %v, want %v", name, chunk, want)
		}
	}
}
