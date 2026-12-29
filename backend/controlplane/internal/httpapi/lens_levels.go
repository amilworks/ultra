package httpapi

import (
	"math"
	"math/bits"
	"slices"
	"strconv"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/coarse"
)

const (
	// Levels are added until the longest axis has at most this many samples, so that the
	// first picture of a file needs a single chunk or two.
	lensSmallestVolume = 128
	lensSmallestPlane  = 512

	// lensMaxVolumeBytes is the most that a volume, which is one channel at one time point, may
	// have for its coarser levels to be computed while somebody waits, and lensMaxPackedBytes
	// if it has to be decoded first, which is much slower than reading. lensMaxCoarseBytes is
	// the most that the smallest level in a file may have, because it is loaded first.
	lensMaxVolumeBytes = 4 << 30
	lensMaxPackedBytes = 1 << 30
	lensMaxCoarseBytes = 512 << 20
	// lensMaxBlockBytes is the most that a strip or tile may have if it is packed. It is unpacked
	// as a whole, and lensPartsBytes has to have room for a few of them. All those together that
	// a chunk or a few rows of a computed level need may have as much, or they would be unpacked
	// again for the next one.
	lensMaxBlockBytes = lensPartsBytes / 3
	// lensMaxWorkBytes is the most memory that a chunk of a computed level may need, so that two
	// can be made at the same time.
	lensMaxWorkBytes = lensMemoryBytes / 2

	// lensMaxAxis and lensMaxChannels are limits of the reader, as is lensMaxLevels.
	lensMaxAxis     = 1 << 24
	lensMaxChannels = 4096
)

// lensLevel is one array of the store.
type lensLevel struct {
	lensGrid
	path string
	// scale is how many samples of level 0 one sample covers.
	scale [3]float64
	// stored is the number of the level in the file. If factor is set, the level is not in
	// the file and is computed.
	stored int
	factor *[3]int64
	rule   coarse.Rule
	// isFlat means that it is level 0 again, in chunks for slices across x or y.
	isFlat bool
}

// lensRules are the ways to make a coarser level, by the names they have in multiscales[].type
// and in the paths of the levels. Averages of labels would be labels of things that are not
// there. A file rarely says what its numbers are, so both kinds can be asked for.
var lensRules = [...]string{coarse.Average: "mean", coarse.MostFrequent: "mode"}

// check refuses what the reader does not take, and a picture that takes too long to become a small
// one. If the file has coarser levels, the last of them is loaded as a whole. If not, each of them
// is computed from all samples of a volume. It has to be called again when the distances change.
func (picture *lensPicture) check() error {
	base, coarsest := picture.grids[0].shape, picture.grids[len(picture.grids)-1].shape
	if slices.Max(base[:]) > lensMaxAxis || base[1] > lensMaxChannels {
		return lensUnsupported(lensReasonFormat)
	}
	limit := int64(lensMaxVolumeBytes)
	if picture.packed != nil {
		limit = lensMaxPackedBytes
	}
	bytes, ok := lensProduct(base[2], base[3], base[4], picture.number.Bytes())
	picture.isReducible = ok && bytes <= limit && picture.canUnpack()
	isFast := picture.isReducible
	if len(picture.grids) > 1 {
		bytes, ok = lensProduct(coarsest[2], coarsest[3], coarsest[4], picture.number.Bytes())
		isFast = ok && bytes <= lensMaxCoarseBytes
	}
	if !isFast {
		return lensUnsupported(lensReasonNoCoarseLevel)
	}
	return nil
}

// canUnpack reports whether the blocks that a chunk or a few rows of a computed level need can be kept
// until the next ones are made. If a plane is a single strip, those are whole planes. And if a block
// has many planes, there are many for each of them.
func (picture *lensPicture) canUnpack() bool {
	if picture.packed == nil {
		return true
	}
	isTooMuch := func(blocks int64) bool { return blocks > lensMaxBlockBytes/picture.packed.bytes }
	return !isTooMuch(picture.blocksOf(picture.grids[0].chunk, picture.grids[0].chunk)) &&
		!slices.ContainsFunc(picture.computed(coarse.Average), func(level lensLevel) bool {
			return isTooMuch(picture.blocks(level))
		})
}

// blocks is the most blocks of level 0 that the bands next to each other in a chunk need.
func (picture *lensPicture) blocks(level lensLevel) int64 {
	_, rows, _ := picture.bandSize(level)
	step := [5]int64{1, 1, level.factor[2], level.factor[1], level.chunk[4] * level.factor[0]}
	size := step
	size[3] *= rows
	return picture.blocksOf(step, size)
}

// blocksOf is the most blocks of level 0 that have a part of a box, if it begins at a multiple of step.
func (picture *lensPicture) blocksOf(step, size [5]int64) int64 {
	base, block := picture.grids[0].shape, picture.packed
	return lensTouched(step[2], size[2], block.depth, base[2]) *
		lensTouched(step[3], size[3], block.height, base[3]) *
		lensTouched(step[4], size[4], block.width, base[4])
}

// lensTouched is the most blocks of an axis that have a part of a range, if the range begins at a
// multiple of step.
func lensTouched(step, length, block, size int64) int64 {
	common, rest := step, block
	for rest != 0 {
		common, rest = rest, common%rest
	}
	return min((block-common+length-1)/block+1, lensCeil(size, block))
}

// hasLevels reports whether the coarser levels in the file are the ones to use. A file does not say
// how they were made, so for labels others are computed if that is possible.
func (picture *lensPicture) hasLevels(rule coarse.Rule) bool {
	return len(picture.grids) > 1 && (rule == coarse.Average || !picture.isReducible)
}

// levels lists all levels, finest first.
func (picture *lensPicture) levels(rule coarse.Rule) []lensLevel {
	finest := lensLevel{lensGrid: picture.grids[0], path: "0", scale: [3]float64{1, 1, 1}}
	if !picture.hasLevels(rule) {
		return append([]lensLevel{finest}, picture.computed(rule)...)
	}
	levels := []lensLevel{finest}
	for i, grid := range picture.grids[1:] {
		level := lensLevel{lensGrid: grid, path: strconv.Itoa(i + 1), stored: i + 1}
		if picture.scales != nil {
			level.scale = picture.scales[i+1]
		} else {
			level.scale = lensStoredScale(finest.shape, grid.shape, levels[i].scale)
		}
		levels = append(levels, level)
	}
	return levels
}

// computed lists the levels that the server can make of level 0.
func (picture *lensPicture) computed(rule coarse.Rule) []lensLevel {
	base := picture.grids[0].shape
	size := [3]int64{base[4], base[3], base[2]}
	smallest := int64(lensSmallestVolume)
	if size[2] == 1 {
		smallest = lensSmallestPlane
	}
	factors := coarse.Factors(size, picture.alike(), smallest)
	var levels []lensLevel
	for i, factor := range factors[:min(len(factors), lensMaxLevels)] {
		if i == 0 {
			continue
		}
		level := lensLevel{path: lensRules[rule] + "/" + strconv.Itoa(i), factor: &factor, rule: rule}
		level.shape = base
		for axis := range factor {
			level.shape[4-axis] = lensCeil(size[axis], factor[axis])
			level.scale[axis] = float64(factor[axis])
		}
		level.chunk = picture.coarseChunk(level.shape)
		if picture.memory(level) > lensMaxWorkBytes {
			break // The picture is so long and thin that the level before is a small one.
		}
		levels = append(levels, level)
	}
	return levels
}

// lensStoredScale is how many samples of level 0 a sample of a level in the file covers. The file only
// has the sizes. before is the scale of the level before.
func lensStoredScale(base, shape [5]int64, before [3]float64) [3]float64 {
	x, y := newLensFactors(base[4], shape[4]), newLensFactors(base[3], shape[3])
	both := lensFactors{max(x.least, y.least), min(x.most, y.most), x.ratio}
	if base[3] > base[4] {
		both.ratio = y.ratio
	}
	if both.least <= both.most {
		x, y = both, both // Most programs shrink both axes alike.
	}
	return [3]float64{x.likely(before[0]), y.likely(before[1]), 1}
}

// lensFactors are the whole numbers that an axis may have been divided by. There can be several,
// because the size was rounded up or down: 300 samples become 18 or 19 if there is one for each 16, but
// 18 also if there is one for each 17. There can be none, too.
type lensFactors struct {
	least, most int64
	ratio       float64
}

func newLensFactors(base, size int64) lensFactors {
	factors := lensFactors{base/(size+1) + 1, math.MaxInt64, float64(base) / float64(size)}
	if size > 1 {
		factors.most = (base - 1) / (size - 1)
	}
	return factors
}

// likely picks one of the factors. Programs halve the level before, or divide by a power of two.
func (factors lensFactors) likely(before float64) float64 {
	if factors.least > factors.most {
		return factors.ratio
	}
	if halved := int64(2 * before); halved >= factors.least && halved <= factors.most {
		return float64(halved)
	}
	if power := int64(1) << bits.Len64(uint64(factors.least-1)); power <= factors.most {
		return float64(power)
	}
	return max(min(math.Round(factors.ratio), float64(factors.most)), float64(factors.least))
}
