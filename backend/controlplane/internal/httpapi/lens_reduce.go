package httpapi

import (
	"context"
	"errors"
	"sync/atomic"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/coarse"
	"golang.org/x/sync/errgroup"
)

// lensBandBytes is about how much of level 0 a processor has in memory while it computes a level.
const lensBandBytes = 4 << 20

// lensBand is a part of a chunk that is made at once: its place and size there, and the box of
// level 0 that it covers.
type lensBand struct{ place, made, first, covered [5]int64 }

// bandSize is how many samples of a computed level are made at once along x and y, and how much
// memory that takes. What they cover has about lensBandBytes, or more if one sample alone covers
// more, as in the smallest level of a picture that is much longer than wide.
func (picture *lensPicture) bandSize(level lensLevel) (columns, rows, bytes int64) {
	base, block := picture.grids[level.stored].shape, int64(1)
	for axis, factor := range level.factor {
		block *= min(factor, base[4-axis])
	}
	sample := picture.number.Bytes()
	fitting := max(lensBandBytes/(block*sample), 1)
	columns = min(fitting, level.chunk[4])
	rows = min(fitting/columns, level.chunk[3])
	bytes = columns * rows * (block + 1) * sample
	if level.rule == coarse.MostFrequent {
		bytes += 8 * block // To count the labels of a block, it is copied as larger numbers.
	}
	return columns, rows, bytes
}

// bands cuts a box of a computed level into parts that can be made on their own.
func (picture *lensPicture) bands(level lensLevel, first, size [5]int64) []lensBand {
	columns, rows, _ := picture.bandSize(level)
	base := picture.grids[level.stored].shape
	var bands []lensBand
	for plane := range size[0] * size[1] * size[2] {
		for y := int64(0); y < size[3]; y += rows {
			for x := int64(0); x < size[4]; x += columns {
				band := lensBand{
					place: [5]int64{plane / (size[1] * size[2]), plane / size[2] % size[1], plane % size[2], y, x},
					made:  [5]int64{1, 1, 1, min(rows, size[3]-y), min(columns, size[4]-x)},
				}
				band.covered = band.made
				for axis, place := range band.place {
					band.first[axis] = first[axis] + place
				}
				for i, factor := range level.factor {
					axis := 4 - i
					band.first[axis] *= factor
					band.covered[axis] = min(band.made[axis]*factor, base[axis]-band.first[axis])
				}
				bands = append(bands, band)
			}
		}
	}
	return bands
}

// reduce computes a box of a coarser level from level 0. Processors that have nothing else to do
// help. What the file does not contain is zero, as in level 0.
func (picture *lensPicture) reduce(
	ctx context.Context, level lensLevel, first, size [5]int64, into []byte,
) error {
	_, _, bytes := picture.bandSize(level)
	group, inGroup := errgroup.WithContext(ctx)
	var isThere atomic.Bool
	for _, band := range picture.bands(level, first, size) {
		work := func() error {
			err := lensRecovered(inGroup, func() error {
				return picture.reduceBand(inGroup, level, band, into, size)
			})
			if errors.Is(err, errLensAbsent) {
				return nil
			}
			isThere.Store(true)
			return err
		}
		if inGroup.Err() != nil {
			break
		}
		var release func()
		if picture.helper != nil {
			release = picture.helper(bytes)
		}
		if release != nil {
			group.Go(func() error {
				defer release()
				return work()
			})
		} else if err := work(); err != nil {
			group.Go(func() error { return err })
			break
		}
	}
	if err := errors.Join(group.Wait(), ctx.Err()); err != nil {
		return err
	}
	if !isThere.Load() {
		return errLensAbsent
	}
	return nil
}

// reduceBand makes a band and puts it into its place in a box of this size.
func (picture *lensPicture) reduceBand(
	ctx context.Context, level lensLevel, band lensBand, into []byte, size [5]int64,
) error {
	bytes := picture.number.Bytes()
	covered := make([]byte, lensBoxSize(band.covered)*bytes)
	if err := picture.readBox(ctx, level.stored, band.first, band.covered, covered); err != nil {
		return err
	}
	made := make([]byte, lensBoxSize(band.made)*bytes)
	coarse.Reduce(
		made, covered, coarse.Numbers{Type: picture.number, Order: picture.order, NoData: picture.facts.NoData},
		[3]int64{band.covered[4], band.covered[3], band.covered[2]}, *level.factor, level.rule,
	)
	lensCopyBox(into, size, band.place, made, band.made, [5]int64{}, band.made, bytes)
	return nil
}
