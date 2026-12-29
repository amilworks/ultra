package pictures

import (
	"context"
	"io"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/hdf5"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

const (
	// lookedAt is how many pixels of the middle plane are looked at along each side.
	lookedAt = 256
	// mostLabels is how many different numbers there may be among them. The older viewer has the same limit.
	mostLabels = 256
	// mostWork is how many bytes may have to be unpacked for that.
	mostWork = 64 << 20
)

// lookForLabels finds out whether whole numbers without a telling name are labels. In the middle of the
// picture there are then few of them, and nearly each has neighbours with the same number. That is not so
// for anything measured. Numbers of 8 bits are always few, so of these only the name counts.
func (array *Array) lookForLabels(ctx context.Context, source io.ReaderAt, blocks hdf5.Blocks) error {
	picture := array.picture
	bytes := picture.Number.Bytes()
	if picture.IsLabels || picture.Size[1] != 1 || !isWhole(picture.Number) || bytes == 1 {
		return nil
	}
	first, size := [5]int64{0, 0, picture.Size[2] / 2}, [5]int64{1, 1, 1}
	for axis := 3; axis < 5; axis++ {
		size[axis] = min(picture.Size[axis], lookedAt)
		first[axis] = (picture.Size[axis] - size[axis]) / 2
	}
	if block := picture.Block; block != nil {
		if (size[3]/block.Height+2)*(size[4]/block.Width+2) > mostWork/block.Bytes {
			return nil
		}
	}
	part := make([]byte, size[3]*size[4]*bytes)
	if err := array.Read(ctx, source, first, size, part, blocks); err != nil {
		return skipped(err)
	}
	array.IsLabels = areLabels(part, picture.Number, int(size[4]))
	return nil
}

// areLabels compares neighbours. Where both have the most frequent number, that is mostly the background,
// and does not count.
func areLabels(part []byte, number samples.Number, width int) bool {
	values := make([]uint64, len(part)/int(number.Bytes()))
	counts := map[uint64]int{}
	frequent := uint64(0)
	for i := range values {
		switch number.Bytes() {
		case 2:
			values[i] = uint64(little.Uint16(part[2*i:]))
		case 4:
			values[i] = uint64(little.Uint32(part[4*i:]))
		default:
			values[i] = little.Uint64(part[8*i:])
		}
		counts[values[i]]++
		if len(counts) > mostLabels {
			return false
		}
		if counts[values[i]] > counts[frequent] {
			frequent = values[i]
		}
	}
	same, all := 0, 0
	compare := func(a, b uint64) {
		if a == frequent && b == frequent {
			return
		}
		all++
		if a == b {
			same++
		}
	}
	for i, value := range values {
		if (i+1)%width != 0 {
			compare(value, values[i+1])
		}
		if i+width < len(values) {
			compare(value, values[i+width])
		}
	}
	return all > 0 && same*5 >= all*4
}
