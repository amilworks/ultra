package coarse

import (
	"encoding/binary"
	"math/bits"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// lanes averages whole numbers of 8 or 16 bits that are never missing. Most scans consist of
// them, and it is several times as fast as averages because it computes with eight bytes at a
// time.
//
// A word is divided into lanes, at first one for each sample. Adding every second lane to its
// neighbour leaves half as many of twice the width. This is repeated until a lane has the sum
// of all samples of a row that become one, or fills the word. The rows of a block are added up
// in this form, and a shift divides all lanes of a word together.
//
// It works for whole blocks only, and only if their number of samples is a power of two and no
// lane can overflow. averages does the rest. The results are the same, because dividing by a
// power of two is exact in float64 too.
type lanes struct {
	averages *averages
	format   format
	factor   int
	// flip turns signed numbers into unsigned ones that are larger by half their range.
	flip  uint64
	steps []step
	// width is that of a lane after all steps, in bits.
	width int
	// words are the sums of the whole blocks. A block may be longer than a word.
	words         []uint64
	wordsPerBlock int
}

// step doubles the width of lanes.
type step struct {
	width int
	// even has all bits of every second lane.
	even uint64
}

func newLanes(format format, size, factor int64) *lanes {
	lanes := &lanes{
		averages:      newAverages(format, size, factor),
		format:        format,
		factor:        int(factor),
		width:         8 * format.bytes,
		wordsPerBlock: max(int(factor)*format.bytes/8, 1),
	}
	switch format.number {
	case samples.Int8:
		lanes.flip = 1 << 7
	case samples.Int16:
		lanes.flip = 1 << 15
	}
	for left := factor; left > 1 && lanes.width < 64; left /= 2 {
		even := inEachLane(1<<lanes.width-1, 2*lanes.width)
		lanes.steps = append(lanes.steps, step{lanes.width, even})
		lanes.width *= 2
	}
	whole := int(size) * format.bytes / 8 / lanes.wordsPerBlock * lanes.wordsPerBlock
	lanes.words = make([]uint64, whole)
	return lanes
}

// inEachLane repeats a number in all lanes of a word.
func inEachLane(number uint64, width int) uint64 {
	return ^uint64(0) / (1<<width - 1) * number
}

func (lanes *lanes) reduce(into []byte, rows rows) {
	count := uint(lanes.factor * rows.count())
	if bits.OnesCount(count) > 1 || bits.TrailingZeros(count) > lanes.width-8*lanes.format.bytes {
		lanes.averages.reduce(into, rows)
		return
	}
	clear(lanes.words)
	for row := range rows.all {
		lanes.add(lanes.format.littleEndian(row, lanes.averages.spare))
	}
	if into = lanes.divide(into, count); len(into) > 0 {
		lanes.averages.reduce(into, rows.part(8*len(lanes.words), rows.length))
	}
}

func (lanes *lanes) add(row []byte) {
	flip, steps := inEachLane(lanes.flip, 8*lanes.format.bytes), lanes.steps
	for i := range lanes.words {
		word := binary.LittleEndian.Uint64(row[8*i:]) ^ flip
		for _, step := range steps {
			// The compiler does not know that a width is less than 64. "&63" spares its test.
			word = word&step.even + word>>(step.width&63)&step.even
		}
		lanes.words[i] += word
	}
}

// divide writes the averages of the whole blocks and returns what is left of into.
func (lanes *lanes) divide(into []byte, count uint) []byte {
	bytes, shift := lanes.format.bytes, bits.TrailingZeros(count)
	half := inEachLane(uint64(count/2), lanes.width)
	flip := inEachLane(lanes.flip, lanes.width)
	for words := lanes.words; len(words) > 0; words = words[lanes.wordsPerBlock:] {
		sum := half
		for _, word := range words[:lanes.wordsPerBlock] {
			sum += word
		}
		average := sum>>shift ^ flip
		for range 64 / lanes.width {
			// Above the bits of the sample are some that the shift has moved out of the next
			// lane. They are not written.
			lanes.format.put(into, average)
			into = into[bytes:]
			average >>= lanes.width
		}
	}
	return into
}
