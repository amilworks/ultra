package coarse

import "math"

// averages computes averages of any numbers. It adds up the samples of a block in the order in
// which they lie in memory. Rust does the same, and a sum of floats depends on the order.
type averages struct {
	format format
	factor int
	spare  []byte
	row    []float64
	sums   []float64
	// known counts the samples with a value.
	known []int
}

func newAverages(format format, size, factor int64) *averages {
	return &averages{
		format: format,
		factor: int(factor),
		spare:  make([]byte, size*int64(format.bytes)),
		row:    make([]float64, size),
		sums:   make([]float64, blocks(size, factor)),
		known:  make([]int, blocks(size, factor)),
	}
}

// reduce also takes rows that are shorter than the announced size. lanes passes on their ends.
func (averages *averages) reduce(into []byte, rows rows) {
	format, factor := &averages.format, averages.factor
	row := averages.row[:rows.length/format.bytes]
	count := len(into) / format.bytes
	sums, known := averages.sums[:count], averages.known[:count]
	clear(sums)
	clear(known)
	for samples := range rows.all {
		format.number.Decode(row, format.littleEndian(samples, averages.spare))
		averages.add(sums, known, row)
	}
	for i, sum := range sums {
		bits := format.missing
		if isEnough(known[i], min(factor, len(row)-i*factor)*rows.count()) {
			average := sum / float64(known[i])
			if !format.number.IsFloat() {
				average = math.Floor(average + 0.5)
			}
			bits = format.encode(average)
		}
		format.put(into[i*format.bytes:], bits)
	}
}

func (averages *averages) add(sums []float64, known []int, row []float64) {
	format := averages.format
	for i, sum := range sums {
		block := row[:min(averages.factor, len(row))]
		row = row[len(block):]
		count := known[i]
		for _, value := range block {
			if format.isKnown(value) {
				sum += value
				count++
			}
		}
		sums[i], known[i] = sum, count
	}
}
