package tiff

import (
	"context"
	"errors"
	"math"
)

// Not every file says that a page is only a smaller copy of another. The sizes make it possible, and then the
// samples decide: some small places of the smaller page are held against the same places of the larger one. These
// say nothing about what was drawn between them, such as a scale bar. So all of the page is searched for that.

const (
	// placeSide is how many samples of the smaller page a place has along each side.
	placeSide = 16
	// A place without structure looks the same in any two pictures. So many places are looked at to find so many
	// that have some, and with fewer than the last number nothing is said.
	mostPlaces, comparedPlaces, fewestPlaces = 64, 8, 4
	// drawnSamples is how many samples of a place show that something was drawn there. The thinnest line has more.
	drawnSamples = 8
	// maxBand is how many samples of a row are searched at once, those of all channels together.
	maxBand = 12 << 10
	// leastBand is how many samples are searched at once at least, because each band costs some calls to the disk.
	// So it has the rows of one place, and on a narrow page those of several.
	leastBand = 4 << 10
	// maxCompared is how many bytes are unpacked or compared at most for one file.
	maxCompared = 64 << 20
	// maxSlices is of how many slices the places are taken.
	maxSlices = 4
)

// likeness says what the samples tell about two pages.
type likeness uint8

const (
	unknown likeness = iota
	isCopy
	isOther
)

// comparison holds the pages of a file against each other. It keeps what it has unpacked, because the next place
// often lies in the same strip.
type comparison struct {
	reader reader
	kept   map[BlockKey][]byte
	bytes  int64 // that have been unpacked or compared
}

// comparison returns the only one of a file, so that its limit is for all pages together.
func (parser *parser) comparison() *comparison {
	if parser.compared == nil {
		parser.compared = &comparison{kept: map[BlockKey][]byte{}}
		parser.compared.reader = reader{parser: parser, blocks: parser.compared}
	}
	return parser.compared
}

// Get is what the reader asks for a strip or tile.
func (comparison *comparison) Get(
	ctx context.Context, key BlockKey, size int64, decode func(context.Context) ([]byte, error),
) ([]byte, error) {
	if samples, ok := comparison.kept[key]; ok {
		return samples, nil
	}
	if comparison.bytes += size; comparison.bytes > maxCompared {
		return nil, errTooMuch
	}
	samples, err := decode(ctx)
	if err == nil {
		comparison.kept[key] = samples
	}
	return samples, err
}

var errTooMuch = errors.New("too much would have to be unpacked")

// likeness compares pages with as many finer ones, of which each sample covers a number along each side. hasForm
// says that they are taken for copies even if the samples do not tell. Such pages are slides nearly always, so
// nothing is searched for on them: they are large, and in JPEG a sharp edge can look as if somebody had drawn it.
func (comparison *comparison) likeness(finer, coarser []*page, factor int64, hasForm bool) (likeness, error) {
	answer, err := comparison.compare(finer, coarser, factor, hasForm)
	if errors.Is(err, errTooMuch) || errors.Is(err, ErrDamaged) || errors.Is(err, ErrUnsupported) {
		return unknown, nil // The pages stay what they are without this.
	}
	return answer, err
}

// compare does what likeness says, and returns every error.
func (comparison *comparison) compare(finer, coarser []*page, factor int64, hasForm bool) (likeness, error) {
	fine, coarse := finer[0].layout, coarser[0].layout
	if comparison.reader.parser.file.isOnlyDescribed || comparison.bytes > maxCompared ||
		fine.trouble.kind != nil || coarse.trouble.kind != nil {
		return unknown, nil
	}
	width, height := min(fine.width/factor, coarse.width), min(fine.height/factor, coarse.height)
	if width < 1 || height < 1 {
		return unknown, nil
	}
	size := area{width: min(width, placeSide), height: min(height, placeSide)}
	noise := noiseOf(fine, coarse)
	seen := map[[3]int64]bool{}
	var found evidence
	for i := 0; i < mostPlaces && found.places < comparedPlaces; i++ {
		slice := spread(i, 0.5497004779019703, min(int64(len(coarser)), maxSlices))
		slice = slice * int64(len(coarser)-1) / max(min(int64(len(coarser)), maxSlices)-1, 1)
		place := size
		place.x = spread(i, 0.8191725133961645, width-size.width+1)
		place.y = spread(i, 0.6710436067037893, height-size.height+1)
		if key := [3]int64{slice, place.x, place.y}; seen[key] {
			continue
		} else {
			seen[key] = true
		}
		small, err := comparison.part(coarser[slice], place)
		if err != nil {
			return unknown, err
		}
		structure := noise.structureOf(small, int(coarse.channels))
		if !noise.shows(small, structure) {
			continue
		}
		large, err := comparison.part(finer[slice], place.times(factor))
		if err != nil {
			return unknown, err
		}
		found.add(small, large, place, factor, structure, noise)
	}
	answer := found.verdict(noise)
	if answer != isCopy || hasForm {
		return answer, nil
	}
	// Filters that sharpen go beyond what they cover, the more the stronger the structure is.
	noise.beyond += math.Sqrt(found.structure/float64(found.places)) / 4
	isDrawnOn, err := comparison.isDrawnOn(finer, coarser, area{width: width, height: height}, factor, noise)
	switch {
	case isDrawnOn:
		return isOther, nil
	case errors.Is(err, errTooMuch):
		return isCopy, nil // What has been searched until then counts.
	}
	return isCopy, err
}

// isDrawnOn searches the smaller pages, band by band, for something that the larger ones do not have.
func (comparison *comparison) isDrawnOn(
	finer, coarser []*page, size area, factor int64, noise noise,
) (bool, error) {
	// The next copy has a quarter of the samples or less. So each can take three quarters of what is left.
	limit := comparison.bytes + (maxCompared-comparison.bytes)/4*3
	channels := coarser[0].layout.channels
	wide := min(max(maxBand/channels/placeSide, 1)*placeSide, size.width)
	high := ceil(leastBand, wide*channels*placeSide) * placeSide
	across, down := ceil(size.width, wide), ceil(size.height, high)
	bands := across * down * int64(len(coarser))
	seen := map[int64]bool{}
	// With this step, twice as many numbers as there are bands get to all of them.
	for i := 0; int64(i) < 2*bands && comparison.bytes < limit; i++ {
		band := spread(i, 0.6180339887498949, bands)
		if seen[band] {
			continue
		}
		seen[band] = true
		slice, row, column := band/across/down, band/across%down, band%across
		part := area{column * wide, row * high, wide, high}.common(size)
		small, err := comparison.part(coarser[slice], part)
		if err != nil {
			return false, err
		}
		around := part.grown().common(size)
		large, err := comparison.part(finer[slice], around.times(factor))
		if err != nil {
			return false, err
		}
		if hasOwn(small, large, part, around, factor, noise) {
			return true, nil
		}
	}
	return false, nil
}

// hasOwn reports whether a part of the smaller page has a place with something that the larger one does not have in
// the area around that part.
func hasOwn(small, large []float64, part, around area, factor int64, noise noise) bool {
	left, top, row := part.x-around.x, part.y-around.y, around.width*factor
	whole := area{width: around.width, height: around.height}
	for ; len(small) > 0; small, large = small[part.width*part.height:], large[row*around.height*factor:] {
		counts := make([]int, ceil(part.width, placeSide))
		for y := range part.height {
			if y%placeSide == 0 {
				clear(counts) // The next places begin.
			}
			for x := range part.width {
				sample, itself := small[y*part.width+x], area{left + x, top + y, 1, 1}
				// Some filters let a sample show a bit of what its neighbours cover. Few need that second look.
				if noise.isOutside(sample, large, row, itself.times(factor)) &&
					noise.isOutside(sample, large, row, itself.grown().common(whole).times(factor)) {
					if counts[x/placeSide]++; counts[x/placeSide] == drawnSamples {
						return true
					}
				}
			}
		}
	}
	return false
}

// isOutside reports whether a sample is clearly darker or brighter than all samples of an area.
func (noise noise) isOutside(sample float64, samples []float64, row int64, area area) bool {
	low, high := math.Inf(1), math.Inf(-1)
	for y := range area.height {
		for _, other := range samples[(area.y+y)*row+area.x:][:area.width] {
			low, high = min(low, other), max(high, other)
		}
	}
	beyond := noise.beyond + (high-low)/4
	return sample < low-beyond || sample > high+beyond
}

// spread returns the place with a number, below a limit. However many are taken, they lie evenly.
func spread(number int, step float64, limit int64) int64 {
	_, part := math.Modf(0.5 + step*float64(number))
	return int64(part * float64(limit))
}

func (a area) times(factor int64) area {
	return area{a.x * factor, a.y * factor, a.width * factor, a.height * factor}
}

// grown returns the area with one more sample on each side.
func (a area) grown() area { return area{a.x - 1, a.y - 1, a.width + 2, a.height + 2} }

// part reads a part of a page, channel by channel.
func (comparison *comparison) part(from *page, part area) ([]float64, error) {
	layout := from.layout
	bytes := layout.number.Bytes()
	plane := part.width * part.height * bytes
	// This counts for what is kept as well: a file can have thousands of pages that fit to each other.
	if comparison.bytes += plane * layout.channels; comparison.bytes > maxCompared {
		return nil, errTooMuch
	}
	raw := make([]byte, plane*layout.channels)
	level := levelPages{shape: layout.shape(), pages: []*page{from}}
	err := comparison.reader.plane(comparison.reader.parser.source.ctx, &level, 0, &target{
		area: part, samples: raw, bytes: bytes, row: part.width * bytes, plane: plane, channels: layout.channels,
	})
	if err != nil {
		return nil, err
	}
	numbers := make([]float64, part.width*part.height*layout.channels)
	layout.number.Decode(numbers, raw)
	return numbers, nil
}

// noise is what two pages may differ by even if one was made of the other.
type noise struct {
	rounding float64 // of whole numbers
	least    float64 // structure that is more than noise, beyond rounding
	beyond   float64 // the range of the samples that one stands for
}

func noiseOf(fine, coarse *layout) noise {
	switch {
	case fine.compression == jpegCompressed || coarse.compression == jpegCompressed:
		return noise{rounding: 0.5, least: 8, beyond: 4}
	case fine.number.IsFloat():
		return noise{}
	}
	return noise{rounding: 0.5, least: 0.12, beyond: 1}
}

// structureOf returns the variance of the samples about the mean of their channel, beyond what rounding does. Two
// pictures that have nothing in common differ by as much. If only their difference were relieved of the rounding,
// any two with the numbers 0 and 1 would nearly be the same.
func (noise noise) structureOf(samples []float64, channels int) float64 {
	plane, sum := len(samples)/channels, 0.0
	for ; len(samples) > 0; samples = samples[plane:] {
		mean := 0.0
		for i, sample := range samples[:plane] {
			mean += (sample - mean) / float64(i+1)
		}
		for _, sample := range samples[:plane] {
			sum += noise.beyondRounding(sample - mean)
		}
	}
	return sum / float64(plane*channels)
}

func (noise noise) shows(samples []float64, structure float64) bool {
	largest := 0.0
	for _, sample := range samples {
		largest = max(largest, math.Abs(sample))
	}
	// Floats that lie far from 0 are not exact either.
	return structure > 0 && structure >= noise.least*noise.least && math.Sqrt(structure) > 1e-5*largest
}

// evidence is what the places have shown so far.
type evidence struct {
	places           int
	difference       float64 // of all places together, each at most 1
	brighter         float64
	structure        float64
	inside, compared int
}

// add compares a place. large has factor x factor samples for each of small.
func (evidence *evidence) add(small, large []float64, place area, factor int64, structure float64, noise noise) {
	ways, inside := factor*factor, 0
	squares, sums := make([]float64, ways+1), make([]float64, ways+1)
	channels := int64(len(small)) / (place.width * place.height)
	for c := range channels {
		plane := large[c*ways*place.width*place.height:]
		for y := range place.height {
			for x := range place.width {
				sample := small[(c*place.height+y)*place.width+x]
				mean, low, high := 0.0, math.Inf(1), math.Inf(-1)
				for v := range factor {
					row := plane[((y*factor+v)*place.width+x)*factor:]
					for u, covered := range row[:factor] {
						mean += covered
						low, high = min(low, covered), max(high, covered)
						difference := sample - covered
						sums[v*factor+int64(u)] += difference
						squares[v*factor+int64(u)] += noise.beyondRounding(difference)
					}
				}
				difference := sample - mean/float64(ways)
				sums[ways] += difference
				squares[ways] += noise.beyondRounding(difference)
				beyond := noise.beyond + (high-low)/4
				if sample >= low-beyond && sample <= high+beyond {
					inside++
				}
			}
		}
	}
	best := 0
	for i := range squares {
		if squares[i] < squares[best] || math.IsNaN(squares[best]) {
			best = i
		}
	}
	if math.IsNaN(squares[best]) {
		return // A part of the larger page has no value.
	}
	count := float64(len(small))
	evidence.inside += inside
	evidence.compared += len(small)
	evidence.places++
	evidence.difference += min(squares[best]/count/structure, 1)
	evidence.brighter += sums[best] / count
	evidence.structure += structure
}

func (noise noise) beyondRounding(difference float64) float64 {
	difference = max(math.Abs(difference)-noise.rounding, 0)
	return difference * difference
}

func (evidence *evidence) verdict(noise noise) likeness {
	if evidence.places < fewestPlaces {
		return unknown
	}
	places := float64(evidence.places)
	brighter := max(math.Abs(evidence.brighter/places)-noise.rounding, 0) / math.Sqrt(evidence.structure/places)
	inside := float64(evidence.inside) / float64(evidence.compared)
	switch difference := evidence.difference / places; {
	case difference <= 0.3 && brighter <= 0.05:
		return isCopy
	case difference >= 0.6 && inside <= 0.6:
		return isOther
	}
	return unknown
}
