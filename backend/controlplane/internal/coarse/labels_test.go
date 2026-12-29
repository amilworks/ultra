package coarse

import (
	"math"
	"math/rand/v2"
	"reflect"
	"testing"
)

func TestLabelsAreChosenAndNeverMixed(t *testing.T) {
	expect(t, become[uint8](t, MostFrequent, nil, 0, 0, 7), 0)
	expect(t, become[uint8](t, MostFrequent, nil, 7, 7, 0), 7)
	expect(t, become[uint32](t, MostFrequent, nil, 1, 2, 3, 3, 4, 5), 3)
	expect(t, become[int16](t, MostFrequent, nil, 9, 8, -7, 8, 9, 8), 8)
}

func TestTheSmallestLabelWinsATie(t *testing.T) {
	expect(t, become[uint16](t, MostFrequent, nil, 4, 2, 4, 2, 9), 2)
	expect(t, become[int8](t, MostFrequent, nil, 5, -1, -2, -2, -1, 5), -2)
	expect(t, become[int64](t, MostFrequent, nil, 1, math.MinInt64), math.MinInt64)
	expect(t, become[float64](t, MostFrequent, nil, 0.5, 0.25), 0.25)
	expect(t, become[float64](t, MostFrequent, nil, 1, 0), 0)
}

func TestTheSignCountsForWhatIsSmallest(t *testing.T) {
	expect(t, become[uint8](t, MostFrequent, nil, 1<<7, 1), 1)
	expect(t, become[uint16](t, MostFrequent, nil, 1<<15, 1), 1)
	expect(t, become[uint32](t, MostFrequent, nil, 1<<31, 1), 1)
	expect(t, become[uint64](t, MostFrequent, nil, 1<<63, 1), 1)
	expect(t, become[int8](t, MostFrequent, nil, 1, -1, -2), -2)
	expect(t, become[int16](t, MostFrequent, nil, 1, -1, -2), -2)
	expect(t, become[int32](t, MostFrequent, nil, 1, -1, -2), -2)
	expect(t, become[int64](t, MostFrequent, nil, 1, -1, -2), -2)
	expect(t, become[float32](t, MostFrequent, nil, 1, -1, -2), -2)
	expect(t, become[float64](t, MostFrequent, nil, 1, -1, -2), -2)
}

func TestLabelsOf64BitsAreExact(t *testing.T) {
	// float64 does not tell these two apart.
	expect(t, become[uint64](t, MostFrequent, nil, 1<<53, 1<<53+1, 1<<53+1), 1<<53+1)
	expect(t, become[int64](t, MostFrequent, nil, -1<<53-1, -1<<53, -1<<53, 3, 4, 5, 6), -1<<53)
}

func TestMissingLabelsDoNotCount(t *testing.T) {
	code := pointer(0)
	expect(t, become[uint8](t, MostFrequent, code, 0, 0, 0, 5, 6, 6), 6)
	expect(t, become[uint8](t, MostFrequent, code, 0, 0, 0, 0, 6, 6, 6), 0)
	expect(t, become[uint8](t, MostFrequent, code, 0, 0), 0)
	infinity := float32(math.Inf(1))
	expect(t, become(t, MostFrequent, nil, infinity, infinity, 6, 7), 6)
	if got := math.Float32bits(become(t, MostFrequent, nil, infinity, infinity, 6)); got != 0x7fc00000 {
		t.Errorf("got %x", got)
	}
}

func TestMinusZeroIsTheLabelZero(t *testing.T) {
	minus := math.Copysign(0, -1)
	expect(t, become(t, MostFrequent, nil, minus, 0, 5, 5, 0, minus, 5), 0)
}

// TestAreasAndTheirBordersAreReducedAlike has pictures with areas of all sizes. The search for
// many blocks with a single label may not change what comes out.
func TestAreasAndTheirBordersAreReducedAlike(t *testing.T) {
	compareLabels[uint8](t)
	compareLabels[int8](t)
	compareLabels[uint16](t)
	compareLabels[int32](t)
	compareLabels[uint64](t)
	compareLabels[float32](t)
	compareLabels[float64](t)
}

func compareLabels[T sample](t *testing.T) {
	dice := rand.New(rand.NewPCG(3, 4))
	for range 100 {
		size := [3]int64{1 + dice.Int64N(60), 1 + dice.Int64N(10), 1 + dice.Int64N(10)}
		factor := [3]int64{1 + dice.Int64N(9), 1 + dice.Int64N(4), 1 + dice.Int64N(4)}
		base := make([]T, size[0]*size[1]*size[2])
		change := 1 + dice.IntN(100)
		for i := range base {
			base[i] = base[max(i-1, 0)]
			if dice.IntN(change) == 0 {
				base[i] = T(dice.IntN(4))
			}
		}
		got := reduced(t, MostFrequent, pointer(3), size, factor, base)
		for i, label := range got {
			if label != label {
				got[i] = 3 // Among floats, a missing label is NaN.
			}
		}
		if want := counted(size, factor, base); !reflect.DeepEqual(got, want) {
			t.Fatalf("%T, size %v, factor %v:\n%v\n%v", base[0], size, factor, got, want)
		}
	}
}

// counted is the level of a picture that has the labels 0, 1 and 2, and 3 where one is missing.
func counted[T sample](size, factor [3]int64, base []T) []T {
	var level [3]int64
	for axis := range size {
		level[axis] = (size[axis] + factor[axis] - 1) / factor[axis]
	}
	counts := make([][4]int, level[0]*level[1]*level[2])
	for i, label := range base {
		line := int64(i) / size[0]
		x, y, z := int64(i)%size[0]/factor[0], line%size[1]/factor[1], line/size[1]/factor[2]
		counts[(z*level[1]+y)*level[0]+x][int(label)]++
	}
	labels := make([]T, len(counts))
	for i, count := range counts {
		for label := 1; label < 3; label++ {
			if count[label] > count[int(labels[i])] {
				labels[i] = T(label)
			}
		}
		if count[0]+count[1]+count[2] < count[3] {
			labels[i] = 3
		}
	}
	return labels
}
