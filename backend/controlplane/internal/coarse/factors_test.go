package coarse

import (
	"math"
	"reflect"
	"testing"
)

func TestEvenSamplesAreHalvedOnEveryAxis(t *testing.T) {
	got := Factors([3]int64{500, 300, 200}, [3]float64{1, 1, 1}, 64)
	want := [][3]int64{{1, 1, 1}, {2, 2, 2}, {4, 4, 4}, {8, 8, 8}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v", got)
	}
}

func TestThickSlicesAreKeptUntilTheOthersHaveCaughtUp(t *testing.T) {
	got := Factors([3]int64{512, 512, 60}, [3]float64{0.7, 0.7, 5}, 32)
	want := [][3]int64{{1, 1, 1}, {2, 2, 1}, {4, 4, 1}, {8, 8, 1}, {16, 16, 2}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v", got)
	}
}

func TestASinglePlaneDoesNotDecideAboutTheOthers(t *testing.T) {
	// The distance between planes means nothing if there is only one.
	for _, distance := range []float64{1, 0, math.NaN()} {
		got := Factors([3]int64{1000, 600, 1}, [3]float64{4, 8, distance}, 256)
		want := [][3]int64{{1, 1, 1}, {2, 1, 1}, {4, 2, 1}, {8, 4, 1}}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("distance %v: %v", distance, got)
		}
	}
}

func TestASmallPictureHasOneLevel(t *testing.T) {
	got := Factors([3]int64{128, 64, 3}, [3]float64{1, 1, 1}, 128)
	if !reflect.DeepEqual(got, [][3]int64{{1, 1, 1}}) {
		t.Fatalf("got %v", got)
	}
}

func TestWithoutAUsableDistanceAllAxesAreHalvedTogether(t *testing.T) {
	for _, distance := range []float64{0, -1, math.NaN(), math.Inf(1), math.Inf(-1)} {
		got := Factors([3]int64{8, 8, 8}, [3]float64{0.1, distance, 5}, 2)
		if !reflect.DeepEqual(got, [][3]int64{{1, 1, 1}, {2, 2, 2}, {4, 4, 4}}) {
			t.Errorf("distance %v: %v", distance, got)
		}
	}
}

func TestSizesThatNoFileHasEndInOneSample(t *testing.T) {
	sizes := [3]int64{math.MaxInt64, 0, -5}
	factors := Factors(sizes, [3]float64{math.SmallestNonzeroFloat64, 1, 1}, -1)
	if last := factors[len(factors)-1]; last != [3]int64{1 << 62, 1, 1} {
		t.Fatalf("got %v", last)
	}
}
