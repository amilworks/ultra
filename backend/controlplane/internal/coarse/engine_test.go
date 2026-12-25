package coarse

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"reflect"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// engineCases are cases with the results of the engine. testdata/make/main.rs makes them.
type engineCases struct {
	Factors []struct {
		Size    [3]int64
		Spacing [3]float64
		Largest int64
		Factors [][3]int64
	}
	Averages []engineCase
	Labels   []engineCase
}

type engineCase struct {
	Type         string
	NoData       *float64 `json:"no_data"`
	Size, Factor [3]int64
	// Base and Reduced have nil where a sample has no value.
	Base, Reduced []*float64
}

func readEngineCases(t *testing.T) engineCases {
	t.Helper()
	text, err := os.ReadFile("testdata/cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases engineCases
	if err := json.Unmarshal(text, &cases); err != nil {
		t.Fatal(err)
	}
	if len(cases.Factors) == 0 || len(cases.Averages) == 0 || len(cases.Labels) == 0 {
		t.Fatal("cases are missing")
	}
	return cases
}

func TestFilesGetTheLevelsOfTheEngine(t *testing.T) {
	for _, test := range readEngineCases(t).Factors {
		got := Factors(test.Size, test.Spacing, test.Largest)
		if !reflect.DeepEqual(got, test.Factors) {
			t.Errorf("size %v, spacing %v: got %v, want %v", test.Size, test.Spacing, got, test.Factors)
		}
	}
}

func TestLevelsHaveTheNumbersOfTheEngine(t *testing.T) {
	cases := readEngineCases(t)
	for _, test := range cases.Averages {
		test.check(t, Average)
	}
	for _, test := range cases.Labels {
		test.check(t, MostFrequent)
	}
}

func (test engineCase) check(t *testing.T, rule Rule) {
	t.Helper()
	number := numberNamed(t, test.Type)
	nan := math.Float64frombits(0x7ff8000000000000) // This one is f64::NAN in Rust.
	missing := nan
	if test.NoData != nil {
		missing = *test.NoData
	}
	written := missing
	if number.IsFloat() {
		written = nan
	}
	want := engineSamples(t, number, binary.LittleEndian, test.Reduced, written)
	for _, order := range []binary.ByteOrder{binary.LittleEndian, binary.BigEndian} {
		base := engineSamples(t, number, order, test.Base, missing)
		got := make([]byte, len(want))
		Reduce(got, base, Numbers{number, order, test.NoData}, test.Size, test.Factor, rule)
		if !bytes.Equal(got, want) {
			t.Errorf("rule %d, %v %v, size %v, factor %v:\n got %x\nwant %x",
				rule, number, order, test.Size, test.Factor, got, want)
		}
	}
}

func numberNamed(t *testing.T, name string) samples.Number {
	t.Helper()
	for number := samples.Uint8; number <= samples.Float64; number++ {
		if number.String() == name {
			return number
		}
	}
	t.Fatalf("there is no type %q", name)
	return 0
}

func engineSamples(t *testing.T, number samples.Number, order binary.ByteOrder, values []*float64, missing float64) []byte {
	t.Helper()
	var all []byte
	for _, known := range values {
		value := missing
		if known != nil {
			value = *known
		}
		var sample any
		switch number {
		case samples.Uint8:
			sample = uint8(value)
		case samples.Int8:
			sample = int8(value)
		case samples.Uint16:
			sample = uint16(value)
		case samples.Int16:
			sample = int16(value)
		case samples.Uint32:
			sample = uint32(value)
		case samples.Int32:
			sample = int32(value)
		case samples.Uint64:
			sample = uint64(value)
		case samples.Int64:
			sample = int64(value)
		case samples.Float32:
			sample = float32(value)
		case samples.Float64:
			sample = value
		}
		all = append(all, packed(t, order, sample)...)
	}
	return all
}
