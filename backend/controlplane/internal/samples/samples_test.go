package samples

import (
	"encoding/binary"
	"slices"
	"strconv"
	"strings"
	"testing"
)

func TestTheNameOfATypeSaysHowLargeItIs(t *testing.T) {
	for number := Uint8; number <= Float64; number++ {
		bits, err := strconv.ParseInt(strings.TrimLeft(number.String(), "abcdefghijklmnopqrstuvwxyz"), 10, 64)
		if err != nil || bits != 8*number.Bytes() {
			t.Errorf("%s has %d bytes", number, number.Bytes())
		}
		if number.IsFloat() != strings.HasPrefix(number.String(), "float") {
			t.Errorf("%s: IsFloat is %t", number, number.IsFloat())
		}
	}
}

func TestSamplesOfEveryTypeBecomeNumbers(t *testing.T) {
	for number, test := range map[Number]struct {
		stored any
		want   []float64
	}{
		Uint8:   {[]uint8{1, 1<<8 - 2}, []float64{1, 1<<8 - 2}},
		Int8:    {[]int8{1, -2}, []float64{1, -2}},
		Uint16:  {[]uint16{1, 1<<16 - 2}, []float64{1, 1<<16 - 2}},
		Int16:   {[]int16{1, -2}, []float64{1, -2}},
		Uint32:  {[]uint32{1, 1<<32 - 2}, []float64{1, 1<<32 - 2}},
		Int32:   {[]int32{1, -2}, []float64{1, -2}},
		Uint64:  {[]uint64{1, 1<<64 - 2}, []float64{1, 1 << 64}},
		Int64:   {[]int64{1, -2}, []float64{1, -2}},
		Float32: {[]float32{0.5, -2}, []float64{0.5, -2}},
		Float64: {[]float64{0.1, -2}, []float64{0.1, -2}},
	} {
		row, err := binary.Append(nil, binary.LittleEndian, test.stored)
		if err != nil {
			t.Fatal(err)
		}
		got := make([]float64, 2)
		if number.Decode(got, row); !slices.Equal(got, test.want) {
			t.Errorf("%s: the numbers are %v, not %v", number, got, test.want)
		}
	}
}
