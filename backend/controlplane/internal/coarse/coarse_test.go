package coarse

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"reflect"
	"runtime"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

type sample interface {
	uint8 | int8 | uint16 | int16 | uint32 | int32 | uint64 | int64 | float32 | float64
}

func numberOf[T sample]() samples.Number {
	var zero T
	switch any(zero).(type) {
	case uint8:
		return samples.Uint8
	case int8:
		return samples.Int8
	case uint16:
		return samples.Uint16
	case int16:
		return samples.Int16
	case uint32:
		return samples.Uint32
	case int32:
		return samples.Int32
	case uint64:
		return samples.Uint64
	case int64:
		return samples.Int64
	case float32:
		return samples.Float32
	default:
		return samples.Float64
	}
}

// packed lays samples out as a file does.
func packed(t *testing.T, order binary.ByteOrder, samples any) []byte {
	t.Helper()
	all, err := binary.Append(nil, order, samples)
	if err != nil {
		t.Fatal(err)
	}
	return all
}

// reduced is the level that these samples get. The order of their bytes must not matter.
func reduced[T sample](t *testing.T, rule Rule, noData *float64, size, factor [3]int64, base []T) []T {
	t.Helper()
	count := int64(1)
	for axis := range size {
		count *= (size[axis] + factor[axis] - 1) / factor[axis]
	}
	number := numberOf[T]()
	little, big := make([]byte, count*number.Bytes()), make([]byte, count*number.Bytes())
	Reduce(little, packed(t, binary.LittleEndian, base), Numbers{number, binary.LittleEndian, noData}, size, factor, rule)
	Reduce(big, packed(t, binary.BigEndian, base), Numbers{number, binary.BigEndian, noData}, size, factor, rule)
	if !bytes.Equal(little, big) {
		t.Errorf("%v %v: the order of the bytes matters:\n%x\n%x", number, factor, little, big)
	}
	level := make([]T, count)
	if _, err := binary.Decode(little, binary.LittleEndian, level); err != nil {
		t.Fatal(err)
	}
	return level
}

// become is the one sample that all of these become.
func become[T sample](t *testing.T, rule Rule, noData *float64, block ...T) T {
	t.Helper()
	size := [3]int64{int64(len(block)), 1, 1}
	return reduced(t, rule, noData, size, size, block)[0]
}

func pointer(value float64) *float64 { return &value }

func expect[T sample](t *testing.T, got, want T) {
	t.Helper()
	if got != want {
		t.Errorf("got %v, want %v", got, want)
	}
}

func TestWholeNumbersAreRoundedOnceHalvesUp(t *testing.T) {
	expect(t, become[uint8](t, Average, nil, 1, 2), 2)
	expect(t, become[uint8](t, Average, nil, 254, 255), 255)
	expect(t, become[int8](t, Average, nil, -1, -2), -1)
	expect(t, become[int8](t, Average, nil, -127, -128), -127)
	expect(t, become[uint16](t, Average, nil, 65534, 65535, 65535, 65534), 65535)
	expect(t, become[int16](t, Average, nil, -3, -3, -4), -3)
	expect(t, become[int16](t, Average, nil, -32768, -32768, -32768, -32767), -32768)
	expect(t, become[uint32](t, Average, nil, 1<<32-1, 1<<32-2), 1<<32-1)
	expect(t, become[int32](t, Average, nil, -5, -6), -5)
	expect(t, become[uint64](t, Average, nil, 1, 1, 2), 1)
	expect(t, become[int64](t, Average, nil, -5, -6), -5)
}

func TestFloatsAreNotRounded(t *testing.T) {
	expect(t, become[float32](t, Average, nil, 1, 2), 1.5)
	expect(t, become[float64](t, Average, nil, -1, -2), -1.5)
	// 5 times a third is another number.
	expect(t, become[float64](t, Average, nil, 1, 2, 2), 5.0/3)
}

func TestFloatsAreAddedInTheOrderOfTheFile(t *testing.T) {
	// 1 is lost next to 1e16, so other orders give other sums.
	base := []float64{1e16, 1, 1, -1e16}
	expect(t, reduced(t, Average, nil, [3]int64{2, 2, 1}, [3]int64{2, 2, 1}, base)[0], 0)
	base = []float64{1e16, -1e16, 1, 1}
	expect(t, reduced(t, Average, nil, [3]int64{2, 1, 2}, [3]int64{2, 1, 2}, base)[0], 0.5)
}

func TestABlockAtTheEndHasTheSamplesThatAreThere(t *testing.T) {
	// Every sample is x + 10y + 100z, and the averages of 0, 1, 2 in pairs are 0.5 and 2.
	var base []uint8
	for z := range uint8(3) {
		for y := range uint8(3) {
			for x := range uint8(3) {
				base = append(base, x+10*y+100*z)
			}
		}
	}
	got := reduced(t, Average, nil, [3]int64{3, 3, 3}, [3]int64{2, 2, 2}, base)
	want := []uint8{56, 57, 71, 72, 206, 207, 221, 222}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v", got)
	}
}

func TestBandsHaveTheSameNumbersAsTheWhole(t *testing.T) {
	// Large files are read in bands of some planes.
	const planes = 4
	size, factor := [3]int64{21, 10, 11}, [3]int64{2, 4, 2}
	base := make([]uint8, size[0]*size[1]*size[2])
	for i := range base {
		base[i] = uint8(i * i / 7)
	}
	for _, rule := range []Rule{Average, MostFrequent} {
		var level []uint8
		for left := base; len(left) > 0; {
			band := left[:min(planes*size[0]*size[1], int64(len(left)))]
			left = left[len(band):]
			depth := int64(len(band)) / size[0] / size[1]
			level = append(level, reduced(t, rule, nil, [3]int64{size[0], size[1], depth}, factor, band)...)
		}
		if whole := reduced(t, rule, nil, size, factor, base); !bytes.Equal(level, whole) {
			t.Errorf("rule %d:\n%v\n%v", rule, level, whole)
		}
	}
}

func TestHalfOfTheSamplesNeedAValue(t *testing.T) {
	code := pointer(9)
	expect(t, become[uint8](t, Average, code, 9, 4), 4)
	expect(t, become[uint8](t, Average, code, 9, 9, 4), 9)
	expect(t, become[int32](t, Average, code, 9, 9), 9)
	expect(t, become[int32](t, Average, code, 1, 9, 4, 9, 9, 6), 4)
	// "Half" is 0.499, as in the engine.
	block := make([]uint8, 10_000)
	for i := range 5010 {
		block[i] = 9
	}
	expect(t, become(t, Average, code, block...), 0)
	expect(t, become(t, MostFrequent, code, block...), 0)
	block[5010] = 9
	expect(t, become(t, Average, code, block...), 9)
	expect(t, become(t, MostFrequent, code, block...), 9)
}

func TestWhatIsNotFiniteOrTooLargeIsMissing(t *testing.T) {
	infinity := math.Inf(1)
	for _, missing := range []float32{float32(math.NaN()), float32(infinity), -float32(infinity), 3.4e38, -3.4e38} {
		expect(t, become(t, Average, nil, missing, 1), 1)
		// These bits are f32::NAN in Rust, and those below f64::NAN.
		if got := math.Float32bits(become(t, Average, nil, missing, missing, 1)); got != 0x7fc00000 {
			t.Errorf("%v: %x", missing, got)
		}
	}
	for _, missing := range []float64{math.NaN(), infinity, -infinity, 3.4e38, -limit} {
		expect(t, become(t, Average, nil, missing, 1), 1)
		if got := math.Float64bits(become(t, Average, nil, missing, missing, 1)); got != 0x7ff8000000000000 {
			t.Errorf("%v: %x", missing, got)
		}
	}
	expect(t, become[float32](t, Average, nil, 3.3999e38, 3.3999e38), 3.3999e38)
	expect(t, become(t, Average, nil, -math.Nextafter(limit, 0)), -math.Nextafter(limit, 0))
}

func TestTheCodeForNoDataHasTheTypeOfTheSamples(t *testing.T) {
	code := pointer(0.1)
	expect(t, become[float32](t, Average, code, 0.1, 5), 5)
	expect(t, become[float64](t, Average, code, 0.1, 5), 5)
	// As 64-bit floats these two are different numbers.
	expect(t, become[float64](t, Average, code, float64(float32(0.1)), float64(float32(0.1))), float64(float32(0.1)))
}

func TestACodeThatTheTypeCannotHoldIsThatOfNoSample(t *testing.T) {
	for _, code := range []float64{-1, 6.5, 256, 1e300, math.Inf(1), math.Inf(-1), math.NaN()} {
		expect(t, become[uint8](t, Average, &code, 0, 6, 7, 255), 67)
		expect(t, become[uint8](t, Average, &code, 255, 0, 0), 85)
		expect(t, become[uint8](t, MostFrequent, &code, 255, 0, 255), 255)
	}
}

func TestWholeNumbersOf64BitsStayInTheirRange(t *testing.T) {
	// float64 rounds the largest up to a number that the types do not have.
	const unsigned, signed = math.MaxUint64, math.MaxInt64
	expect(t, become[uint64](t, Average, nil, unsigned, unsigned), unsigned)
	expect(t, become[int64](t, Average, nil, signed, signed), signed)
	expect(t, become[uint64](t, Average, nil, 1<<63, 1<<63), 1<<63)
	expect(t, become[int64](t, Average, nil, 1<<62, 1<<62), 1<<62)
	expect(t, become[int64](t, Average, nil, math.MinInt64, math.MinInt64), math.MinInt64)
	expect(t, become[uint64](t, Average, pointer(unsigned), unsigned, unsigned, 5), unsigned)
	expect(t, become[int64](t, Average, pointer(signed), signed, signed, 5), signed)
	expect(t, become[int64](t, Average, pointer(math.MinInt64), math.MinInt64, math.MinInt64, 5), math.MinInt64)
}

// TestEightBytesAtATimeGiveTheSameAverages compares lanes with averages. A code that no sample
// has keeps Reduce from using lanes.
func TestEightBytesAtATimeGiveTheSameAverages(t *testing.T) {
	compareLanes[uint8](t)
	compareLanes[int8](t)
	compareLanes[uint16](t)
	compareLanes[int16](t)
}

func compareLanes[T uint8 | int8 | uint16 | int16](t *testing.T) {
	dice := rand.New(rand.NewPCG(1, 2))
	for range 100 {
		size := [3]int64{1 + dice.Int64N(70), 1 + dice.Int64N(9), 1 + dice.Int64N(9)}
		factor := [3]int64{1 << dice.IntN(6), 1 << dice.IntN(4), 1 + dice.Int64N(8)}
		base := make([]T, size[0]*size[1]*size[2])
		for i := range base {
			base[i] = T(dice.Uint32())
		}
		fast := reduced(t, Average, nil, size, factor, base)
		slow := reduced(t, Average, pointer(0.5), size, factor, base)
		if !reflect.DeepEqual(fast, slow) {
			t.Fatalf("%T, size %v, factor %v:\n%v\n%v", base[0], size, factor, fast, slow)
		}
	}
}

func TestSumsOfManySamplesDoNotOverflow(t *testing.T) {
	for _, rows := range []int64{64, 128, 256, 1024} {
		white := bytes.Repeat([]uint8{255}, int(8*rows))
		got := reduced(t, Average, nil, [3]int64{8, rows, 1}, [3]int64{2, rows, 1}, white)
		if !bytes.Equal(got, white[:4]) {
			t.Errorf("%d rows: %v", rows, got)
		}
	}
}

func TestOnlyTheLevelIsWritten(t *testing.T) {
	into := []byte{1, 1, 1, 1}
	Reduce(into, []byte{5, 5, 5, 7, 7, 99}, Numbers{Type: samples.Uint8}, [3]int64{5, 1, 1}, [3]int64{3, 4, 4}, Average)
	if !reflect.DeepEqual(into, []byte{5, 7, 1, 1}) {
		t.Fatalf("got %v", into)
	}
}

func TestAPictureWithoutSamplesHasAnEmptyLevel(t *testing.T) {
	for _, rule := range []Rule{Average, MostFrequent} {
		for _, size := range [][3]int64{{0, 1, 1}, {4, 0, 1}, {4, 4, 0}, {-1, -1, 1}} {
			into := []byte{1}
			Reduce(into, nil, Numbers{Type: samples.Uint8}, size, [3]int64{2, 2, 2}, rule)
			if into[0] != 1 {
				t.Errorf("rule %d, size %v: %v", rule, size, into)
			}
		}
	}
}

func TestAFactorIsNoLargerThanThePictureAndNoSmallerThanOne(t *testing.T) {
	for _, rule := range []Rule{Average, MostFrequent} {
		into, base := make([]byte, 4), []byte{3, 0, 3, 0, 5, 0, 5, 0}
		numbers := Numbers{Type: samples.Int16, Order: binary.LittleEndian}
		Reduce(into, base, numbers, [3]int64{2, 2, 1}, [3]int64{1 << 62, 0, -1}, rule)
		if !reflect.DeepEqual(into, []byte{3, 0, 5, 0}) {
			t.Errorf("rule %d: %v", rule, into)
		}
		// Four rows with so many samples would have 2^64+4 of them.
		threes := []int16{3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3}
		expect(t, reduced(t, rule, nil, [3]int64{4, 4, 1}, [3]int64{1<<62 + 1, 4, 1}, threes)[0], 3)
	}
}

// Small pictures of slices that are small already are made with this factor along every axis.
func TestAFactorOfOneGivesTheSamplesThemselves(t *testing.T) {
	expectItself[uint8](t, 0, math.MaxUint8)
	expectItself[int8](t, math.MinInt8, math.MaxInt8)
	expectItself[uint16](t, 0, math.MaxUint16)
	expectItself[int16](t, math.MinInt16, math.MaxInt16)
	expectItself[uint32](t, 0, math.MaxUint32)
	expectItself[int32](t, math.MinInt32, math.MaxInt32)
	expectItself[uint64](t, 0, 1<<63) // Averages of 64 bits have the 53 bits of a float64.
	expectItself[int64](t, math.MinInt64, 1<<62)
	expectItself[float32](t, -3.3e38, 0.1)
	expectItself[float64](t, -3.3e38, 0.1)
}

func expectItself[T sample](t *testing.T, ends ...T) {
	t.Helper()
	base := make([]T, 38) // So many that some are taken eight bytes at a time, and some are left over.
	for i := range base {
		base[i] = T(3 * i)
	}
	copy(base[8:], ends)
	for _, rule := range []Rule{Average, MostFrequent} {
		got := reduced(t, rule, nil, [3]int64{19, 2, 1}, [3]int64{1, 1, 1}, base)
		if !reflect.DeepEqual(got, base) {
			t.Errorf("%v, rule %d: got %v, want %v", numberOf[T](), rule, got, base)
		}
	}
}

func TestAMissingOrderOfBytesIsNotGuessed(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("the samples were read in some order")
		}
	}()
	Reduce(make([]byte, 2), make([]byte, 4), Numbers{Type: samples.Int16}, [3]int64{2, 1, 1}, [3]int64{2, 1, 1}, Average)
}

// TestShortRowsNeedLittleMemory has a block that covers as many rows as samples.
func TestShortRowsNeedLittleMemory(t *testing.T) {
	const count = 1 << 18
	base := make([]byte, count)
	for i := range base {
		base[i] = byte(i)
	}
	size := [3]int64{1, count / 4, 4}
	// Labels are sorted as numbers of eight bytes. The race detector doubles that.
	for rule, most := range map[Rule]uint64{Average: 4096, MostFrequent: 17 * count} {
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		Reduce(make([]byte, 1), base, Numbers{Type: samples.Uint8}, size, size, rule)
		runtime.ReadMemStats(&after)
		if bytes := after.TotalAlloc - before.TotalAlloc; bytes > most {
			t.Errorf("rule %d: %d bytes for %d samples", rule, bytes, count)
		}
	}
}

func TestABufferThatIsTooShortIsNoticed(t *testing.T) {
	for _, test := range []struct {
		into, base int
		size       [3]int64
	}{
		{3, 8, [3]int64{4, 1, 1}},
		{4, 7, [3]int64{4, 1, 1}},
		// The number of these samples does not fit into 64 bits.
		{8, 8, [3]int64{1, 1 << 32, 1 << 32}},
	} {
		// There is room behind the end of the slices, but it is not theirs.
		into, base := make([]byte, 10), bytes.Repeat([]byte{7}, 10)
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%+v is enough", test)
				}
			}()
			numbers := Numbers{Type: samples.Int16, Order: binary.LittleEndian}
			Reduce(into[:test.into], base[:test.base], numbers, test.size, [3]int64{2, 1, 1}, Average)
		}()
		if !bytes.Equal(into, make([]byte, 10)) {
			t.Errorf("%+v: %v was written", test, into)
		}
	}
}
