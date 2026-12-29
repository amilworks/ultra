package filters

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math/rand/v2"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/klauspost/compress/zlib"
)

// What other programs have packed is in ../testdata/packed.h5, and the tests of the package above read it.

func is(t testing.TB, what string, got, want any) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		t.Errorf("%s is %v, not %v", what, got, want)
	}
}

func must[T any](value T, err error) T {
	if err != nil {
		panic(err)
	}
	return value
}

const most = 1000

func undone(id uint64, data []byte, settings ...uint32) string {
	return string(must(Filter{id, settings}.Undo(data, most)))
}

func TestPartsThatRepeatThemselves(t *testing.T) {
	want := "ab" + strings.Repeat("ab", 5)
	is(t, "LZF", undone(32000, []byte{1, 'a', 'b', 0xe0, 1, 1}), want)
	is(t, "LZ4", string(must(appendLZ4(make([]byte, 0, 12), []byte{0x26, 'a', 'b', 2, 0, 0}, 12))), want)
	is(t, "the way of Blosc", string(must(appendBloscLZ(make([]byte, 0, 12), []byte{1, 'a', 'b', 0xe0, 1, 1}, 12))), want)

	// Longer distances than two bytes of control can say have two bytes more.
	far := []byte{31}
	far = append(far, bytes.Repeat([]byte("0123456789abcdef"), 2)...)
	for range 300 {
		far = append(append(far, 31), bytes.Repeat([]byte{'.'}, 32)...)
	}
	before := 301 * 32
	far = append(far, 0x20|31, 255, byte((before-8192)>>8), byte(before-8192), 0, '!')
	got := must(appendBloscLZ(make([]byte, 0, before+4), far, before+4))
	is(t, "a part from far away", string(got[before:]), "012!")
}

func TestAgain(t *testing.T) {
	for distance := 1; distance < 9; distance++ {
		for count := range 40 {
			want := []byte("abcdefgh")
			got := again(slices.Clone(want), distance, count)
			for range count {
				want = append(want, want[len(want)-distance])
			}
			is(t, "what is repeated", string(got), string(want))
		}
	}
}

func TestShuffledNumbers(t *testing.T) {
	is(t, "what is left at the end", undone(2, []byte{1, 2, 3, 4, 5, 6, 7}, 3), "\x01\x03\x05\x02\x04\x06\x07")
	is(t, "numbers of a byte", undone(2, []byte("abc"), 1), "abc")
	random := rand.New(rand.NewPCG(1, 2))
	for element := 1; element < 18; element++ {
		numbers := make([]byte, 24*element)
		for i := range numbers {
			numbers[i] = byte(random.Uint32())
		}
		byBytes, byBits := make([]byte, len(numbers)), make([]byte, len(numbers))
		for i, value := range numbers {
			number, part := i/element, i%element
			byBytes[part*24+number] = value
			for bit := range 8 {
				byBits[(part*8+bit)*3+number/8] |= value >> bit & 1 << (number % 8)
			}
		}
		joined := make([]byte, len(numbers))
		joinBytes(joined, byBytes, element)
		is(t, "numbers from bytes", joined, numbers)
		clear(joined)
		joinBits(joined, byBits, make([]byte, len(numbers)), element)
		is(t, "numbers from bits", joined, numbers)
	}
}

func TestChecksums(t *testing.T) {
	// 0x6162 + 0x6364 + 0x6500, and the sum of all sums on the way, without what is a multiple of 0xffff.
	is(t, "the checksum", fletcher32([]byte("abcde")), uint32(0x4ff029c7))
	is(t, "that of many numbers", fletcher32(bytes.Repeat([]byte{0xff, 0xfe}, 100_000)), uint32(0x20a8795e))

	data := []byte("abcd")
	right := fletcher32(data)
	for name, sum := range map[string]uint32{"the checksum": right, "that of old versions": right>>8&0xff00ff | right&0xff00ff<<8} {
		is(t, name, undone(Checksum, little.AppendUint32(data[:4:4], sum)), "abcd")
	}
	_, err := Filter{ID: Checksum}.Undo([]byte{1, 2, 3, 4, 5}, most)
	is(t, "the error of a wrong one", err, ErrChecksum)
}

// blosc is a piece as Blosc packs it: the version, a byte that nobody needs, flags, and the bytes of a number.
func blosc(size, block uint32, flags byte, element byte, rest ...byte) []byte {
	data := []byte{2, 1, flags, element}
	for _, number := range []uint32{size, block, uint32(16 + len(rest))} {
		data = little.AppendUint32(data, number)
	}
	return append(data, rest...)
}

func TestPiecesThatCannotBeUnpacked(t *testing.T) {
	sizes := func(size uint64, block uint32, rest ...byte) []byte {
		return append(big.AppendUint32(big.AppendUint64(nil, size), block), rest...)
	}
	for name, test := range map[string]struct {
		id       uint64
		data     []byte
		settings []uint32
	}{
		"nothing at all":                   {1, nil, nil},
		"no zlib":                          {1, []byte("this is something else"), nil},
		"no Zstandard":                     {32015, []byte("this is something else"), nil},
		"a checksum without its place":     {Checksum, []byte{1, 2, 3}, nil},
		"a part from before the start":     {32000, []byte{0, 'a', 0x20, 1}, nil},
		"a long part from there":           {32000, []byte{0, 'a', 0xe0, 9, 1}, nil},
		"a part without its distance":      {32000, []byte{0, 'a', 0x20}, nil},
		"a part without its length":        {32000, []byte{0, 'a', 0xe0}, nil},
		"fewer bytes than it says":         {32000, []byte{5, 'a'}, nil},
		"more bytes than there can be":     {32000, bytes.Repeat([]byte{0, 'a', 0xe0, 255, 0}, 100), nil},
		"LZ4 without its sizes":            {32004, []byte{1, 2, 3}, nil},
		"LZ4 with blocks of nothing":       {32004, sizes(4, 0, 0, 0, 0, 0, 0), nil},
		"LZ4 of more than there can be":    {32004, sizes(most+1, most+1, make([]byte, 100)...), nil},
		"LZ4 that is too short":            {32004, sizes(4, 4, 0, 0, 0, 9, 1), nil},
		"LZ4 from before the start":        {32004, sizes(9, 9, 0, 0, 0, 4, 0x10, 'a', 2, 0), nil},
		"LZ4 from no distance":             {32004, sizes(9, 9, 0, 0, 0, 4, 0x10, 'a', 0, 0), nil},
		"LZ4 with half a distance":         {32004, sizes(9, 9, 0, 0, 0, 3, 0x10, 'a', 1), nil},
		"LZ4 without the rest of a length": {32004, sizes(300, 300, 0, 0, 0, 2, 0xf0, 255), nil},
		"Blosc without a header":           {32001, []byte{2, 1, 1, 1}, nil},
		"a later Blosc":                    {32001, append([]byte{5}, blosc(4, 4, 2, 1, 1, 2, 3, 4)[1:]...), nil},
		"Blosc with a wrong length":        {32001, blosc(4, 4, 2, 1, 1, 2, 3), nil},
		"Blosc without its blocks":         {32001, blosc(8, 4, 0, 1, 24, 0, 0, 0), nil},
		"a block of Blosc from outside":    {32001, blosc(4, 4, 0, 1, 99, 0, 0, 0), nil},
		"Blosc packed in no known way":     {32001, blosc(4, 4, 7<<5, 1, 20, 0, 0, 0, 1, 0, 0, 0, 1), nil},
		"Blosc with a block too large":     {32001, blosc(4, 5, 0, 1, 20, 0, 0, 0, 1, 0, 0, 0, 1), nil},
		"two blocks of Blosc in one place": {32001, blosc(8, 4, 1<<5, 1, 24, 0, 0, 0, 24, 0, 0, 0, 5, 0, 0, 0, 0x40, 'a', 'b', 'c', 'd'), nil},
		"Snappy with a wrong length":       {32001, blosc(4, 4, 2<<5, 1, 20, 0, 0, 0, 3, 0, 0, 0, 1, 0, 'a'), nil},
		"bits without a size":              {32008, []byte{1}, nil},
		"bits packed in no known way":      {32008, make([]byte, 99), []uint32{0, 0, 2, 0, 9}},
		"bits in odd blocks":               {32008, make([]byte, 99), []uint32{0, 0, 1, 9, 0}},
		"packed bits that are missing":     {32008, sizes(64, 64), []uint32{0, 0, 1, 64, 2}},
		"SZIP without a size":              {4, []byte{1}, []uint32{32, 8, 8, 64}},
		"SZIP with an odd block":           {4, make([]byte, 99), []uint32{32, 7, 8, 64}},
		"SZIP of 12 bits":                  {4, make([]byte, 99), []uint32{32, 8, 12, 64}},
		"SZIP that ends too early":         {4, []byte{64, 0, 0, 0, 0xff, 1}, []uint32{32, 8, 8, 64}},
		"SZIP with too many zeros":         {4, []byte{16, 0, 0, 0, 0, 0, 0, 0, 1}, []uint32{0, 8, 8, 16}},
		"half a number of SZIP":            {4, []byte{3, 0, 0, 0, 1, 1, 1}, []uint32{0, 8, 16, 16}},
		"differences without a header":     {6, make([]byte, 20), []uint32{2, 0, 4, 0, 2}},
		"differences of 3 bytes":           {6, make([]byte, 99), []uint32{2, 0, 4, 0, 3}},
		"differences that are missing":     {6, append([]byte{9}, make([]byte, 20)...), []uint32{2, 0, 4, 0, 2}},
		"differences of too many bits":     {6, append([]byte{17}, make([]byte, 98)...), []uint32{2, 0, 4, 0, 2}},
		"decimals of another kind":         {6, make([]byte, 99), []uint32{1, 0, 4, 1, 4}},
		"more numbers than can be":         {6, make([]byte, 99), []uint32{2, 0, 1 << 30, 0, 8}},
	} {
		if data, err := (Filter{test.id, test.settings}).Undo(test.data, most); !errors.Is(err, ErrBroken) {
			t.Errorf("%s gives %d bytes and %v", name, len(data), err)
		}
	}
	is(t, "an empty piece of Blosc", undone(32001, blosc(0, 0, 0, 1)), "")
	is(t, "one block of Blosc", undone(32001, blosc(4, 4, 1<<5, 1, 20, 0, 0, 0, 5, 0, 0, 0, 0x40, 'a', 'b', 'c', 'd')), "abcd")
}

func TestOnlyKnownFiltersAreUndone(t *testing.T) {
	is(t, "gzip", Filter{ID: 1}.IsKnown(), true)
	is(t, "ZFP", Filter{ID: 32013}.IsKnown(), false)
}

// packed are pieces that can be unpacked, one or more for each filter.
func packed() map[string]struct {
	Filter
	data []byte
} {
	var zipped bytes.Buffer
	writer := zlib.NewWriter(&zipped)
	must(writer.Write(bytes.Repeat([]byte("abcd"), 20)))
	if err := writer.Close(); err != nil {
		panic(err)
	}
	lz4 := []byte{0x4f, 'a', 'b', 'c', 'd', 4, 0, 52, 0x50, '.', '.', '.', '.', '.'}
	return map[string]struct {
		Filter
		data []byte
	}{
		"gzip":       {Filter{1, []uint32{6}}, zipped.Bytes()},
		"shuffle":    {Filter{2, []uint32{4}}, []byte("abcdefghijklmnop")},
		"LZF":        {Filter{ID: 32000}, []byte{3, 'a', 'b', 'c', 'd', 0xe0, 55, 3}},
		"LZ4":        {Filter{ID: 32004}, append([]byte{0, 0, 0, 0, 0, 0, 0, 80, 0, 0, 0, 80, 0, 0, 0, byte(len(lz4))}, lz4...)},
		"Blosc":      {Filter{ID: 32001}, blosc(80, 80, 1<<5|1, 2, append([]byte{20, 0, 0, 0, byte(len(lz4)), 0, 0, 0}, lz4...)...)},
		"bits":       {Filter{32008, []uint32{0, 0, 2, 40, 2}}, append([]byte{0, 0, 0, 0, 0, 0, 0, 80, 0, 0, 0, 80, 0, 0, 0, byte(len(lz4))}, lz4...)},
		"SZIP":       {Filter{4, []uint32{32, 8, 8, 32}}, []byte{40, 0, 0, 0, 0x01, 0x41, 0x23, 0x44, 0x55, 0x11, 0x99, 0x87, 0x22, 0x12, 0x43, 0x98, 0x76, 0x54, 0x32, 0x10}},
		"difference": {Filter{6, []uint32{2, 0, 10, 0, 2}}, append(append([]byte{3, 0, 0, 0, 8, 5}, make([]byte, 15)...), 0xa5, 0x3c, 0x99, 0x10)},
	}
}

func TestPiecesThatCanBeUnpacked(t *testing.T) {
	for range 3 { // What unpacked the first ones is used again.
		for name, piece := range packed() {
			if data, err := piece.Undo(slices.Clone(piece.data), most); err != nil || len(data) == 0 {
				t.Errorf("%s gives %d bytes and %v", name, len(data), err)
			}
		}
	}
}

func TestBrokenPiecesNeitherCrashNorGrow(t *testing.T) {
	random := rand.New(rand.NewPCG(3, 4))
	for name, piece := range packed() {
		for range 20_000 {
			data := slices.Clone(piece.data)
			for range 1 + random.IntN(3) {
				data[random.IntN(len(data))] = byte(random.Uint32())
			}
			settings := slices.Clone(piece.Settings)
			if len(settings) > 0 && random.IntN(4) == 0 {
				settings[random.IntN(len(settings))] = random.Uint32() >> random.IntN(32)
			}
			unpacked, err := Filter{piece.ID, settings}.Undo(data[:random.IntN(len(data)+1)], most)
			if err != nil && !errors.Is(err, ErrBroken) || len(unpacked) > most {
				t.Fatalf("%s gives %d bytes and %v", name, len(unpacked), err)
			}
		}
	}
}

func FuzzUndo(f *testing.F) {
	for _, piece := range packed() {
		var settings []byte
		for _, setting := range piece.Settings {
			settings = binary.LittleEndian.AppendUint32(settings, setting)
		}
		f.Add(uint16(piece.ID), settings, piece.data)
	}
	f.Fuzz(func(t *testing.T, id uint16, bytes, data []byte) {
		var settings []uint32
		for ; len(bytes) >= 4; bytes = bytes[4:] {
			settings = append(settings, binary.LittleEndian.Uint32(bytes))
		}
		filter := Filter{uint64(id), settings}
		if !filter.IsKnown() {
			return
		}
		const most = 1 << 16
		if unpacked, err := filter.Undo(data, most); err != nil && err != ErrBroken && err != ErrChecksum || len(unpacked) > max(most, len(data)) {
			t.Fatalf("%d bytes and %v", len(unpacked), err)
		}
	})
}
