package tiff

import (
	"bytes"
	"errors"
	"math/rand/v2"
	"slices"
	"testing"
)

// lzwStrip is a strip of LZW that grows code by code.
type lzwStrip struct {
	bytes       []byte
	free        int // bits of the last byte
	next, width int // as in unpackLZW
}

// lzwOf writes codes behind a clear mark.
func lzwOf(codes ...int) *lzwStrip {
	strip := &lzwStrip{width: lzwFewestBits}
	strip.add(lzwClear)
	strip.add(codes...)
	return strip
}

// add writes codes with as many bits as they should have.
func (strip *lzwStrip) add(codes ...int) {
	for _, code := range codes {
		strip.put(code, strip.width)
		if code == lzwClear {
			strip.next, strip.width = lzwEnd, lzwFewestBits
		} else if strip.next < 1<<lzwMostBits {
			strip.next++
			if strip.next+1 == 1<<strip.width && strip.width < lzwMostBits {
				strip.width++
			}
		}
	}
}

func (strip *lzwStrip) put(code, width int) {
	for bit := width - 1; bit >= 0; bit-- {
		if strip.free == 0 {
			strip.bytes, strip.free = append(strip.bytes, 0), 8
		}
		strip.free--
		strip.bytes[len(strip.bytes)-1] |= byte(code>>bit&1) << strip.free
	}
}

// packLZW packs like libtiff: always the longest string that is in the table, and a clear mark
// before the table is full.
func packLZW(raw []byte) []byte {
	strip, table, start := lzwOf(), map[string]int{}, 0
	code := func(text []byte) int {
		if len(text) == 1 {
			return int(text[0])
		}
		return table[string(text)]
	}
	for end := 1; end < len(raw); end++ {
		longer := string(raw[start : end+1])
		if _, isThere := table[longer]; isThere {
			continue
		}
		strip.add(code(raw[start:end]))
		table[longer] = lzwEnd + 1 + len(table)
		start = end
		if table[longer] == 4093 {
			strip.add(lzwClear)
			clear(table)
		}
	}
	strip.add(code(raw[start:]), lzwEnd)
	return strip.bytes
}

func TestLZWIsUndone(t *testing.T) {
	random := rand.New(rand.NewPCG(1, 2))
	noise := func(count, numbers int) []byte {
		raw := make([]byte, count)
		for i := range raw {
			raw[i] = byte(random.IntN(numbers))
		}
		return raw
	}
	for name, raw := range map[string][]byte{
		"a sample":           {7},
		"all the same":       bytes.Repeat([]byte{7}, 100_000), // Each string is used as soon as it is there.
		"two in turn":        bytes.Repeat([]byte{7, 8}, 10_000),
		"noise":              noise(30_000, 256),
		"noise of few kinds": noise(100_000, 3),
	} {
		got, err := unpackLZW(packLZW(raw), int64(len(raw)), int64(len(raw)))
		if err != nil || !bytes.Equal(got, raw) {
			t.Errorf("%s: %v, or other samples", name, err)
		}
	}
	// The mark at the beginning may be missing, because the table is empty anyway.
	got, err := unpackLZW(bits(9, 7, 258, 8, 257), 4, 4)
	is(t, "the error without the first mark", err, nil)
	is(t, "the samples without the first mark", got, []byte{7, 7, 7, 8})
}

func TestTheRestOfAStripOfLZWCountsOnlyIfItIsMoreThanAnEndMark(t *testing.T) {
	const twoBytes = lzwEnd + 1 // the first string
	ends := map[string]struct {
		put  func(strip *lzwStrip, before int)
		want error
	}{
		"an end mark":                    {func(strip *lzwStrip, _ int) { strip.add(lzwEnd) }, nil},
		"an end mark of old libtiff":     {func(strip *lzwStrip, before int) { strip.put(lzwEnd, before) }, nil},
		"nothing":                        {func(*lzwStrip, int) {}, nil},
		"a string":                       {func(strip *lzwStrip, _ int) { strip.add(twoBytes) }, nil},
		"a string and eight bits":        {func(strip *lzwStrip, _ int) { strip.add(twoBytes); strip.put(0, 8) }, errSize},
		"a string and an end mark":       {func(strip *lzwStrip, _ int) { strip.add(twoBytes, lzwEnd) }, errSize},
		"a string and a short end mark":  {func(strip *lzwStrip, _ int) { strip.add(twoBytes); strip.put(lzwEnd, 9) }, errSize},
		"a clear mark and an end mark":   {func(strip *lzwStrip, _ int) { strip.add(lzwClear, lzwEnd) }, nil},
		"an end mark and something else": {func(strip *lzwStrip, _ int) { strip.add(lzwEnd, twoBytes, twoBytes) }, nil},
	}
	// Each sample is a code of its own. So many of them have all the lengths that codes can have.
	random := rand.New(rand.NewPCG(1, 2))
	var raw []byte
	strip := lzwOf()
	for size := int64(1); size <= 2000; size++ {
		before := strip.width
		raw = append(raw, byte(random.Uint32()))
		strip.add(int(raw[size-1]))
		for name, end := range ends {
			ended := *strip
			ended.bytes = slices.Clone(strip.bytes)
			end.put(&ended, before)
			for _, part := range []int64{size, 1 + size/2} { // The second is a last strip that is filled up.
				got, err := unpackLZW(ended.bytes, part, size)
				if err != end.want || err == nil && !bytes.Equal(got, raw[:part]) {
					t.Fatalf("%s after %d of %d samples: %v, or other samples", name, part, size, err)
				}
			}
		}
	}
}

func TestAPageOfOldLibtiffIsRead(t *testing.T) {
	// With so many samples in a strip the last one makes the codes longer. The end mark does not
	// follow that.
	for _, width := range []int{254, 766, 1790} {
		page := packed(width, 3, lzwCompressed, nil, map[uint16]any{tagRowsPerStrip: uint32(1)})
		var want []byte
		for row := range 3 {
			strip := lzwOf()
			for x := range width {
				want = append(want, byte(x*x+row))
				strip.add(int(want[len(want)-1]))
			}
			strip.put(lzwEnd, strip.width-1)
			page.blocks = append(page.blocks[:row], strip.bytes)
		}
		is(t, "the samples", all(t, only(t, plain.file(page)), 0), want)
	}
}

func TestATableOfLZWMayStayFull(t *testing.T) {
	// Few programs write no clear mark, and they use the last string that there is room for. Nothing
	// may run over then, so there are more codes than a number of 16 bits can count.
	const lastString = 1<<lzwMostBits - 1
	strip := lzwOf()
	var raw []byte
	for i := range 70_000 {
		raw = append(raw, byte(i*i>>3))
		strip.add(int(raw[len(raw)-1]))
		if strip.next == 1<<lzwMostBits && i%100 == 0 {
			first := lastString - lzwEnd - 1 // The first string begins with the first sample, and so on.
			raw = append(raw, raw[first], raw[first+1])
			strip.add(lastString)
		}
	}
	strip.add(lzwEnd)
	got, err := unpackLZW(strip.bytes, int64(len(raw)), int64(len(raw)))
	if err != nil || !bytes.Equal(got, raw) {
		t.Errorf("%v, or other samples", err)
	}
}

func TestBrokenLZWIsDamaged(t *testing.T) {
	for name, strip := range map[string][]byte{
		"nothing":                         nil,
		"only an end mark":                lzwOf(lzwEnd).bytes,
		"a string before there is one":    lzwOf(258, 7, 7, 7, 7).bytes,
		"a string that comes later":       lzwOf(7, 259, 7, 7, 7).bytes,
		"a string of before a clear mark": lzwOf(7, 7, 7, lzwClear, 7, 259, 7, 7).bytes,
	} {
		if _, err := unpackLZW(strip, 5, 5); !errors.Is(err, ErrDamaged) || err == errSize {
			t.Errorf("%s: %v", name, err)
		}
	}

	// Of a strip that ends early, only the end mark may be missing.
	strip := lzwOf()
	var raw []byte
	for i := range 2000 {
		raw = append(raw, byte(i*i))
		strip.add(int(raw[i]))
	}
	needed := len(strip.bytes)
	strip.add(lzwEnd)
	for length := range strip.bytes {
		got, err := unpackLZW(strip.bytes[:length], 2000, 2000)
		if length >= needed {
			is(t, "the error without an end mark", err, nil)
			is(t, "the samples without an end mark", got, raw)
		} else if !errors.Is(err, ErrDamaged) || err == errSize {
			t.Fatalf("%d of %d bytes: %v", length, needed, err)
		}
	}

	random := rand.New(rand.NewPCG(1, 2))
	for range 20_000 {
		strip := make([]byte, 2+random.IntN(300))
		for i := range strip {
			strip[i] = byte(random.Uint32())
		}
		strip[0], strip[1] = 0x80, strip[1]&0x7f // a clear mark
		size := 1 + random.Int64N(500)
		got, err := unpackLZW(strip, size, size+random.Int64N(500))
		if err == nil && int64(len(got)) != size || err != nil && !errors.Is(err, ErrDamaged) {
			t.Fatalf("%d samples of noise: %v, and %d bytes", size, err, len(got))
		}
	}
}

func TestLZWNeedsNoMoreMemoryThanThePageSays(t *testing.T) {
	// Each string is a byte longer than the one before, and the last one follows again and again.
	strip := lzwOf(0)
	for code := lzwEnd + 1; code < 1<<lzwMostBits; code++ {
		strip.add(code)
	}
	for range 100_000 {
		strip.add(1<<lzwMostBits - 1)
	}
	for _, size := range []int64{1, 10_000, 10_000_000} {
		var err error
		used := allocated(func() { _, err = unpackLZW(strip.bytes, size, size) })
		is(t, "the error", err, errSize)
		if used > size+size/4+1000 {
			t.Errorf("%d bytes were allocated for %d", used, size)
		}
	}
}
