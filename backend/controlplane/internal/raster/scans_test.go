package raster

import (
	"bytes"
	"errors"
	"slices"
	"strings"
	"testing"
)

// partsOf cuts a JPEG file into its segments. The samples of a scan stay with it.
func partsOf(content string) (parts []string) {
	for len(content) > 0 {
		size := 2
		if marker := content[1]; marker != jpegStart && marker != jpegEnd {
			size += int(content[2])<<8 | int(content[3])
			for marker == jpegScan && (content[size] != 0xff || content[size+1] == 0 || content[size+1]&^7 == jpegRestart) {
				size++
			}
		}
		parts, content = append(parts, content[:size]), content[size:]
	}
	return parts
}

func TestAJPEGWithoutATableOrAScanIsDamaged(t *testing.T) {
	files := testdata(t, "*.jpg")
	for _, name := range []string{"grey.jpg", "colour-420.jpg", "rgb.jpg", "progressive.jpg"} {
		parts := partsOf(files[name])
		for i, part := range parts {
			if part[1] != jpegTable && part[1] != jpegScan {
				continue
			}
			rest := slices.Concat(parts[:i], parts[i+1:])
			if _, _, err := decode(strings.Join(rest, "")); !errors.Is(err, ErrDamaged) {
				t.Errorf("%s without segment %d, which has the marker %#x: got the error %v", name, i, part[1], err)
			}
		}
	}
}

func TestRestartsInSeparateScansAreNotCalledDamage(t *testing.T) {
	const name = "restarts-progressive.jpg"
	if _, _, err := decode(testdata(t, name)[name]); !errors.Is(err, ErrUnsupported) {
		t.Errorf("got the error %v", err)
	}
}

// The following tests put files together from three kinds of segments and samples. The pictures
// have 32 x 16 pixels, and all their samples are 128. There is only one code. It has one bit,
// which is 0, and says that nothing changes.

// tableOf has 64 equal steps of one or two bytes.
func tableOf(number byte, step string) string {
	return string([]byte{byte(len(step)-1)<<4 | number}) + strings.Repeat(step, 64)
}

// headerOf numbers the channels from 1 on. The first one has table 0, and the others have table 1.
func headerOf(marker byte, factors string) string {
	content := "\x08\x00\x10\x00\x20" + string([]byte{byte(len(factors))})
	for i, factor := range []byte(factors) {
		content += string([]byte{byte(i + 1), factor, byte(min(i, 1))})
	}
	return segment(marker, content)
}

// scanOf has some channels, the coefficients and bits that rest says, and the samples.
func scanOf(channels, rest, samples string) string {
	content := string([]byte{byte(len(channels))})
	for _, channel := range []byte(channels) {
		content += string([]byte{channel, 0})
	}
	return segment(jpegScan, content+rest) + samples
}

func TestTheDecoderGetsOnlyFilesThatItReadsRight(t *testing.T) {
	const all, half, wide = "\x01\x02\x03", "\x22\x11\x11", "\x41\x21\x21"
	const whole, everyBlock, noRestarts = "\x00\x3f\x00", "\xff\xdd\x00\x04\x00\x01", "\xff\xdd\x00\x04\x00\x00"
	const eightBlocks = "\x00\xff\xd0\x00\xff\xd1\x00\xff\xd2\x00\xff\xd3\x00\xff\xd4\x00\xff\xd5\x00\xff\xd6\x00" // with marks between them
	table0, table1 := segment(jpegTable, tableOf(0, "\x01")), segment(jpegTable, tableOf(1, "\x01"))
	otherTable1 := segment(jpegTable, tableOf(1, "\x02"))
	codes := segment(0xc4, "\x00\x01"+zeros(16)) + segment(0xc4, "\x10\x01"+zeros(16))
	tables := codes + table0 + table1

	// Every channel in a scan of its own. There are eight blocks of the first one, and two of each
	// of the others. A block takes two bits, for the first coefficient and for all the others.
	separate := tables + headerOf(jpegHeader, half)
	first, second, third := scanOf("\x01", whole, zeros(2)), scanOf("\x02", whole, zeros(1)), scanOf("\x03", whole, zeros(1))

	// The first coefficient of all channels at once, then the others, which need one bit for a block.
	progressive := tables + headerOf(jpegProgressive, half)
	brightness := scanOf(all, "\x00\x00\x00", zeros(2))
	withoutLastBit, lastBit := scanOf(all, "\x00\x00\x01", zeros(2)), scanOf(all, "\x00\x00\x10", zeros(2))
	details := func(channel string, scans int) (content string) {
		for first := range scans {
			last := first + 1
			if last == scans {
				last = 63
			}
			content += scanOf(channel, string([]byte{byte(first + 1), byte(last), 0}), zeros(1))
		}
		return content
	}
	allDetails := details("\x01", 1) + details("\x02", 1) + details("\x03", 1)

	for name, test := range map[string]struct {
		segments string
		want     error
	}{
		"one scan":                          {separate + scanOf(all, whole, zeros(3)), nil},
		"one scan for each channel":         {separate + first + second + third, nil},
		"bytes that belong nowhere":         {separate + first + zeros(10000) + second + third, nil},
		"other data behind the end":         {separate + first + second + third + "\xff\xd9\x00\x02" + scanOf("\x01", whole, "\x00\xff\xd0\x00"), nil},
		"coefficients that nobody looks at": {separate + scanOf(all, "\x05\x09\x73", zeros(3)), nil},
		"no samples of a channel":           {separate + first + third, ErrDamaged},
		"a scan without content":            {separate + segment(jpegScan, "") + first + second + third, ErrDamaged},

		"two tables of two bytes in one segment": {codes + segment(jpegTable, tableOf(0, "\x00\x01")+tableOf(1, "\x00\x01")) + headerOf(jpegHeader, half) + first + second + third, nil},
		"a table that is missing":                {codes + table0 + headerOf(jpegHeader, half) + first + second + third, ErrDamaged},
		"a table that comes too late":            {codes + table0 + headerOf(jpegHeader, half) + first + second + table1 + third, ErrDamaged},
		"a table that is cut off":                {separate + segment(jpegTable, "\x00\x01") + first + second + third, ErrDamaged},
		"a table that changes after its use":     {separate + first + second + third + otherTable1, nil},

		"restarts in one scan":                 {separate + everyBlock + scanOf(all, whole, "\x00\x00\xff\xd0\x00\x00"), nil},
		"restarts where a block is a unit":     {separate + first + everyBlock + scanOf("\x02", whole, "\x00\xff\xd0\x00") + scanOf("\x03", whole, "\x00\xff\xd0\x00"), nil},
		"restarts where four blocks are one":   {separate + everyBlock + scanOf("\x01", whole, "\x00\xff\xd0\x00") + second + third, ErrUnsupported},
		"restarts where two blocks are one":    {tables + headerOf(jpegHeader, "\x21\x11\x11") + everyBlock + scanOf("\x01", whole, "\x00\xff\xd0\x00") + second + third, ErrUnsupported},
		"restarts in grey, where it is one":    {tables + headerOf(jpegProgressive, "\x22") + everyBlock + scanOf("\x01", "\x00\x00\x00", eightBlocks) + scanOf("\x01", "\x01\x3f\x00", eightBlocks), nil},
		"restarts in a scan of all channels":   {progressive + everyBlock + scanOf(all, "\x00\x00\x00", "\x00\xff\xd0\x00") + noRestarts + allDetails, nil},
		"two blocks where another has four":    {tables + headerOf(jpegHeader, wide) + first + scanOf("\x02", whole, zeros(1)) + scanOf("\x03", whole, zeros(1)), ErrUnsupported},
		"the same in a scan with all channels": {tables + headerOf(jpegHeader, wide) + scanOf(all, whole, zeros(4)), nil},

		"progressive":                       {progressive + brightness + allDetails, nil},
		"progressive, bit by bit":           {progressive + withoutLastBit + lastBit + allDetails, nil},
		"the last bit is missing":           {progressive + withoutLastBit + allDetails, ErrDamaged},
		"a bit in between is missing":       {progressive + scanOf(all, "\x00\x00\x02", zeros(2)) + lastBit + allDetails, ErrDamaged},
		"a bit that nobody waits for":       {progressive + brightness + lastBit + allDetails, ErrDamaged},
		"no details":                        {progressive + brightness, ErrDamaged},
		"no details of a channel":           {progressive + brightness + details("\x01", 1) + details("\x02", 1), ErrDamaged},
		"one coefficient is missing":        {progressive + brightness + details("\x01", 1) + details("\x02", 1) + scanOf("\x03", "\x01\x3e\x00", zeros(1)), ErrDamaged},
		"details that come twice":           {progressive + brightness + allDetails + details("\x02", 1), ErrDamaged},
		"details that come first":           {progressive + details("\x02", 1) + brightness + details("\x01", 1) + details("\x03", 1), ErrDamaged},
		"only details":                      {progressive + allDetails, ErrDamaged},
		"a coefficient that does not exist": {progressive + brightness + scanOf("\x02", "\x01\xff\x00", zeros(1)), ErrDamaged},

		"a table that comes between two bits":   {codes + table0 + headerOf(jpegProgressive, half) + withoutLastBit + table1 + lastBit + allDetails, ErrDamaged},
		"a table that changes too early":        {progressive + brightness + otherTable1 + allDetails, ErrUnsupported},
		"a table that changes between two bits": {progressive + withoutLastBit + otherTable1 + lastBit + allDetails, ErrUnsupported},
		"a table that is repeated":              {progressive + brightness + table1 + allDetails, nil},

		"as many scans as are allowed":         {progressive + brightness + details("\x01", 63) + details("\x02", 1) + details("\x03", mostScans-65), nil},
		"one more":                             {progressive + brightness + details("\x01", 63) + details("\x02", 1) + details("\x03", mostScans-64), ErrUnsupported},
		"one more, but behind a second header": {progressive + brightness + headerOf(jpegProgressive, half) + details("\x01", 63) + details("\x02", 1) + details("\x03", mostScans-64), ErrUnsupported},
		"a second header":                      {progressive + brightness + headerOf(jpegProgressive, half) + allDetails, ErrDamaged},
	} {
		picture, planes, err := decode("\xff\xd8" + test.segments + "\xff\xd9")
		if !errors.Is(err, test.want) {
			t.Errorf("%s: got the error %v, want %v", name, err, test.want)
		}
		if err == nil && !bytes.Equal(planes, bytes.Repeat([]byte{128}, int(picture.Bytes()))) {
			t.Errorf("%s: got wrong samples", name)
		}
	}
}

func TestOnlyOneHeaderIsLookedAt(t *testing.T) {
	const size = "\x08\x00\x10\x00\x20"
	for _, tooShort := range []string{"", size, size + "\x01\x01\x11"} {
		if err := CheckScans(strings.NewReader("\xff\xd8" + segment(jpegHeader, tooShort))); err != nil {
			t.Errorf("a header of %d bytes: got the error %v", len(tooShort), err)
		}
	}
	many := strings.Repeat(headerOf(jpegHeader, strings.Repeat("\x11", 255)), 1000)
	if taken := allocated(func() { _ = CheckScans(strings.NewReader("\xff\xd8" + many)) }); taken > 1<<20 {
		t.Errorf("many headers took %d bytes", taken)
	}
}

func TestBlocksAreCountedInBothDirections(t *testing.T) {
	// Go 1.27 is the first version that reads the second file at all.
	for _, factors := range []string{"\x41\x21\x21", "\x14\x12\x12"} {
		file := segment(jpegTable, tableOf(1, "\x01")) + headerOf(jpegHeader, factors) + scanOf("\x02", "\x00\x3f\x00", "")
		if err := CheckScans(strings.NewReader(file)); !errors.Is(err, ErrUnsupported) {
			t.Errorf("factors %x: got the error %v", factors, err)
		}
	}
}
