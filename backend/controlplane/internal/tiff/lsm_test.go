package tiff

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// Where the header of an LSM file has what.
const (
	lsmX, lsmY, lsmZ, lsmC, lsmT, lsmP, lsmM = 8, 12, 16, 20, 24, 264, 268

	lsmStepX, lsmStepY, lsmStepZ = 40, 48, 56

	lsmScan, lsmColors, lsmPeriod, lsmStamps = 88, 108, 112, 132
)

// lsm is the header of an LSM file: numbers of the size that they have there, by their places.
type lsm map[int]any

func (header lsm) of(bytes int) []byte {
	raw := make([]byte, bytes)
	little.PutUint32(raw, lsmMarks[1])
	little.PutUint32(raw[4:], uint32(bytes))
	for at, number := range header {
		if whole, ok := number.(int); ok {
			number = int32(whole)
		}
		if _, err := binary.Encode(raw[at:], little, number); err != nil {
			panic(err)
		}
	}
	return raw
}

// file puts the header into the first of some pages, and a preview behind each.
func (header lsm) file(pages ...sheet) []byte {
	var all []sheet
	for _, page := range pages {
		all = append(all, page, flat(2, 2, 255).reduced())
	}
	all[0] = all[0].with(map[uint16]any{tagLSM: header.of(lsmLongest)})
	return plain.file(all...)
}

// ofPixels makes pages of a single pixel, with the samples 0, 1, 2 and so on.
func ofPixels(count int) []sheet {
	pages := make([]sheet, count)
	for i := range pages {
		pages[i] = grey(1, byte(i))
	}
	return pages
}

// behind puts something behind the end of an LSM file, and says in its header where it is.
func behind(t testing.TB, file []byte, at int, content []byte) []byte {
	t.Helper()
	header := int(little.Uint32(entryOf(t, file, 0, tagLSM)[8:]))
	little.PutUint32(file[header+at:], uint32(len(file)))
	return append(file, content...)
}

func TestWhatTheRowsOfAnLSMFileAreDependsOnTheScan(t *testing.T) {
	const um = "micrometer"
	steps := lsm{lsmStepX: 0.25e-6, lsmStepY: 0.5e-6, lsmStepZ: 2e-6}
	for scan, test := range []struct {
		x, y, z, t int
		size       [5]int64
		apart      [3]float64
	}{
		{1, 2, 3, 1, [5]int64{1, 1, 3, 2, 1}, [3]float64{0.25, 0.5, 2}},
		{1, 1, 2, 1, [5]int64{1, 1, 1, 2, 1}, [3]float64{0.25, 2, 0}},
		{1, 1, 1, 2, [5]int64{1, 1, 1, 2, 1}, [3]float64{0.25, 0, 2}},
		{1, 2, 1, 3, [5]int64{3, 1, 1, 2, 1}, [3]float64{0.25, 0.5, 2}},
		{1, 1, 2, 3, [5]int64{3, 1, 1, 2, 1}, [3]float64{0.25, 2, 0}},
		{1, 1, 1, 2, [5]int64{1, 1, 1, 2, 1}, [3]float64{0.25, 0, 2}},
		{1, 2, 3, 2, [5]int64{2, 1, 3, 2, 1}, [3]float64{0.25, 0.5, 2}},
		{1, 2, 3, 2, [5]int64{2, 1, 3, 2, 1}, [3]float64{0.25, 0.5, 2}},
		{1, 1, 2, 1, [5]int64{1, 1, 1, 2, 1}, [3]float64{0.25, 2, 0}},
		{1, 1, 2, 3, [5]int64{3, 1, 1, 2, 1}, [3]float64{0.25, 2, 0}},
		{1, 1, 1, 2, [5]int64{1, 1, 1, 2, 1}, [3]float64{0.25, 0, 2}},
	} {
		header := lsm{lsmX: test.x, lsmY: test.y, lsmZ: test.z, lsmC: 1, lsmT: test.t, lsmScan: uint16(scan)}
		for at, step := range steps {
			header[at] = step
		}
		pages := make([]sheet, test.size[0]*test.size[2])
		want := make([]byte, len(pages))
		for i := range pages {
			pages[i], want[i] = grey(1, byte(i), 99), byte(i)
		}
		picture := only(t, header.file(pages...))
		what := fmt.Sprintf("scan %d: ", scan)
		is(t, what+"the size", picture.Size, test.size)
		is(t, what+"the planes", firsts(t, picture), want)
		is(t, what+"the distances", picture.Spacing.Step, test.apart)
		is(t, what+"the unit", picture.Spacing.Unit[0], um)
		is(t, what+"the notes", len(picture.Notes), 0)
	}
}

func TestPositionsAndTilesOfAnLSMFileArePictures(t *testing.T) {
	header := lsm{lsmX: 1, lsmY: 1, lsmZ: 2, lsmC: 1, lsmT: 1, lsmP: 2, lsmM: 3, lsmScan: uint16(0)}
	pictures := opened(t, header.file(ofPixels(12)...)).Pictures
	var names []string
	var planes [][]byte
	for _, picture := range pictures {
		names, planes = append(names, picture.Name), append(planes, firsts(t, picture))
	}
	is(t, "the names", names, []string{
		"Position 1, Tile 1", "Position 2, Tile 1", "Position 1, Tile 2", "Position 2, Tile 2", "Position 1, Tile 3", "Position 2, Tile 3",
	})
	is(t, "the planes", planes, [][]byte{{0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}, {10, 11}})

	delete(header, lsmM)
	pictures = opened(t, header.file(ofPixels(4)...)).Pictures
	is(t, "the names without tiles", [2]string{pictures[0].Name, pictures[1].Name}, [2]string{"Position 1", "Position 2"})
	delete(header, lsmP)
	is(t, "the name of a single picture", only(t, header.file(ofPixels(2)...)).Name, "")
}

func TestTimePointsOfAnLSMFile(t *testing.T) {
	stamps := func(times ...float64) []byte {
		raw, _ := binary.Append(nil, little, []int32{int32(8 + 8*len(times)), int32(len(times))})
		raw, _ = binary.Append(raw, little, times)
		return raw
	}
	for name, test := range map[string]struct {
		asked  float64
		stamps []byte
		want   *Interval
	}{
		"as they were":              {1, stamps(3, 5.5, 8), &Interval{2.5, "second"}},
		"as somebody asked for":     {1, nil, &Interval{1, "second"}},
		"of a recording that ended": {1, stamps(3, 5.5), &Interval{1, "second"}},
		"as fast as it could":       {0, nil, nil},
		"all at the same time":      {1, stamps(3, 3, 3), nil},
		"in the wrong order":        {1, stamps(8, 5, 3), nil},
	} {
		header := lsm{lsmX: 1, lsmY: 1, lsmC: 1, lsmT: 3, lsmScan: uint16(3), lsmPeriod: test.asked}
		file := header.file(ofPixels(3)...)
		if test.stamps != nil {
			// There is something behind them in every file.
			file = append(behind(t, file, lsmStamps, test.stamps), make([]byte, 64)...)
		}
		picture := only(t, file)
		is(t, name+": the interval", picture.Interval, test.want)
		is(t, name+": the notes", len(picture.Notes), 0)
	}
}

// lsmShown describes channels: their colours and their names.
func lsmShown(colors [][3]byte, names ...string) []byte {
	raw := make([]byte, 24)
	for _, color := range colors {
		raw = append(raw, color[0], color[1], color[2], 0)
	}
	little.PutUint32(raw[12:], 24)
	little.PutUint32(raw[16:], uint32(len(raw)))
	for _, name := range names {
		raw = append(append(little.AppendUint32(raw, uint32(len(name)+1)), name...), 0)
	}
	little.PutUint32(raw, uint32(len(raw)))
	little.PutUint32(raw[4:], uint32(len(colors)))
	little.PutUint32(raw[8:], uint32(len(names)))
	return raw
}

func TestChannelsOfAnLSMFile(t *testing.T) {
	header := lsm{lsmX: 1, lsmY: 1, lsmZ: 1, lsmC: 3}
	page := grey(1, 0).with(map[uint16]any{tagSamples: uint16(3), tagPlanar: uint16(2), tagBits: []uint16{8, 8, 8}, tagPhotometric: uint16(2)})
	page.blocks = [][]byte{{7}, {8}, {9}}
	colors := [][3]byte{{255, 0, 0}, {0, 255, 128}, {}}
	for name, test := range map[string]struct {
		shown []byte
		want  []Channel
		notes []string
	}{
		"with colours":            {lsmShown(colors, "Ch1-T1", "Ch2", ""), []Channel{{Name: "Ch1-T1", Color: "#ff0000"}, {Name: "Ch2", Color: "#00ff80"}, {}}, nil},
		"without them":            {nil, nil, nil},
		"with too few of them":    {lsmShown(colors[:2], "Ch1", "Ch2"), nil, []string{"metadata:ignored"}},
		"with a name without end": {lsmShown(colors, "Ch1", "Ch2", "Ch3")[:47], nil, []string{"metadata:ignored"}},
	} {
		file := header.file(page)
		if test.shown != nil {
			little.PutUint32(test.shown, uint32(len(test.shown)))
			file = behind(t, file, lsmColors, test.shown)
		}
		picture := only(t, file)
		is(t, name+": the channels", picture.Channels, test.want)
		is(t, name+": the notes", picture.Notes, test.notes)
		is(t, name+": whether it has colours", picture.IsColor, false)
		is(t, name+": the planes", firsts(t, picture), []byte{7, 8, 9})
	}
}

func TestPagesOfAnLSMFileAreNotWhatTheStandardAsksFor(t *testing.T) {
	open := func(header lsm, page sheet) *Picture { t.Helper(); return only(t, header.file(page)) }
	one := lsm{lsmX: 2, lsmY: 1, lsmC: 1}

	// Samples of 16 bits with a palette for 8 bits, which nobody could use.
	page := grey(2, 0, 0).with(map[uint16]any{tagBits: uint16(16), tagPhotometric: uint16(3), tagColorMap: make([]uint16, 768)})
	page.blocks = [][]byte{{1, 2, 3, 4}}
	picture := open(one, page)
	is(t, "the samples with a palette", all(t, picture, 0), []byte{1, 2, 3, 4})
	is(t, "the channels with a palette", len(picture.Channels), 0)

	page = grey(2, 0, 0).with(map[uint16]any{tagBits: uint16(32)})
	page.blocks = [][]byte{make([]byte, 8)}
	is(t, "samples of 32 bits", open(one, page).Number, samples.Float32)

	// The numbers of two channels stand in the page or somewhere else in the file.
	two := lsm{lsmX: 2, lsmY: 1, lsmC: 2}
	page = grey(2, 0, 0).with(map[uint16]any{tagSamples: uint16(2), tagPlanar: uint16(2), tagBits: []uint16{16, 16}})
	page.blocks = [][]byte{{1, 0, 2, 0}, {3, 0, 4, 0}}
	is(t, "two channels", all(t, open(two, page), 0), []byte{1, 0, 2, 0, 3, 0, 4, 0})
	file := two.file(page)
	little.PutUint32(entryOf(t, file, 0, tagBits)[8:], uint32(len(file)))
	is(t, "two channels with their bits elsewhere", all(t, only(t, append(file, 16, 0, 16, 0)), 0), []byte{1, 0, 2, 0, 3, 0, 4, 0})
	for name, elsewhere := range map[string][]byte{"other bits": {16, 0, 8, 0}, "nothing": nil} {
		if err := refused(append(bytes.Clone(file), elsewhere...)); !errors.Is(err, ErrUnsupported) && !errors.Is(err, ErrDamaged) {
			t.Fatalf("with %s there the error is %v", name, err)
		}
	}

	// A packed strip is said to be as long as what is in it, which may be more or less than it is.
	var rows [][]byte
	for _, row := range [][]byte{bytes.Repeat([]byte{7}, 300), {3, 141, 59, 26, 5, 35, 89, 79, 32, 38}} {
		rows = append(rows, append(row, make([]byte, 300-len(row))...))
	}
	page = grey(300, make([]byte, 600)...).with(map[uint16]any{
		tagCompression: uint16(lzwCompressed), tagRowsPerStrip: uint32(1), tagStripBytes: []uint32{300, 300},
	})
	page.blocks = [][]byte{packLZW(rows[0]), packLZW(rows[1])}
	is(t, "packed strips", all(t, open(lsm{lsmX: 300, lsmY: 2, lsmC: 1}, page), 0), bytes.Join(rows, nil))
}

func TestTheFileOfAnLSMMicroscope(t *testing.T) {
	const um = "micrometer"
	picture := only(t, testFile(t, "lsm")) // whose samples TestFilesOfTifffileHaveTheSamplesThatWereWritten looks at
	is(t, "the distances", *picture.Spacing, Spacing{[3]float64{0.25, 0.5, 2}, [3]string{um, um, um}})
	is(t, "the interval", *picture.Interval, Interval{2.5, "second"})
	is(t, "the channels", picture.Channels, []Channel{{Name: "Ch1-T1", Color: "#ff0000"}, {Name: "Ch2", Color: "#00ff00"}})
	is(t, "the notes", len(picture.Notes), 0)
}

func TestAHeaderOfAnLSMFileThatCannotBeTrueIsIgnored(t *testing.T) {
	for name, header := range map[string]lsm{
		"more planes than pages": {lsmX: 1, lsmY: 1, lsmZ: 5, lsmC: 1},
		"planes without an end":  {lsmX: 1, lsmY: 1, lsmZ: 1 << 30, lsmC: 1, lsmT: 1 << 30, lsmP: 1 << 30, lsmM: 1 << 30},
		"a wider page":           {lsmX: 2, lsmY: 1, lsmZ: 4, lsmC: 1},
		"a higher page":          {lsmX: 1, lsmY: 2, lsmZ: 4, lsmC: 1},
		"another channel":        {lsmX: 1, lsmY: 1, lsmZ: 4, lsmC: 2},
		"a scan of the future":   {lsmX: 1, lsmY: 1, lsmZ: 4, lsmC: 1, lsmScan: uint16(11)},
		"nothing":                {4: 0},
	} {
		picture := only(t, header.file(ofPixels(4)...))
		is(t, name+": the size", picture.Size, [5]int64{1, 1, 4, 1, 1})
		is(t, name+": the planes", firsts(t, picture), []byte{0, 1, 2, 3})
		is(t, name+": the notes", picture.Notes, []string{"metadata:ignored"})
	}
	pages := ofPixels(2)
	pages[1] = pages[1].with(map[uint16]any{tagFormat: uint16(2)})
	pictures := opened(t, lsm{lsmX: 1, lsmY: 1, lsmZ: 2, lsmC: 1}.file(pages...)).Pictures
	is(t, "the number of pictures with other samples on the second page", len(pictures), 2)
}

// endless is a file with nothing but zeros behind its content.
type endless []byte

func (file endless) ReadAt(into []byte, at int64) (int, error) {
	clear(into)
	if at < int64(len(file)) {
		copy(into, file[at:])
	}
	return len(into), nil
}

func TestFilesThatOnlyLookLikeLSM(t *testing.T) {
	header := lsm{lsmX: 1, lsmY: 1, lsmZ: 1, lsmC: 1}.of(lsmLongest)
	with := func(header []byte) sheet { return grey(1, 0).with(map[uint16]any{tagLSM: header}) }
	older := bytes.Clone(header)
	little.PutUint32(older, lsmMarks[0])
	is(t, "the size of an older one", only(t, plain.file(with(older[:lsmShortest]))).Size, [5]int64{1, 1, 1, 1, 1})
	for name, file := range map[string][]byte{
		"another mark":    plain.file(with(append([]byte{9, 9, 9, 9}, header[4:]...))),
		"a short header":  plain.file(with(header[:lsmShortest-1])),
		"the other order": forms["big-endian"].file(with(header)),
		"larger places":   form{order: binary.LittleEndian, isBig: true}.file(with(header)),
	} {
		if err := refused(file); !errors.Is(err, ErrUnsupported) {
			t.Errorf("%s: the error is %v", name, err)
		}
	}
	if err := refused(plain.file(with(header).reduced())); !errors.Is(err, ErrDamaged) {
		t.Errorf("with nothing but a preview the error is %v", err)
	}
	file := endless(plain.file(with(header)))
	if _, err := Open(context.Background(), file, lsmLargest); !errors.Is(err, ErrUnsupported) {
		t.Errorf("of 4 GiB the error is %v", err)
	}
}
