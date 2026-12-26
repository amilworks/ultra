package microscope

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math/rand/v2"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// examples are files of all three makers in which most of what the package knows is used.
func examples(t testing.TB) map[string][]byte {
	files := map[string][]byte{}
	names, err := filepath.Glob("testdata/*.czi")
	if err != nil || len(names) == 0 {
		t.Fatal("there are no files")
	}
	for _, name := range names {
		name = strings.TrimSuffix(filepath.Base(name), ".czi")
		files[name] = testFile(t, name)
	}
	files["levels"] = cziOf(
		`<Scaling><Items><Distance Id="X"><Value>2.5E-07</Value></Distance></Items></Scaling>`,
		tile{at: "S0 C0 Z0", width: 20, height: 10}, tile{at: "S0 C0 Z0", width: 10, height: 5, factor: 2},
		tile{at: "S1 C1 Z1", width: 9, height: 9}, tile{at: "S1 C1 Z1", width: 3, height: 3, factor: 3},
	)
	files["positions"] = recording{
		picture:    []item{{"bCalibrated", true}, {"dCalibration", 0.65}},
		experiment: loop(1, []item{count(2), {"dPeriod", 500.0}}, loop(2, positions("A1", "A2"), loop(4, []item{count(3), {"dZStep", 1.5}}))),
		frames:     frames(12, 2),
	}.file()
	files["packed frames"] = recording{
		attributes: map[string]any{"eCompression": int32(0)}, frames: map[int][]byte{0: deflate([]byte{1, 2}), 1: deflate([]byte{3, 4})},
		experiment: loop(1, []item{count(2)}),
	}.file()
	channels, plane := lifChannelAt(0, 8, "Green")+lifChannelAt(4, 8, "Red"), lifAxisOf(1, 2, 1)+lifAxisOf(2, 2, 2)
	files["elements"] = lifOf("2", lifImage("one", 0, channels, plane+lifAxisOf(3, 2, 8)+lifAxisOf(4, 2, 16))+
		`<Element Name="folder"><Children>`+lifImage("two", 1, channels, plane+lifAxisOf(10, 2, 8))+"</Children></Element>",
		counted(32), counted(16))
	return files
}

// lookAround opens a file that may be broken, and reads the first and the last corner of every level. It
// returns the first error.
func lookAround(file []byte) error {
	made, err := Open(context.Background(), bytes.NewReader(file), int64(len(file)))
	if err != nil {
		return err
	}
	var first error
	for _, picture := range made.Pictures {
		for level := range picture.Levels {
			last, corner := picture.Size, [5]int64{}
			last[3], last[4] = picture.Levels[level].Height, picture.Levels[level].Width
			for axis, length := range last {
				if length < 1 {
					return fmt.Errorf("the size is %v", last)
				}
				corner[axis] = min(length, 5)
				last[axis] -= corner[axis]
			}
			for _, place := range [][5]int64{{}, last} {
				if _, err := box(picture, level, place, corner); first == nil {
					first = err
				}
			}
		}
	}
	return first
}

// isKnown reports whether an error is one of those that a broken file may give.
func isKnown(err error) bool {
	return err == nil || errors.Is(err, ErrDamaged) || errors.Is(err, ErrUnsupported) || errors.Is(err, ErrAbsent) ||
		errors.Is(err, errTooLarge)
}

func TestBrokenFilesNeitherCrashNorNeedMuchMemory(t *testing.T) {
	random := rand.New(rand.NewPCG(1, 2))
	for name, whole := range examples(t) {
		for range 1000 {
			file := spoiled(random, whole)
			var err error
			if used := allocated(func() { err = lookAround(file) }); used > 20_000_000 {
				t.Errorf("%s: %d bytes were allocated", name, used)
			}
			if !isKnown(err) {
				t.Errorf("%s: the error is %v", name, err)
			}
		}
	}
}

// spoiled changes a file in one of the ways in which files break, or are made to.
func spoiled(random *rand.Rand, file []byte) []byte {
	file = bytes.Clone(file)
	switch random.IntN(5) {
	case 0:
		return file[:random.IntN(len(file))]
	case 1: // a number that is far too large, or no number at all
		wild := []uint64{0, 1, 1<<16 - 1, 1 << 16, 1<<31 - 1, 1 << 31, 1<<32 - 1, 1 << 40, 1 << 62, 1 << 63, 1<<64 - 1, uint64(len(file))}
		number := add(nil, wild[random.IntN(len(wild))])
		copy(file[random.IntN(len(file)):], number[:4+4*random.IntN(2)])
	case 2: // something at the place of something else
		length := 1 + random.IntN(12)
		copy(file[random.IntN(len(file)-length):], file[random.IntN(len(file)-length):][:length])
	default:
		for range 1 + random.IntN(5) {
			file[random.IntN(len(file))] = byte(random.Uint32())
		}
	}
	return file
}

func TestSmallFilesCannotClaimMuch(t *testing.T) {
	const megabyte = 1 << 20
	long := strings.Repeat("n", 100_000)
	channel, plane := lifChannelAt(0, 8, ""), lifAxisOf(1, 1, 1)+lifAxisOf(2, 1, 1)
	folders := func(count int, name string) string {
		return strings.Repeat(`<Element Name="`+name+`"><Children>`, count) + lifImage("in", 0, channel, plane) + strings.Repeat("</Children></Element>", count)
	}
	piece := func(at string, bytes int64, change tile) []byte {
		change.at = at
		file := cziOf("", change)
		little.PutUint64(file[segmentBytes+512+segmentBytes+8:], uint64(bytes))
		return file
	}
	scenes := `<Information><Image><Dimensions><S><Scenes>` + strings.Repeat(`<Scene Index="0" Name="`+long+`"/>`, 1) + `</Scenes></S></Dimensions></Image></Information>`
	var views []tile
	for view := range 2000 {
		views = append(views, tile{at: fmt.Sprintf("S%d V%d", view%2, view/2), width: 1, height: 1})
	}
	values := make([]item, nd2MaxValues/64)
	for i := range values {
		values[i] = item{"", true}
	}
	groups := make([]item, 65)
	for i := range groups {
		groups[i] = item{"", values}
	}
	for name, test := range map[string]struct {
		file []byte
		want error // or nil if the file is in order
		most int64 // bytes of memory
	}{
		"a packed piece of a thousand terabytes": {piece("", 1<<50, tile{width: 1 << 29, height: 1 << 29, compression: 5, samples: []byte{1}}), ErrDamaged, megabyte},
		"a piece of a thousand terabytes":        {piece("", 1<<50, tile{width: 1 << 29, height: 1 << 20, samples: []byte{1}}), ErrDamaged, megabyte},
		"a packed piece that is too large":       {cziOf("", tile{width: 1 << 15, height: 1 << 15, compression: 5, samples: make([]byte, 1<<15)}), errTooLarge, megabyte},
		"a channel for each of many samples":     {recording{attributes: map[string]any{"uiWidth": uint32(1), "uiComp": uint32(1 << 17), "uiWidthBytes": uint32(1 << 17)}, frames: map[int][]byte{0: make([]byte, 1<<17)}}.file(), nil, 100 * megabyte},
		"folders in folders with long names":     {lifOf("2", folders(3000, long[:1000]), []byte{1}), nil, 150 * megabyte},
		"folders without an end":                 {lifOf("2", folders(20_000, "f"), []byte{1}), ErrDamaged, 100 * megabyte},
		"many tiles with a long name":            {lifOf("2", lifImage(long, 0, channel, plane+lifAxisOf(10, 10_000, 1)), make([]byte, 10_000)), nil, 40 * megabyte},
		"more tiles than anybody looks at":       {lifOf("2", lifImage("one", 0, channel, plane+lifAxisOf(10, 10_001, 1)), make([]byte, 10_001)), ErrUnsupported, 10 * megabyte},
		"many views of a scene with a long name": {cziOf(scenes, views...), nil, 20 * megabyte},
		"too many tags":                          {cziOf(strings.Repeat("<a/>", maxTags+1), tile{width: 1, height: 1}), nil, 600 * megabyte},
		"too many values":                        {recording{picture: groups, frames: frames(1, 2)}.file(), ErrUnsupported, 400 * megabyte},
		"a time series without an end":           {recording{experiment: loop(1, []item{count(1<<32 - 1)}), frames: frames(2, 2)}.file(), ErrUnsupported, megabyte},
	} {
		t.Run(name, func(t *testing.T) {
			var err error
			used := allocated(func() { err = lookAround(test.file) })
			t.Logf("%d KB for a file of %d KB", used>>10, len(test.file)>>10)
			if used > test.most {
				t.Errorf("%d bytes were allocated for a file of %d", used, len(test.file))
			}
			if !errors.Is(err, test.want) {
				t.Errorf("the error is %v, not %v", err, test.want)
			}
		})
	}
}

func TestNamesEndSomewhere(t *testing.T) {
	is(t, "a short name", shortened("é"), "é")
	is(t, "a long name", shortened(strings.Repeat("a", 2*maxName)), strings.Repeat("a", maxName))
	is(t, "a long name of long letters", shortened("a"+strings.Repeat("é", maxName)), "a"+strings.Repeat("é", maxName/2-1))
}

func TestReadingEndsWithItsContext(t *testing.T) {
	file := testFile(t, "tiles")
	picture := only(t, file)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	into := make([]byte, 2)
	is(t, "the error of reading", picture.Read(ctx, 0, [5]int64{}, [5]int64{1, 1, 1, 1, 1}, into, &kept{}), context.Canceled)
	_, err := Open(ctx, bytes.NewReader(file), int64(len(file)))
	is(t, "the error of opening", err, context.Canceled)
}

func FuzzFile(f *testing.F) {
	for _, file := range examples(f) {
		f.Add(file)
	}
	f.Fuzz(func(t *testing.T, file []byte) {
		start := time.Now()
		if err := lookAround(file); !isKnown(err) {
			t.Fatal(err)
		}
		if took := time.Since(start); took > 5*time.Second {
			t.Fatalf("it took %v", took)
		}
	})
}
