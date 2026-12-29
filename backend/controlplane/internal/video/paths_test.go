package video

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"reflect"
	"slices"
	"testing"
)

// These tests take a file of testdata and write a part of it in another way that programs have, too.

// rewritten copies an MP4 file. change gets the content of each box that has the name at the end of names,
// and returns the boxes to write instead.
func rewritten(content []byte, change func([]byte) []byte, names ...string) []byte {
	var out []byte
	for _, part := range boxesIn(content) {
		switch {
		case part.name != names[0]:
			out = append(out, boxOf(part.name, part.content)...)
		case len(names) == 1:
			out = append(out, change(part.content)...)
		default:
			out = append(out, boxOf(part.name, rewritten(part.content, change, names[1:]...))...)
		}
	}
	return out
}

func boxOf(name string, content []byte) []byte {
	out := binary.BigEndian.AppendUint32(nil, uint32(8+len(content)))
	return append(append(out, name...), content...)
}

func numbers(all ...uint32) (out []byte) {
	for _, number := range all {
		out = binary.BigEndian.AppendUint32(out, number)
	}
	return out
}

// shownMs lists when pictures are shown.
func shownMs(file *File) (all []int64) {
	for _, at := range file.Times {
		all = append(all, (at*1000+file.Scale/2)/file.Scale)
	}
	return all
}

func TestPlacesMayHave64Bits(t *testing.T) {
	content := read(t, "h264.mp4")
	want := opened(t, content)
	long := rewritten(content, func(old []byte) []byte {
		rows := append([]byte(nil), old[:8]...)
		for at := 8; at < len(old); at += 4 {
			rows = append(append(rows, 0, 0, 0, 0), old[at:at+4]...)
		}
		return boxOf("co64", rows)
	}, "moov", "trak", "mdia", "minf", "stbl", "stco")
	if got := opened(t, long); !reflect.DeepEqual(got, want) {
		t.Errorf("%+v", got)
	}
}

func TestACutFilmShowsItsPartsOneAfterTheOther(t *testing.T) {
	// A second of the file is 1000 units for the film and 10240 for the pictures. The first picture is at 1024.
	const second, first = 10240, 1024
	for _, test := range []struct {
		name  string
		edits []byte
		times []int64
		end   int64
	}{
		{"two parts", numbers(0, 2, 300, first, 1<<16, 200, first+second, 1<<16), []int64{0, 100, 200, 300, 400}, 500},
		{"a part that begins within a picture", numbers(0, 1, 250, first+second/20, 1<<16), []int64{0, 50, 150, 250}, 300},
		{"an empty part first", numbers(0, 2, 700, 1<<32-1, 1<<16, 300, first, 1<<16), []int64{0, 100, 200}, 300},
	} {
		content := rewritten(read(t, "h264.mp4"), func([]byte) []byte { return boxOf("edts", boxOf("elst", test.edits)) },
			"moov", "trak", "edts")
		file := opened(t, content)
		if got := shownMs(file); !slices.Equal(got, test.times[:len(got)]) || len(got) < len(test.times)-1 {
			t.Errorf("%s: %v", test.name, got)
		}
		if len(file.Frames) != 24 {
			t.Errorf("%s: a decoder needs the hidden ones, too", test.name)
		}
		if end := file.End * 1000 / file.Scale; end < test.times[len(file.Times)-1] || end > test.end {
			t.Errorf("%s: until %d ms", test.name, end)
		}
	}
	again := rewritten(read(t, "h264.mp4"), func([]byte) []byte {
		return boxOf("edts", boxOf("elst", numbers(0, 2, 300, first, 1<<16, 300, first, 1<<16)))
	}, "moov", "trak", "edts")
	if _, err := open(again); !errors.Is(err, ErrUnsupported) {
		t.Error("a film that repeats itself:", err)
	}
}

func TestTheContainerKnowsTheColoursBetter(t *testing.T) {
	entry := func(old []byte) []byte {
		// The entry is behind the version and the count, and its boxes are behind 78 bytes.
		one := boxesIn(old[8:])[0]
		colours := append([]byte("nclx\x00\x09\x00\x12\x00\x09"), 0x80)
		grown := append(append([]byte(nil), one.content...), boxOf("colr", colours)...)
		return boxOf("stsd", append(append([]byte(nil), old[:8]...), boxOf(one.name, grown)...))
	}
	names := []string{"moov", "trak", "mdia", "minf", "stbl", "stsd"}
	file := opened(t, rewritten(read(t, "hevc.mp4"), entry, names...))
	want := Colour{Primaries: 9, Transfer: 18, Matrix: 9, IsFull: true, Bits: 8, Across: 2, Down: 2}
	if file.Colour != want || !file.Colour.IsHDR() {
		t.Errorf("%+v", file.Colour)
	}
}

func TestPicturesCodedInSeveralWaysAreRefused(t *testing.T) {
	content := rewritten(read(t, "hevc.mp4"), func(old []byte) []byte {
		other := append([]byte(nil), old[8:]...)
		other[len(other)-1]++
		return boxOf("stsd", slices.Concat(old[:4], numbers(2), old[8:], other))
	}, "moov", "trak", "mdia", "minf", "stbl", "stsd")
	if _, err := open(content); !errors.Is(err, ErrUnsupported) {
		t.Error(err)
	}
}

// Without its index, an AVI file is read from the beginning to the end.
func TestAnAVIFileNeedsNoIndex(t *testing.T) {
	for _, name := range []string{"jpeg.avi", "raw.avi"} {
		content := read(t, name)
		want := opened(t, content)
		copy(content[bytes.Index(content, []byte("idx1")):], "JUNK")
		if got := opened(t, content); !reflect.DeepEqual(got, want) {
			t.Errorf("%s: %+v", name, got.Frames)
		}
	}
	// Some programs count from the beginning of the file.
	content := read(t, "jpeg.avi")
	want := opened(t, content)
	base := uint32(bytes.Index(content, []byte("movi")))
	index := bytes.Index(content, []byte("idx1")) + 8
	for at := index; at+16 <= len(content); at += 16 {
		binary.LittleEndian.PutUint32(content[at+8:], binary.LittleEndian.Uint32(content[at+8:])+base)
	}
	if got := opened(t, content); !reflect.DeepEqual(got, want) {
		t.Errorf("%+v", got.Frames)
	}
}

func TestLargeAVIFilesHaveAnIndexOfIndexes(t *testing.T) {
	content := read(t, "raw.avi")
	want := opened(t, content).Frames[:4]
	put := binary.LittleEndian
	// Two parts of the index are behind everything else, and each has two of the five pictures.
	room := content[bytes.Index(content, []byte("JUNK")):]
	copy(room, "indx")
	clear(room[8 : 8+24+2*16])
	put.PutUint16(room[8:], 4)
	put.PutUint32(room[12:], 2)
	for i := range 2 {
		const base = 1000
		part := append([]byte("ix00"), make([]byte, 4+24+2*8)...)
		put.PutUint32(part[4:], uint32(len(part)-8))
		put.PutUint16(part[8:], 2)
		part[11] = 1
		put.PutUint32(part[12:], 2)
		copy(part[16:], "00db")
		put.PutUint64(part[20:], base)
		for j, frame := range want[2*i : 2*i+2] {
			put.PutUint32(part[32+8*j:], uint32(frame.Offset-base))
			put.PutUint32(part[36+8*j:], uint32(frame.Size)|1<<31)
		}
		put.PutUint64(room[8+24+16*i:], uint64(len(content)))
		put.PutUint32(room[8+24+16*i+8:], uint32(len(part)))
		content = append(content, part...)
		room = content[bytes.Index(content, []byte("indx")):]
	}
	if got := opened(t, content).Frames; !slices.Equal(got, want) {
		t.Errorf("%+v", got)
	}
}

func TestAnEmptyStillIsTheOneBefore(t *testing.T) {
	content := read(t, "raw.avi")
	index := bytes.Index(content, []byte("idx1")) + 8
	binary.LittleEndian.PutUint32(content[index+2*16+12:], 0)
	file := opened(t, content)
	if len(file.Times) != 5 || file.Frames[2].Offset != file.Frames[1].Offset || file.Frames[2].Size != file.Frames[1].Size {
		t.Errorf("%+v", file.Frames)
	}
	// A decoder gets no empty pictures.
	samples := []sample{{Frame: Frame{Size: 4, IsKey: true}, lasts: 1}, {shown: 1, lasts: 1}, {Frame: Frame{Size: 5}, shown: 2, lasts: 1}}
	coded := &File{Codec: "vp8"}
	if err := coded.arrange(samples, nil); err != nil || len(coded.Frames) != 2 || !slices.Equal(coded.Times, []int64{0, 2}) {
		t.Errorf("%+v, %v", coded, err)
	}
}

// ebml writes an element.
func ebml(id uint32, content []byte) []byte {
	name := bytes.TrimLeft(binary.BigEndian.AppendUint32(nil, id), "\x00")
	size := binary.BigEndian.AppendUint64(nil, uint64(len(content))|1<<56)
	return slices.Concat(name, size, content)
}

// A film that ends between a key and the pictures that are written after it, but shown before it.
func TestAHiddenKeyIsOneOnlyIfWhatFollowsCanBeShown(t *testing.T) {
	samples := make([]sample, 9)
	for i, shown := range []int64{0, 1, 4, 2, 3, 7, 5, 6, 8} {
		samples[i] = sample{Frame: Frame{Size: 4, IsKey: i%5 == 0 || i == 2}, shown: shown, lasts: 1}
	}
	for _, test := range []struct {
		name   string
		scenes []scene
		keys   []int
	}{
		{"all is shown", nil, []int{0, 2, 5}},
		{"it ends before a key", []scene{{0, 7}}, []int{0, 2}},
		{"it ends with a key", []scene{{0, 8}}, []int{0, 2, 5}},
		{"it begins after a key", []scene{{8, 9}}, []int{0, 2, 5}},
		{"what needs the one before is left out as well", []scene{{0, 2}, {8, 9}}, []int{0, 2, 5}},
	} {
		file := &File{Codec: "vp8"}
		if err := file.arrange(slices.Clone(samples), test.scenes); err != nil {
			t.Fatal(err)
		}
		var keys []int
		for i, frame := range file.Frames {
			if frame.IsKey {
				keys = append(keys, i)
			}
		}
		if !slices.Equal(keys, test.keys) {
			t.Errorf("%s: %v", test.name, keys)
		}
	}
}

func webm(pixels, blocks []byte) []byte { return matroska("V_VP8", pixels, blocks) }

func matroska(codec string, pixels, blocks []byte) []byte {
	track := ebml(idTrack, slices.Concat(ebml(idNumber, []byte{1}), ebml(idType, []byte{1}), ebml(idCodec, []byte(codec)),
		ebml(idLasts, numbers(40_000_000)), ebml(idVideo, pixels)))
	sound := ebml(idTrack, slices.Concat(ebml(idNumber, []byte{2}), ebml(idType, []byte{2})))
	return append(ebml(0x1A45DFA3, nil), ebml(idSegment, slices.Concat(ebml(idTracks, append(track, sound...)), blocks))...)
}

func TestBlocksInGroupsAndHiddenPicturesOfVP8(t *testing.T) {
	const isShown = 16
	first := []byte{isShown, 0, 0, 0x9d, 1, 0x2a, 40, 0, 30, 0}
	block := func(track, at, flags byte, picture ...byte) []byte {
		return append([]byte{0x80 | track, 0, at, flags}, picture...)
	}
	group := func(parts ...[]byte) []byte { return ebml(idGroup, slices.Concat(parts...)) }
	blocks := ebml(idCluster, slices.Concat(
		ebml(idTime, []byte{100}),
		group(ebml(idBlock, block(1, 0, 0, first...))),
		ebml(idSimpleBlock, block(2, 0, 0x80, 1, 2, 3)),
		ebml(idSimpleBlock, block(1, 39, 0, 1, 7, 7)),
		group(ebml(idBlock, block(1, 40, 0, isShown|1, 7, 7)), ebml(idReference, []byte{0xd8}), ebml(idBlockLasts, []byte{25})),
	))
	file := opened(t, webm(slices.Concat(ebml(idWidth, []byte{40}), ebml(idHeight, []byte{30}),
		ebml(idShownWidth, []byte{80}), ebml(idShownHeight, []byte{30}),
		ebml(idColour, slices.Concat(ebml(idMatrix, []byte{1}), ebml(idRange, []byte{2})))), blocks))
	if file.Width != 40 || file.Height != 30 || file.Aspect != [2]int64{2, 1} || !file.HasSound {
		t.Errorf("%+v", file)
	}
	if file.Colour.Matrix != 1 || !file.Colour.IsFull {
		t.Errorf("%+v", file.Colour)
	}
	if !slices.Equal(shownMs(file), []int64{0, 40}) || file.End != 65 {
		t.Errorf("%v until %d", file.Times, file.End)
	}
	shown := []int32{0, Hidden, 1}
	for i, frame := range file.Frames {
		if frame.Shown != shown[i] || frame.IsKey != (i == 0) {
			t.Errorf("picture %d: %+v", i, frame)
		}
	}
	if _, err := open(webm(nil, ebml(idCluster, ebml(idSimpleBlock, block(1, 0, 0x82, first...))))); !errors.Is(err, ErrUnsupported) {
		t.Error("several pictures in one block:", err)
	}
}

// firstOfVP8 is the beginning of a picture of 40 x 30 pixels.
var firstOfVP8 = []byte{16, 0, 0, 0x9d, 1, 0x2a, 40, 0, 30, 0}

func shownBlock(picture []byte) []byte {
	return ebml(idSimpleBlock, append([]byte{0x81, 0, 0, 0x80}, picture...))
}

func TestTheShapeOfAPixelMayBeSaidAsARatio(t *testing.T) {
	sized := func(wide, high uint32, more ...[]byte) []byte {
		return slices.Concat(ebml(idWidth, []byte{40}), ebml(idHeight, []byte{30}), ebml(idShownWidth, numbers(wide)),
			ebml(idShownHeight, numbers(high)), slices.Concat(more...))
	}
	const pixels, centimetres, ratio, unknown = 0, 1, 3, 4
	unit := func(number byte) []byte { return ebml(idShownUnit, []byte{number}) }
	for name, test := range map[string]struct {
		video []byte
		want  [2]int64
	}{
		"twice as wide":             {sized(80, 30, unit(pixels)), [2]int64{2, 1}},
		"off by a part of a pixel":  {sized(41, 30, unit(pixels)), [2]int64{1, 1}},
		"16 to 9":                   {sized(16, 9, unit(ratio)), [2]int64{4, 3}},
		"4 to 3, as it is":          {sized(4, 3, unit(ratio)), [2]int64{1, 1}},
		"3 to 2, which is close":    {sized(3, 2, unit(ratio)), [2]int64{9, 8}},
		"centimetres":               {sized(24, 9, unit(centimetres)), [2]int64{2, 1}},
		"in a way nobody knows":     {sized(16, 9, unit(unknown)), [2]int64{1, 1}},
		"far too wide for anything": {sized(1<<32-1, 1, unit(ratio)), [2]int64{1, 1}},
		"nothing about it":          {slices.Concat(ebml(idWidth, []byte{40}), ebml(idHeight, []byte{30})), [2]int64{1, 1}},
	} {
		if file := opened(t, webm(test.video, ebml(idCluster, shownBlock(firstOfVP8)))); file.Aspect != test.want {
			t.Errorf("%s: %v", name, file.Aspect)
		}
	}
}

// Phones write how they were held. If a program copies such a film to Matroska, it writes the angle there.
func TestAPhoneMayBeHeldInFourWaysInMatroskaToo(t *testing.T) {
	angle := func(id uint32, degrees float32) []byte { return ebml(id, numbers(math.Float32bits(degrees))) }
	for name, test := range map[string]struct {
		pose []byte
		want int
	}{
		"upright":             {angle(idPoseRoll, 0), 0},
		"to the left":         {angle(idPoseRoll, 90), 3},
		"upside down":         {angle(idPoseRoll, 180), 2},
		"upside down as well": {angle(idPoseRoll, -180), 2},
		"to the right":        {angle(idPoseRoll, -90), 1},
		"once around":         {angle(idPoseRoll, -360), 0},
		"askew":               {angle(idPoseRoll, 30), 0},
		"nowhere":             {angle(idPoseRoll, float32(math.NaN())), 0},
		"mirrored":            {append(angle(idPoseRoll, 90), angle(idPoseYaw, 180)...), 0},
	} {
		file := opened(t, webm(ebml(idProjection, test.pose), ebml(idCluster, shownBlock(firstOfVP8))))
		if file.Turned != test.want {
			t.Errorf("%s: %d", name, file.Turned)
		}
	}
}

func TestTheUnitOfTimeMayBeSmall(t *testing.T) {
	timed := func(scale uint32, at ...byte) []byte {
		file := webm(nil, ebml(idCluster, append(ebml(idTime, at), shownBlock(firstOfVP8)...)))
		// The file has a head of nine bytes, and then its segment begins.
		segment := file[bytes.Index(file, []byte{0x18, 0x53, 0x80, 0x67})+4+8:]
		return append(ebml(0x1A45DFA3, nil), ebml(idSegment, append(ebml(idInfo, ebml(idScale, numbers(scale))), segment...))...)
	}
	// After more than an hour, in microseconds.
	if file := opened(t, timed(1000, 2, 0, 0, 0, 0)); file.Scale != 1_000_000 || len(file.Times) != 1 {
		t.Errorf("%+v", file)
	}
	// No clock has gone on for so long, and with the numbers of the pictures it would be over.
	for _, at := range [][]byte{{0x7f, 255, 255, 255, 255, 255, 255, 255}, {0x20, 0, 0, 0, 0, 0, 0, 0}} {
		if _, err := open(timed(1000, at...)); !errors.Is(err, ErrDamaged) {
			t.Errorf("% x: %v", at, err)
		}
	}
}

func TestPhotosInMatroskaHavePixels(t *testing.T) {
	photos := read(t, "jpeg.avi")
	frame := opened(t, photos).Frames[0]
	blocks := ebml(idCluster, shownBlock(photos[frame.Offset:frame.Offset+frame.Size]))
	file := opened(t, matroska("V_MJPEG", slices.Concat(ebml(idWidth, []byte{90}), ebml(idHeight, []byte{62})), blocks))
	if file.Aspect != [2]int64{1, 1} || file.Width != 90 || file.Stills == nil {
		t.Errorf("%+v", file)
	}
}

// The recordings of Chromium have 64 bits for the times of a track.
func TestATrackMayHaveLongTimes(t *testing.T) {
	want := opened(t, read(t, "parts.mp4"))
	content := rewrittenParts(t, func(old []byte) []byte {
		long := append([]byte{1}, old[1:4]...)
		long = append(append(append(long, 0, 0, 0, 0), old[4:8]...), append([]byte{0, 0, 0, 0}, old[8:12]...)...)
		long = append(append(long, old[12:20]...), append([]byte{0, 0, 0, 0}, old[20:24]...)...)
		return boxOf("tkhd", append(long, old[24:]...))
	}, "moov", "trak", "tkhd")
	got := opened(t, content)
	if !slices.Equal(got.Times, want.Times) || len(got.Frames) != len(want.Frames) || got.Turned != want.Turned {
		t.Errorf("%d pictures at %v", len(got.Frames), got.Times)
	}
}

// rewrittenParts rewrites a box of parts.mp4. Its pictures are counted from where each part begins, so it does
// not matter that the parts come later.
func rewrittenParts(t *testing.T, change func([]byte) []byte, names ...string) []byte {
	t.Helper()
	return rewritten(read(t, "parts.mp4"), change, names...)
}

func TestARecordingMayHaveManyParts(t *testing.T) {
	want := opened(t, read(t, "parts.mp4"))
	content := rewrittenParts(t, func(old []byte) []byte {
		return append(boxOf("moov", old), bytes.Repeat(boxOf("free", nil), 80_000)...)
	}, "moov")
	if got := opened(t, content); len(got.Frames) != len(want.Frames) {
		t.Errorf("%d of %d pictures", len(got.Frames), len(want.Frames))
	}
}

func TestEachPictureOfARecordingCountsOnce(t *testing.T) {
	const each = 400_000 // Two runs of these are fewer than maxFrames, and three are more.
	run := boxOf("trun", numbers(0, each))
	moment := boxOf("traf", slices.Concat(boxOf("tfhd", numbers(0, 1)), run, run))
	frames, _, err := (&track{number: 1}).added(nil, 0, usually{lasts: 1, size: 1}, moment, 0, 2*each)
	if err != nil || len(frames) != 2*each {
		t.Errorf("%d pictures, %v", len(frames), err)
	}
	moment = boxOf("traf", slices.Concat(boxOf("tfhd", numbers(0, 1)), run, run, run))
	if _, _, err := (&track{number: 1}).added(nil, 0, usually{lasts: 1, size: 1}, moment, 0, 3*each); !errors.Is(err, ErrUnsupported) {
		t.Error(err)
	}
}

// failingAfter is a file on a disk of which a part cannot be read.
type failingAfter struct {
	*bytes.Reader
	most int64
}

func (file failingAfter) ReadAt(into []byte, offset int64) (int, error) {
	if offset+int64(len(into)) > file.most {
		return 0, errBroken
	}
	return file.Reader.ReadAt(into, offset)
}

// The list of a recording is kept. If a part of it were missing only because the disk failed, it would be
// missing afterwards, too.
func TestADiskThatFailsBehindTheIndexIsNoticed(t *testing.T) {
	// So much is read at once that the parts have to be far from the index.
	content := rewrittenParts(t, func(old []byte) []byte {
		return append(boxOf("moov", old), boxOf("free", make([]byte, 3*nearBytes))...)
	}, "moov")
	opened(t, content)
	size := int64(len(content))
	file := failingAfter{bytes.NewReader(content), int64(bytes.Index(content, []byte("free"))) + 2*nearBytes}
	if _, err := Open(t.Context(), file, size); !errors.Is(err, errBroken) {
		t.Error(err)
	}
}

func TestPartsThatTouchDoNotShowTheSameTwice(t *testing.T) {
	// The first part lasts 333 ms, which is a bit less than 3410 units of the pictures, and the next one begins at 3409.
	const first = 1024
	touching := func(gap uint32) []byte {
		return rewritten(read(t, "h264.mp4"), func([]byte) []byte {
			return boxOf("edts", boxOf("elst", numbers(0, 2, 333, first, 1<<16, 400, first+gap, 1<<16)))
		}, "moov", "trak", "edts")
	}
	file := opened(t, touching(3409))
	if got := shownMs(file); !slices.IsSorted(got) || len(got) < 7 || len(got) > 9 {
		t.Errorf("%v", got)
	}
	if _, err := open(touching(3300)); !errors.Is(err, ErrUnsupported) {
		t.Error("a film that shows a bit of the same twice:", err)
	}
}

func TestPicturesInAnotherFileAreNotLookedForInThisOne(t *testing.T) {
	content := rewritten(read(t, "h264.mp4"), func([]byte) []byte {
		return boxOf("dref", append(numbers(0, 1), boxOf("url ", append(numbers(0), "file:///other.mp4\x00"...))...))
	}, "moov", "trak", "mdia", "minf", "dinf", "dref")
	if _, err := open(content); !errors.Is(err, ErrUnsupported) {
		t.Error(err)
	}
}

// What is kept of a file is small, and the index that it comes from may have many megabytes.
func TestOnlyWhatADecoderNeedsIsKeptOfTheIndex(t *testing.T) {
	for _, name := range []string{"h264.mp4", "hevc.mp4", "h264.mkv", "av1.webm"} {
		if config := opened(t, read(t, name)).Config; len(config) == 0 || cap(config) > 2*len(config)+16 {
			t.Errorf("%s: %d bytes in %d", name, len(config), cap(config))
		}
	}
}

// Lists of an AVI file can lie in each other. If each were followed, a small file could use up the memory for
// calls, and the whole server would end.
func TestListsInListsAreNotFollowedForever(t *testing.T) {
	for _, name := range []string{"hdrl", "movi"} {
		const lists = 2 << 20
		content := append([]byte("RIFF\x00\x00\x00\x00AVI "), make([]byte, 12*lists)...)
		binary.LittleEndian.PutUint32(content[4:], uint32(len(content)-8))
		for at := 12; at < len(content); at += 12 {
			copy(content[at:], "LIST")
			binary.LittleEndian.PutUint32(content[at+4:], uint32(len(content)-at-8))
			copy(content[at+8:], name)
		}
		if name == "movi" {
			// These lie in the list with the pictures of a file that is read from the beginning to the end.
			raw := read(t, "raw.avi")
			raw = raw[:bytes.Index(raw, []byte("movi"))+4]
			content = append(raw, content[24:]...)
			binary.LittleEndian.PutUint32(content[4:], uint32(len(content)-8))
			binary.LittleEndian.PutUint32(content[len(raw)-8:], uint32(len(content)-len(raw)+4))
		}
		if _, err := open(content); err == nil {
			t.Errorf("%s: it has no pictures", name)
		}
	}
}

// countingReader adds up what is read.
type countingReader struct {
	*bytes.Reader
	read int64
}

func (file *countingReader) ReadAt(into []byte, offset int64) (int, error) {
	file.read += int64(len(into))
	return file.Reader.ReadAt(into, offset)
}

func TestAnIndexIsNotReadAgainAndAgain(t *testing.T) {
	content := read(t, "raw.avi")
	want := opened(t, content)
	put := binary.LittleEndian
	// Every row names the same part, which has no pictures but many bytes.
	const rows, bytesOfPart = 60, 4 << 20
	room := content[bytes.Index(content, []byte("JUNK")):]
	if size := put.Uint32(room[4:]); size < 24+16*rows {
		t.Fatalf("there is room for %d bytes", size)
	}
	copy(room, "indx")
	clear(room[8 : 8+24+16*rows])
	put.PutUint32(room[12:], rows)
	part := make([]byte, bytesOfPart)
	copy(part, "ix00")
	put.PutUint32(part[4:], bytesOfPart-8)
	put.PutUint16(part[8:], 2)
	part[11] = 1
	copy(part[16:], "00db")
	for i := range rows {
		put.PutUint64(room[8+24+16*i:], uint64(len(content)))
		put.PutUint32(room[8+24+16*i+8:], bytesOfPart)
	}
	content = append(content, part...)
	file := &countingReader{Reader: bytes.NewReader(content)}
	got, err := Open(t.Context(), file, int64(len(content)))
	if err != nil || !slices.Equal(got.Frames, want.Frames) {
		t.Errorf("%+v, %v", got, err)
	}
	if file.read > maxIndexBytes+1<<20 {
		t.Errorf("%d MiB were read", file.read>>20)
	}
}

func TestNumbersWithoutAPaletteAreGrey(t *testing.T) {
	about := make([]byte, 40)
	binary.LittleEndian.PutUint32(about, 40)
	binary.LittleEndian.PutUint16(about[14:], 8)
	stills, err := (&tape{about: about}).stills()
	if err != nil || stills.Palette != nil || !stills.IsGrey() {
		t.Errorf("%+v, %v", stills, err)
	}
}

func TestARecordingOfStillsEndsWithItsLastWholePicture(t *testing.T) {
	for _, name := range []string{"raw.avi", "jpeg.avi"} {
		content := read(t, name)
		want := opened(t, content).Frames
		last := want[len(want)-1]
		file := opened(t, content[:last.Offset+last.Size/2])
		if !slices.Equal(file.Frames, want[:len(want)-1]) || len(file.Times) != len(want)-1 {
			t.Errorf("%s: %d of %d pictures", name, len(file.Frames), len(want))
		}
		// A film of one picture that is not whole is none.
		if name == "raw.avi" {
			if _, err := open(content[:want[0].Offset+want[0].Size/2]); !errors.Is(err, ErrDamaged) {
				t.Error(err)
			}
		}
	}
}

// Numbers from the examples in ITU-T H.264, table 9-1 and 9-3.
func TestNumbersOfVariableLength(t *testing.T) {
	in := &bitReader{from: []byte{0b1_010_011_0, 0b0100_0010, 0b1_1_010_011, 0b00100_000}}
	var got []int64
	for range 5 {
		got = append(got, int64(in.unsigned()))
	}
	for range 4 {
		got = append(got, int64(in.signed()))
	}
	if want := []int64{0, 1, 2, 3, 4, 0, 1, -1, 2}; !slices.Equal(got, want) || in.isOver {
		t.Errorf("%v", got)
	}
	if in.unsigned(); !in.isOver {
		t.Error("the end was not noticed")
	}
}
