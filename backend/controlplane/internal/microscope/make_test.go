package microscope

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"unicode/utf16"

	"github.com/klauspost/compress/zlib"
)

// add appends numbers and texts to a file, as they are stored.
func add(file []byte, values ...any) []byte {
	for _, value := range values {
		if text, ok := value.(string); ok {
			value = []byte(text)
		}
		var err error
		if file, err = binary.Append(file, little, value); err != nil {
			panic(err)
		}
	}
	return file
}

// twoBytes is a text in letters of two bytes.
func twoBytes(text string) []byte { return add(nil, utf16.Encode([]rune(text))) }

// tile is a piece that a test puts into a CZI file. If it does not say something else, the tile has
// samples of 8 bits that are not packed, and all of them are 0.
type tile struct {
	at            string // its place along the axes, such as "C1 Z2 M5"
	x, y          int
	width, height int // of what is stored
	factor        int // how many samples of the finest level each stands for, if that is not one
	pixel         int32
	compression   int32
	samples       []byte
	depth         int // how many planes it has, if that is not one
}

// filled returns the tile with the same sample everywhere.
func (tile tile) filled(sample byte) tile {
	tile.samples = bytes.Repeat([]byte{sample}, tile.width*tile.height)
	return tile
}

// entry is the tile as the directory lists it.
func (tile tile) entry(at int) []byte {
	factor := max(tile.factor, 1)
	axes := add(nil, "X\x00\x00\x00", int32(tile.x), int32(tile.width*factor), float32(0), int32(tile.width),
		"Y\x00\x00\x00", int32(tile.y), int32(tile.height*factor), float32(0), int32(tile.height))
	for _, place := range strings.Fields(tile.at) {
		number, err := strconv.ParseInt(place[1:], 10, 32)
		if err != nil {
			panic(err)
		}
		size := int32(1)
		if place[0] == 'Z' {
			size = int32(max(tile.depth, 1))
		}
		axes = add(axes, place[:1]+"\x00\x00\x00", int32(number), size, float32(0), int32(0))
	}
	return add(nil, "DV", tile.pixel, int64(at), int32(0), tile.compression, make([]byte, 6), int32(len(axes)/axisBytes), axes)
}

// segment appends a segment of a CZI file.
func segment(file []byte, name string, content []byte) []byte {
	length := int64(len(content))
	return add(append(append(file, name...), make([]byte, 16-len(name))...), length, length, content)
}

// cziOf makes a CZI file of a description and tiles.
func cziOf(description string, tiles ...tile) []byte {
	const header, place = segmentBytes + 512, segmentBytes + 52
	file := segment(nil, cziFile, make([]byte, header-segmentBytes))
	var entries []byte
	for i, tile := range tiles {
		entry := tile.entry(len(file))
		entries = append(entries, entry...)
		if tile.samples == nil {
			tile = tile.filled(0)
		}
		metadata := strings.Repeat("<METADATA/>", i%3) // so that the samples begin anywhere
		content := add(nil, int32(len(metadata)), int32(0), int64(len(tile.samples)), entry)
		content = append(content, make([]byte, max(0, 256-len(content)))...)
		file = segment(file, cziPiece, add(content, metadata, tile.samples))
	}
	little.PutUint64(file[place:], uint64(len(file)))
	file = segment(file, cziDirectory, add(nil, int32(len(tiles)), make([]byte, 124), entries))
	if description != "" {
		little.PutUint64(file[place+8:], uint64(len(file)))
		text := "<ImageDocument><Metadata>" + description + "</Metadata></ImageDocument>"
		file = segment(file, cziMetadata, add(nil, int32(len(text)), make([]byte, 252), text))
	}
	return file
}

// item is a value of the metadata of an ND2 file. Its kind is that of the value, and []item is a group.
type item struct {
	name  string
	value any
}

// encoded writes values as an ND2 file has them.
func encoded(items ...item) []byte {
	var raw []byte
	for _, entry := range items {
		start := func(kind byte) []byte {
			return add([]byte{kind, byte(len(entry.name) + 1)}, twoBytes(entry.name+"\x00"))
		}
		switch value := entry.value.(type) {
		case bool:
			raw = add(raw, start(nd2Bool), value)
		case int32:
			raw = add(raw, start(nd2Int32), value)
		case uint32:
			raw = add(raw, start(nd2Uint32), value)
		case int64:
			raw = add(raw, start(nd2Int64), value)
		case uint64:
			raw = add(raw, start(nd2Uint64), value)
		case float64:
			raw = add(raw, start(nd2Float64), value)
		case string:
			raw = add(raw, start(nd2Text), twoBytes(value+"\x00"))
		case []byte:
			raw = add(raw, start(nd2Bytes), uint64(len(value)), value)
		case []item:
			inside, before := encoded(value...), start(nd2List)
			raw = add(raw, before, uint32(len(value)), uint64(len(before)+12+len(inside)), inside, make([]byte, 8*len(value)))
		default:
			panic(fmt.Sprintf("no kind for %T", value))
		}
	}
	return raw
}

// recording is what a test puts into an ND2 file. If it does not say something else, a frame is a single
// row of two samples of 8 bits for each channel, and there is one channel.
type recording struct {
	attributes map[string]any // that are not the usual ones
	picture    []item         // what the first frame shows
	experiment []item         // the outermost loop
	frames     map[int][]byte
	gap        int // bytes between the name of a frame and its content, if they are not as in most files
}

// frames makes frames for all numbers up to one. Each sample is ten times the number of the frame, plus its
// place in the frame.
func frames(count, samples int) map[int][]byte {
	made := map[int][]byte{}
	for number := range count {
		for place := range samples {
			made[number] = append(made[number], byte(10*number+place))
		}
	}
	return made
}

func (recording recording) file() []byte {
	attributes := map[string]any{
		"uiWidth": uint32(2), "uiHeight": uint32(1), "uiWidthBytes": uint32(2), "uiComp": uint32(1),
		"uiBpcInMemory": uint32(8), "uiBpcSignificant": uint32(8), "uiSequenceCount": uint32(len(recording.frames)),
		"eCompression": int32(2),
	}
	maps.Copy(attributes, recording.attributes)
	var all []item
	for _, name := range slices.Sorted(maps.Keys(attributes)) {
		if attributes[name] != nil {
			all = append(all, item{name, attributes[name]})
		}
	}
	var file, places []byte
	chunk := func(name string, gap int, content []byte) {
		places = add(places, name, uint64(len(file)), uint64(len(content)))
		file = add(file, uint32(nd2Mark), uint32(len(name)+gap), uint64(len(content)), name, make([]byte, gap), content)
	}
	chunk(nd2Signature, 0, add(nil, "Ver3.0", make([]byte, 58)))
	chunk(nd2Attributes, 3, encoded(item{"SLxImageAttributes", all}))
	chunk(nd2First, 0, encoded(item{"SLxPictureMetadata", recording.picture}))
	if recording.experiment != nil {
		chunk(nd2Experiment, 5, encoded(item{"SLxExperiment", recording.experiment}))
	}
	for _, number := range slices.Sorted(maps.Keys(recording.frames)) {
		name := fmt.Sprintf("%s%d!", nd2FrameName, number)
		gap := recording.gap
		if gap == 0 {
			gap = 4072 - len(name)
		}
		chunk(name, gap, add(nil, float64(number), recording.frames[number]))
	}
	at := len(file)
	places = add(places, nd2MapEnd, uint64(at))
	chunk(nd2MapName, 0, places)
	return add(file, nd2MapEnd, uint64(at))
}

// loop is something that a microscope repeated, with other loops inside of it.
func loop(kind int32, parameters []item, inside ...[]item) []item {
	made := []item{{"eType", kind}, {"uLoopPars", parameters}}
	var next []item
	for _, loop := range inside {
		next = append(next, item{"", loop})
	}
	if next != nil {
		made = append(made, item{"ppNextLevelEx", next})
	}
	return made
}

func count(count int) item { return item{"uiCount", uint32(count)} }

// positions are the places of a stage, by their names.
func positions(names ...string) []item {
	var points []item
	for _, name := range names {
		points = append(points, item{"", []item{{"dPosX", 1.5}, {"dPosName", name}}})
	}
	return []item{count(len(names)), {"Points", points}}
}

// deflate packs bytes as an ND2 file does.
func deflate(raw []byte) []byte {
	var packed bytes.Buffer
	writer := zlib.NewWriter(&packed)
	if _, err := writer.Write(raw); err != nil {
		panic(err)
	}
	if err := writer.Close(); err != nil {
		panic(err)
	}
	return packed.Bytes()
}

// lifOf makes a LIF file of what is inside of its outermost element, and of the samples of the pictures.
func lifOf(version, elements string, blocks ...[]byte) []byte {
	text := twoBytes(`<LMSDataContainerHeader Version="` + version + `"><Element Name="file.lif">` +
		`<Memory Size="0" MemoryBlockID="none"/><Children>` + elements + "</Children></Element></LMSDataContainerHeader>")
	file := add(nil, uint32(lifMark), uint32(5+len(text)), byte(lifStar), uint32(len(text)/2), text)
	for i, block := range blocks {
		name := twoBytes(fmt.Sprintf("block%d", i))
		size := add(nil, uint64(len(block)))
		if version == "1" {
			size = size[:4]
		}
		file = add(file, uint32(lifMark), uint32(6+len(size)+len(name)), byte(lifStar), size, byte(lifStar),
			uint32(len(name)/2), name, block)
	}
	return file
}

// lifImage is a picture in a LIF file, whose samples are in a block.
func lifImage(name string, block int, channels, axes string) string {
	return fmt.Sprintf(`<Element Name="%s"><Data><Image><ImageDescription><Channels>%s</Channels><Dimensions>%s</Dimensions>`+
		`</ImageDescription></Image></Data><Memory Size="1" MemoryBlockID="block%d"/><Children/></Element>`,
		name, channels, axes, block)
}

// lifChannelAt is a channel that begins at a place of the block.
func lifChannelAt(place, bits int, color string) string {
	return fmt.Sprintf(`<ChannelDescription DataType="0" ChannelTag="0" Resolution="%d" LUTName="%s" BytesInc="%d"/>`, bits, color, place)
}

// lifAxisOf is an axis whose samples are one apart, in metres or seconds, and lie some bytes from each
// other.
func lifAxisOf(kind, count, step int) string {
	return fmt.Sprintf(`<DimensionDescription DimID="%d" NumberOfElements="%d" Origin="0" Length="%d" Unit="m" BytesInc="%d"/>`,
		kind, count, count-1, step)
}

func opened(t testing.TB, file []byte) []*Picture {
	t.Helper()
	made, err := Open(context.Background(), bytes.NewReader(file), int64(len(file)))
	if err != nil {
		t.Fatal(err)
	}
	return made.Pictures
}

// only returns the picture of a file that has a single one.
func only(t testing.TB, file []byte) *Picture {
	t.Helper()
	pictures := opened(t, file)
	if len(pictures) != 1 {
		t.Fatalf("there are %d pictures", len(pictures))
	}
	return pictures[0]
}

// refusal opens a file and reads all of its first picture. It returns the first error.
func refusal(file []byte) error {
	made, err := Open(context.Background(), bytes.NewReader(file), int64(len(file)))
	if err == nil {
		_, err = box(made.Pictures[0], 0, [5]int64{}, made.Pictures[0].Size)
	}
	return err
}

// errTooLarge is for pieces that a test does not want to have in memory.
var errTooLarge = errors.New("a piece is too large")

// kept is the simplest thing that keeps pieces. It counts how many were unpacked.
type kept struct {
	pieces map[int64][]byte
	made   int
}

func (kept *kept) Get(
	ctx context.Context, at, size int64, unpack func(context.Context) ([]byte, error),
) ([]byte, error) {
	if piece, ok := kept.pieces[at]; ok {
		return piece, nil
	}
	if size > 16<<20 {
		return nil, errTooLarge
	}
	piece, err := unpack(ctx)
	if err != nil {
		return nil, err
	}
	if kept.pieces == nil {
		kept.pieces = map[int64][]byte{}
	}
	kept.pieces[at] = piece
	kept.made++
	return piece, nil
}

// all reads a whole level.
func all(t testing.TB, picture *Picture, level int) []byte {
	t.Helper()
	size := picture.Size
	size[3], size[4] = picture.Levels[level].Height, picture.Levels[level].Width
	samples, err := box(picture, level, [5]int64{}, size)
	if err != nil && !errors.Is(err, ErrAbsent) {
		t.Fatal(err)
	}
	return samples
}

func box(picture *Picture, level int, first, size [5]int64) ([]byte, error) {
	into := make([]byte, size[0]*size[1]*size[2]*size[3]*size[4]*picture.Number.Bytes())
	for i := range into {
		into[i] = 0xaa // so that samples that are not written are noticed
	}
	return into, picture.Read(context.Background(), level, first, size, into, &kept{})
}

// allocated returns how many bytes some work allocates.
func allocated(work func()) int64 {
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	work()
	runtime.ReadMemStats(&after)
	return int64(after.TotalAlloc - before.TotalAlloc)
}

func testFile(t testing.TB, name string) []byte {
	t.Helper()
	file, err := os.ReadFile(filepath.Join("testdata", name+".czi"))
	if err != nil {
		t.Fatal(err)
	}
	return file
}

// is stops a test if a value is not the one that it should be.
func is(t testing.TB, what string, got, want any) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("%s is %v, not %v", what, got, want)
	}
}
