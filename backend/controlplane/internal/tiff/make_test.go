package tiff

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"maps"
	"reflect"
	"runtime"
	"slices"
	"testing"
)

// sheet is a page that a test puts into a file.
type sheet struct {
	tags     map[uint16]any
	blocks   [][]byte // strips or tiles. One that is nil was never written
	children []sheet  // the directories below it
}

// grey makes a page with samples of 8 bits in a single strip.
func grey(width int, samples ...byte) sheet {
	return sheet{blocks: [][]byte{samples}, tags: map[uint16]any{
		tagWidth: uint32(width), tagHeight: uint32(len(samples) / width),
		tagBits: uint16(8), tagPhotometric: uint16(blackIsZero),
	}}
}

// pixel makes a page with a single pixel, which has some samples side by side.
func pixel(photometric uint16, samples ...byte) sheet {
	page := grey(1, 0).with(map[uint16]any{tagSamples: uint16(len(samples)), tagPhotometric: photometric})
	page.blocks = [][]byte{samples}
	return page
}

// flat makes a page whose samples are all the same.
func flat(width, height int, sample byte) sheet {
	return grey(width, bytes.Repeat([]byte{sample}, width*height)...)
}

// with returns the page with other tags. A value of nil removes one.
func (page sheet) with(tags map[uint16]any) sheet {
	page.tags = maps.Clone(page.tags)
	maps.Copy(page.tags, tags)
	return page
}

func (page sheet) described(text string) sheet {
	return page.with(map[uint16]any{tagDescription: text})
}

func (page sheet) reduced() sheet {
	return page.with(map[uint16]any{tagSubfileType: uint32(1)})
}

// inTile returns the page with its samples in a tile and not in a strip.
func (page sheet) inTile() sheet {
	return page.with(map[uint16]any{tagTileWidth: page.tags[tagWidth], tagTileHeight: page.tags[tagHeight]})
}

// form is how a file is written.
type form struct {
	order interface {
		binary.ByteOrder
		binary.AppendByteOrder
	}
	isBig bool
	gap   int // bytes that lie between the parts of the file
}

var plain = form{order: binary.LittleEndian}

// file writes pages one after the other.
func (form form) file(pages ...sheet) []byte {
	file := []byte("II")
	if form.order.String() == "BigEndian" {
		file = []byte("MM")
	}
	if form.isBig {
		file = form.order.AppendUint16(file, 43)
		file = form.order.AppendUint16(file, 8)
		file = form.order.AppendUint16(file, 0)
	} else {
		file = form.order.AppendUint16(file, 42)
	}
	pointer := len(file)
	file = form.appendPlace(file, 0)
	for _, page := range pages {
		var at int
		file, at = form.appendPage(file, page)
		form.putPlace(file[pointer:], at)
		pointer = len(file) - form.placeBytes()
	}
	return file
}

func (form form) placeBytes() int {
	if form.isBig {
		return 8
	}
	return 4
}

func (form form) appendPlace(file []byte, place int) []byte {
	if form.isBig {
		return form.order.AppendUint64(file, uint64(place))
	}
	return form.order.AppendUint32(file, uint32(place))
}

func (form form) putPlace(file []byte, place int) {
	if form.isBig {
		form.order.PutUint64(file, uint64(place))
	} else {
		form.order.PutUint32(file, uint32(place))
	}
}

// appendPage writes the samples of a page and then its directory. It returns the place of the
// directory, which ends with the place of the next one.
func (form form) appendPage(file []byte, page sheet) ([]byte, int) {
	tags := map[uint16]any{}
	if page.blocks != nil {
		offsets, lengths := make([]uint32, len(page.blocks)), make([]uint32, len(page.blocks))
		for i, block := range page.blocks {
			if block != nil {
				file = append(file, make([]byte, form.gap)...)
				offsets[i], lengths[i] = uint32(len(file)), uint32(len(block))
				file = append(file, block...)
			}
		}
		tags[tagStripOffsets], tags[tagStripBytes] = offsets, lengths
	}
	if page.children != nil {
		places := make([]uint32, len(page.children))
		for i, child := range page.children {
			var at int
			file, at = form.appendPage(file, child)
			places[i] = uint32(at)
		}
		tags[tagChildren] = places
	}
	maps.Copy(tags, page.tags)
	maps.DeleteFunc(tags, func(_ uint16, value any) bool { return value == nil })

	kinds, values := map[uint16]uint16{}, map[uint16][]byte{}
	for tag, value := range tags {
		kinds[tag], values[tag] = form.value(value)
	}
	for _, tag := range slices.Sorted(maps.Keys(tags)) {
		if value := values[tag]; len(value) > form.placeBytes() {
			file = append(file, make([]byte, form.gap)...)
			values[tag] = form.appendPlace(nil, len(file))
			file = append(file, value...)
		}
	}
	file = append(file, make([]byte, form.gap)...)
	at := len(file)
	if form.isBig {
		file = form.order.AppendUint64(file, uint64(len(tags)))
	} else {
		file = form.order.AppendUint16(file, uint16(len(tags)))
	}
	for _, tag := range slices.Sorted(maps.Keys(tags)) {
		_, value := form.value(tags[tag])
		file = form.order.AppendUint16(file, tag)
		file = form.order.AppendUint16(file, kinds[tag])
		file = form.appendPlace(file, len(value)/int(kindBytes[kinds[tag]]))
		file = append(file, values[tag]...)
		file = append(file, make([]byte, form.placeBytes()-len(values[tag]))...)
	}
	return form.appendPlace(file, 0), at
}

// value writes the value of a tag, and returns its kind.
func (form form) value(value any) (kind uint16, bytes []byte) {
	switch value := value.(type) {
	case string:
		return 2, append([]byte(value), 0)
	case []byte:
		return 7, value
	case uint16:
		return 3, form.order.AppendUint16(nil, value)
	case []uint16:
		for _, number := range value {
			bytes = form.order.AppendUint16(bytes, number)
		}
		return 3, bytes
	case uint32:
		return 4, form.order.AppendUint32(nil, value)
	case []uint32:
		for _, number := range value {
			bytes = form.order.AppendUint32(bytes, number)
		}
		return 4, bytes
	case int32:
		return 9, form.order.AppendUint32(nil, uint32(value))
	case uint64:
		return 16, form.order.AppendUint64(nil, value)
	case [2]uint32: // a fraction
		return 5, form.order.AppendUint32(form.order.AppendUint32(nil, value[0]), value[1])
	case [][2]uint32:
		for _, number := range value {
			_, fraction := form.value(number)
			bytes = append(bytes, fraction...)
		}
		return 5, bytes
	}
	panic(fmt.Sprintf("no kind for %T", value))
}

// directoryOf returns the directory of a page in a plain file: how many tags there are, twelve bytes
// for each of them, and the place of the next directory.
func directoryOf(file []byte, page int) []byte {
	directory := file[little.Uint32(file[4:]):]
	end := 2 + 12*int(little.Uint16(directory))
	for ; page > 0; page-- {
		directory = file[little.Uint32(directory[end:]):]
		end = 2 + 12*int(little.Uint16(directory))
	}
	return directory[:end+4]
}

// entryOf returns the bytes for a tag in the directory of a page: its number, the kind of its
// values, how many there are, and the only one or the place of all.
func entryOf(t testing.TB, file []byte, page int, tag uint16) []byte {
	t.Helper()
	for entry := range slices.Chunk(directoryOf(file, page)[2:], 12) {
		if len(entry) == 12 && little.Uint16(entry) == tag {
			return entry
		}
	}
	t.Fatalf("page %d does not have the tag %d", page, tag)
	return nil
}

// opened opens a file that has to be in order.
func opened(t testing.TB, file []byte) *File {
	t.Helper()
	made, err := Open(context.Background(), bytes.NewReader(file), int64(len(file)))
	if err != nil {
		t.Fatal(err)
	}
	return made
}

// refused opens a file and reads all of its first picture. It returns the first error.
func refused(file []byte) error {
	made, err := Open(context.Background(), bytes.NewReader(file), int64(len(file)))
	if err == nil {
		_, err = box(made.Pictures[0], 0, [5]int64{}, made.Pictures[0].Size)
	}
	return err
}

// kept is the simplest thing that keeps blocks. It counts how many were unpacked.
type kept struct {
	blocks map[BlockKey][]byte
	made   int
}

func (kept *kept) Get(
	ctx context.Context, key BlockKey, size int64, decode func(context.Context) ([]byte, error),
) ([]byte, error) {
	if block, ok := kept.blocks[key]; ok {
		return block, nil
	}
	block, err := decode(ctx)
	if err != nil {
		return nil, err
	}
	if int64(len(block)) != size {
		return nil, fmt.Errorf("a block has %d bytes, not %d", len(block), size)
	}
	if kept.blocks == nil {
		kept.blocks = map[BlockKey][]byte{}
	}
	kept.blocks[key] = block
	kept.made++
	return block, nil
}

// all reads a whole level.
func all(t testing.TB, picture *Picture, level int) []byte {
	t.Helper()
	size := picture.Size
	size[3], size[4] = picture.Levels[level].Height, picture.Levels[level].Width
	samples, err := box(picture, level, [5]int64{}, size)
	if err != nil {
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

// firsts returns the first sample of every plane, in the order t c z. Planes that the file does
// not contain give 0.
func firsts(t testing.TB, picture *Picture) []byte {
	t.Helper()
	size := picture.Size
	size[3], size[4] = 1, 1
	samples, err := box(picture, 0, [5]int64{}, size)
	if err != nil && err != ErrAbsent {
		t.Fatal(err)
	}
	return samples
}

// only returns the picture of a file that has a single one.
func only(t testing.TB, file []byte) *Picture {
	t.Helper()
	pictures := opened(t, file).Pictures
	if len(pictures) != 1 {
		t.Fatalf("there are %d pictures", len(pictures))
	}
	return pictures[0]
}

// allocated returns how many bytes some work allocates.
func allocated(work func()) int64 {
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	work()
	runtime.ReadMemStats(&after)
	return int64(after.TotalAlloc - before.TotalAlloc)
}

// inUse returns how many bytes are in use when all that nobody needs any more is gone.
func inUse() int64 {
	var memory runtime.MemStats
	runtime.GC()
	runtime.GC() // what lies in a pool goes with the second one
	runtime.ReadMemStats(&memory)
	return int64(memory.HeapAlloc)
}

// is stops a test if a value is not the one that it should be.
func is(t testing.TB, what string, got, want any) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("%s is %v, not %v", what, got, want)
	}
}
