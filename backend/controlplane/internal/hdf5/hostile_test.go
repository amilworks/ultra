package hdf5

import (
	"bytes"
	"context"
	"errors"
	"math/rand/v2"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// errTooLarge is what a caller's Blocks answers if a piece is too large for it.
var errTooLarge = errors.New("the piece is too large")

// modest keeps nothing, and refuses large pieces.
type modest struct{}

func (modest) Get(ctx context.Context, _, size int64, unpack func(context.Context) ([]byte, error)) ([]byte, error) {
	if size > 1<<20 {
		return nil, errTooLarge
	}
	return unpack(ctx)
}

// lookAround opens a file that may be broken, and reads everything that is in it, but only the first and the
// last corner of the data sets. It returns the first error. As nearly each change makes a checksum wrong,
// they can be ignored.
func lookAround(data []byte, ignoresChecksums bool) error {
	ctx, source := context.Background(), bytes.NewReader(data)
	file := &File{
		source: until{ctx, source}, size: int64(len(data)), groups: map[int64][]link{}, ignoresChecksums: ignoresChecksums,
	}
	if err := file.open(); err != nil {
		return err
	}
	root, err := file.Tree()
	if err != nil {
		return err
	}
	var first error
	keep := func(err error) bool {
		if first == nil {
			first = err
		}
		return err == nil
	}
	root.all(func(node *Node) {
		values, err := node.Attributes()
		keep(err)
		for _, value := range values {
			value.Numbers()
			_, err := value.Texts()
			keep(err)
			_, err = value.Object()
			keep(err)
		}
		if !node.IsDataset() {
			return
		}
		_, err = node.Value()
		keep(err)
		dataset, err := node.Dataset()
		if !keep(err) || !keep(dataset.Find(file)) {
			return
		}
		rank := len(dataset.Shape)
		start, corner, size := make([]int64, rank), make([]int64, rank), make([]int64, rank)
		for axis, length := range dataset.Shape {
			if length == 0 {
				return
			}
			size[axis] = 1
			if axis >= rank-3 {
				size[axis] = min(length, 9)
			}
			corner[axis] = length - size[axis]
		}
		count, _ := product(size...)
		into := make([]byte, count*dataset.Number.Bytes())
		for _, place := range [][]int64{start, corner} {
			box := Box{place, size, stepsOf(size, dataset.Number.Bytes())}
			keep(dataset.Read(ctx, source, int64(len(data)), box, into, modest{}))
		}
	})
	return first
}

// isKnown reports whether an error is one of those that a broken file may give.
func isKnown(err error) bool { return err == nil || isAbout(err) || errors.Is(err, errTooLarge) }

// allocated is how many bytes a function takes from memory.
func allocated(run func()) uint64 {
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	run()
	runtime.ReadMemStats(&after)
	return after.TotalAlloc - before.TotalAlloc
}

func TestBrokenFilesNeitherCrashNorNeedMuchMemory(t *testing.T) {
	random := rand.New(rand.NewPCG(1, 2))
	for name, whole := range examples(t) {
		if err := lookAround(whole, false); err != nil && !strings.Contains(err.Error(), "elements of class") {
			t.Errorf("%s: %v", name, err)
		}
		usual := allocated(func() { _ = lookAround(whole, true) })
		count := 300
		if len(whole) > 100_000 {
			count = 30 // These have hundreds of data sets.
		}
		for range count {
			file := spoiled(random, whole)
			var err error
			// What a broken file can ask for at most are the places of the pieces, and a list that goes round
			// in circles.
			if used := allocated(func() { err = lookAround(file, true) }); used > 2*usual+400<<20 {
				t.Errorf("%s: %d bytes were allocated, not %d", name, used, usual)
			}
			if !isKnown(err) {
				t.Errorf("%s: the error is %v", name, err)
			}
		}
	}
}

func TestFilesThatEndTooEarly(t *testing.T) {
	for name, whole := range examples(t) {
		for end := range min(len(whole), 2500) {
			if err := lookAround(whole[:end], true); err == nil || !isKnown(err) {
				t.Fatalf("%s: the first %d bytes give %v", name, end, err)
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
		for range 20 {
			number := little.AppendUint64(nil, wild[random.IntN(len(wild))])
			copy(file[random.IntN(len(file)):], number[:4+4*random.IntN(2)])
		}
	case 2: // something at the place of something else
		for range 20 {
			length := 1 + random.IntN(12)
			copy(file[random.IntN(len(file)-length):], file[random.IntN(len(file)-length):][:length])
		}
	default:
		for range 1 + random.IntN(100) {
			file[random.IntN(len(file))] = byte(random.Uint32())
		}
	}
	return file
}

func TestReadingEndsWithItsContext(t *testing.T) {
	data := examples(t)["latest"]
	file, root := opened(t, data)
	dataset := must(root.at("packed/gzip u2").Dataset())
	if err := dataset.Find(file); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	box := Box{make([]int64, 3), []int64{1, 1, 1}, []int64{2, 2, 2}}
	err := dataset.Read(ctx, bytes.NewReader(data), int64(len(data)), box, make([]byte, 2), kept{})
	is(t, "the error of reading", err, context.Canceled)
	_, err = Open(ctx, bytes.NewReader(data), int64(len(data)))
	is(t, "the error of opening", err, context.Canceled)

	// If somebody gives up while a piece is read, nobody unpacks it.
	ctx, cancel = context.WithCancel(context.Background())
	err = dataset.Read(ctx, &abandoned{bytes.NewReader(data), cancel}, int64(len(data)), box, make([]byte, 2), nil)
	is(t, "the error of unpacking", err, context.Canceled)
}

// abandoned is a file that somebody no longer wants to read once a part of it is there.
type abandoned struct {
	*bytes.Reader
	giveUp func()
}

func (source *abandoned) ReadAt(into []byte, at int64) (int, error) {
	defer source.giveUp()
	return source.Reader.ReadAt(into, at)
}

// A small file can lead to the same place again and again, and say that there is any number of something.
// It must get neither much memory nor much time for that.
func TestWhatAFileCannotAskFor(t *testing.T) {
	const megabyte = 1 << 20
	many, long := make([]link, megabyte), strings.Repeat("x", 8000)
	repeated := func(once func(file *File) error) func(*File) error {
		return func(file *File) error {
			for range 2 * maxStructure / megabyte {
				if err := once(file); err != nil {
					return err
				}
			}
			return nil
		}
	}
	for what, test := range map[string]struct {
		read func(file *File) error
		want error
	}{
		"texts without a size": {func(*File) error {
			value := Value{elements: elements{class: classText}}
			return value.fill([]int64{1 << 40}, nil)
		}, ErrDamaged},
		"the same long name for each link": {func(file *File) error {
			node := append([]byte("SNOD\x01\x00\xff\xff"), make([]byte, 0xffff*40)...)
			file.source.source, file.size = bytes.NewReader(node), int64(len(node))
			_, err := file.tableNode(0, append(bytes.Repeat([]byte("x"), megabyte), 0))
			return err
		}, ErrUnsupported},
		"many links that lead to a large group": {repeated(func(file *File) error {
			file.groups[0] = many
			_, err := file.follow(&Object{file: file}, link{at: nowhere, path: "nothing"}, 0)
			return err
		}), ErrUnsupported},
		"a long name that many others are nearly like": {repeated(func(file *File) error {
			file.groups[0] = slices.Repeat([]link{{name: long + "x"}}, len(long))
			_, err := file.follow(&Object{file: file}, link{at: nowhere, path: long + "y"}, 0)
			return err
		}), ErrUnsupported},
		"a path that goes nowhere for long": {repeated(func(file *File) error {
			_, err := file.follow(&Object{file: file}, link{at: nowhere, path: strings.Repeat("./", megabyte/2)}, 0)
			return err
		}), ErrUnsupported},
		"the same object of a heap": {func(file *File) error {
			heap := &heap{
				file: file, offsetBytes: 4, sizeBytes: 3, columns: 4, first: megabyte, largest: megabyte,
				blocks: map[int64][]byte{0: make([]byte, megabyte)},
			}
			return repeated(func(*File) error {
				_, err := heap.object([]byte{0, 0, 0, 0, 0, 0xff, 0xff, 0x0f})
				return err
			})(file)
		}, ErrUnsupported},
		"many groups with the same links": {func(file *File) error {
			// Each has a name of one letter, and leads to another file.
			entry := message{kind: messageLink, data: []byte{1, 8, 64, 1, 'x', 0, 0}}
			for at := range int64(2 * maxStructure / linkBytes / maxLinks) {
				group := &Object{file: file, at: at, messages: slices.Repeat([]message{entry}, maxLinks)}
				if links, err := file.links(group); err != nil || len(links) != maxLinks {
					return err
				}
			}
			return nil
		}, ErrUnsupported},
		"a few numbers in large pieces": {func(file *File) error {
			nowhere := bytes.Repeat([]byte{0xff}, 8)
			object := &Object{file: file, messages: []message{
				{kind: messageSpace, data: slices.Concat([]byte{2, 2, 0, 1}, little.AppendUint64(nil, 9), little.AppendUint64(nil, 1))},
				{kind: messageType, data: []byte{0x10, 0, 0, 0, 1, 0, 0, 0, 0, 0, 8, 0}},
				{kind: messageFilters, data: []byte{2, 1, 1, 0, 0, 0, 0, 0}},
				{kind: messageLayout, data: slices.Concat([]byte{3, 2, 3}, nowhere, []byte{1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0})},
			}}
			dataset := must(object.Dataset())
			if _, piece := dataset.Packed(); piece != 16*megabyte || !slices.Equal(dataset.counts(), []int64{9, 1}) {
				return errors.New("the data set is another one")
			}
			_, err := object.Value()
			return err
		}, ErrUnsupported},
		"messages without content": {func(file *File) error {
			header := append([]byte("OHDR\x02\x02"), little.AppendUint32(nil, 16*megabyte)...)
			header = append(header, make([]byte, 16*megabyte+checksumBytes)...)
			file.source.source, file.size, file.ignoresChecksums = bytes.NewReader(header), int64(len(header)), true
			_, err := file.object(0)
			return err
		}, ErrUnsupported},
		"many data sets with many pieces": {repeated(func(file *File) error {
			huge := Dataset{Shape: []int64{1 << 59}, layout: layout{kind: chunked, chunk: []int64{1}, at: nowhere}}
			if err := huge.Find(file); !errors.Is(err, ErrUnsupported) {
				return errors.New("there is no error for 2^59 pieces")
			}
			large := Dataset{Shape: []int64{maxChunks / 2}, layout: layout{kind: chunked, chunk: []int64{1}, at: nowhere}}
			return large.Find(file)
		}), ErrUnsupported},
		"more filters than there can be": {func(file *File) error {
			cursor := &cursor{file: file, data: append([]byte{2, 33}, make([]byte, 1000)...)}
			cursor.filters()
			return cursor.err
		}, ErrDamaged},
	} {
		file := &File{source: until{ctx: context.Background()}, placeBytes: 8, lengthBytes: 8, groups: map[int64][]link{}}
		var err error
		if used := allocated(func() { err = test.read(file) }); used > 8*maxStructure {
			t.Errorf("%s: %d bytes were allocated", what, used)
		}
		if !errors.Is(err, test.want) {
			t.Errorf("%s: the error is %v", what, err)
		}
	}
}

func TestPathsThatAreTooLong(t *testing.T) {
	file, whole := opened(t, examples(t)["latest"])
	at := whole.at("types/one").Object.at
	file.groups[file.root] = []link{
		{name: strings.Repeat("x", maxPath), at: at}, {name: strings.Repeat("y", maxPath-1), at: at},
	}
	root := must(file.Tree())
	is(t, "how many objects are found", len(root.Children), 1)
	is(t, "the length of the path", len(root.Children[0].Path), maxPath)
	is(t, "that something is missing", root.IsIncomplete, true)
}

func TestNumbersThatAreElsewhere(t *testing.T) {
	dataset := &Dataset{Shape: []int64{4}, Number: samples.Uint8, elements: elements{bytes: 1}, layout: layout{kind: elsewhere}}
	if err := dataset.Find(nil); !errors.Is(err, ErrUnsupported) {
		t.Errorf("to look for them gives %v", err)
	}
	box := Box{First: []int64{0}, Size: []int64{4}, Steps: []int64{1}}
	is(t, "the error of who reads them", dataset.Read(context.Background(), nil, 0, box, make([]byte, 4), nil), errNotFound)
}

func TestWrongBoxes(t *testing.T) {
	data := examples(t)["latest"]
	file, root := opened(t, data)
	dataset := must(root.at("packed/gzip u2").Dataset()) // of the shape 5, 13, 11
	read := func(first, size, steps []int64, bytesOf int) error {
		return dataset.Read(context.Background(), bytes.NewReader(data), int64(len(data)), Box{first, size, steps}, make([]byte, bytesOf), kept{})
	}
	one := []int64{1, 1, 1}
	is(t, "the error before Find", read(one, one, []int64{2, 2, 2}, 2), errNotFound)
	if err := dataset.Find(file); err != nil {
		t.Fatal(err)
	}
	is(t, "the error of a right box", read(one, []int64{2, 3, 4}, []int64{24, 8, 2}, 48), nil)
	for name, err := range map[string]error{
		"an axis is missing":         read(one[:2], one[:2], one[:2], 2),
		"nothing is wanted":          read(one, []int64{1, 0, 1}, []int64{2, 2, 2}, 0),
		"it begins before the start": read([]int64{0, -1, 0}, one, []int64{2, 2, 2}, 2),
		"it ends behind the end":     read([]int64{0, 12, 0}, []int64{1, 2, 1}, []int64{2, 2, 2}, 4),
		"the buffer is too small":    read(one, []int64{2, 3, 4}, []int64{24, 8, 2}, 46),
		"the buffer is too large":    read(one, []int64{2, 3, 4}, []int64{24, 8, 2}, 50),
		"the numbers overlap":        read(one, []int64{2, 3, 4}, []int64{24, 2, 2}, 48),
		"there are gaps":             read(one, []int64{2, 1, 1}, []int64{4, 2, 2}, 4),
	} {
		is(t, name, err, errBox)
	}
}

func TestTextsWithWrongLengths(t *testing.T) {
	_, root := opened(t, examples(t)["latest"])
	value := root.Child("attributes").attribute("text")
	for name, test := range map[string]struct {
		at    int
		bytes string
		want  string // or empty if there is none
	}{
		"longer than its room":  {0, "\xff\xff\xff\xff", "häl lo"},
		"shorter than its room": {0, "\x04\x00\x00\x00", "häl"},
		"of no length":          {0, "\x00\x00\x00\x00", ""},
		"nowhere":               {4, "\xff\xff\xff\xff\xff\xff\xff\xff", ""},
	} {
		changed := value
		changed.data = bytes.Clone(value.data)
		copy(changed.data[test.at:], test.bytes)
		texts, err := changed.Texts()
		is(t, "a text "+name, texts, []string{test.want})
		is(t, "the error of a text "+name, err, nil)
	}
	for name, at := range map[string]int{"in another heap": 4, "with another number": 12} {
		changed := value
		changed.data = bytes.Clone(value.data)
		changed.data[at] += 8
		if _, err := changed.Texts(); !errors.Is(err, ErrDamaged) {
			t.Errorf("a text %s gives %v", name, err)
		}
	}
}

func FuzzFile(f *testing.F) {
	for _, file := range examples(f) {
		f.Add(file, true)
	}
	f.Fuzz(func(t *testing.T, file []byte, ignoresChecksums bool) {
		start := time.Now()
		if err := lookAround(file, ignoresChecksums); !isKnown(err) {
			t.Fatal(err)
		}
		if took := time.Since(start); took > 20*time.Second {
			t.Fatalf("it took %v", took)
		}
	})
}
