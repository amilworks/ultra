package hdf5

import (
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"
)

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

// examples are the files that testdata/make.py has written, one for each version of the format.
func examples(t testing.TB) map[string][]byte {
	files := map[string][]byte{}
	names, err := filepath.Glob("testdata/*.h5.gz")
	if err != nil || len(names) == 0 {
		t.Fatal("there are no files")
	}
	for _, name := range names {
		packed := must(os.Open(name))
		files[strings.TrimSuffix(filepath.Base(name), ".h5.gz")] = must(io.ReadAll(must(gzip.NewReader(packed))))
		packed.Close()
	}
	return files
}

func opened(t testing.TB, data []byte) (*File, *Node) {
	t.Helper()
	file, err := Open(context.Background(), bytes.NewReader(data), int64(len(data)))
	if err != nil {
		t.Fatal(err)
	}
	root, err := file.Tree()
	if err != nil {
		t.Fatal(err)
	}
	return file, root
}

// all calls visit for each object of a file.
func (node *Node) all(visit func(*Node)) {
	visit(node)
	for _, child := range node.Children {
		child.all(visit)
	}
}

func (node *Node) at(path string) *Node {
	for name := range strings.SplitSeq(path, "/") {
		if node = node.Child(name); node == nil {
			panic("there is no " + path)
		}
	}
	return node
}

func (node *Node) attribute(name string) Value {
	for _, value := range must(node.Attributes()) {
		if value.Name == name {
			return value
		}
	}
	panic("there is no attribute " + name)
}

func names(node *Node) []string {
	var names []string
	for _, child := range node.Children {
		names = append(names, child.Name)
	}
	return names
}

// numbers reads all of a data set.
func numbers(file []byte, dataset *Dataset) ([]byte, error) {
	count, _ := product(dataset.Shape...)
	into := make([]byte, count*dataset.Number.Bytes())
	box := Box{make([]int64, len(dataset.Shape)), dataset.Shape, stepsOf(dataset.Shape, dataset.Number.Bytes())}
	return into, dataset.Read(context.Background(), bytes.NewReader(file), int64(len(file)), box, into, nil)
}

func TestEveryNumberIsTheOneThatH5pyReads(t *testing.T) {
	for name, data := range examples(t) {
		t.Run(name, func(t *testing.T) {
			file, root := opened(t, data)
			count := 0
			root.all(func(node *Node) {
				if !node.IsDataset() {
					return
				}
				count++
				dataset, err := node.Dataset()
				if err == nil {
					err = dataset.Find(file)
				}
				if err != nil {
					t.Errorf("%s: %v", node.Path, err)
					return
				}
				got, err := numbers(data, dataset)
				sum := sha256.Sum256(got)
				if want := must(node.attribute("sha256").Texts())[0]; err != nil || hex.EncodeToString(sum[:]) != want {
					t.Errorf("%s has other numbers, or an error: %v", node.Path, err)
				}
			})
			is(t, "the number of data sets", float64(count), root.attribute("data sets").Numbers()[0])
		})
	}
}

func TestBoxes(t *testing.T) {
	random := rand.New(rand.NewPCG(1, 2))
	for name, data := range examples(t) {
		file, root := opened(t, data)
		root.all(func(node *Node) {
			if !node.IsDataset() {
				return
			}
			dataset := must(node.Dataset())
			if err := dataset.Find(file); err != nil {
				t.Fatal(err)
			}
			whole := must(numbers(data, dataset))
			for range 20 {
				box, bytesOf := randomBox(random, dataset)
				into := make([]byte, bytesOf)
				if err := dataset.Read(context.Background(), bytes.NewReader(data), int64(len(data)), box, into, kept{}); err != nil {
					t.Fatalf("%s: %s: %v", name, node.Path, err)
				}
				if !bytes.Equal(into, picked(whole, dataset, box, bytesOf)) {
					t.Fatalf("%s: %s: the box %v has other numbers", name, node.Path, box)
				}
			}
		})
	}
}

// randomBox returns a box whose axes go into the buffer in any order.
func randomBox(random *rand.Rand, dataset *Dataset) (Box, int64) {
	rank := len(dataset.Shape)
	box := Box{make([]int64, rank), make([]int64, rank), make([]int64, rank)}
	for axis, length := range dataset.Shape {
		box.Size[axis] = 1 + random.Int64N(min(length, 300))
		box.First[axis] = random.Int64N(length - box.Size[axis] + 1)
	}
	bytes := dataset.Number.Bytes()
	for _, axis := range random.Perm(rank) {
		box.Steps[axis] = bytes
		bytes *= box.Size[axis]
	}
	return box, bytes
}

// picked takes a box out of all the numbers, one after the other.
func picked(whole []byte, dataset *Dataset, box Box, bytes int64) []byte {
	element := dataset.Number.Bytes()
	steps := stepsOf(dataset.Shape, element)
	into := make([]byte, bytes)
	position := make([]int64, len(box.Size))
	for {
		var from, to int64
		for axis, index := range position {
			from += (box.First[axis] + index) * steps[axis]
			to += index * box.Steps[axis]
		}
		copy(into[to:][:element], whole[from:])
		axis := len(position) - 1
		for ; axis >= 0; axis-- {
			if position[axis]++; position[axis] < box.Size[axis] {
				break
			}
			position[axis] = 0
		}
		if axis < 0 {
			return into
		}
	}
}

// kept keeps everything.
type kept map[int64][]byte

func (kept kept) Get(ctx context.Context, at, size int64, unpack func(context.Context) ([]byte, error)) ([]byte, error) {
	if data, ok := kept[at]; ok {
		return data, nil
	}
	data, err := unpack(ctx)
	kept[at] = data
	return data, err
}

func TestTypes(t *testing.T) {
	for name, data := range examples(t) {
		_, root := opened(t, data)
		if root.Child("types") == nil {
			continue
		}
		for path, want := range map[string]string{
			"types/little u1": "uint8", "types/big i1": "int8", "types/little u2": "uint16", "types/big i2": "int16",
			"types/little u4": "uint32", "types/big i4": "int32", "types/little u8": "uint64", "types/big i8": "int64",
			"types/little f2": "float32", "types/big f2": "float32", "types/big f4": "float32", "types/little f8": "float64",
			"types/truth": "int8", "types/words": "uint16",
		} {
			dataset := must(root.at(path).Dataset())
			is(t, name+": the type of "+path, dataset.Number.String(), want)
			is(t, name+": "+path+" having names", dataset.IsNamed, path == "types/truth" || path == "types/words")
		}
		is(t, "the shape of a single number", must(root.at("types/one").Dataset()).Shape, []int64{})
		shape, bytes := must(root.at("packed/all f8").Dataset()).Packed()
		is(t, "the shape of packed pieces", shape, []int64{2, 5, 11})
		is(t, "the size of packed pieces", bytes, int64(2*5*11*8))
		shape, _ = must(root.at("index/grows along both").Dataset()).Packed()
		is(t, "the shape of others", shape, []int64(nil))
	}
}

func TestHalvesOfNumbers(t *testing.T) {
	for bits := range 1 << 16 {
		sign, exponent, mantissa := 1-2*float64(bits>>15), bits>>10&31, float64(bits&1023)
		want := sign * math.Ldexp(1024+mantissa, exponent-25)
		switch {
		case exponent == 0:
			want = sign * math.Ldexp(mantissa, -24)
		case exponent == 31 && mantissa == 0:
			want = math.Inf(int(sign))
		case exponent == 31:
			want = math.NaN()
		}
		got := float64(half(uint16(bits)))
		if got != want && !(math.IsNaN(got) && math.IsNaN(want)) || math.Signbit(got) != (bits>>15 == 1) {
			t.Fatalf("%#x is %v, not %v", bits, got, want)
		}
	}
}

func TestTree(t *testing.T) {
	for name, data := range examples(t) {
		file, root := opened(t, data)
		if root.Child("links") == nil {
			continue
		}
		// It is found under the first name that leads to it.
		is(t, name+": a group that keeps its order", names(root.at("links/the same")), []string{"zinc", "iron", "nickel"})
		is(t, name+": a large group that keeps its order", names(root.Child("many ordered")),
			[]string{"zinc", "iron", "nickel", "copper", "lead", "gold", "silver", "tin", "cobalt", "argon", "neon"})
		many := names(root.Child("many"))
		is(t, name+": the number of groups", len(many), 150)
		is(t, name+": the first and the last one", []string{many[0], many[149]}, []string{"a long name with the number 000", "a long name with the number 149"})
		is(t, name+": many groups being in order", slices.IsSorted(many), true)
		// What has been found before is not found again, and nothing leads out of the file.
		is(t, name+": the links", names(root.Child("links")), []string{"the same", "to a later one"})
		is(t, name+": the path of an object", root.Child("links").Child("the same").Path, "/links/the same")
		is(t, name+": the number behind a link", must(root.at("links/to a later one").Value()).Numbers(), []float64{5})
		is(t, name+": the order of the first group", names(root)[:3], []string{"attributes", "compact", "index"})
		links := must(file.links(root.Child("links").Object))
		is(t, name+": the number of links", len(links), 7)
		is(t, name+": the longest name", links[6].name, strings.Repeat("x", 255))
		for i, group := range root.Child("z lengths").Children {
			texts := must(group.attribute(strings.Repeat("n", 150)).Texts())
			is(t, name+": the attribute of group "+strconv.Itoa(i), texts, []string{strings.Repeat("t", must(strconv.Atoi(group.Name)))})
		}
		is(t, name+": the number of groups with an attribute", len(root.Child("z lengths").Children), 59)
	}
}

// What cannot be read is left out. Its group says so, and everything else is there.
func TestATreeWithSomethingBroken(t *testing.T) {
	data := examples(t)["latest"]
	_, whole := opened(t, data)
	whole.all(func(node *Node) { is(t, "that something is missing in "+node.Path, node.IsIncomplete, false) })

	broken := slices.Clone(data)
	broken[whole.at("many ordered/iron").Object.at]++
	_, root := opened(t, broken)
	is(t, "that something is missing in the first group", root.IsIncomplete, false)
	is(t, "that something is missing there", root.Child("many ordered").IsIncomplete, true)
	is(t, "what is there", names(root.Child("many ordered")), slices.DeleteFunc(
		names(whole.Child("many ordered")), func(name string) bool { return name == "iron" }))
	is(t, "the other groups", names(root), names(whole))
}

func TestAttributes(t *testing.T) {
	for name, data := range examples(t) {
		_, root := opened(t, data)
		values := root.Child("attributes")
		if many := root.Child("many"); values == nil && many != nil {
			is(t, name+": a text", must(many.attribute("text").Texts()), []string{"in a heap"})
		}
		if values == nil {
			continue
		}
		for attribute, want := range map[string][]float64{
			"number": {5}, "numbers": {0, 1, 2, 3, 4, 5}, "big": {1, -2}, "half": {1.5}, "truth": {1}, "largest": {1 << 63},
			"none": {}, "empty": {}, "text": nil, "object": nil, "pair": nil,
		} {
			is(t, name+": "+attribute, values.attribute(attribute).Numbers(), want)
		}
		for attribute, want := range map[string][]string{
			"text": {"häl lo"}, "bytes": {"fixed"}, "texts": {"a", "bcd", ""}, "long": {strings.Repeat("x", 5000)}, "blanks": {"ab"},
			"number": nil, "object": nil, "pair": nil,
		} {
			is(t, name+": "+attribute, must(values.attribute(attribute).Texts()), want)
		}
		is(t, name+": an object", must(values.attribute("object").Object()).at, root.at("links/the same").Object.at)
		is(t, name+": no object", must(values.attribute("number").Object()), (*Object)(nil))

		many := root.Child("many attributes")
		is(t, name+": the number of many attributes", len(must(many.Attributes())), 41) // but not the one that is too long
		is(t, name+": one of many", many.attribute("number 37").Numbers(), []float64{37})
		is(t, name+": a long one of many", must(many.attribute("long").Texts()), []string{strings.Repeat("y", 5000)})
	}
}

// Whoever keeps data sets has to know what they take.
func TestMemory(t *testing.T) {
	is(t, "how many bytes a place has", reflect.TypeFor[place]().Size(), uintptr(16))
	for _, name := range []string{"oldest", "v108", "v110", "latest"} {
		file, root := opened(t, examples(t)[name])
		for path, want := range map[string]int64{
			"compact":         4 * 6 * 4,
			"types/little f8": 0,
			"index/fixed":     16 * 3 * 4,
		} {
			dataset := must(root.at(path).Dataset())
			if err := dataset.Find(file); err != nil {
				t.Fatal(err)
			}
			is(t, name+": what is kept of "+path, dataset.Memory(), want)
		}
	}
}

func TestValuesOfDataSets(t *testing.T) {
	_, root := opened(t, examples(t)["latest"])
	is(t, "a packed value", must(root.at("packed/gzip u2").Value()).Numbers()[:4], []float64{0, 7, 14, 21})
	is(t, "a value with a point in the other order", must(root.at("types/big f2").Value()).Numbers()[:4], []float64{0, 7, 14, 21})
	root.at("types/one").messages = nil
	if _, err := root.at("types/one").Value(); !errors.Is(err, ErrUnsupported) {
		t.Errorf("the error is %v", err)
	}
}

func TestChecksums(t *testing.T) {
	// The first two are from the source of lookup3.
	for text, want := range map[string]uint32{"": 0xdeadbeef, "Four score and seven years ago": 0x17770551} {
		is(t, "the checksum of "+text, checksum([]byte(text)), want)
	}
}
