package storedzip

import (
	"archive/zip"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"slices"
	"testing"
	"testing/iotest"
	"time"
)

var testTime = time.Date(2026, 3, 4, 5, 6, 8, 0, time.UTC)

// testContent is a file in memory. A large one has only zeros, which take no room.
type testContent struct {
	io.ReaderAt
	isOpen *int
}

func (content testContent) Close() error {
	*content.isOpen--
	return nil
}

type testZeros int64

func (zeros testZeros) ReadAt(to []byte, at int64) (int, error) {
	count := min(int64(len(to)), int64(zeros)-at)
	clear(to[:count])
	if count < int64(len(to)) {
		return int(count), io.EOF
	}
	return int(count), nil
}

// testFiles are files by their names. opened counts how often each was opened.
type testFiles struct {
	files    []File
	contents map[string][]byte
	opened   map[string]int
	isOpen   int
}

func newTestFiles(sizes map[string]int) *testFiles {
	test := &testFiles{contents: map[string][]byte{}, opened: map[string]int{}}
	for name, size := range sizes {
		content := make([]byte, size)
		for at := range content {
			content[at] = byte(at*7 + at>>8 + len(name))
		}
		test.contents[name] = content
		test.files = append(test.files, File{Name: name, Size: int64(size)})
	}
	slices.SortFunc(test.files, func(a, b File) int { return bytes.Compare([]byte(a.Name), []byte(b.Name)) })
	return test
}

func (test *testFiles) open(file File) (Content, error) {
	test.opened[file.Name]++
	content, ok := test.contents[file.Name]
	if !ok {
		return nil, fmt.Errorf("%s is gone", file.Name)
	}
	test.isOpen++
	return testContent{bytes.NewReader(content), &test.isOpen}, nil
}

func (test *testFiles) archive(t *testing.T) *Archive {
	t.Helper()
	archive, err := New(test.files, testTime)
	if err != nil {
		t.Fatal(err)
	}
	return archive
}

func readAll(t *testing.T, reader *Reader) []byte {
	t.Helper()
	all, err := io.ReadAll(reader)
	if err != nil {
		t.Fatal(err)
	}
	if err := reader.Close(); err != nil {
		t.Fatal(err)
	}
	return all
}

func TestTheLibraryReadsWhatWasLaidOut(t *testing.T) {
	test := newTestFiles(map[string]int{
		"s.zarr/.zattrs": 10, "s.zarr/0/0.0": bufferSize, "s.zarr/0/0.1": bufferSize + 1, "s.zarr/0/1.0": 0,
		"s.zarr/0/1.1": 3*bufferSize + 5, "s.zarr/grün": 77,
	})
	archive := test.archive(t)
	all := readAll(t, archive.Read(t.Context(), test.open))
	if int64(len(all)) != archive.Size() {
		t.Fatalf("%d bytes, %d were announced", len(all), archive.Size())
	}
	if test.isOpen != 0 {
		t.Errorf("%d files are still open", test.isOpen)
	}
	read, err := zip.NewReader(bytes.NewReader(all), int64(len(all)))
	if err != nil {
		t.Fatal(err)
	}
	for index, entry := range read.File {
		want := test.files[index]
		if entry.Name != want.Name || entry.NonUTF8 || entry.Mode() != 0o644 || !entry.Modified.Equal(testTime) {
			t.Errorf("entry %d is %q %v %v, want %q", index, entry.Name, entry.Mode(), entry.Modified, want.Name)
		}
		file, err := entry.Open()
		if err != nil {
			t.Fatal(err)
		}
		// This compares the checksum, too.
		if content, err := io.ReadAll(file); err != nil || !bytes.Equal(content, test.contents[want.Name]) {
			t.Errorf("%s has %d bytes and the error %v", want.Name, len(content), err)
		}
	}
	if len(read.File) != len(test.files) {
		t.Errorf("%d entries, want %d", len(read.File), len(test.files))
	}
}

// The reader keeps to the rules that http.ServeContent relies on.
func TestAReaderIsLikeAFile(t *testing.T) {
	test := newTestFiles(map[string]int{"a": 5, "b": 0, "c": 900, "d": 31})
	archive := test.archive(t)
	all := readAll(t, archive.Read(t.Context(), test.open))
	if err := iotest.TestReader(archive.Read(t.Context(), test.open), all); err != nil {
		t.Error(err)
	}
}

func TestEveryPlaceCanBeTheFirst(t *testing.T) {
	test := newTestFiles(map[string]int{"a": 5, "b": 0, "c": bufferSize + 40, "d": 31})
	all := readAll(t, test.archive(t).Read(t.Context(), test.open))
	places := []int{0, 1, 29, 30, 31, 35, 36, 66, 67, 97, 98, 98 + bufferSize, len(all) - 1, len(all)}
	for at := len(all) - 400; at < len(all); at += 3 {
		places = append(places, at)
	}
	for _, at := range places {
		// Each archive knows no checksum yet, as after a restart of the server.
		reader := test.archive(t).Read(t.Context(), test.open)
		if _, err := reader.Seek(int64(at), io.SeekStart); err != nil {
			t.Fatal(err)
		}
		if got := readAll(t, reader); !bytes.Equal(got, all[at:]) {
			t.Errorf("from byte %d on: %d bytes, want %d", at, len(got), len(all)-at)
		}
	}
}

// Sizes and places beyond 4 GiB lie behind the names. The large file here has only zeros, and its checksum
// is said to be known, so that nobody reads it.
func TestLargeSizesNeed64Bits(t *testing.T) {
	const large = 1<<32 + 9
	files := []File{{"small", 3}, {"large", large}, {"behind", 4}}
	archive, err := New(files, testTime)
	if err != nil {
		t.Fatal(err)
	}
	archive.learn(1, sum{value: 7, upTo: large})
	isOpen := 0
	reader := testAt{archive.Read(t.Context(), func(file File) (Content, error) {
		isOpen++
		return testContent{testZeros(file.Size), &isOpen}, nil
	})}
	read, err := zip.NewReader(reader, archive.Size())
	if err != nil {
		t.Fatal(err)
	}
	place := int64(0)
	for index, entry := range read.File {
		if entry.Name != files[index].Name || int64(entry.UncompressedSize64) != files[index].Size {
			t.Errorf("entry %d is %q with %d bytes", index, entry.Name, entry.UncompressedSize64)
		}
		place += localLength(files[index])
		if at, err := entry.DataOffset(); err != nil || at != place {
			t.Errorf("%s begins at %d, want %d, %v", entry.Name, at, place, err)
		}
		place += files[index].Size
	}
	// A program that reads from the start on needs the size in front of the file, too.
	behindName := make([]byte, 20)
	if _, err := reader.ReadAt(behindName, localLength(files[0])+3+localHeaderLength+5); err != nil {
		t.Fatal(err)
	}
	if want := "\x01\x00\x10\x00\x09\x00\x00\x00\x01\x00\x00\x00\x09\x00\x00\x00\x01\x00\x00\x00"; string(behindName) != want {
		t.Errorf("in front of the large file: %x", behindName)
	}
	file, err := read.File[2].Open()
	if err != nil {
		t.Fatal(err)
	}
	if content, err := io.ReadAll(file); err != nil || string(content) != "\x00\x00\x00\x00" {
		t.Errorf("behind the large file: %x, %v", content, err)
	}
}

// testAt reads from places, as the library wants to.
type testAt struct{ reader *Reader }

func (at testAt) ReadAt(to []byte, offset int64) (int, error) {
	if _, err := at.reader.Seek(offset, io.SeekStart); err != nil {
		return 0, err
	}
	return io.ReadFull(at.reader, to)
}

func TestMoreThan65535Files(t *testing.T) {
	for _, count := range []int{65534, 65535, 65536, 70000} {
		sizes := map[string]int{}
		for index := range count {
			sizes[fmt.Sprintf("s.zarr/0/%05d", index)] = index % 2
		}
		test := newTestFiles(sizes)
		all := readAll(t, test.archive(t).Read(t.Context(), test.open))
		read, err := zip.NewReader(bytes.NewReader(all), int64(len(all)))
		if err != nil || len(read.File) != count {
			t.Fatalf("%d files: the library finds %d, %v", count, len(read.File), err)
		}
		if has64 := bytes.Contains(all, []byte("PK\x06\x06")); has64 != (count >= 65535) {
			t.Errorf("%d files: a list with 64 bits: %t", count, has64)
		}
	}
}

func TestAFileThatIsGoneEndsTheArchive(t *testing.T) {
	test := newTestFiles(map[string]int{"a": 5, "b": 6, "c": 7})
	delete(test.contents, "b")
	reader := test.archive(t).Read(t.Context(), test.open)
	all, err := io.ReadAll(reader)
	if len(all) != localHeaderLength+1+5 || err == nil || !errors.Is(reader.Err(), err) {
		t.Errorf("%d bytes, %v, %v", len(all), err, reader.Err())
	}
}

func TestAFileThatGotShorterEndsTheArchive(t *testing.T) {
	for name, size := range map[string]int{"small": 100, "large": 2 * bufferSize} {
		test := newTestFiles(map[string]int{name: size})
		test.contents[name] = test.contents[name][:size-1]
		if _, err := io.ReadAll(test.archive(t).Read(t.Context(), test.open)); !errors.Is(err, io.ErrUnexpectedEOF) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestWhoLeavesStopsTheReading(t *testing.T) {
	test := newTestFiles(map[string]int{"a": 5, "b": 3 * bufferSize, "c": 7})
	ctx, leave := context.WithCancel(t.Context())
	reader := test.archive(t).Read(ctx, func(file File) (Content, error) {
		if file.Name == "b" {
			leave()
		}
		return test.open(file)
	})
	if _, err := io.ReadAll(reader); !errors.Is(err, context.Canceled) {
		t.Errorf("the reading ended with %v", err)
	}
	if err := reader.Close(); err != nil || test.isOpen != 0 || test.opened["c"] != 0 {
		t.Errorf("%v, %d files are open, and c was opened %d times", err, test.isOpen, test.opened["c"])
	}
}

// What one download found out about the files, the next one does not read again.
func TestReadersShareTheChecksums(t *testing.T) {
	test := newTestFiles(map[string]int{"a": 5, "b": 3 * bufferSize, "c": 7})
	archive := test.archive(t)
	first := archive.Read(t.Context(), test.open)
	if _, err := io.CopyN(io.Discard, first, 100); err != nil {
		t.Fatal(err)
	}
	clear(test.opened)
	second := archive.Read(t.Context(), test.open)
	if _, err := second.Seek(-40, io.SeekEnd); err != nil {
		t.Fatal(err)
	}
	readAll(t, second)
	if test.opened["a"] != 0 || test.opened["b"] != 0 || test.opened["c"] != 1 {
		t.Errorf("opened again: %v", test.opened)
	}
}

func TestNoArchiveHasANameThatNoneCanHave(t *testing.T) {
	for _, file := range []File{{"", 1}, {string(make([]byte, 65536)), 1}, {"a", -1}} {
		if _, err := New([]File{file}, testTime); err == nil {
			t.Errorf("%.20q with %d bytes", file.Name, file.Size)
		}
	}
	if _, err := New([]File{{"a", 1 << 62}, {"b", 1 << 62}}, testTime); err == nil {
		t.Error("more bytes than can be counted")
	}
}

func TestTheTimeIsOneThatAnArchiveCanHave(t *testing.T) {
	for given, want := range map[time.Time]time.Time{
		testTime.Add(time.Second):                    testTime,
		testTime.In(time.FixedZone("", 7200)):        testTime,
		time.Unix(0, 0):                              time.Date(1980, 1, 1, 0, 0, 0, 0, time.UTC),
		time.Date(2300, 5, 6, 7, 8, 10, 0, time.UTC): time.Date(2107, 5, 6, 7, 8, 10, 0, time.UTC),
	} {
		test := newTestFiles(map[string]int{"a": 1})
		archive, err := New(test.files, given)
		if err != nil {
			t.Fatal(err)
		}
		all := readAll(t, archive.Read(t.Context(), test.open))
		read, err := zip.NewReader(bytes.NewReader(all), int64(len(all)))
		if err != nil {
			t.Fatal(err)
		}
		if got := read.File[0].Modified; !got.Equal(want) {
			t.Errorf("%v became %v, want %v", given, got, want)
		}
	}
}
