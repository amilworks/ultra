package tiff

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"math/rand/v2"
	"path/filepath"
	"testing"
)

// lookAround describes and opens a file that may be broken, and reads the first and the last corner of
// every level. It also decodes the first pages, unless they are large. Whatever is wrong has to be one of the
// errors that are known.
func lookAround(t testing.TB, file []byte) {
	t.Helper()
	check := func(err error) {
		if err != nil && !errors.Is(err, ErrDamaged) && !errors.Is(err, ErrUnsupported) && !errors.Is(err, ErrAbsent) {
			t.Fatal(err)
		}
	}
	made, err := Describe(context.Background(), bytes.NewReader(file), int64(len(file)))
	check(err)
	if err == nil {
		if _, err = box(made.Pictures[0], 0, [5]int64{}, [5]int64{1, 1, 1, 1, 1}); !errors.Is(err, ErrUnsupported) {
			t.Fatalf("a file that was only described is read with %v", err)
		}
	}
	for page := range 2 {
		config, err := ImageConfig(context.Background(), bytes.NewReader(file), int64(len(file)), page)
		check(err)
		if err == nil && config.Width*config.Height < 1<<20 {
			_, err = Image(context.Background(), bytes.NewReader(file), int64(len(file)), page)
			check(err)
		}
	}
	made, err = Open(context.Background(), bytes.NewReader(file), int64(len(file)))
	check(err)
	if err != nil {
		return
	}
	for _, picture := range made.Pictures {
		for level := range picture.Levels {
			whole, corner := picture.Size, [5]int64{}
			whole[3], whole[4] = picture.Levels[level].Height, picture.Levels[level].Width
			for axis, length := range whole {
				if length < 1 {
					t.Fatalf("the size is %v", whole)
				}
				corner[axis] = min(length, 5)
				whole[axis] -= corner[axis]
			}
			_, err = box(picture, level, [5]int64{}, corner)
			check(err)
			_, err = box(picture, level, whole, corner)
			check(err)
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
		wild := []uint32{0, 1, 1<<16 - 1, 1 << 16, 1<<31 - 1, 1 << 31, 1<<32 - 1, uint32(len(file))}
		at := random.IntN(len(file)/2-2) * 2
		binary.LittleEndian.PutUint32(file[at:], wild[random.IntN(len(wild))])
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

func TestBrokenFilesNeitherCrashNorNeedMuchMemory(t *testing.T) {
	names, err := filepath.Glob("testdata/*.tif")
	if err != nil || len(names) == 0 {
		t.Fatal("there are no files")
	}
	random := rand.New(rand.NewPCG(1, 2))
	for _, name := range names {
		whole := testFile(t, filepath.Base(name[:len(name)-len(".tif")]))
		for range 200 {
			file := spoiled(random, whole)
			if used := allocated(func() { lookAround(t, file) }); used > 50_000_000 {
				t.Errorf("%s: %d bytes were allocated", name, used)
			}
		}
	}
}

func FuzzFile(f *testing.F) {
	for name := range written {
		f.Add(testFile(f, name))
	}
	f.Fuzz(func(t *testing.T, file []byte) { lookAround(t, file) })
}
