package httpapi

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/coarse"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/openapi"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// lensTestLayouts are files whose samples lie in all the ways that are read: strips and tiles, packed
// or not, numbers of all kinds in both orders, colours beside each other and apart, series, mosaics,
// blocks of several planes, and planes that are not there.
func lensTestLayouts(t *testing.T) map[string][]byte {
	t.Helper()
	names, err := filepath.Glob("../tiff/testdata/*.tif")
	if err != nil || len(names) == 0 {
		t.Fatalf("%d files, %v", len(names), err)
	}
	files := map[string][]byte{
		"series.nii": lensTestNifti{
			order: binary.BigEndian, datatype: 4, dims: []int64{21, 13, 9, 2, 2}, samples: lensTestSamples(4 * 21 * 13 * 9 * 2),
		}.write(t, 1),
		"head.mgh": lensTestMgh{kind: 3, size: [4]int32{17, 14, 9, 2}, samples: lensTestSamples(17 * 14 * 9 * 2 * 4)}.write(t),
	}
	stack := testOmeTIFFStackBytes(t, 5, 4, 3, 1, []string{"a"}, make([]uint16, 5*4*3))
	entry := []byte(`<TiffData IFD="1" FirstT="0" FirstZ="1" FirstC="0" PlaneCount="1"/>`)
	files["a plane is missing.ome.tif"] = bytes.Replace(stack, entry, bytes.Repeat([]byte(" "), len(entry)), 1)
	for _, name := range []string{"tiles.czi", "zstd-u1.czi", "positions.nd2", "pictures.lif"} {
		files[name] = lensTestMicroscope(t, name)
	}
	for _, name := range []string{"arrays", "gaps", "imaris", "views"} {
		files[name+".h5"] = lensTestHDF5(t, name)
	}
	for _, name := range names {
		if files[filepath.Base(name)], err = os.ReadFile(name); err != nil {
			t.Fatal(err)
		}
	}
	return files
}

func TestLensFlatChunksHaveTheSamplesOfLevel0(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormats...))
	uploads, err := os.OpenRoot(server.root)
	if err != nil {
		t.Fatal(err)
	}
	defer uploads.Close()
	for name, content := range lensTestLayouts(t) {
		path, err := filepath.Rel(server.root, server.stored(server.upload(name, content)))
		if err != nil {
			t.Fatal(err)
		}
		source := &lensSource{format: lensFormatTIFF, digest: "a digest", uploads: uploads, path: filepath.ToSlash(path)}
		switch filepath.Ext(name) {
		case ".nii":
			source.format = lensFormatNIfTI
		case ".mgh":
			source.format = lensFormatFreeSurfer
		case ".czi", ".nd2", ".lif":
			source.format = filepath.Ext(name)[1:]
		case ".h5":
			source.format = lensFormatHDF5
		}
		file, err := server.engine.openFile(t.Context(), source)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		for i := range file.pictures {
			picture, err := file.picture(t.Context(), i)
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			read := func(level lensLevel) []byte {
				all := make([]byte, lensBoxSize(level.shape)*picture.number.Bytes())
				for index := range lensTestIndices(level.shape, level.chunk) {
					chunk, err := picture.readChunk(t.Context(), level, index)
					if err == nil {
						copyLensTestChunk(t, all, chunk, index, level.shape, level.chunk, picture.number.Bytes())
					} else if !errors.Is(err, errLensAbsent) {
						t.Fatalf("%s, picture %d, chunk %v of %s: %v", name, i, index, level.path, err)
					}
				}
				return all
			}
			want := read(picture.levels(coarse.Average)[0])
			for _, level := range []lensLevel{picture.flat("across/x", 4, 3), picture.flat("across/y", 3, 3)} {
				if !bytes.Equal(read(level), want) {
					t.Errorf("%s, picture %d: %s is not the same as level 0", name, i, level.path)
				}
			}
		}
		_ = file.close()
	}
}

// Whoever looks at a small volume gets all of it at once, and then needs the server no more.
func TestLensOffersFlatChunksWhereTheyPay(t *testing.T) {
	stack := [5]int64{1, 1, 300, 1024, 1024}
	for name, test := range map[string]struct {
		shape    [5]int64
		number   samples.Number
		together int64
		packed   *lensBlock
		want     string
	}{
		"a stack":                        {stack, samples.Uint16, 1, nil, "across/x 8 across/y 8"},
		"32 MiB":                         {[5]int64{1, 1, 64, 512, 512}, samples.Uint16, 1, nil, "across/x 8 across/y 8"},
		"less than 32 MiB":               {[5]int64{1, 1, 63, 512, 512}, samples.Uint16, 1, nil, ""},
		"many small time points":         {[5]int64{900, 1, 63, 512, 512}, samples.Uint16, 1, nil, ""},
		"three small channels":           {[5]int64{1, 3, 22, 512, 512}, samples.Uint16, 1, nil, "across/x 8 across/y 8"},
		"many small channels":            {[5]int64{1, 90, 21, 512, 512}, samples.Uint16, 1, nil, ""},
		"a single plane":                 {[5]int64{1, 1, 1, 30_000, 30_000}, samples.Uint16, 1, nil, ""},
		"colours":                        {[5]int64{1, 3, 300, 1024, 1024}, samples.Uint8, 3, nil, "across/x 5 across/y 5"},
		"numbers of 64 bits":             {stack, samples.Float64, 1, nil, "across/x 2 across/y 2"},
		"colours of 64 bits":             {[5]int64{1, 3, 300, 1024, 1024}, samples.Float64, 3, nil, ""},
		"narrower than a chunk is deep":  {[5]int64{1, 1, 3000, 9000, 5}, samples.Uint8, 1, nil, "across/x 5 across/y 8"},
		"4 GiB":                          {[5]int64{1, 1, 512, 2048, 2048}, samples.Uint16, 1, nil, "across/x 8 across/y 8"},
		"more than 4 GiB":                {[5]int64{1, 1, 513, 2048, 2048}, samples.Uint16, 1, nil, "across/y 8"},
		"strips, together 64 MiB":        {[5]int64{1, 1, 32, 1024, 1024}, samples.Uint16, 1, &lensBlock{1024, 16, 1, 1 << 15}, "across/x 64 across/y 8"},
		"strips, together more":          {[5]int64{1, 1, 33, 1024, 1024}, samples.Uint16, 1, &lensBlock{1024, 16, 1, 1 << 15}, "across/y 8"},
		"strips as high as their images": {[5]int64{1, 1, 33, 1024, 1024}, samples.Uint16, 1, &lensBlock{1024, 1024, 1, 1 << 21}, ""},
		"strips of 100 rows":             {[5]int64{1, 3, 300, 1024, 1024}, samples.Uint8, 3, &lensBlock{1024, 100, 1, 3 * 1024 * 100}, "across/y 25"},
		"strips of 257 rows":             {[5]int64{1, 1, 300, 1024, 1024}, samples.Uint16, 1, &lensBlock{1024, 257, 1, 1 << 20}, ""},
		"tiles of a small stack":         {[5]int64{1, 1, 32, 1024, 1024}, samples.Uint16, 1, &lensBlock{256, 256, 1, 1 << 17}, "across/x 16 across/y 16"},
		"tiles, 192 MiB for a slice":     {[5]int64{1, 1, 384, 1024, 1024}, samples.Uint16, 1, &lensBlock{256, 256, 1, 1 << 17}, "across/x 64 across/y 64"},
		"tiles, more than 192 MiB":       {[5]int64{1, 1, 385, 1024, 1024}, samples.Uint16, 1, &lensBlock{256, 256, 1, 1 << 17}, ""},
		"cubes":                          {stack, samples.Uint16, 1, &lensBlock{64, 64, 64, 1 << 19}, "across/x 16 across/y 16"},
		"cubes of three channels":        {[5]int64{1, 3, 300, 1024, 1024}, samples.Uint8, 1, &lensBlock{64, 64, 64, 3 << 18}, "across/x 16 across/y 16"},
		"deeper blocks than the picture": {stack, samples.Uint16, 1, &lensBlock{128, 128, 1024, 1 << 25}, ""},
	} {
		picture := &lensPicture{number: test.number, together: test.together, packed: test.packed}
		picture.grids = []lensGrid{{shape: test.shape}}
		var got []string
		for _, level := range picture.across() {
			depth := level.chunk[map[string]int{"across/x": 4, "across/y": 3}[level.path]]
			got = append(got, fmt.Sprint(level.path, " ", depth))
			if size := picture.chunkBytes(level.lensGrid); size > lensChunkBytes {
				t.Errorf("%s: a chunk of %s has %d bytes", name, level.path, size)
			}
		}
		if got := strings.Join(got, " "); got != test.want {
			t.Errorf("%s: %q, want %q", name, got, test.want)
		}
	}
}

// Others look at other files, so nothing may be kept that was unpacked for the last slices.
func TestLensUnpacksLittleForWhoeverGoesThroughAStack(t *testing.T) {
	for name, test := range map[string]struct {
		planes, size, width, height, channels int64
	}{
		"thin strips":                    {30, 1024, 1024, 8, 1},
		"tiles":                          {96, 1024, 256, 256, 1},
		"many strips":                    {250, 1000, 1000, 128, 1},
		"strips that chunks do not fit":  {250, 1000, 1000, 131, 1},
		"more of them":                   {960, 1024, 1024, 98, 1},
		"twenty channels in every strip": {40, 512, 512, 8, 20},
	} {
		picture := &lensPicture{number: samples.Uint16, together: 1, packed: &lensBlock{
			test.width, test.height, 1, 2 * test.width * test.height * test.channels,
		}}
		picture.grids = []lensGrid{{shape: [5]int64{1, test.channels, test.planes, test.size, test.size}}}
		for _, level := range picture.across() {
			block, blocks, depth := test.width, lensCeil(test.size, test.height), level.chunk[4]
			if level.path == "across/y" {
				block, blocks, depth = test.height, lensCeil(test.size, test.width), level.chunk[3]
			}
			atOnce, chunks := int64(0), make([]int64, lensCeil(test.size, block))
			for first := int64(0); first < test.size; first += depth {
				last := min(first+depth, test.size) - 1
				atOnce = max(atOnce, last/block-first/block+1)
				for i := first / block; i <= last/block; i++ {
					chunks[i]++
				}
			}
			all := blocks * picture.packed.bytes * test.planes // for each place along the axis
			if needed := atOnce * all; needed > lensMaxUnpackedBytes {
				t.Errorf("%s, %s: %d MiB for a slice", name, level.path, needed>>20)
			}
			times := slices.Max(chunks)
			if step := (times - 1) * all / block; times > lensUnpackings+1 && step > lensStepBytes {
				t.Errorf("%s, %s: unpacked %d times, %d KiB for each slice", name, level.path, times, step>>10)
			}
		}
	}
}

// Whole rows are read for a few samples of each, and several planes at a time if they are small. That
// takes more memory than the chunk.
func TestLensCountsTheRowsThatAFlatChunkIsCutFrom(t *testing.T) {
	for _, shape := range [][5]int64{{1, 1, 64, 300, 8000}, {1, 1, 4096, 128, 64}} {
		volume := lensVolume{number: samples.Uint16, shape: shape, volumeBytes: 2 * lensBoxSize(shape)}
		picture := &lensPicture{number: samples.Uint16, together: 1, grids: []lensGrid{{shape: shape}}}
		picture.read = func(_ context.Context, _ int, first, size [5]int64, into []byte) error {
			return volume.read(&lensTestReads{}, first, size, into)
		}
		for _, level := range picture.across() {
			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			if _, err := picture.readChunk(t.Context(), level, [5]int64{}); err != nil {
				t.Fatal(err)
			}
			runtime.ReadMemStats(&after)
			taken, counted := int64(after.TotalAlloc-before.TotalAlloc), picture.memory(level)
			if taken > counted || taken < counted/3 {
				t.Errorf("%s of %v: took %d bytes, counted are %d", level.path, shape, taken, counted)
			}
		}
	}
}

func TestLensHandsOutLevel0AgainForSlicesAcrossXAndY(t *testing.T) {
	server := newLensTestServer(t)
	volume := lensTestNifti{datatype: 512, dims: []int64{257, 257, 257}, samples: lensTestSamples(257 * 257 * 257 * 2)}
	id := server.upload("large.nii", volume.write(t, 1))
	checkLensContract(t, "a large volume", server.get(id, "lens").Body.Bytes(), &openapi.LensDocument{})
	document := server.document(id)
	want := map[string]string{"x": "across/x", "y": "across/y"}
	if got := document.Ultra.Across; !maps.Equal(got, want) {
		t.Fatalf("the arrays are %v, want %v", got, want)
	}
	for path, text := range document.Metadata {
		if got := string(server.object(id, document, path)); got != text {
			t.Errorf("%s = %s, want what the document says: %s", path, got, text)
		}
	}
	base, all := server.finest(id, document, 2)
	for axis, chunk := range map[string][5]int64{"x": {1, 1, 256, 256, 8}, "y": {1, 1, 256, 8, 256}} {
		level := server.array(document, want[axis])
		if level.shape != base.shape || level.chunk != chunk || level.number != base.number || level.endian != base.endian {
			t.Errorf("across %s it is %+v, and level 0 is %+v", axis, level, base)
		}
		if !bytes.Equal(server.read(id, document, level, 2), all) {
			t.Errorf("across %s it has other samples than level 0", axis)
		}
	}
	if labels := server.picture(id, "lens?semantics=labels"); !maps.Equal(labels.Ultra.Across, want) {
		t.Errorf("the arrays of labels are %v, want %v", labels.Ultra.Across, want)
	}
	volume.dims[2], volume.samples = 254, volume.samples[:257*257*254*2]
	small := server.document(server.upload("small.nii", volume.write(t, 1)))
	if _, levels := server.levels(small); small.Ultra.Across != nil || len(small.Metadata) != 1+len(levels) {
		t.Errorf("a small volume has the arrays %v and %d files", small.Ultra.Across, len(small.Metadata))
	}
}

func TestLensFlatChunksAreInTheGroupOfTheirPicture(t *testing.T) {
	plain := lensTestPage{width: 1024, height: 1024, samples: make([]byte, 1<<20), isPacked: true}
	pages := slices.Repeat([]lensTestPage{plain}, 32)
	pages[21].samples = lensTestSamples(1 << 20)
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	id := server.upload("two.tif", lensTestTIFF(append(pages, newLensTestPage(40, 30))...))
	document := server.document(id)
	if document.Image != "0" || document.Ultra.Across["x"] != "across/x" {
		t.Fatalf("picture %q with the arrays %v", document.Image, document.Ultra.Across)
	}
	if level := server.array(document, "0/across/x"); level.chunk != [5]int64{1, 1, 32, 256, 32} {
		t.Fatalf("it has chunks of %v", level.chunk)
	}
	chunk := server.object(id, document, "0/across/x/c/0/0/0/2/21")
	for y := range 256 {
		want := pages[21].samples[(2*256+y)*1024+21*32:][:32]
		if got := chunk[(21*256+y)*32:][:32]; !bytes.Equal(got, want) {
			t.Fatalf("row %d is %v, want %v", y, got, want)
		}
	}
}

func TestLensFlatChunksOfPackedFilesTakeHalfOfTheProcessorsAtMost(t *testing.T) {
	page := lensTestPage{width: 1024, height: 1024, samples: make([]byte, 1<<20), isPacked: true}
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	id := server.upload("stack.tif", lensTestTIFF(slices.Repeat([]lensTestPage{page}, 32)...))
	store, slots := server.document(id).Store, int64(0)
	for server.engine.flat.TryAcquire(1) {
		slots++
	}
	if most := max(int64(runtime.GOMAXPROCS(0))/2, 1); slots < 1 || slots > most {
		t.Errorf("%d are cut at a time, want %d at most", slots, most)
	}
	const flat, image = "across/x/c/0/0/0/0/0", "0/c/0/0/9/0/0"
	if answer := server.ask(id, store+flat, 20*time.Millisecond); answer.Code != http.StatusServiceUnavailable {
		t.Errorf("one more for somebody who has left = %d", answer.Code)
	}
	if answer := server.ask(id, store+image, 5*time.Second); answer.Code != http.StatusOK {
		t.Errorf("an image beside them = %d %s", answer.Code, answer.Body)
	}
	server.engine.flat.Release(slots)
	if answer := server.get(id, store+flat); answer.Code != http.StatusOK {
		t.Errorf("one more after them = %d %s", answer.Code, answer.Body)
	}
}
