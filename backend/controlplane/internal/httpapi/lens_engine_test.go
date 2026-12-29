package httpapi

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/bytecache"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/coarse"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

func TestLensStopsWorkingForThoseWhoLeft(t *testing.T) {
	server := newLensTestServer(t)
	id := server.upload("scan.nii", lensTestNifti{
		datatype: 2, dims: []int64{1500, 40, 1}, samples: lensTestSamples(1500 * 40),
	}.write(t, 1))
	document := server.document(id)
	gone, leave := context.WithCancel(context.Background())
	leave()
	path := document.Store + "mean/1/c/0/0/0/0/0"
	request := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+id+"/"+path, nil).WithContext(gone)
	// Without a status it would be an empty chunk to whoever still reads.
	answer := server.send(request, lensTestUser, lensTestOrg)
	if answer.Body.Len() != 0 || answer.Code != http.StatusServiceUnavailable ||
		answer.Header().Get("Cache-Control") != "no-store" {
		t.Errorf("%d %s %v, want 503 and no text", answer.Code, answer.Body, answer.Header())
	}
	// Nothing of it may stay behind for the next one.
	if got := server.object(id, document, "mean/1/c/0/0/0/0/0"); len(got) == 0 {
		t.Error("the part is empty")
	}
	if held := server.engine.memory.used; held != 0 {
		t.Errorf("%d bytes are still counted", held)
	}
}

// Requests for the same part share the work, and any of them may be given up: also the one that
// does the work with the file that it has opened.
func TestLensAnswersWhileOthersGiveUp(t *testing.T) {
	pages := make([]lensTestPage, 12)
	for i := range pages {
		pages[i] = newLensTestPage(1100, 900)
		pages[i].samples = append(pages[i].samples[i:], pages[i].samples[:i]...)
		pages[i].isPacked = true
	}
	file := lensTestTIFF(pages...)
	open := func() (*lensTestServer, string, lensDocument, lensTestLevel) {
		server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
		id := server.upload("stack.tif", file)
		document := server.document(id)
		_, levels := server.levels(document)
		return server, id, document, levels[1]
	}

	server, id, document, level := open()
	want := make(map[string][]byte)
	begun := time.Now()
	for index := range lensTestIndices(level.shape, level.chunk) {
		path := fmt.Sprintf("%s/c/%d/%d/%d/%d/%d", level.path, index[0], index[1], index[2], index[3], index[4])
		want[path] = server.object(id, document, path)
	}
	typical := time.Since(begun) / time.Duration(len(want))

	server, id, document, _ = open()
	const together = 6
	var requests sync.WaitGroup
	round := 0
	for path, whole := range want {
		round++
		for i := range together {
			// Every second one leaves, at another moment each time. The first one does.
			ctx, leave := context.WithCancel(t.Context())
			if i%2 == 0 {
				time.AfterFunc(typical*time.Duration((round*7+i)%20)/10, leave)
			}
			request := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+id+"/"+document.Store+path, nil)
			requests.Go(func() {
				defer leave()
				answer := server.send(request.WithContext(ctx), lensTestUser, lensTestOrg)
				hasLeft := i%2 == 0 && answer.Body.Len() == 0
				if !hasLeft && !bytes.Equal(answer.Body.Bytes(), whole) {
					t.Errorf("%s, request %d: %d with %d bytes", path, i, answer.Code, answer.Body.Len())
				}
			})
		}
		requests.Wait()
	}
	if held := server.engine.memory.used; held != 0 {
		t.Errorf("%d bytes are still counted", held)
	}
}

// wide uploads a picture with a coarser level, and returns the path of a chunk of it.
func (server *lensTestServer) wide() (id string, document lensDocument, coarser string) {
	server.t.Helper()
	id = server.upload("scan.nii", lensTestNifti{
		datatype: 2, dims: []int64{1300, 1100, 1}, samples: lensTestSamples(1300 * 1100),
	}.write(server.t, 1))
	return id, server.document(id), "mean/1/c/0/0/0/0/0"
}

// takeProcessors takes all processors of the engine until the test gives them back.
func (server *lensTestServer) takeProcessors() (release func()) {
	server.t.Helper()
	all := int64(min(runtime.GOMAXPROCS(0), lensMaxProcessors))
	if !server.engine.processors.TryAcquire(all) {
		server.t.Fatal("the processors are not free")
	}
	return func() { server.engine.processors.Release(all) }
}

// ask is get for somebody who waits only so long.
func (server *lensTestServer) ask(id, path string, patience time.Duration) *httptest.ResponseRecorder {
	server.t.Helper()
	ctx, leave := context.WithTimeout(server.t.Context(), patience)
	defer leave()
	request := httptest.NewRequestWithContext(ctx, http.MethodGet, "/v2/uploads/"+id+"/"+path, nil)
	return server.send(request, lensTestUser, lensTestOrg)
}

// Whoever finds no room, or leaves the queue, holds nothing. What they gave back would be missing in
// the count of the others, until the limit is none any more.
func TestLensCountsOnlyTheMemoryThatIsTaken(t *testing.T) {
	server := newLensTestServer(t)
	id, document, coarser := server.wide()
	const others = lensMemoryBytes - 1
	if !server.engine.memory.tryAcquire(others) {
		t.Fatal("no room for the others")
	}
	check := func(what string) {
		t.Helper()
		if used := server.engine.memory.used; used != others {
			t.Fatalf("%s: %d bytes are counted, the others hold %d", what, used, others)
		}
	}
	paths := []string{document.Store + "0/c/0/0/0/0/0", document.Store + coarser}
	for _, path := range paths {
		answer := server.get(id, path)
		if answer.Code != http.StatusServiceUnavailable || answer.Header().Get("Retry-After") == "" {
			t.Errorf("%s without room = %d %s", path, answer.Code, answer.Body)
		}
		check("without room")
	}
	release := server.takeProcessors()
	for _, path := range paths {
		if answer := server.ask(id, path, 20*time.Millisecond); answer.Code != http.StatusServiceUnavailable {
			t.Errorf("%s for somebody who left = %d", path, answer.Code)
		}
		check("after somebody left the queue")
	}
	release()
	server.engine.memory.release(others)
	server.object(id, document, coarser)
	if used := server.engine.memory.used; used != 0 {
		t.Errorf("%d bytes are still counted", used)
	}
}

func TestLensHelpersGiveBackWhatTheyTook(t *testing.T) {
	processors := int64(min(runtime.GOMAXPROCS(0), lensMaxProcessors))
	for name, room := range map[string]int64{"with memory": 2, "without": 1} {
		engine := newLensEngine()
		engine.memory = newByteAdmissionBudget(room)
		release := engine.helper(2)
		if (release != nil) != (room == 2) {
			t.Fatalf("%s: a helper came = %v", name, release != nil)
		}
		if release != nil {
			if engine.memory.used != 2 || engine.processors.TryAcquire(processors) {
				t.Errorf("%s: a helper has no processor, or not the %d bytes that are counted", name, engine.memory.used)
			}
			release()
		}
		if !engine.processors.TryAcquire(processors) || engine.memory.used != 0 {
			t.Errorf("%s: a processor or %d bytes did not come back", name, engine.memory.used)
		}
	}
}

// To send what was made before needs no processor, and only the memory for the answer.
func TestLensSendsWhatIsReadyWhileOthersWork(t *testing.T) {
	server := newLensTestServer(t)
	id, document, coarser := server.wide()
	want := server.object(id, document, coarser)
	defer server.takeProcessors()()
	if !server.engine.memory.tryAcquire(lensMemoryBytes - int64(len(want))) {
		t.Fatal("no room for the others")
	}
	answer := server.ask(id, document.Store+coarser, 5*time.Second)
	if answer.Code != http.StatusOK || !bytes.Equal(answer.Body.Bytes(), want) {
		t.Errorf("%d with %d bytes, want 200 with %d", answer.Code, answer.Body.Len(), len(want))
	}
	if !server.engine.memory.tryAcquire(int64(len(want))) {
		t.Fatal("the answer is still counted")
	}
	answer = server.ask(id, document.Store+coarser, 5*time.Second)
	if used := server.engine.memory.used; answer.Code != http.StatusServiceUnavailable || used != lensMemoryBytes {
		t.Errorf("without room to send it: %d, and %d bytes are counted", answer.Code, used)
	}
}

func TestLensAsksForPatienceIfNothingMoreCanBeKept(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	server.engine.parts = bytecache.New[lensPartKey](1)
	page := newLensTestPage(100, 50)
	page.isPacked = true
	id := server.upload("scan.tif", lensTestTIFF(page))
	answer := server.get(id, server.document(id).Store+"0/c/0/0/0/0/0")
	if answer.Code != http.StatusServiceUnavailable || answer.Header().Get("Retry-After") == "" {
		t.Errorf("%d %s", answer.Code, answer.Body)
	}
}

func TestLensPicturesOfAFileGetHelp(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	path, err := filepath.Rel(server.root, server.stored(server.upload("scan.tif", lensTestTIFF(newLensTestPage(40, 30)))))
	if err != nil {
		t.Fatal(err)
	}
	uploads, err := os.OpenRoot(server.root)
	if err != nil {
		t.Fatal(err)
	}
	defer uploads.Close()
	for _, isForList := range []bool{false, true} {
		source := &lensSource{
			format: lensFormatTIFF, digest: "a digest", uploads: uploads, path: filepath.ToSlash(path), isForList: isForList,
		}
		file, err := server.engine.openFile(t.Context(), source)
		if err != nil {
			t.Fatal(err)
		}
		defer file.close()
		picture, err := file.picture(t.Context(), 0)
		if err != nil {
			t.Fatal(err)
		}
		release := picture.helper(1)
		if release == nil {
			t.Fatal("nobody helps, although all processors are free")
		}
		release()
		part := int64(max(min(runtime.GOMAXPROCS(0)/2, lensThumbnailsAtOnce), 1))
		if !server.engine.thumbnails.TryAcquire(part) {
			t.Fatal("the part of the lists is taken")
		}
		release = picture.helper(1)
		if (release == nil) != isForList {
			t.Errorf("while lists use all of their part, somebody helps: %t, and it is for a list: %t", release != nil, isForList)
		}
		if release != nil {
			release()
		}
		server.engine.thumbnails.Release(part)
	}
}

// A page of a list draws many small pictures at once. If those that help were not counted, it would have all
// processors as soon as nobody uses them for a moment.
func TestLensListsGetHelpOnlyFromTheirPart(t *testing.T) {
	engine := newLensEngine()
	processors := min(runtime.GOMAXPROCS(0), lensMaxProcessors)
	part := max(min(runtime.GOMAXPROCS(0)/2, lensThumbnailsAtOnce), 1)
	var given []func()
	for {
		release := engine.helperForList(1)
		if release == nil {
			break
		}
		given = append(given, release)
	}
	if len(given) != part {
		t.Errorf("%d help, and not %d of %d", len(given), part, processors)
	}
	if processors > part {
		release := engine.helper(1)
		if release == nil {
			t.Fatal("nobody is left for whoever looks at a file")
		}
		release()
	}
	for _, release := range given {
		release()
	}
	// Whatever is missing for one of them, nothing of the rest is lost.
	if !engine.memory.tryAcquire(lensMemoryBytes) {
		t.Fatal("not all memory came back")
	}
	if engine.helperForList(1) != nil {
		t.Error("somebody helps without memory")
	}
	engine.memory.release(lensMemoryBytes)
	if !engine.thumbnails.TryAcquire(int64(part)) || !engine.processors.TryAcquire(int64(processors)) {
		t.Error("not all processors came back")
	}
	if engine.helperForList(1) != nil {
		t.Error("somebody helps, although all are at work")
	}
}

// In a goroutine of its own a panic would end the whole process, and with it the work of everybody.
func TestLensMakesAnErrorOfAPanic(t *testing.T) {
	var helpers lensTestHelpers
	picture := &lensPicture{
		number: samples.Uint8, order: binary.LittleEndian, together: 1, spacing: [3]float64{1, 1, 1},
		grids:  []lensGrid{{shape: [5]int64{1, 1, 64, 1024, 1024}, chunk: [5]int64{1, 1, 1, 1024, 1024}}},
		helper: helpers.help,
		read: func(_ context.Context, _ int, first, _ [5]int64, _ []byte) error {
			panic(fmt.Sprintf("nobody thought of plane %d", first[2]))
		},
	}
	if _, err := picture.readChunk(t.Context(), picture.levels(coarse.Average)[1], [5]int64{}); err == nil {
		t.Error("the panic was lost")
	} else if strings.Contains(err.Error(), "nobody") {
		t.Errorf("the error tells the user of the panic: %v", err)
	}
	if out := helpers.out.Load(); out != 0 {
		t.Errorf("%d helpers did not come back", out)
	}
}

// What is not finished must not be kept: its missing samples would be black for a week.
func TestLensGivesNoLevelThatIsHalfFinished(t *testing.T) {
	broken := errors.New("broken")
	picture := func(read func(first [5]int64) error) (*lensPicture, lensLevel) {
		picture := &lensPicture{
			number: samples.Uint8, order: binary.LittleEndian, together: 1, spacing: [3]float64{1, 1, 1},
			grids: []lensGrid{{shape: [5]int64{1, 1, 64, 1024, 1024}, chunk: [5]int64{1, 1, 1, 1024, 1024}}},
			read:  func(_ context.Context, _ int, first, _ [5]int64, _ []byte) error { return read(first) },
		}
		return picture, picture.levels(coarse.Average)[1]
	}
	ctx, leave := context.WithCancel(t.Context())
	left, level := picture(func([5]int64) error {
		leave() // after the first part has been read
		return nil
	})
	if _, err := left.readChunk(ctx, level, [5]int64{}); !errors.Is(err, context.Canceled) {
		t.Errorf("after somebody left the error is %v", err)
	}
	damaged, level := picture(func(first [5]int64) error {
		if first[2] >= 32 {
			return broken
		}
		return nil
	})
	if _, err := damaged.readChunk(t.Context(), level, [5]int64{}); !errors.Is(err, broken) {
		t.Errorf("with a damaged part the error is %v", err)
	}
}

// Whatever comes after a part that failed would be thrown away.
func TestLensStopsAtAPartThatFails(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		broken := errors.New("broken")
		var read atomic.Int32
		picture := &lensPicture{
			number: samples.Uint8, order: binary.LittleEndian, together: 1, spacing: [3]float64{1, 1, 1},
			grids: []lensGrid{{shape: [5]int64{1, 1, 64, 1024, 1024}, chunk: [5]int64{1, 1, 1, 1024, 1024}}},
			read: func(context.Context, int, [5]int64, [5]int64, []byte) error {
				read.Add(1)
				return broken
			},
			helper: func(int64) func() {
				synctest.Wait() // The helper before this one has failed by now.
				return func() {}
			},
		}
		level := picture.levels(coarse.Average)[1]
		if _, err := picture.readChunk(t.Context(), level, [5]int64{}); !errors.Is(err, broken) {
			t.Errorf("error = %v", err)
		}
		if parts := read.Load(); parts > 2 {
			t.Errorf("%d parts were read", parts)
		}
	})
}

// The limit is worth as much as the numbers that it adds up.
func TestLensWorkTakesTheMemoryThatIsCounted(t *testing.T) {
	built, _ := debug.ReadBuildInfo()
	if built != nil && slices.Contains(built.Settings, debug.BuildSetting{Key: "-race", Value: "true"}) {
		t.Skip("the race detector doubles what it takes to count labels")
	}
	// The last chunk of a level reaches over the picture, and takes no more than one band to make.
	const width, height = 2045, 1021
	for _, rule := range []coarse.Rule{coarse.Average, coarse.MostFrequent} {
		picture := &lensPicture{
			number: samples.Uint16, order: binary.LittleEndian, together: 1, spacing: [3]float64{1, 1, 1},
			grids: []lensGrid{{shape: [5]int64{1, 1, 1, height, width}, chunk: [5]int64{1, 1, 1, 512, 512}}},
			read: func(_ context.Context, _ int, _, _ [5]int64, into []byte) error {
				for i := range into {
					into[i] = byte(i)
				}
				return nil
			},
		}
		// One sample of a very long picture covers so many that to count its labels takes memory.
		long := lensLevel{path: "long", factor: &[3]int64{512, 512, 1}, scale: [3]float64{512, 512, 1}, rule: rule}
		long.shape, long.chunk = [5]int64{1, 1, 1, 2, 2}, [5]int64{1, 1, 1, 1, 1}
		for _, level := range append(picture.levels(rule), long) {
			var last [5]int64
			for axis := range last {
				last[axis] = lensCeil(level.shape[axis], level.chunk[axis]) - 1
			}
			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			if _, err := picture.readChunk(t.Context(), level, last); err != nil {
				t.Fatal(err)
			}
			runtime.ReadMemStats(&after)
			const little = 64 << 10 // for what is no sample
			taken, counted := int64(after.TotalAlloc-before.TotalAlloc), picture.memory(level)
			if taken > counted+little || taken < counted/2 {
				t.Errorf("%s: took %d bytes, counted are %d", level.path, taken, counted)
			}
		}
	}
}

// lensTestTiles writes a picture in tiles that are packed. They all have the same samples, which lie in
// the file only once.
func lensTestTiles(edge, tile int) []byte {
	u16, u32 := binary.LittleEndian.AppendUint16, binary.LittleEndian.AppendUint32
	const short, long, packBits = 3, 4, 32773
	run, count := min(tile*tile, 128), edge/tile*(edge/tile)
	packed := bytes.Repeat([]byte{byte(257 - run), 7}, tile*tile/run)
	offsets := 8 + len(packed)
	lengths := offsets + 4*count
	file := append(u32([]byte("II*\x00"), uint32(lengths+4*count)), packed...)
	for _, number := range [2]int{8, len(packed)} {
		file = append(file, bytes.Repeat(u32(nil, uint32(number)), count)...)
	}
	fields := [...][4]int{
		{256, long, 1, edge}, {257, long, 1, edge}, {258, short, 1, 8}, {259, short, 1, packBits}, {262, short, 1, 1},
		{322, long, 1, tile}, {323, long, 1, tile}, {324, long, count, offsets}, {325, long, count, lengths},
	}
	file = u16(file, uint16(len(fields)))
	for _, field := range fields {
		file = u16(u16(file, uint16(field[0])), uint16(field[1]))
		file = u32(u32(file, uint32(field[2])), uint32(field[3]))
	}
	return u32(file, 0)
}

// To keep track of a tile can take many times what is in it.
func TestLensKeepsTilesOfAnySizeWithinItsLimit(t *testing.T) {
	inUse := func() int64 {
		var memory runtime.MemStats
		runtime.GC()
		runtime.GC() // what lies in a pool goes with the second one
		runtime.ReadMemStats(&memory)
		return int64(memory.HeapAlloc)
	}
	const edge, limit = 4096, 4096 * 4096 // so that all samples of the picture may be kept
	for _, tile := range []int{4, 16, 32, 64, 256} {
		server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
		server.engine.parts = bytecache.New[lensPartKey](limit)
		id := server.upload("tiles.tif", lensTestTiles(edge, tile))
		document := server.document(id)
		_, levels := server.levels(document)
		before := inUse()
		for _, sample := range server.read(id, document, levels[len(levels)-1], 1) {
			if sample != 7 {
				t.Fatalf("tiles of %d: a sample is %d", tile, sample)
			}
		}
		if taken := inUse() - before; taken > limit*9/8 {
			t.Errorf("tiles of %d: %d bytes are kept, and the limit is %d", tile, taken, limit)
		}
		runtime.KeepAlive(server)
	}
}

// The browser waits for half a minute and then asks again. A level that takes longer has to arrive all
// the same, and one that hardly was begun should not keep a processor busy for nobody.
func TestLensFinishesALevelThatWasBegunLongAgo(t *testing.T) {
	const planes = 64 // Each takes a second.
	for name, test := range map[string]struct {
		patience      time.Duration
		others        int64 // of the levels that are finished for nobody
		reads, second int
	}{
		"begun long ago":        {30 * time.Second, 0, planes, planes - 30},
		"just begun":            {3 * time.Second, 0, planes + 3, planes},
		"beside too many other": {30 * time.Second, lensFinishedAtOnce, planes + 30, planes},
	} {
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				engine, reads := newLensEngine(), 0
				picture := &lensPicture{
					number: samples.Uint8, order: binary.LittleEndian, together: 1, spacing: [3]float64{1, 1, 1},
					grids: []lensGrid{{shape: [5]int64{1, 1, planes, 2048, 2048}, chunk: [5]int64{1, 1, 1, 1024, 1024}}},
					read: func(ctx context.Context, _ int, _, _ [5]int64, _ []byte) error {
						reads++
						time.Sleep(time.Second)
						return ctx.Err()
					},
				}
				level := lensLevel{
					lensGrid: lensGrid{shape: [5]int64{1, 1, planes, 1, 1}, chunk: [5]int64{1, 1, planes, 1, 1}},
					factor:   &[3]int64{2048, 2048, 1}, rule: coarse.Average, path: "mean/1",
				}
				if !engine.finishing.TryAcquire(test.others) {
					t.Fatal("something is finished for nobody already")
				}
				ask := func(patience time.Duration) (int, error) {
					ctx, leave := context.WithTimeout(t.Context(), patience)
					defer leave()
					start := time.Now()
					_, err := engine.computeChunk(ctx, lensPartKey{path: level.path}, picture, level, [5]int64{})
					return int(time.Since(start) / time.Second), err
				}
				go func() {
					if _, err := ask(test.patience); !errors.Is(err, context.DeadlineExceeded) {
						t.Errorf("the first one got the error %v", err)
					}
				}()
				time.Sleep(test.patience + time.Millisecond)
				if seconds, err := ask(time.Hour); err != nil || max(seconds-test.second, test.second-seconds) > 1 {
					t.Errorf("the second one waited for %d s, want %d, and got the error %v", seconds, test.second, err)
				}
				if reads != test.reads && reads != test.reads+1 {
					t.Errorf("%d planes were read, want %d", reads, test.reads)
				}
				synctest.Wait()
				if !engine.finishing.TryAcquire(lensFinishedAtOnce - test.others) {
					t.Error("something is still being finished")
				}
			})
		})
	}
}

// The first slice of a stack comes from level 0 while the coarser levels are computed. A browser may
// ask for more parts of these than there are processors.
func TestLensReadsLevel0WhileItComputes(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(0))
	for _, processors := range []int{2, 8} {
		runtime.GOMAXPROCS(processors)
		synctest.Test(t, func(t *testing.T) {
			const planes = 4 // Each takes a second.
			engine := newLensEngine()
			picture := &lensPicture{
				number: samples.Uint8, order: binary.LittleEndian, together: 1, spacing: [3]float64{1, 1, 1},
				grids: []lensGrid{{shape: [5]int64{1, 1, planes, 2048, 2048}, chunk: [5]int64{1, 1, 1, 1024, 1024}}},
				read: func(context.Context, int, [5]int64, [5]int64, []byte) error {
					time.Sleep(time.Second)
					return nil
				},
				helper: engine.helper,
			}
			level := lensLevel{
				lensGrid: lensGrid{shape: [5]int64{1, 1, planes, 1, 1}, chunk: [5]int64{1, 1, planes, 1, 1}},
				factor:   &[3]int64{2048, 2048, 1}, rule: coarse.Average,
			}
			var computed sync.WaitGroup
			for number := range 2 * processors {
				computed.Go(func() {
					key := lensPartKey{path: fmt.Sprint(number)}
					if _, err := engine.computeChunk(t.Context(), key, picture, level, [5]int64{}); err != nil {
						t.Error(err)
					}
				})
			}
			synctest.Wait()
			start := time.Now()
			_, err := engine.withProcessor(t.Context(), 0, func(context.Context) ([]byte, error) { return nil, nil })
			// Whoever helps to compute is ready after a plane.
			if waited := time.Since(start); err != nil || waited != time.Second {
				t.Errorf("with %d processors it waits for %v, and the error is %v", processors, waited, err)
			}
			computed.Wait()
		})
	}
}

// For nobody it is not worth every effort.
func TestLensStopsAtSomeTimeIfNobodyWaits(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		engine := newLensEngine()
		ctx, leave := context.WithTimeout(t.Context(), 30*time.Second)
		defer leave()
		start := time.Now()
		picture := &lensPicture{
			number: samples.Uint8, order: binary.LittleEndian, together: 1, spacing: [3]float64{1, 1, 1},
			grids: []lensGrid{{shape: [5]int64{1, 1, 1, 1024, 1024}, chunk: [5]int64{1, 1, 1, 1024, 1024}}},
			read: func(ctx context.Context, _ int, _, _ [5]int64, _ []byte) error {
				<-ctx.Done()
				return ctx.Err()
			},
		}
		_, err := engine.computeChunk(ctx, lensPartKey{path: "mean/1"}, picture, picture.computed(coarse.Average)[0], [5]int64{})
		if took := time.Since(start); !errors.Is(err, context.DeadlineExceeded) || took != 30*time.Second+lensLongestWork {
			t.Errorf("it took %v and ended with %v", took, err)
		}
	})
}
