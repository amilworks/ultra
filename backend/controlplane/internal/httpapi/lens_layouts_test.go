package httpapi

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"unsafe"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
)

func TestLensKeepsTheLayoutsUsedLast(t *testing.T) {
	layouts := newLensLayouts(lensTIFFPlanes)
	put := func(name string, planes int64) {
		layouts.put(name, &tiff.File{Pictures: []*tiff.Picture{{
			Size: [5]int64{planes / 4, 2, 1, 1, 1}, Levels: make([]tiff.Level, 2),
		}}})
	}
	expect := func(names ...string) {
		t.Helper()
		var kept []string
		for _, layout := range layouts.kept {
			kept = append(kept, layout.version)
		}
		if !slices.Equal(kept, names) {
			t.Errorf("%q are kept, not %q", kept, names)
		}
	}
	const half = lensLayoutPlanes / 2
	put("a", 4)
	put("b", half)
	put("c", 4)
	if layouts.get("a") == nil || layouts.get("d") != nil {
		t.Error("found what is not there, or not what is")
	}
	expect("a", "c", "b")
	put("d", half-4*lensFilePlanes-8)
	expect("d", "a", "c", "b")
	put("a", 4) // This one was opened twice at the same time.
	expect("a", "d", "c", "b")
	put("e", 4)
	expect("e", "a", "d", "c")
	put("f", 3*lensLayoutPlanes)
	expect("f")
	put("g", 4)
	expect("g")
}

// The pages of a large stack take seconds and hundreds of MiB to go through. A browser asks for many
// parts of it at the same time.
func TestLensGoesThroughAFileOnceForAllWhoAsk(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const together = 20
		layouts := newLensLayouts(lensTIFFPlanes)
		var reads atomic.Int32
		goOn := make(chan struct{})
		read := func(ctx context.Context) (*tiff.File, error) {
			reads.Add(1)
			<-goOn
			return &tiff.File{}, ctx.Err()
		}
		gone, leave := context.WithCancel(t.Context())
		results := make(chan error)
		ask := func(ctx context.Context) {
			content, err := layouts.find(ctx, "a", false, read)
			if err == nil && content == nil {
				err = errors.New("nothing was found")
			}
			results <- err
		}
		go ask(gone)
		synctest.Wait()
		for range together - 1 {
			go ask(t.Context())
		}
		synctest.Wait()
		// The one who reads leaves. The others need what is found, and so does the next one.
		leave()
		close(goOn)
		left := 0
		for range together {
			if err := <-results; errors.Is(err, context.Canceled) {
				left++
			} else if err != nil {
				t.Error(err)
			}
		}
		if left != 1 || reads.Load() != 1 {
			t.Errorf("%d were told that they left, and the file was read %d times", left, reads.Load())
		}
		if _, err := layouts.find(t.Context(), "a", false, read); err != nil || reads.Load() != 1 {
			t.Errorf("afterwards the file is read again, or the error is %v", err)
		}
	})
}

func TestLensGoesThroughFewFilesAtOnce(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		layouts := newLensLayouts(lensTIFFPlanes)
		var begun atomic.Int32
		goOn := make(chan struct{})
		var files sync.WaitGroup
		for i := range 3 * lensLayoutsAtOnce {
			files.Go(func() {
				_, err := layouts.find(t.Context(), fmt.Sprint(i), false, func(context.Context) (*tiff.File, error) {
					begun.Add(1)
					<-goOn
					return &tiff.File{}, nil
				})
				if err != nil {
					t.Error(err)
				}
			})
		}
		for round := range int32(3) {
			synctest.Wait()
			if got := begun.Load(); got != (round+1)*lensLayoutsAtOnce {
				t.Errorf("after %d files %d more are read at once", round*lensLayoutsAtOnce, got-round*lensLayoutsAtOnce)
			}
			for range lensLayoutsAtOnce {
				goOn <- struct{}{}
			}
		}
		files.Wait()
	})
}

// The files come from anybody. A mistake in a reader must not end the answer to somebody.
func TestLensAnswersWhenAReaderCrashes(t *testing.T) {
	layouts := newLensLayouts(lensTIFFPlanes)
	content, err := layouts.find(t.Context(), "a", false, func(context.Context) (*tiff.File, error) {
		panic("this is wrong")
	})
	if err == nil || content != nil {
		t.Errorf("a crash gives %v and %v", content, err)
	}
}

func TestLensForgetsWhatWentWrong(t *testing.T) {
	layouts := newLensLayouts(lensTIFFPlanes)
	broken := errors.New("broken")
	for _, want := range []error{broken, nil} {
		_, err := layouts.find(t.Context(), "a", false, func(context.Context) (*tiff.File, error) {
			return &tiff.File{}, want
		})
		if !errors.Is(err, want) {
			t.Errorf("error = %v, want %v", err, want)
		}
	}
}

// To describe thousands of pictures again for each chunk would take longer than to read the chunk. All requests
// use the same descriptions, also those that run at the same time.
func TestLensDescribesTheFileOfAMicroscopeOnce(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormats...))
	id := server.upload("positions.nd2", lensTestMicroscope(t, "positions.nd2"))
	lensTestDescribedOnce(t, server, id, server.document(id), server.engine.microscopes)
	list := server.engine.microscopes.kept[0].content
	var want int64
	for i, picture := range list.pictures {
		want += list.inFile[i].Pieces() + 4 + picture.weight()/256
	}
	if got := lensMicroscopePlanes(list); got != want || got < 6*int64(len(list.pictures)) {
		t.Errorf("a list of %d pictures counts as %d planes, not %d", len(list.pictures), got, want)
	}
}

func TestLensDescribesThePicturesOfATIFFOnce(t *testing.T) {
	var pages []lensTestPage
	for i := range 6 {
		pages = append(pages, newLensTestPage(40+i, 30))
	}
	server := newLensTestServer(t, withLensTestFormats(lensFormatTIFF))
	id := server.upload("plate.tif", lensTestTIFF(pages...))
	document := server.document(id)
	if got := len(document.Ultra.Images); got != len(pages) {
		t.Fatalf("the file has %d pictures, not %d", got, len(pages))
	}
	lensTestDescribedOnce(t, server, id, document, server.engine.layouts)
	list := server.engine.layouts.kept[0].content
	var want int64
	for _, picture := range list.pictures {
		want += 1 + 4 + picture.weight()/256
	}
	if got := lensTIFFListPlanes(list); got != want {
		t.Errorf("a list of %d pictures counts as %d planes, not %d", len(list.pictures), got, want)
	}
}

// lensTestSaid is all that is said of the pictures in a list.
func lensTestSaid(t *testing.T, pictures []*lensPicture) string {
	t.Helper()
	var said strings.Builder
	for _, picture := range pictures {
		fmt.Fprintf(&said, "%+v %+v %s\n", *picture, picture.packed, lensTestJSON(t, picture.facts))
	}
	return said.String()
}

func lensTestDescribedOnce[Picture any](
	t *testing.T, server *lensTestServer, id string, document lensDocument, layouts *lensLayouts[lensPictureList[Picture]],
) {
	t.Helper()
	list := layouts.kept[0].content
	count, before := len(list.pictures), lensTestSaid(t, list.pictures)
	chunk := func(image int) string {
		_, levels := server.levels(server.picture(id, fmt.Sprintf("lens?image=%d", image)))
		return levels[0].path + "/c/0/0/0/0/0"
	}
	var requests sync.WaitGroup
	for image := range min(len(list.pictures), 8) {
		requests.Go(func() { server.object(id, document, chunk(image)) })
		requests.Go(func() { server.picture(id, fmt.Sprintf("lens?image=%d&semantics=labels", image)) })
	}
	requests.Wait()
	if layouts.kept[0].content != list {
		t.Error("the file has been described again")
	}
	if after := lensTestSaid(t, list.pictures); after != before {
		t.Errorf("a request has changed what the others use:\n%s\nbefore:\n%s", after, before)
	}

	path := chunk(0)
	taken := func() int64 {
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		for range 10 {
			server.object(id, document, path)
		}
		runtime.ReadMemStats(&after)
		return int64(after.TotalAlloc-before.TotalAlloc) / 10
	}
	few := taken()
	const times = 1000
	list.pictures, list.inFile = slices.Repeat(list.pictures, times), slices.Repeat(list.inFile, times)
	if many := taken(); many > 2*few {
		t.Errorf("a chunk of a file with few pictures takes %d bytes, and of one with %d %d", few, len(list.pictures), many)
	}
	list.pictures, list.inFile = list.pictures[:count], list.inFile[:count]

	// If nothing can be shown, the reason is kept in the same place.
	layouts.kept[0].content = &lensPictureList[Picture]{refusal: lensUnsupported(lensReasonNoCoarseLevel)}
	if got, want := server.answer(id, "lens"), `415 {"error":"lens_unsupported","reason":"no_coarse_level"}`; got != want {
		t.Errorf("a file with nothing to show gives %s, want %s", got, want)
	}
	layouts.kept[0].content = list
}

func TestLensCountsWhatADescriptionTakes(t *testing.T) {
	const levels, channels = 5, 100
	picture := &lensPicture{grids: make([]lensGrid, levels), scales: make([][3]float64, levels)}
	picture.facts.Channels = make([]lensChannel, channels)
	var takes int64
	for what, bytes := range map[string]int{
		"itself":   int(unsafe.Sizeof(*picture)),
		"levels":   levels * int(unsafe.Sizeof(picture.grids[0])+unsafe.Sizeof(picture.scales[0])),
		"channels": channels * int(unsafe.Sizeof(picture.facts.Channels[0])+unsafe.Sizeof([2]float64{})),
	} {
		t.Logf("%s: %d bytes", what, bytes)
		takes += int64(bytes)
	}
	if got := picture.weight(); got < takes || got > 3*takes/2 {
		t.Errorf("a description of %d bytes counts as %d", takes, got)
	}
}
