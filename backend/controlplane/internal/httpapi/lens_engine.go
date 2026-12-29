package httpapi

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"runtime"
	"runtime/debug"
	"sync/atomic"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/bytecache"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/hdf5/pictures"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/microscope"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/tiff"
	"golang.org/x/sync/semaphore"
)

const (
	// lensMemoryBytes bounds what all requests together hold in memory while they compute and
	// while they send.
	lensMemoryBytes = 256 << 20
	// lensPartsBytes bounds what is kept of decoded and computed parts.
	lensPartsBytes = 384 << 20
	// lensMaxProcessors keeps the largest machines from filling lensMemoryBytes.
	lensMaxProcessors = 32
	// lensWorthFinishing is how long a level has been computed when it is finished even if nobody
	// waits for it any more, lensFinishedAtOnce how many of those there are at a time. The browser
	// gives up after half a minute and asks again. If all work began anew each time, a level that
	// takes longer would never come into sight.
	lensWorthFinishing = 5 * time.Second
	lensFinishedAtOnce = 2
	// lensLongestWork is how long work goes on for which nobody may be waiting any more.
	lensLongestWork = 2 * time.Minute
	// lensPatience is how long a document waits for an uncompressed copy.
	lensPatience = 2 * time.Second
	// lensSendPatience is how long the other side may take for a small piece of an answer.
	lensSendPatience = 30 * time.Second
	// lensThumbnailsAtOnce is how many small pictures are drawn at a time, if that leaves half of the
	// processors to those who look at a file.
	lensThumbnailsAtOnce = 4
)

// lensEngine holds what the Lens routes share between requests.
type lensEngine struct {
	unpacker     *lensUnpacker
	memory       *byteAdmissionBudget
	patience     time.Duration
	sendPatience time.Duration
	// processors do the work of the presented files, and finishing counts the work that nobody waits
	// for. parts is what they made. layouts say what can be shown of the TIFF files that were read
	// last, and where the samples are. microscopes say the same of the files that a microscope wrote,
	// arrays of HDF5 files, and videos where the pictures are in those. openArrays are those arrays
	// that somebody has looked at. originals is what the files that are shown through their copies say
	// about themselves.
	processors, finishing *semaphore.Weighted
	// computing counts the chunks of coarser levels that are being computed, which can take many
	// seconds each. They leave a processor to the parts of level 0, if there is more than one.
	computing *semaphore.Weighted
	// flat counts the flat chunks that are being cut from packed files. Hardly anything else takes a
	// processor for as long, so they leave half of them to others.
	flat        *semaphore.Weighted
	parts       *bytecache.Cache[lensPartKey]
	layouts     *lensLayouts[lensPictureList[tiff.Picture]]
	microscopes *lensLayouts[lensPictureList[microscope.Picture]]
	arrays      *lensLayouts[lensPictureList[pictures.Picture]]
	openArrays  *lensLayouts[pictures.Array]
	originals   *lensLayouts[tiff.File]
	videos      *lensLayouts[lensVideo]
	// rasterWork counts the bytes that the decoders of PNG and JPEG use while they work, and
	// smallRasterWork those of the decoders that need little.
	rasterWork, smallRasterWork *semaphore.Weighted
	refusals                    lensRefusals
	// thumbnails counts the small pictures that are being drawn, and thumbnailRasterWork the bytes that
	// decoders use for them. packedReach is how far a packed file is read for one, unpacked.
	thumbnails, thumbnailRasterWork *semaphore.Weighted
	packedReach                     int64
}

func newLensEngine() *lensEngine {
	processors := int64(min(runtime.GOMAXPROCS(0), lensMaxProcessors))
	return &lensEngine{
		unpacker:            newLensUnpacker(),
		memory:              newByteAdmissionBudget(lensMemoryBytes),
		patience:            lensPatience,
		sendPatience:        lensSendPatience,
		processors:          semaphore.NewWeighted(processors),
		computing:           semaphore.NewWeighted(max(processors-1, 1)),
		flat:                semaphore.NewWeighted(max(processors/2, 1)),
		finishing:           semaphore.NewWeighted(lensFinishedAtOnce),
		parts:               bytecache.New[lensPartKey](lensPartsBytes),
		layouts:             newLensLayouts(lensTIFFListPlanes),
		microscopes:         newLensLayouts(lensMicroscopePlanes),
		arrays:              newLensLayouts(lensArraysPlanes),
		openArrays:          newLensLayouts(lensOpenArrayPlanes),
		originals:           newLensLayouts(lensTIFFPlanes),
		videos:              newLensLayouts(lensVideoPlanes),
		rasterWork:          semaphore.NewWeighted(lensRasterWorkBytes),
		smallRasterWork:     semaphore.NewWeighted(lensSmallRasterWorkBytes),
		thumbnails:          semaphore.NewWeighted(int64(max(min(runtime.GOMAXPROCS(0)/2, lensThumbnailsAtOnce), 1))),
		thumbnailRasterWork: semaphore.NewWeighted(lensThumbnailRasterBytes),
		packedReach:         lensThumbnailBytes,
	}
}

// withProcessor does work that needs a processor for all of its time, and so many bytes of memory,
// which may be none. More of it at once than there are processors would only make everybody wait
// longer. Who needs a strip or tile that somebody else is unpacking keeps the processor for so long,
// which is less than a second for the largest ones. To give it back would mean to queue again after
// each of them.
func (engine *lensEngine) withProcessor(
	ctx context.Context, bytes int64, work func(context.Context) ([]byte, error),
) ([]byte, error) {
	if err := engine.processors.Acquire(ctx, 1); err != nil {
		return nil, err
	}
	defer engine.processors.Release(1)
	if bytes > 0 && !engine.memory.tryAcquire(bytes) {
		return nil, errLensBusy
	}
	defer engine.memory.release(bytes)
	return work(ctx)
}

// helper finds a processor that nobody waits for, and memory for its work. It returns nil if there
// is none, and otherwise what gives both back.
func (engine *lensEngine) helper(bytes int64) (release func()) {
	if !engine.processors.TryAcquire(1) {
		return nil
	}
	if !engine.memory.tryAcquire(bytes) {
		engine.processors.Release(1)
		return nil
	}
	return func() {
		engine.memory.release(bytes)
		engine.processors.Release(1)
	}
}

// helperForList is helper for the small pictures of lists. Those that help count as well there, so that all of
// them together get only a part of the processors.
func (engine *lensEngine) helperForList(bytes int64) (release func()) {
	if !engine.thumbnails.TryAcquire(1) {
		return nil
	}
	giveBack := engine.helper(bytes)
	if giveBack == nil {
		engine.thumbnails.Release(1)
		return nil
	}
	return func() {
		giveBack()
		engine.thumbnails.Release(1)
	}
}

// computeChunk makes a chunk of a computed level, or finds it. That takes long to compute and little to
// keep. Who finds it kept, or waits while somebody else computes it, needs neither a processor nor memory.
// While it is computed, its size counts there and not among what is kept.
func (engine *lensEngine) computeChunk(
	ctx context.Context, key lensPartKey, picture *lensPicture, level lensLevel, index [5]int64,
) ([]byte, error) {
	var begun atomic.Pointer[time.Time]
	work, end := context.WithCancel(context.WithoutCancel(ctx))
	defer end()
	stop := context.AfterFunc(ctx, func() {
		start := begun.Load()
		if start == nil || time.Since(*start) < lensWorthFinishing || !engine.finishing.TryAcquire(1) {
			end()
			return
		}
		defer engine.finishing.Release(1)
		select {
		case <-work.Done():
		case <-time.After(lensLongestWork):
			end()
		}
	})
	defer stop()
	chunk, err := engine.kept(work, key, 0, func(work context.Context) ([]byte, error) {
		if err := engine.computing.Acquire(work, 1); err != nil {
			return nil, err
		}
		defer engine.computing.Release(1)
		return engine.withProcessor(work, picture.memory(level), func(work context.Context) ([]byte, error) {
			now := time.Now()
			begun.Store(&now)
			return picture.readChunk(work, level, index)
		})
	})
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	return chunk, err
}

// lensRecovered does work and makes an error of a panic. In a goroutine of its own nobody else
// would catch it, and it would end the whole process.
func lensRecovered(ctx context.Context, work func() error) (err error) {
	defer func() {
		if cause := recover(); cause != nil {
			// The cause may name a file, so only the log has it.
			slog.ErrorContext(ctx, "recovered panic in the Lens engine",
				"panic", fmt.Sprint(cause), "stack", string(debug.Stack()))
			err = errors.New("a part of the work ended early")
		}
	}()
	return work()
}

// lensPartKey names something that was decoded or computed from a version of a file: a chunk of a
// coarser level by its path, a strip or tile of a TIFF by its place, all of a PNG or JPEG, or a small
// picture. The list of an uploaded store has the path that it has there. A piece from an HDF5 file or that of a
// microscope has its place behind lensPiece.
type lensPartKey struct {
	version string
	path    string
	block   tiff.BlockKey
}

// lensDecoded is the path for all samples of a file, and those of its pieces begin with lensPiece. No
// chunk has such a path.
const (
	lensDecoded = "decoded"
	lensPiece   = "piece/"
)

// kept looks a part up, or has it computed and keeps it for the next request. It does not return
// before compute has, so compute can read from the file that this request has opened. While compute
// works, size bytes count as if they were kept already.
func (engine *lensEngine) kept(
	ctx context.Context, key lensPartKey, size int64, compute func(context.Context) ([]byte, error),
) ([]byte, error) {
	part, err := engine.parts.Get(ctx, key, size, compute)
	if errors.Is(err, bytecache.ErrFull) {
		return nil, errLensBusy
	}
	return part, err
}
