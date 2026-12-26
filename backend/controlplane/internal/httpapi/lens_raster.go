package httpapi

import (
	"context"
	"encoding/binary"
	"errors"
	"runtime"
	"strings"
	"sync"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/raster"
)

const (
	// lensMaxRasterBytes is the most that a PNG or JPEG may have when it is decoded. What does not fit
	// into lensPartsBytes would be decoded again for every chunk. The difference is room for other
	// parts.
	lensMaxRasterBytes = 320 << 20
	// lensRasterWorkBytes is what all decoders may take together, and so the most that one may
	// need. Those that need little have their own share, so that a figure does not wait behind
	// photos.
	lensRasterWorkBytes      = 448 << 20
	lensSmallRasterWorkBytes = 64 << 20
	lensSmallRasterBytes     = 16 << 20
)

// openRaster opens a PNG or JPEG. These formats can only be decoded as a whole, which happens
// right away, so that a damaged file is known as one before any of it is shown. A photo that is
// shown through its copy because it is so large is not decoded, and nobody learns that it is damaged.
func (engine *lensEngine) openRaster(ctx context.Context, source *lensSource) (*lensFile, error) {
	file, info, err := source.open()
	if err != nil {
		return nil, err
	}
	defer file.Close()
	content, err := raster.Open(file, info.Size())
	if err != nil {
		return nil, lensRasterError(err)
	}
	bytes := content.Bytes()
	if bytes > lensMaxRasterBytes || content.Work() > lensRasterWorkBytes {
		return nil, lensUnsupported(lensReasonNoCoarseLevel)
	}
	picture := lensRasterPicture(content)
	if err := picture.check(); err != nil {
		return nil, err
	}
	// Who looks at the photo when its copy becomes ready goes on with the photo. Otherwise everything would be
	// loaded again before their eyes.
	isShown := source.content == lensContent(source.digest)
	if source.hasCopies && isLensPoster(content) && !isShown {
		if copied, err := engine.openCopy(ctx, source); err == nil {
			like := copied.pictures[0]
			if like.number == picture.number && like.grids[0].shape == picture.grids[0].shape {
				return copied, nil
			}
			_ = copied.close()
		}
	}
	version := lensVersion(source.digest, info, false)
	if refusal, ok := engine.refusals.get(version); ok {
		return nil, refusal
	}
	all, err := engine.decodeRaster(ctx, lensPartKey{version: version, path: lensDecoded}, content)
	if err != nil {
		err = lensRasterError(err)
		var refusal lensRefusal
		if errors.As(err, &refusal) {
			engine.refusals.put(version, refusal)
		}
		return nil, err
	}
	picture.facts.Notes = strings.Fields(string(all[bytes:]))
	picture.read = func(_ context.Context, _ int, first, size [5]int64, into []byte) error {
		shape := picture.grids[0].shape
		lensCopyBox(into, size, [5]int64{}, all, shape, first, size, picture.number.Bytes())
		return nil
	}
	return &lensFile{
		digest: source.digest, version: version,
		pictures: []*lensPicture{picture}, close: func() error { return nil },
	}, nil
}

// isLensPoster reports whether a picture is better shown through its copy, which has tiles. Of two that take
// more than half of lensPartsBytes only one is kept. If two people looked at them, each would be decoded
// again and again. But the copy must have the same samples, and nobody knows what the program that writes it
// makes of a picture that is not plain.
func isLensPoster(content *raster.Picture) bool {
	return content.Bytes() > lensPartsBytes/2 && content.IsPlain
}

// lensRefusals has the pictures of which it was found out only by decoding them that they cannot be shown.
// That may take a second, and every chunk of their copies asks for it.
type lensRefusals struct {
	mu   sync.Mutex
	kept map[string]lensRefusal // by the version of the file
}

// lensMaxRefusals is so large that the pictures somebody looks at are hardly ever forgotten.
const lensMaxRefusals = 1024

func (refusals *lensRefusals) get(version string) (refusal lensRefusal, ok bool) {
	refusals.mu.Lock()
	defer refusals.mu.Unlock()
	refusal, ok = refusals.kept[version]
	return refusal, ok
}

func (refusals *lensRefusals) put(version string, refusal lensRefusal) {
	refusals.mu.Lock()
	defer refusals.mu.Unlock()
	if refusals.kept == nil || len(refusals.kept) >= lensMaxRefusals {
		refusals.kept = map[string]lensRefusal{}
	}
	refusals.kept[version] = refusal
}

// decodeRaster decodes a picture as soon as there are memory and a processor for it, or finds it decoded.
// While it is decoded, its memory counts as the one of a decoder.
func (engine *lensEngine) decodeRaster(
	ctx context.Context, key lensPartKey, content *raster.Picture,
) ([]byte, error) {
	share, work, taken := engine.rasterWork, content.Work(), int64(0)
	if work <= lensSmallRasterBytes {
		share = engine.smallRasterWork
	}
	defer func() {
		if taken > lensSmallRasterBytes {
			// What a decoder leaves behind is in memory until it is collected, and so is a photo that had
			// to go for this one. By itself Go lets as much pile up as there is in use, which would be
			// several photos.
			runtime.GC()
		}
		share.Release(taken)
	}()
	return engine.kept(ctx, key, 0, func(ctx context.Context) ([]byte, error) {
		if err := share.Acquire(ctx, work); err != nil {
			return nil, err
		}
		taken = work
		return engine.withProcessor(ctx, 0, func(ctx context.Context) ([]byte, error) {
			all, err := content.Decode(ctx)
			// The notes are known only now, and nobody decodes the picture again for them. So they are
			// kept behind the samples.
			return append(all, strings.Join(content.Notes, " ")...), err
		})
	})
}

func lensRasterPicture(content *raster.Picture) *lensPicture {
	picture := &lensPicture{
		number:   content.Number,
		order:    binary.LittleEndian,
		together: content.Channels,
		spacing:  [3]float64{1, 1, 1},
	}
	if content.Channels == 3 {
		picture.facts.Semantics = lensColour
	}
	shape := [5]int64{1, content.Channels, 1, content.Height, content.Width}
	picture.grids = []lensGrid{{shape, picture.finestChunk(shape, lensBlock{width: 1, height: 1})}}
	return picture
}

// lensRasterError says what an error of the decoder means to the user.
func lensRasterError(err error) error {
	switch {
	case errors.Is(err, raster.ErrUnsupported):
		return lensUnsupported(lensReasonFormat)
	case errors.Is(err, raster.ErrDamaged):
		return lensUnreadable(lensReasonDamaged)
	}
	return err
}
