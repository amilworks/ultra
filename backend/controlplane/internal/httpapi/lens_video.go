package httpapi

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"io"
	"io/fs"
	"math"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/raster"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/video"
)

// A video is presented like any other file: its pictures are the time points of an array. The browser has a
// decoder for them, mostly in its hardware, and the server has none. So the server says where each picture
// lies in the file and hands the file out in parts, and the reader in the browser makes the chunks of the array
// itself. engine/docs/wire.md says how. The pictures of some AVI and MOV files are plain samples, or a JPEG
// or PNG each. No browser plays those, and the server makes their chunks as those of every other file.

const (
	// lensVideoFolder has what only a video has. No level is called like that.
	lensVideoFolder = "video/"
	lensVideoIndex  = lensVideoFolder + "index"
	lensVideoParts  = lensVideoFolder + "parts/"
	// lensVideoPart is the size of the parts that the file is handed out in. On a slow line the first picture
	// comes with the first part, and on a fast one the browser asks for several at the same time.
	lensVideoPart = 256 << 10
	// lensVideoFrame is what the index has for each picture: its place in the file and its size, both in bytes,
	// and which time point it is.
	lensVideoFrame = 16
	// lensVideoPatience is how long the page waits to learn whether a video is shown, before it opens it.
	lensVideoPatience = 3 * time.Second
	// lensLongestIndex is how long the list of the pictures may take. Most files have one, and the others are
	// read from the beginning to the end.
	lensLongestIndex = time.Minute
	// lensMaxStillBytes is the most that a JPEG or PNG of a video may have. One of 8K has less.
	lensMaxStillBytes = 64 << 20
)

// lensVideo is what is kept of a video.
type lensVideo struct {
	*video.File
	// channels and number are those of the first picture, if the pictures are stills.
	channels int64
	number   samples.Number
	// refusal is why the file is not shown.
	refusal error
}

// lensVideoPlanes says of how many planes of a TIFF file the places take as much memory. Those of a frame
// take 32 bytes.
func lensVideoPlanes(content *lensVideo) int64 {
	if content.File == nil {
		return 0
	}
	return int64(len(content.Frames)) / 8
}

// lensVideoFacts tell the reader how to decode a video.
type lensVideoFacts struct {
	// Codec and Config are for the VideoDecoder of the browser.
	Codec  string `json:"codec"`
	Config []byte `json:"config,omitempty"`
	// Width and Height are those of a decoded picture, which is turned to the right so often by 90 degrees.
	Width  int64 `json:"width"`
	Height int64 `json:"height"`
	Turned int   `json:"turned,omitempty"`
	// Red and Blue are how much of the brightness they are, and IsFull means that it goes from 0 to 255.
	Red    float64 `json:"red"`
	Blue   float64 `json:"blue"`
	IsFull bool    `json:"full,omitempty"`
	// Index is where the list of the pictures is, Parts the folder with the parts of the file, by their
	// numbers. All have PartBytes, but the last one, with which the file has Bytes.
	Index     string `json:"index"`
	Parts     string `json:"parts"`
	PartBytes int64  `json:"part_bytes"`
	Bytes     int64  `json:"bytes"`
}

// findVideo opens a video and reads its index, or finds it kept. The file is only open if there is no error.
func (engine *lensEngine) findVideo(
	ctx context.Context, source *lensSource,
) (*lensVideo, lensOpenFile, error) {
	file, info, err := source.open()
	if err != nil {
		return nil, lensOpenFile{}, err
	}
	open := lensOpenFile{file, info.Size(), lensVersion(source.digest, info, false)}
	content, err := engine.videos.find(ctx, open.version, source.isForList, func(ctx context.Context) (*lensVideo, error) {
		return readLensVideo(ctx, file, info.Size(), lensLongestIndex)
	})
	if err == nil {
		err = content.refusal
	}
	if err != nil {
		_ = file.Close()
		return nil, lensOpenFile{}, err
	}
	return content, open, nil
}

// readLensVideo describes a video. What it refuses is kept as well, because the interface asks for it before it
// opens a file. That goes for a file, too, that takes longer than the patience: the next one who asks would
// wait as long, and nobody else could open a video meanwhile.
func readLensVideo(ctx context.Context, file io.ReaderAt, size int64, patience time.Duration) (*lensVideo, error) {
	within, cancel := context.WithTimeout(ctx, patience)
	defer cancel()
	content, err := describeLensVideo(within, file, size)
	if errors.Is(err, context.DeadlineExceeded) && ctx.Err() == nil {
		err = lensUnsupported(lensReasonFormat)
	}
	var refusal lensRefusal
	if errors.As(err, &refusal) {
		return &lensVideo{refusal: refusal}, nil
	}
	return content, err
}

// lensOpenFile is a file with its size, and with the name of what it has in it now.
type lensOpenFile struct {
	fs.File
	size    int64
	version string
}

func (file lensOpenFile) ReadAt(into []byte, offset int64) (int, error) {
	return file.File.(io.ReaderAt).ReadAt(into, offset)
}

// checkLensVideo refuses pictures that would be shown with wrong colours. A film for a bright screen would
// look dull, and browsers give nobody the samples of it.
func checkLensVideo(content *video.File) error {
	colour := content.Colour
	_, _, isKnown := content.Weights()
	switch {
	case colour.Bits != 8 || colour.IsHDR():
		return lensUnsupported(lensReasonDataType)
	case !isKnown || colour.Across == 0:
		return lensUnsupported(lensReasonFormat)
	}
	return nil
}

// describeLensVideo reads the index of a video and refuses what is not shown.
func describeLensVideo(ctx context.Context, file io.ReaderAt, size int64) (*lensVideo, error) {
	content, err := video.Open(ctx, file, size)
	if err != nil {
		return nil, lensVideoError(err)
	}
	described := &lensVideo{File: content, channels: 3, number: samples.Uint8}
	if content.Stills == nil {
		return described, checkLensVideo(content)
	}
	if !content.Stills.IsPacked {
		if content.Stills.IsGrey() {
			described.channels = 1
		}
		return described, nil
	}
	first, err := openLensStill(file, content, 0)
	if err != nil {
		return nil, err
	}
	described.channels, described.number = first.Channels, first.Number
	content.Width, content.Height = first.Width, first.Height
	return described, nil
}

// lookAtVideo says whether the engine shows a video, and whether there is something to hear. If that is not
// known in time, the page opens the file and learns the rest then. It closes the source, however late.
func (engine *lensEngine) lookAtVideo(source *lensSource, patience time.Duration) (hasSound bool, err error) {
	type found struct {
		hasSound bool
		err      error
	}
	answer := make(chan found, 1)
	go func() {
		defer source.close()
		content, file, err := engine.findVideo(context.Background(), source)
		if err != nil {
			answer <- found{err: err}
			return
		}
		answer <- found{content.HasSound, file.Close()}
	}()
	late := time.NewTimer(patience)
	defer late.Stop()
	select {
	case found := <-answer:
		return found.hasSound, found.err
	case <-late.C:
		return false, nil
	}
}

func (engine *lensEngine) openVideo(ctx context.Context, source *lensSource) (*lensFile, error) {
	content, file, err := engine.findVideo(ctx, source)
	if err != nil {
		return nil, err
	}
	picture := lensVideoPicture(content, file.size)
	if content.Stills != nil {
		stills := &lensStills{engine: engine, content: content, file: file}
		picture.read = stills.read
	}
	if err := picture.check(); err != nil {
		_ = file.Close()
		return nil, err
	}
	return &lensFile{
		digest: source.digest, version: file.version, pictures: []*lensPicture{picture}, close: file.Close,
	}, nil
}

// upright is how large the pictures are as they are seen.
func (content *lensVideo) upright() (width, height int64) {
	if content.Turned%2 == 1 {
		return content.Height, content.Width
	}
	return content.Width, content.Height
}

// lensVideoPicture describes the array. Its rows and columns are those of the upright picture.
func lensVideoPicture(content *lensVideo, size int64) *lensPicture {
	width, height := content.upright()
	aspect := content.Aspect
	if content.Turned%2 == 1 {
		aspect[0], aspect[1] = aspect[1], aspect[0]
	}
	picture := &lensPicture{
		number:   content.number,
		order:    binary.LittleEndian,
		together: content.channels,
		spacing:  [3]float64{float64(aspect[0]) / float64(aspect[1]), 1, 1},
		// Nobody can ask the server for a chunk of a video that the browser has to decode.
		read: func(context.Context, int, [5]int64, [5]int64, []byte) error { return fs.ErrNotExist },
	}
	if content.channels == 3 {
		picture.facts.Semantics = lensColour
	}
	shape := [5]int64{int64(len(content.Times)), content.channels, 1, height, width}
	picture.grids = []lensGrid{{shape, picture.finestChunk(shape, lensBlock{width: 1, height: 1})}}
	picture.facts.Time = lensVideoTime(content.File)
	if content.Stills == nil {
		red, blue, _ := content.Weights()
		picture.facts.Video = &lensVideoFacts{
			Codec: content.Codec, Config: content.Config,
			Width: content.Width, Height: content.Height, Turned: content.Turned,
			Red: red, Blue: blue, IsFull: content.Colour.IsFull,
			Index: lensVideoIndex, Parts: lensVideoParts, PartBytes: lensVideoPart, Bytes: size,
		}
	}
	return picture
}

func lensVideoTime(content *video.File) *lensTime {
	rate, isEven := content.Rate()
	if rate == 0 {
		return nil
	}
	times := &lensTime{Step: 1 / rate, Unit: "second"}
	if !isEven {
		times.At = make([]float64, len(content.Times))
		for i, at := range content.Times {
			// A tenth of a millisecond is enough, and shorter to write.
			times.At[i] = math.Round(float64(at)/float64(content.Scale)*1e4) / 1e4
		}
	}
	return times
}

// lensVideoError says what an error of the reader of videos means to the user.
func lensVideoError(err error) error {
	switch {
	case errors.Is(err, video.ErrUnsupported):
		return lensUnsupported(lensReasonFormat)
	case errors.Is(err, video.ErrDamaged):
		return lensUnreadable(lensReasonDamaged)
	}
	return err
}

// serveVideoPart sends the list of the pictures, or a part of the file as it was uploaded.
func (engine *lensEngine) serveVideoPart(
	w http.ResponseWriter, r *http.Request, source *lensSource, content, path string,
) error {
	if content != lensContent(source.digest) {
		return errLensSuperseded
	}
	found, file, err := engine.findVideo(r.Context(), source)
	if err != nil {
		return err
	}
	defer file.Close()
	if found.Stills != nil {
		return fs.ErrNotExist
	}
	if path == lensVideoIndex {
		return engine.serveSamples(w, r, lensVideoList(found.File), lensImmutable)
	}
	name, ok := strings.CutPrefix(path, lensVideoParts)
	number, err := strconv.ParseInt(name, 10, 64)
	if !ok || err != nil || strconv.FormatInt(number, 10) != name || number < 0 || number > (file.size-1)/lensVideoPart {
		return fs.ErrNotExist
	}
	offset := number * lensVideoPart
	return serveLensObject(w, r, io.NewSectionReader(file, offset, min(lensVideoPart, file.size-offset)), lensImmutable)
}

// lensVideoList writes the pictures in the order in which they are decoded. The highest bit of the size says
// that a decoder can begin with the picture. One that nobody sees is at the time point -1.
func lensVideoList(content *video.File) []byte {
	list := make([]byte, 0, lensVideoFrame*len(content.Frames))
	for _, frame := range content.Frames {
		size := uint32(frame.Size)
		if frame.IsKey {
			size |= 1 << 31
		}
		list = binary.LittleEndian.AppendUint64(list, uint64(frame.Offset))
		list = binary.LittleEndian.AppendUint32(list, size)
		list = binary.LittleEndian.AppendUint32(list, uint32(frame.Shown))
	}
	return list
}

// lensStills reads the pictures of a video that are plain samples, or a JPEG or PNG each.
type lensStills struct {
	engine  *lensEngine
	content *lensVideo
	file    lensOpenFile
}

func (stills *lensStills) read(ctx context.Context, _ int, first, size [5]int64, into []byte) error {
	content := stills.content
	width, height := content.upright()
	shape := [5]int64{1, content.channels, 1, height, width}
	bytes := content.number.Bytes()
	each := size
	each[0] = 1
	for t := range size[0] {
		planes, err := stills.planes(ctx, first[0]+t)
		if err != nil {
			return err
		}
		from := first
		from[0] = 0
		lensCopyBox(into[t*lensBoxSize(each)*bytes:], each, [5]int64{}, planes, shape, from, each, bytes)
	}
	return nil
}

// planes makes the samples of a time point, or finds them.
func (stills *lensStills) planes(ctx context.Context, time int64) ([]byte, error) {
	content := stills.content
	// Stills are shown in the order in which they are in the file, but some may be left out.
	number := slices.IndexFunc(content.Frames, func(frame video.Frame) bool { return int64(frame.Shown) == time })
	if number < 0 {
		return nil, fs.ErrNotExist
	}
	key := lensPartKey{version: stills.file.version, path: "still/" + strconv.Itoa(number)}
	size := content.Width * content.Height * content.channels * content.number.Bytes()
	turn := func(planes []byte) {
		raster.Turn(planes, int(content.Width), int(content.Height), int(content.number.Bytes()), content.Turned)
	}
	coded := lensStillSize(content.File, number)
	if !content.Stills.IsPacked {
		return stills.engine.kept(ctx, key, coded+size, func(context.Context) ([]byte, error) {
			coded, err := lensStillBytes(stills.file, content.File, number)
			if err != nil {
				return nil, err
			}
			planes, err := content.Stills.Planes(coded, content.Width, content.Height)
			if err != nil {
				return nil, lensVideoError(err)
			}
			turn(planes)
			return planes, nil
		})
	}
	// While one is decoded, it needs a few times its size.
	return stills.engine.kept(ctx, key, coded+4*size, func(ctx context.Context) ([]byte, error) {
		still, err := openLensStill(stills.file, content.File, number)
		if err != nil {
			return nil, err
		}
		if still.Width != content.Width || still.Height != content.Height ||
			still.Channels != content.channels || still.Number != content.number {
			return nil, lensUnreadable(lensReasonDamaged) // It is not one of this film.
		}
		planes, err := still.Decode(ctx)
		if err != nil {
			return nil, lensRasterError(err)
		}
		turn(planes)
		return planes, nil
	})
}

// lensStillSize is how much of a picture is read. A file may say that one of plain samples has more bytes
// than its samples.
func lensStillSize(content *video.File, number int) int64 {
	size := content.Frames[number].Size
	if !content.Stills.IsPacked {
		size = min(size, content.Stills.Bytes(content.Height))
	}
	return size
}

func lensStillBytes(file io.ReaderAt, content *video.File, number int) ([]byte, error) {
	size := lensStillSize(content, number)
	if content.Stills.IsPacked && size > lensMaxStillBytes {
		return nil, lensUnsupported(lensReasonNoCoarseLevel)
	}
	coded := make([]byte, size)
	if _, err := file.ReadAt(coded, content.Frames[number].Offset); err != nil && !errors.Is(err, io.EOF) {
		return nil, err
	}
	return coded, nil
}

// openLensStill reads the header of a picture that is a JPEG or PNG file of its own.
func openLensStill(file io.ReaderAt, content *video.File, number int) (*raster.Picture, error) {
	coded, err := lensStillBytes(file, content, number)
	if err != nil {
		return nil, err
	}
	coded = content.Stills.Packed(coded)
	still, err := raster.Open(bytes.NewReader(coded), int64(len(coded)))
	if err != nil {
		return nil, lensRasterError(err)
	}
	if still.Work() > lensMaxBlockBytes {
		return nil, lensUnsupported(lensReasonNoCoarseLevel)
	}
	return still, nil
}
