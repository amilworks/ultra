package httpapi

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"io"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"

	"github.com/klauspost/compress/gzip" // unpacks about twice as fast as compress/gzip
)

const (
	lensUnpacksAtOnce = 2
	// lensFailureMemory is how long a failed attempt answers for the file, so that a
	// browser that keeps asking learns of the failure instead of starting another one.
	lensFailureMemory = time.Minute
	// lensMostBehind is how much may follow the last sample in its part of a gzip file.
	lensMostBehind = 1 << 30
	// lensMoment is how long a document waits for the whole copy, although some of the file could be
	// shown. Most copies are whole by then, and nobody hears that they were being written.
	lensMoment = 500 * time.Millisecond
)

// lensUnpacker writes uncompressed copies of gzip files into the derivative cache, where
// every chunk is one read. A file is unpacked once at a time, whoever asks for it.
type lensUnpacker struct {
	slots chan struct{}
	// diskFree is how many bytes the disk has left. room is held while a job makes room for its copy.
	diskFree func(path string) (int64, error)
	room     sync.Mutex
	mu       sync.Mutex
	// jobs are running or failed a short time ago, by the path of the copy.
	jobs map[string]*lensUnpackJob
}

func newLensUnpacker() *lensUnpacker {
	return &lensUnpacker{
		slots:    make(chan struct{}, lensUnpacksAtOnce),
		diskFree: diskFree,
		jobs:     map[string]*lensUnpackJob{},
	}
}

type lensUnpackJob struct {
	// volume is what the header announces. The copy ends with its last sample, or with what a FreeSurfer
	// file says behind it.
	volume  lensVolume
	written atomic.Int64
	// stage is the file that is being written. some is closed when there is a time point in it.
	stage      atomic.Pointer[fs.FileInfo]
	some, done chan struct{}
	hasSome    bool // only for the goroutine that writes
	// hasRoom is set when the disk has room for the copy. It is guarded by the unpacker.
	hasRoom bool
	// failure and failedAt are guarded by the unpacker and set before done is closed.
	failure  error
	failedAt time.Time
}

// lensPreparing is the error for a file whose uncompressed copy is still being written.
type lensPreparing struct{ job *lensUnpackJob }

func (lensPreparing) Error() string {
	return "an uncompressed copy of the file is being written"
}

// wait returns when the copy is whole. After a moment it is enough if there is something to show,
// and when the patience is over it reports that there is nothing.
func (preparing lensPreparing) wait(ctx context.Context, patience time.Duration) bool {
	moment, end := time.NewTimer(min(lensMoment, patience)), time.NewTimer(patience)
	defer moment.Stop()
	defer end.Stop()
	select {
	case <-preparing.job.done:
		return true
	case <-moment.C:
	case <-ctx.Done():
		return false
	}
	select {
	case <-preparing.job.done:
		return true
	case <-preparing.job.some:
		return true
	case <-end.C:
	case <-ctx.Done():
	}
	return preparing.job.times() > 0
}

func (preparing lensPreparing) answer() map[string]any {
	answer := map[string]any{"status": "preparing"}
	if preparing.job.written.Load() > 0 {
		answer["progress"] = preparing.job.progress()
	}
	return answer
}

// progress is how much of the copy is written, from 0 to 1. It is not 1 before the job has ended,
// because its last step compares the checksum.
func (job *lensUnpackJob) progress() float64 {
	return min(float64(job.written.Load())/float64(job.volume.end), 0.99)
}

// times is how many time points of a series can be shown already. A file has all time points of one
// channel before those of the next. If it says something behind its samples, it has to be there whole.
func (job *lensUnpackJob) times() int64 {
	if job.stage.Load() == nil || job.volume.shape[0] < 2 || job.volume.behind > 0 {
		return 0
	}
	volumes := (job.written.Load() - job.volume.start) / job.volume.volumeBytes
	return max(volumes-(job.volume.shape[1]-1)*job.volume.shape[0], 0)
}

// Write counts what is written to the copy.
func (job *lensUnpackJob) Write(part []byte) (int, error) {
	job.written.Add(int64(len(part)))
	if !job.hasSome && job.times() > 0 {
		job.hasSome = true
		close(job.some)
	}
	return len(part), nil
}

// lensGrowing is a copy that is still being written. A part that is not there yet is lensPreparing.
type lensGrowing struct {
	file io.ReaderAt
	job  *lensUnpackJob
}

func (growing lensGrowing) ReadAt(into []byte, at int64) (int, error) {
	if at+int64(len(into)) > growing.job.written.Load() {
		return 0, lensPreparing{growing.job}
	}
	return growing.file.ReadAt(into, at)
}

// openStage opens the copy that a job is writing, if there is something to show in it. Its name
// belongs to the upload and not to the job, so it may be the file of another one.
func (job *lensUnpackJob) openStage(source *lensSource) (*os.File, error) {
	if job.times() == 0 {
		return nil, lensPreparing{job}
	}
	name, err := niftiSidecarStageName(source.record.FileID)
	if err != nil {
		return nil, err
	}
	file, info, err := openLensFile(source.uploads, resourceDerivedDir+"/"+name)
	switch {
	case errors.Is(err, fs.ErrNotExist):
		return nil, lensPreparing{job}
	case err != nil:
		return nil, err
	case !os.SameFile(info, *job.stage.Load()):
		_ = file.Close()
		return nil, lensPreparing{job}
	}
	return file, nil
}

// lensIsCompressed goes by the content, because names are often wrong.
func lensIsCompressed(file io.ReaderAt) (bool, error) {
	start := make([]byte, 2)
	if _, err := file.ReadAt(start, 0); err != nil && !errors.Is(err, io.EOF) {
		return false, err
	}
	return bytes.Equal(start, []byte{0x1f, 0x8b}), nil
}

// openUnpacked opens the uncompressed copy of a file, or has it written.
func (engine *lensEngine) openUnpacked(
	source *lensSource, compressed *os.File,
) (*os.File, lensVolume, error) {
	if !niftiDecompressCacheEnabled() {
		return nil, lensVolume{}, lensUnsupported(lensReasonDisabled)
	}
	identity := niftiDecompressedSidecarIdentity{
		root: source.uploadRoot, resourceID: source.record.FileID, sourceSHA256: source.digest,
	}
	if ready := readyDecompressedNiftiSidecar(identity); ready != "" {
		file, info, err := openLensFile(source.uploads, resourceDerivedDir+"/"+filepath.Base(ready))
		if err == nil {
			file, volume, err := lensVolumeOf(source.format, file, info)
			volume.isUnpacked = true
			return file, volume, err
		}
		// It may have been removed a moment ago, and is then written again.
		if !errors.Is(err, fs.ErrNotExist) {
			return nil, lensVolume{}, err
		}
	}
	announced, err := readLensAnnouncement(source.format, compressed)
	if err != nil {
		return nil, lensVolume{}, err
	}
	return nil, lensVolume{}, engine.unpacker.unpack(identity, source.filePath(), announced)
}

// readLensAnnouncement reads the header of a compressed file, before anything is written.
func readLensAnnouncement(format string, compressed io.Reader) (lensVolume, error) {
	unpacked, err := gzip.NewReader(compressed)
	if err != nil {
		return lensVolume{}, lensContentError(err, lensReasonDamaged)
	}
	defer unpacked.Close()
	volume, err := readLensVolume(format, unpacked)
	if err == nil {
		// Whatever keeps the copy from being shown is known before it is written.
		_, err = volume.picture(nil)
	}
	return volume, err
}

// unpack starts the work if nobody has. The error says how far it is, or that it failed.
func (unpacker *lensUnpacker) unpack(
	identity niftiDecompressedSidecarIdentity, sourcePath string, volume lensVolume,
) error {
	target, ok := niftiDecompressedSidecarPath(identity)
	if !ok {
		return errors.New("the upload has no place for a copy")
	}
	unpacker.mu.Lock()
	defer unpacker.mu.Unlock()
	for path, job := range unpacker.jobs {
		if job.failure != nil && time.Since(job.failedAt) > lensFailureMemory {
			delete(unpacker.jobs, path)
		}
	}
	job, ok := unpacker.jobs[target]
	if !ok {
		job = &lensUnpackJob{volume: volume, some: make(chan struct{}), done: make(chan struct{})}
		unpacker.jobs[target] = job
		// The work does not belong to the request: the next one finds the copy, even if
		// this one is given up.
		go func() {
			unpacker.finish(identity, target, job, lensRecovered(context.Background(), func() error {
				return unpacker.run(identity, sourcePath, target, job)
			}))
		}()
	}
	if job.failure != nil {
		return job.failure
	}
	return lensPreparing{job}
}

func (unpacker *lensUnpacker) run(
	identity niftiDecompressedSidecarIdentity, sourcePath, target string, job *lensUnpackJob,
) error {
	unpacker.slots <- struct{}{}
	defer func() { <-unpacker.slots }()
	ctx, cancel := context.WithTimeout(context.Background(), niftiDecompressTimeout())
	defer cancel()
	if readyDecompressedNiftiSidecar(identity) != "" {
		return nil // Another job has finished in between, and nobody needs room.
	}
	if err := unpacker.makeRoom(ctx, identity.root, job); err != nil {
		return err
	}
	return buildAndPublishDecompressedNiftiSidecarWithCopy(
		ctx, identity.root, identity.resourceID, identity.sourceSHA256, sourcePath, target, job.copy,
	)
}

// makeRoom removes old copies if there is no room for the one of a job, which counts as taken from then
// on.
func (unpacker *lensUnpacker) makeRoom(ctx context.Context, root string, job *lensUnpackJob) error {
	unpacker.room.Lock()
	defer unpacker.room.Unlock()
	coming := int64(0)
	unpacker.mu.Lock()
	for _, other := range unpacker.jobs {
		if other.hasRoom && other.failure == nil {
			coming += max(other.volume.end-other.written.Load(), 0)
		}
	}
	unpacker.mu.Unlock()
	if err := limitUnpackedCopies(ctx, root, job.volume.end, coming, unpacker.diskFree); err != nil {
		return err
	}
	unpacker.mu.Lock()
	defer unpacker.mu.Unlock()
	job.hasRoom = true
	return nil
}

func (unpacker *lensUnpacker) finish(
	identity niftiDecompressedSidecarIdentity, target string, job *lensUnpackJob, err error,
) {
	var refusal lensRefusal
	if err != nil && !errors.As(err, &refusal) {
		slog.Error("lens could not write an uncompressed copy",
			"resource_id", identity.resourceID, "error", lensPlainError(err))
		err = lensUnreadable(lensReasonPreparing)
	}
	unpacker.mu.Lock()
	defer unpacker.mu.Unlock()
	if err == nil {
		delete(unpacker.jobs, target)
	}
	job.failure = err
	job.failedAt = time.Now()
	close(job.done)
}

// copy writes the bytes the header announces, and what a FreeSurfer file may say behind them, but never
// more, because a gigabyte of zeros packs into a megabyte. A gzip file may have several parts, one after
// the other. Those after the last sample are not looked at: they need not even be gzip data.
func (job *lensUnpackJob) copy(target io.Writer, packed io.Reader) (int64, error) {
	if file, ok := target.(*os.File); ok {
		if info, err := file.Stat(); err == nil {
			job.stage.Store(&info)
		}
	}
	target = io.MultiWriter(target, job)
	source := bufio.NewReader(packed)
	part := new(gzip.Reader)
	written := int64(0)
	for written < job.volume.end {
		if err := part.Reset(source); err != nil {
			return written, lensGzipError(err)
		}
		part.Multistream(false)
		count, err := copyWithPooledBuffer(target, io.LimitReader(part, job.volume.end-written))
		written += count
		if err != nil {
			return written, lensGzipError(err)
		}
	}
	if job.volume.behind > 0 {
		count, err := io.CopyN(target, part, job.volume.behind)
		written += count
		if err != nil && !errors.Is(err, io.EOF) {
			return written, lensGzipError(err)
		}
	}
	if err := checkGzipPart(part, lensMostBehind); err != nil {
		return written, lensGzipError(err)
	}
	return written, nil
}

var errTooMuchBehind = errors.New("too much follows the last sample")

// checkGzipPart reads what is left of a part of a gzip file, because gzip compares its checksum only at
// the end. It may be any amount: damaged data can unpack to more than there was. So it reads at most
// so many bytes.
func checkGzipPart(part *gzip.Reader, most int64) error {
	part.Multistream(false)
	switch _, err := io.CopyN(io.Discard, part, most); {
	case err == nil:
		return errTooMuchBehind
	case !errors.Is(err, io.EOF):
		return err
	}
	return nil
}

func lensGzipError(err error) error {
	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
		return lensUnreadable(lensReasonTruncated)
	}
	return lensContentError(err, lensReasonDamaged)
}
