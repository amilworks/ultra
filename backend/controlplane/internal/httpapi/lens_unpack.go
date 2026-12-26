package httpapi

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"context"
	"errors"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"
)

const (
	lensUnpacksAtOnce = 2
	// lensFailureMemory is how long a failed attempt answers for the file, so that a
	// browser that keeps asking learns of the failure instead of starting another one.
	lensFailureMemory = time.Minute
	// lensMostBehind is how much may follow the last sample in its part of a gzip file.
	lensMostBehind = 1 << 30
)

// lensUnpacker writes uncompressed copies of gzip files into the derivative cache, where
// every chunk is one read. A file is unpacked once at a time, whoever asks for it.
type lensUnpacker struct {
	slots chan struct{}
	mu    sync.Mutex
	// jobs are running or failed a short time ago, by the path of the copy.
	jobs map[string]*lensUnpackJob
}

func newLensUnpacker() *lensUnpacker {
	return &lensUnpacker{
		slots: make(chan struct{}, lensUnpacksAtOnce),
		jobs:  map[string]*lensUnpackJob{},
	}
}

type lensUnpackJob struct {
	// volume is what the header announces. The copy ends with its last sample, or with what a FreeSurfer
	// file says behind it.
	volume  lensVolume
	written atomic.Int64
	done    chan struct{}
	// failure and failedAt are guarded by the unpacker and set before done is closed.
	failure  error
	failedAt time.Time
}

// lensPreparing is the error for a file whose uncompressed copy is still being written.
type lensPreparing struct{ job *lensUnpackJob }

func (lensPreparing) Error() string {
	return "an uncompressed copy of the file is being written"
}

// wait reports whether the work ended within the time.
func (preparing lensPreparing) wait(ctx context.Context, patience time.Duration) bool {
	timer := time.NewTimer(patience)
	defer timer.Stop()
	select {
	case <-preparing.job.done:
		return true
	case <-timer.C:
	case <-ctx.Done():
	}
	return false
}

func (preparing lensPreparing) answer() map[string]any {
	answer := map[string]any{"status": "preparing"}
	if written := preparing.job.written.Load(); written > 0 {
		answer["progress"] = float64(written) / float64(preparing.job.volume.end)
	}
	return answer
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
		if err != nil {
			return nil, lensVolume{}, err
		}
		return lensVolumeOf(source.format, file, info)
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
		job = &lensUnpackJob{volume: volume, done: make(chan struct{})}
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
	return buildAndPublishDecompressedNiftiSidecarWithCopy(
		ctx, identity.root, identity.resourceID, identity.sourceSHA256, sourcePath, target, job.copy,
	)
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
	target = io.MultiWriter(target, lensProgress{&job.written})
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

// lensProgress counts what is written through it.
type lensProgress struct{ written *atomic.Int64 }

func (progress lensProgress) Write(part []byte) (int, error) {
	progress.written.Add(int64(len(part)))
	return len(part), nil
}
