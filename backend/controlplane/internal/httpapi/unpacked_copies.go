package httpapi

import (
	"context"
	"errors"
	"io/fs"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// Uncompressed copies of packed volumes lie in the derivative cache, see nifti_sidecar_publication.go.
// Every one of them can be made again. So together they may take only a part of the disk, and the ones
// that nobody has used for the longest time go first.

const (
	// unpackedCopiesReserve stays free on the disk beside a new copy, for everything else.
	unpackedCopiesReserve = 1 << 30
	// unpackedCopyRest is how long a copy stays after it was used, however little room there is. Who
	// looks at a file would otherwise wait for it again and again.
	unpackedCopyRest = time.Hour
	// unpackedCopyUse is how exactly it is known when a copy was used last. Its time is set for that,
	// and a request that only reads should not have to write.
	unpackedCopyUse        = 10 * time.Minute
	unpackedCopiesInterval = time.Hour
)

var errNoRoomForCopy = errors.New("the disk has no room for an uncompressed copy")

// unpackedCopiesMost is how many bytes the copies may take. If nobody has set it, it is a quarter of
// what would be free without them, so that they make room when the disk fills up with other things.
func unpackedCopiesMost(free, taken int64) int64 {
	raw := strings.TrimSpace(os.Getenv("ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE_MAX_BYTES"))
	if most, err := strconv.ParseInt(raw, 10, 64); err == nil && most > 0 {
		return most
	}
	return (free + taken) / 4
}

// diskFree is how many bytes can still be written below a path.
func diskFree(path string) (int64, error) {
	var disk syscall.Statfs_t
	if err := syscall.Statfs(path, &disk); err != nil {
		return 0, err
	}
	free, ok := checkedNonNegativeProduct(int64(min(disk.Bavail, math.MaxInt64)), int64(disk.Bsize))
	if !ok {
		return math.MaxInt64, nil
	}
	return free, nil
}

// unpackedCopy is a copy, or one that was begun and not finished.
type unpackedCopy struct {
	name, resourceID string
	isStage          bool
	info             fs.FileInfo
}

// isAtRest says that nobody has used the copy, or written to it, for so long that it may go.
func (copied unpackedCopy) isAtRest() bool {
	return time.Since(copied.info.ModTime()) >= unpackedCopyRest
}

// unpackedCopyNamed takes the name of a copy apart. No other name is ever removed here.
func unpackedCopyNamed(name string) (copied unpackedCopy, ok bool) {
	copied.name = name
	if id, isStage := strings.CutSuffix(name, "__nifti.stage.nii"); isStage {
		copied.resourceID, copied.isStage = strings.CutPrefix(id, ".")
		return copied, copied.isStage && domain.IsCanonicalResourceID(copied.resourceID)
	}
	const between = "__nifti.sha256-"
	cut := strings.LastIndex(name, between)
	if cut < 0 {
		return copied, false
	}
	copied.resourceID = name[:cut]
	digest, isCopy := strings.CutSuffix(name[cut+len(between):], ".nii")
	return copied, isCopy && isSHA256Hex(digest) && domain.IsCanonicalResourceID(copied.resourceID)
}

// unpackedCopiesIn lists the copies, those that were used last at the end.
func unpackedCopiesIn(uploads *os.Root) (copies []unpackedCopy, taken int64, err error) {
	directory, err := uploads.Open(resourceDerivedDir)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, 0, nil
	}
	if err != nil {
		return nil, 0, err
	}
	defer directory.Close()
	names, err := directory.Readdirnames(-1)
	if err != nil {
		return nil, 0, err
	}
	for _, name := range names {
		copied, ok := unpackedCopyNamed(name)
		if !ok {
			continue
		}
		copied.info, err = uploads.Lstat(filepath.Join(resourceDerivedDir, name))
		if err != nil || !copied.info.Mode().IsRegular() {
			continue // It has just gone, or it is none of ours.
		}
		copies = append(copies, copied)
		taken += copied.info.Size()
	}
	slices.SortFunc(copies, func(a, b unpackedCopy) int { return a.info.ModTime().Compare(b.info.ModTime()) })
	return copies, taken, nil
}

// limitUnpackedCopies removes copies until the rest are within their limit, and until there is room
// for a new one of so many bytes, if one is wanted. If there cannot be, it removes none. coming is
// what those will still take that are being written now.
func limitUnpackedCopies(
	ctx context.Context, root string, wanted, coming int64, free func(path string) (int64, error),
) error {
	uploads, err := os.OpenRoot(root)
	if errors.Is(err, fs.ErrNotExist) {
		return nil // Nobody has uploaded anything yet.
	}
	if err != nil {
		return err
	}
	defer uploads.Close()
	copies, taken, err := unpackedCopiesIn(uploads)
	if err != nil {
		return err
	}
	left, err := free(root)
	if err != nil {
		return err
	}
	// A network file system may say that it has no end. Sums with that must not overflow.
	left = min(left, math.MaxInt64/2)
	atRest := int64(0)
	for _, copied := range copies {
		if copied.isAtRest() {
			atRest += copied.info.Size()
		}
	}
	if wanted > 0 && left+atRest-coming-wanted < unpackedCopiesReserve {
		return errNoRoomForCopy
	}
	most := unpackedCopiesMost(left, taken)
	count, size := 0, int64(0)
	for _, copied := range copies {
		isOver := taken+coming+wanted > most
		isTight := wanted > 0 && left-coming-wanted < unpackedCopiesReserve
		if !copied.isStage && (!copied.isAtRest() || !isOver && !isTight) {
			continue
		}
		isGone, err := removeUnpackedCopy(ctx, uploads, copied)
		if err != nil {
			slog.WarnContext(ctx, "an uncompressed copy could not be removed",
				"resource_id", copied.resourceID, "error", lensPlainError(err))
		}
		if isGone {
			count++
			size += copied.info.Size()
			taken -= copied.info.Size()
			left += copied.info.Size()
		}
	}
	if count > 0 {
		slog.InfoContext(ctx, "uncompressed copies removed", "copies", count, "bytes", size, "bytes_left", taken)
	}
	if wanted == 0 {
		return nil
	}
	// A copy that somebody reads takes its place on the disk until that is over, so the disk is asked
	// again.
	if left, err = free(root); err != nil {
		return err
	}
	if left-coming-wanted < unpackedCopiesReserve {
		return errNoRoomForCopy
	}
	return nil
}

// removeUnpackedCopy removes a copy, unless somebody has used it since it was looked at or is writing
// it. Whoever reads from it at the moment can go on.
func removeUnpackedCopy(ctx context.Context, uploads *os.Root, copied unpackedCopy) (bool, error) {
	wait, cancel := context.WithTimeout(ctx, resourceTerminalCleanupLockWait)
	defer cancel()
	lock, err := acquireResourceDerivationCleanupLock(wait, uploads, copied.resourceID, "nifti")
	if errors.Is(err, context.DeadlineExceeded) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	defer lock.release()
	derived, err := uploads.OpenRoot(resourceDerivedDir)
	if err != nil {
		return false, err
	}
	defer derived.Close()
	info, err := derived.Lstat(copied.name)
	if errors.Is(err, fs.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	if !os.SameFile(info, copied.info) || !info.ModTime().Equal(copied.info.ModTime()) {
		return false, nil
	}
	if err := derived.Remove(copied.name); err != nil {
		return false, err
	}
	return true, syncRootDirectory(derived)
}

// RunUnpackedCopyLimit keeps the copies within their limit. Each new one makes room for itself. This is
// for a disk that fills up with other things, and for what was left when a server stopped.
func RunUnpackedCopyLimit(ctx context.Context, root string) {
	ticker := time.NewTicker(unpackedCopiesInterval)
	defer ticker.Stop()
	for {
		if err := limitUnpackedCopies(ctx, root, 0, 0, diskFree); err != nil && ctx.Err() == nil {
			slog.WarnContext(ctx, "the uncompressed copies could not be limited", "error", lensPlainError(err))
		}
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
	}
}
