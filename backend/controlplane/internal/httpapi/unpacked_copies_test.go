package httpapi

import (
	"context"
	"errors"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

const lensTestDigest = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

// copyFolder is an upload folder with files in its derivative cache. Each was used so many hours ago.
type copyFolder struct {
	t    *testing.T
	root string
	free int64
}

func newCopyFolder(t *testing.T) *copyFolder {
	t.Helper()
	folder := &copyFolder{t: t, root: t.TempDir(), free: 100 << 30}
	if err := os.Mkdir(filepath.Join(folder.root, resourceDerivedDir), 0o755); err != nil {
		t.Fatal(err)
	}
	return folder
}

func (folder *copyFolder) path(name string) string {
	return filepath.Join(folder.root, resourceDerivedDir, name)
}

// put writes a file that takes no room on the disk, however large it is.
func (folder *copyFolder) put(name string, size int64, hours float64) string {
	folder.t.Helper()
	path := folder.path(name)
	if err := os.WriteFile(path, nil, 0o600); err != nil {
		folder.t.Fatal(err)
	}
	used := time.Now().Add(-time.Duration(hours * float64(time.Hour)))
	if err := errors.Join(os.Truncate(path, size), os.Chtimes(path, used, used)); err != nil {
		folder.t.Fatal(err)
	}
	return name
}

func (folder *copyFolder) copy(id string, size int64, hours float64) string {
	folder.t.Helper()
	return folder.put(id+"__nifti.sha256-"+lensTestDigest+".nii", size, hours)
}

func (folder *copyFolder) names() []string {
	folder.t.Helper()
	entries, err := os.ReadDir(filepath.Join(folder.root, resourceDerivedDir))
	if err != nil {
		folder.t.Fatal(err)
	}
	var names []string
	for _, entry := range entries {
		names = append(names, entry.Name())
	}
	return names
}

func (folder *copyFolder) limit(wanted, coming int64) error {
	return limitUnpackedCopies(folder.t.Context(), folder.root, wanted, coming,
		func(string) (int64, error) { return folder.free, nil })
}

func TestCopiesThatNobodyUsedForTheLongestTimeGoFirst(t *testing.T) {
	t.Setenv("ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE_MAX_BYTES", "100")
	folder := newCopyFolder(t)
	folder.copy("file_a", 40, 5)
	b := folder.copy("file_b", 40, 9)
	folder.copy("file_c", 40, 7)
	d := folder.copy("file_d", 40, 2)
	if err := folder.limit(0, 0); err != nil {
		t.Fatal(err)
	}
	if want := []string{folder.copyName("file_a"), d}; !slices.Equal(folder.names(), want) {
		t.Errorf("left are %q, want %q", folder.names(), want)
	}
	if slices.Contains(folder.names(), b) {
		t.Error("the oldest is still there")
	}
}

func (folder *copyFolder) copyName(id string) string {
	return id + "__nifti.sha256-" + lensTestDigest + ".nii"
}

func TestACopyThatWasJustUsedStaysHoweverLittleRoomThereIs(t *testing.T) {
	t.Setenv("ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE_MAX_BYTES", "10")
	folder := newCopyFolder(t)
	kept := folder.copy("file_a", 40, 0.9)
	folder.copy("file_b", 40, 1.1)
	if err := folder.limit(0, 0); err != nil {
		t.Fatal(err)
	}
	if want := []string{kept}; !slices.Equal(folder.names(), want) {
		t.Errorf("left are %q, want %q", folder.names(), want)
	}
}

func TestNothingButCopiesIsEverRemoved(t *testing.T) {
	t.Setenv("ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE_MAX_BYTES", "1")
	folder := newCopyFolder(t)
	others := []string{
		folder.put("file_a__pyramid.ome.tif", 40, 99),
		folder.put("file_a__scene3d.bin", 40, 99),
		folder.put("scan.nii", 40, 99),
		folder.put("file_a__nifti.sha256-short.nii", 40, 99),
		folder.put("file_a__nifti.sha256-"+lensTestDigest+".nii.gz", 40, 99),
		folder.put("file_a__nifti.sha256-"+strings.Repeat("z", 64)+".nii", 40, 99),
		folder.put("a b__nifti.sha256-"+lensTestDigest+".nii", 40, 99),
		folder.put("__nifti.stage.nii", 40, 99),
	}
	outside := filepath.Join(folder.root, "file_a__nifti.sha256-"+lensTestDigest+".nii")
	link, directory := folder.copyName("file_link"), folder.copyName("file_directory")
	if err := errors.Join(
		os.WriteFile(outside, []byte("an upload with a strange name"), 0o600),
		os.Symlink(outside, folder.path(link)), os.Mkdir(folder.path(directory), 0o755),
	); err != nil {
		t.Fatal(err)
	}
	folder.copy("file_a", 40, 99)
	if err := folder.limit(0, 0); err != nil {
		t.Fatal(err)
	}
	want := append(slices.Clone(others), link, directory)
	slices.Sort(want)
	if got := folder.names(); !slices.Equal(got, want) {
		t.Errorf("left are %q, want %q", got, want)
	}
	if _, err := os.Stat(outside); err != nil {
		t.Error(err)
	}
}

func TestACopyThatIsReadCanBeReadToItsEnd(t *testing.T) {
	t.Setenv("ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE_MAX_BYTES", "1")
	folder := newCopyFolder(t)
	file, err := os.Open(folder.path(folder.copy("file_a", 5000, 2)))
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	if err := folder.limit(0, 0); err != nil || len(folder.names()) != 0 {
		t.Fatalf("%q, %v", folder.names(), err)
	}
	if count, err := io.Copy(io.Discard, file); err != nil || count != 5000 {
		t.Errorf("%d bytes, %v", count, err)
	}
}

// Whoever has the lock of the copies of a file is writing one.
func TestACopyThatIsBeingWrittenIsLeftAlone(t *testing.T) {
	t.Setenv("ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE_MAX_BYTES", "1")
	folder := newCopyFolder(t)
	stage := folder.put(".file_a__nifti.stage.nii", 40, 9)
	left := folder.put(".file_b__nifti.stage.nii", 40, 0)
	source := filepath.Join(folder.root, "file_a__scan.nii.gz")
	if err := os.WriteFile(source, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	uploads, err := os.OpenRoot(folder.root)
	if err != nil {
		t.Fatal(err)
	}
	defer uploads.Close()
	lock, err := acquireResourceDerivationLock(t.Context(), uploads, "file_a", "nifti", filepath.Base(source))
	if err != nil {
		t.Fatal(err)
	}
	if err := folder.limit(0, 0); err != nil {
		t.Fatal(err)
	}
	if want := []string{stage}; !slices.Equal(folder.names(), want) {
		t.Errorf("left are %q, want %q and not %s, which nobody writes", folder.names(), want, left)
	}
	lock.release()
	if err := folder.limit(0, 0); err != nil || len(folder.names()) != 0 {
		t.Errorf("when nobody writes it any longer: %q, %v", folder.names(), err)
	}
}

func TestANewCopyNeedsRoomBesideAReserve(t *testing.T) {
	folder := newCopyFolder(t)
	const mebibyte = 1 << 20
	folder.copy("file_a", 300*mebibyte, 2)
	folder.copy("file_b", 300*mebibyte, 3)
	// The disk has 1 GiB and 100 MiB. The free space does not grow by what the test removes.
	folder.free = 1124 * mebibyte
	if err := folder.limit(100*mebibyte, 0); err != nil {
		t.Errorf("there is room: %v", err)
	}
	if err := folder.limit(100*mebibyte, 1); !errors.Is(err, errNoRoomForCopy) {
		t.Errorf("another copy is about to take a byte of the reserve: %v", err)
	}
	if got := folder.names(); len(got) != 0 {
		t.Errorf("left are %q, although a copy had no room", got)
	}
}

// A packed file may be a small part of its copy. The previous viewer has a copy written, too.
func TestTheCopyForThePreviousViewerMakesRoomForAllOfItself(t *testing.T) {
	folder := newCopyFolder(t)
	old := folder.copy("file_old", 1000, 2)
	source := filepath.Join(folder.root, "file_new__series.nii.gz")
	writeUint16Nifti(t, source, 4, 10, 10, 10, 5, 1, make([]uint16, 5000), true)
	// The old copy and the packed file fit into it, and so does the new copy alone.
	t.Setenv("ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE_MAX_BYTES", "11000")
	digest := testFileSHA256(t, source)
	maybeDecompressNiftiSidecar(folder.root, "file_new", digest, source, 5)
	target := folder.path("file_new__nifti.sha256-" + digest + ".nii")
	for deadline := time.Now().Add(20 * time.Second); ; time.Sleep(5 * time.Millisecond) {
		if _, isRunning := niftiDecompressInFlight.Load(target); !isRunning {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the copy is still being written")
		}
	}
	if slices.Contains(folder.names(), old) {
		t.Errorf("left are %q, which take more than they may", folder.names())
	}
}

func TestNothingGoesForACopyThatCannotHaveRoom(t *testing.T) {
	folder := newCopyFolder(t)
	const mebibyte = 1 << 20
	folder.free = unpackedCopiesReserve + 10*mebibyte
	folder.copy("file_a", 2*mebibyte, 2)
	folder.copy("file_b", 3*mebibyte, 3)
	// One that is in use and one that is being written cannot make room.
	folder.copy("file_c", 40*mebibyte, 0.5)
	folder.put(".file_d__nifti.stage.nii", 40*mebibyte, 0)
	before := folder.names()
	if err := folder.limit(15*mebibyte+1, 0); !errors.Is(err, errNoRoomForCopy) {
		t.Errorf("10 and 5 MiB are all that there can be: %v", err)
	}
	if got := folder.names(); !slices.Equal(got, before) {
		t.Errorf("left are %q, want %q", got, before)
	}
}

func TestTheLimitFollowsTheDiskUnlessItIsSet(t *testing.T) {
	for setting, want := range map[string]int64{"": 30, "0": 30, "-5": 30, "many": 30, " 70 ": 70} {
		t.Setenv("ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE_MAX_BYTES", setting)
		if got := unpackedCopiesMost(100, 20); got != want {
			t.Errorf("%q: %d bytes, want %d", setting, got, want)
		}
	}
}

func TestADiskWithoutAnEndIsNeverFull(t *testing.T) {
	for setting, want := range map[string]int{"": 3, "100": 2} {
		t.Setenv("ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE_MAX_BYTES", setting)
		folder := newCopyFolder(t)
		folder.free = math.MaxInt64
		folder.copy("file_a", 40, 2)
		folder.copy("file_b", 40, 3)
		folder.copy("file_c", 40, 4)
		if err := folder.limit(20, 0); err != nil || len(folder.names()) != want {
			t.Errorf("with the limit %q left are %q, want %d, %v", setting, folder.names(), want, err)
		}
	}
}

func TestTheDiskSaysHowMuchIsFree(t *testing.T) {
	if free, err := diskFree(t.TempDir()); err != nil || free <= 0 || free == math.MaxInt64 {
		t.Errorf("%d bytes, %v", free, err)
	}
	if _, err := diskFree(filepath.Join(t.TempDir(), "nothing")); err == nil {
		t.Error("a folder that is not there has room")
	}
}

func TestReadingACopySaysThatItIsUsed(t *testing.T) {
	server := newLensTestServer(t)
	id := server.upload("scan.nii.gz", lensTestGzip(t, lensTestSeries(t)))
	document := server.waitForDocument(id)
	before := server.object(id, document, "0/c/1/0/0/0/0")
	path := filepath.Join(server.root, resourceDerivedDir, server.copies()[0])
	used := func() time.Time {
		info, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		return info.ModTime()
	}
	for hours, isWritten := range map[float64]bool{0.1: false, 5: true} {
		at := time.Now().Add(-time.Duration(hours * float64(time.Hour))).Truncate(time.Second)
		if err := os.Chtimes(path, at, at); err != nil {
			t.Fatal(err)
		}
		if after := server.object(id, document, "0/c/1/0/0/0/0"); string(after) != string(before) {
			t.Error("the samples changed")
		}
		if !used().Equal(at) != isWritten {
			t.Errorf("a copy that was used %v hours ago says %v", hours, used())
		}
	}
}

// What was computed from a copy is kept by its version, and need not be computed again when somebody has
// used it.
func TestTheVersionOfACopyDoesNotChangeWithItsUse(t *testing.T) {
	folder := newCopyFolder(t)
	versionOf := func(name string, isUnpacked bool) string {
		info, err := os.Stat(folder.path(name))
		if err != nil {
			t.Fatal(err)
		}
		return lensVersion(lensTestDigest, info, isUnpacked)
	}
	name := folder.copy("file_a", 40, 3)
	unpacked, stored := versionOf(name, true), versionOf(name, false)
	now := time.Now()
	if err := os.Chtimes(folder.path(name), now, now); err != nil {
		t.Fatal(err)
	}
	if versionOf(name, true) != unpacked {
		t.Error("the copy has another version after somebody used it")
	}
	if versionOf(name, false) == stored {
		t.Error("an upload has the same version although it was changed")
	}
	if versionOf(folder.copy("file_b", 40, 3), true) == unpacked || versionOf(folder.copy("file_a", 41, 3), true) == unpacked {
		t.Error("another copy has the same version")
	}
}

func TestACopyThatWasRemovedIsWrittenAgain(t *testing.T) {
	server := newLensTestServer(t)
	id := server.upload("scan.nii.gz", lensTestGzip(t, lensTestSeries(t)))
	document := server.waitForDocument(id)
	path := filepath.Join(server.root, resourceDerivedDir, server.copies()[0])
	at := time.Now().Add(-2 * time.Hour)
	if err := os.Chtimes(path, at, at); err != nil {
		t.Fatal(err)
	}
	t.Setenv("ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE_MAX_BYTES", "1")
	if err := limitUnpackedCopies(context.Background(), server.root, 0, 0, diskFree); err != nil {
		t.Fatal(err)
	}
	if copies := server.copies(); len(copies) != 0 {
		t.Fatalf("copies = %q, want none", copies)
	}
	for deadline := time.Now().Add(20 * time.Second); ; time.Sleep(5 * time.Millisecond) {
		part := server.get(id, document.Store+"0/c/1/0/0/0/0")
		if part.Code == http.StatusOK {
			break
		}
		if part.Code != http.StatusServiceUnavailable || time.Now().After(deadline) {
			t.Fatalf("a part = %d %s", part.Code, part.Body)
		}
	}
}

func TestLensDoesNotFillTheDisk(t *testing.T) {
	server := newLensTestServer(t)
	small, large := lensTestSeries(t), lensTestNifti{datatype: 2, dims: []int64{20, 20, 20}, samples: lensTestSamples(8000)}.write(t, 1)
	server.engine.unpacker.diskFree = func(string) (int64, error) {
		return unpackedCopiesReserve + int64(len(small)), nil
	}
	log := lensTestLog(func() {
		id := server.upload("large.nii.gz", lensTestGzip(t, large))
		checkLensRefusal(t, server, id, `422 {"error":"lens_unreadable","reason":"preparing"}`)
	})
	if !strings.Contains(log, errNoRoomForCopy.Error()) {
		t.Errorf("the log says %q", log)
	}
	server.waitForDocument(server.upload("small.nii.gz", lensTestGzip(t, small)))
	if copies := server.copies(); len(copies) != 1 {
		t.Errorf("copies = %q, want that of the small file", copies)
	}
}

func TestNobodyMakesRoomForACopyThatIsThere(t *testing.T) {
	server := newLensTestServer(t)
	server.engine.unpacker.diskFree = func(string) (int64, error) { return 0, nil }
	plain := lensTestSeries(t)
	id := server.upload("scan.nii.gz", lensTestGzip(t, plain))
	first := server.unpackByHand(id, plain)
	first.upTo(len(plain))
	first.end(nil)
	// Who looked for the copy just before that starts another job.
	err := server.engine.unpacker.unpack(first.identity, server.stored(id), first.job.volume)
	var late lensPreparing
	if !errors.As(err, &late) {
		t.Fatal(err)
	}
	<-late.job.done
	if late.job.failure != nil {
		t.Errorf("the second job wanted room for another copy: %v", late.job.failure)
	}
}
