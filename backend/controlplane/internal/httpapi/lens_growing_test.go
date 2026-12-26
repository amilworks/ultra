package httpapi

import (
	"bytes"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"testing"
)

// lensTestUnpacking is a copy that a test writes in place of the server, as far as it likes.
type lensTestUnpacking struct {
	server   *lensTestServer
	identity niftiDecompressedSidecarIdentity
	target   string
	job      *lensUnpackJob
	stage    *os.File
	plain    []byte
	hasEnded bool
}

func (server *lensTestServer) unpackByHand(id string, plain []byte) *lensTestUnpacking {
	server.t.Helper()
	volume, err := readNiftiVolume(bytes.NewReader(plain))
	if err != nil {
		server.t.Fatal(err)
	}
	identity := niftiDecompressedSidecarIdentity{
		root: server.root, resourceID: id, sourceSHA256: uploadedResourceRecordForTest(server.t, server.memory, id).SHA256,
	}
	target, _ := niftiDecompressedSidecarPath(identity)
	name, err := niftiSidecarStageName(id)
	if err != nil {
		server.t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
		server.t.Fatal(err)
	}
	stage, err := os.Create(filepath.Join(filepath.Dir(target), name))
	if err != nil {
		server.t.Fatal(err)
	}
	info, err := stage.Stat()
	if err != nil {
		server.t.Fatal(err)
	}
	job := &lensUnpackJob{volume: volume, some: make(chan struct{}), done: make(chan struct{})}
	job.stage.Store(&info)
	unpacker := server.engine.unpacker
	unpacker.mu.Lock()
	defer unpacker.mu.Unlock()
	unpacker.jobs[target] = job
	unpacking := &lensTestUnpacking{
		server: server, identity: identity, target: target, job: job, stage: stage, plain: plain,
	}
	// A test that fails must not leave a job behind that never ends.
	server.t.Cleanup(func() {
		if !unpacking.hasEnded {
			unpacking.end(errors.New("the test has ended"))
		}
	})
	return unpacking
}

// upTo writes the copy up to this byte.
func (unpacking *lensTestUnpacking) upTo(end int) {
	unpacking.server.t.Helper()
	part := unpacking.plain[unpacking.job.written.Load():end]
	if _, err := io.MultiWriter(unpacking.stage, unpacking.job).Write(part); err != nil {
		unpacking.server.t.Fatal(err)
	}
}

func (unpacking *lensTestUnpacking) end(err error) {
	unpacking.server.t.Helper()
	unpacking.hasEnded = true
	name := unpacking.stage.Name()
	_ = unpacking.stage.Close()
	if err == nil {
		if err := os.Rename(name, unpacking.target); err != nil {
			unpacking.server.t.Fatal(err)
		}
	} else if err := os.Remove(name); err != nil {
		unpacking.server.t.Fatal(err)
	}
	unpacking.server.engine.unpacker.finish(unpacking.identity, unpacking.target, unpacking.job, err)
}

// lensTestLongSeries has 5 time points with 16 x 16 x 160 samples of 16 bits, which is enough for a
// coarser level.
func lensTestLongSeries(t *testing.T) (series lensTestNifti, volume int) {
	volume = 16 * 16 * 160 * 2
	return lensTestNifti{datatype: 4, dims: []int64{16, 16, 160, 5}, samples: lensTestSamples(5 * volume)}, volume
}

func TestASeriesCanBeSeenWhileTheRestIsUnpacked(t *testing.T) {
	server := newLensTestServer(t)
	server.engine.patience = 0
	series, volume := lensTestLongSeries(t)
	plain := series.write(t, 1)
	reference := server.upload("plain.nii", plain)
	want := server.document(reference)
	id := server.upload("scan.nii.gz", lensTestGzip(t, plain))
	unpacking := server.unpackByHand(id, plain)

	unpacking.upTo(352 + volume - 1)
	if got := server.get(id, "lens").Code; got != http.StatusAccepted {
		t.Errorf("before the first time point is there = %d, want 202", got)
	}
	unpacking.upTo(352 + 2*volume + 100)
	document := server.document(id)
	if now := document.Ultra.Preparing; now == nil || now.Times != 2 || now.Progress < 0.4 || now.Progress > 0.41 {
		t.Errorf("preparing = %+v, want 2 time points and 40%%", now)
	}
	for path, text := range want.Metadata {
		if document.Metadata[path] != text {
			t.Errorf("%s differs from the one of the plain file", path)
		}
	}
	_, levels := server.levels(document)
	if len(levels) < 2 {
		t.Fatal("there is no coarser level")
	}
	for _, path := range []string{"0/c/0/0/0/0/0", "0/c/1/0/0/0/0", levels[1].path + "/c/1/0/0/0/0"} {
		part := server.get(id, document.Store+path)
		if part.Code != http.StatusOK || part.Header().Get("Cache-Control") != "no-store" {
			t.Errorf("%s = %d, Cache-Control %q", path, part.Code, part.Header().Get("Cache-Control"))
		}
		if !bytes.Equal(part.Body.Bytes(), server.object(reference, want, path)) {
			t.Errorf("%s differs from the one of the plain file", path)
		}
	}
	for _, path := range []string{"0/c/2/0/0/0/0", "0/c/4/0/0/0/0", levels[1].path + "/c/2/0/0/0/0"} {
		part := server.get(id, document.Store+path)
		if part.Code != http.StatusServiceUnavailable || part.Header().Get("Retry-After") != "1" ||
			part.Header().Get("X-Ultra-Lens") != "preparing" {
			t.Errorf("%s = %d %q", path, part.Code, part.Header())
		}
	}

	unpacking.upTo(len(plain))
	if now := server.document(id).Ultra.Preparing; now == nil || now.Times != 5 || now.Progress != 0.99 {
		t.Errorf("before the checksum was compared: %+v", now)
	}
	unpacking.end(nil)
	if now := server.document(id).Ultra.Preparing; now != nil {
		t.Errorf("after the end: %+v", now)
	}
	part := server.get(id, document.Store+"0/c/4/0/0/0/0")
	if part.Code != http.StatusOK || part.Header().Get("Cache-Control") != lensImmutable {
		t.Errorf("after the end = %d, Cache-Control %q", part.Code, part.Header().Get("Cache-Control"))
	}
}

func TestWhatIsWrongAtTheEndEndsWhatWasShown(t *testing.T) {
	server := newLensTestServer(t)
	server.engine.patience = 0
	series, volume := lensTestLongSeries(t)
	plain := series.write(t, 1)
	id := server.upload("scan.nii.gz", lensTestGzip(t, plain))
	unpacking := server.unpackByHand(id, plain)
	unpacking.upTo(352 + 3*volume)
	document := server.document(id)
	server.object(id, document, "0/c/2/0/0/0/0")
	unpacking.end(lensUnreadable(lensReasonDamaged))
	checkLensRefusal(t, server, id, `422 {"error":"lens_unreadable","reason":"damaged"}`)
	if got := server.get(id, document.Store+"0/c/2/0/0/0/0").Code; got != http.StatusUnprocessableEntity {
		t.Errorf("a part of the damaged file = %d, want 422", got)
	}
}

func TestATimePointIsThereWithAllItsChannels(t *testing.T) {
	volume := lensVolume{shape: [5]int64{4, 3, 1, 1, 10}, start: 352, volumeBytes: 10, end: 352 + 120}
	for written, want := range map[int64]int64{0: 0, 352: 0, 352 + 40: 0, 352 + 89: 0, 352 + 90: 1, 352 + 119: 3, 352 + 120: 4} {
		job := &lensUnpackJob{volume: volume}
		job.stage.Store(new(os.FileInfo))
		job.written.Store(written)
		if got := job.times(); got != want {
			t.Errorf("%d time points after %d bytes, want %d", got, written, want)
		}
	}
	single := &lensUnpackJob{volume: lensVolume{shape: [5]int64{1, 1, 4, 1, 10}, start: 352, volumeBytes: 40, end: 392}}
	single.stage.Store(new(os.FileInfo))
	single.written.Store(392)
	if got := single.times(); got != 0 {
		t.Errorf("a volume without time shows %d time points before it is whole", got)
	}
}
