package httpapi

import (
	"bytes"
	"compress/gzip"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

// lensTestSeries is a file with 2 time points of 24 samples.
func lensTestSeries(t *testing.T) []byte {
	t.Helper()
	return lensTestNifti{datatype: 4, dims: []int64{4, 3, 2, 2}, samples: lensTestSamples(96)}.write(t, 1)
}

// copies lists the files the server derived from uploads.
func (server *lensTestServer) copies() []string {
	server.t.Helper()
	entries, err := os.ReadDir(filepath.Join(server.root, resourceDerivedDir))
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		server.t.Fatal(err)
	}
	var names []string
	for _, entry := range entries {
		if strings.HasSuffix(entry.Name(), ".nii") {
			names = append(names, entry.Name())
		}
	}
	return names
}

// holdUnpacking takes the lock under which the copy of a file is written.
func (server *lensTestServer) holdUnpacking(id string) (release func()) {
	server.t.Helper()
	root, err := os.OpenRoot(server.root)
	if err != nil {
		server.t.Fatal(err)
	}
	relative, _ := relativePathUnderRoot(server.root, server.stored(id))
	lock, err := acquireResourceDerivationLock(context.Background(), root, id, "nifti", relative)
	if err != nil {
		server.t.Fatal(err)
	}
	release = sync.OnceFunc(func() {
		lock.release()
		_ = root.Close()
	})
	// A test that fails must not leave a job behind that waits for the lock.
	server.t.Cleanup(release)
	return release
}

// waitForDocument asks again until the copy is whole, as a browser does.
func (server *lensTestServer) waitForDocument(id string) lensDocument {
	server.t.Helper()
	for deadline := time.Now().Add(20 * time.Second); time.Now().Before(deadline); time.Sleep(5 * time.Millisecond) {
		answer := server.get(id, "lens")
		if answer.Code == http.StatusAccepted {
			continue
		}
		if document := server.documentIn("lens", answer); document.Ultra.Preparing == nil {
			return document
		}
	}
	server.t.Fatal("the copy was not written")
	return lensDocument{}
}

func (server *lensTestServer) unpackJobs() []*lensUnpackJob {
	unpacker := server.engine.unpacker
	unpacker.mu.Lock()
	defer unpacker.mu.Unlock()
	var jobs []*lensUnpackJob
	for _, job := range unpacker.jobs {
		jobs = append(jobs, job)
	}
	return jobs
}

func TestLensRecognisesGzipByItsContent(t *testing.T) {
	server := newLensTestServer(t)
	plain := lensTestSeries(t)
	packed := lensTestGzip(t, plain)
	reference := server.upload("plain.nii", plain)
	want := server.document(reference)
	// pigz and bgzip write several parts, of which each is a complete gzip file.
	parts := append(lensTestGzip(t, plain[:100]), lensTestGzip(t, plain[100:])...)

	for _, test := range []struct {
		title, name string
		content     []byte
		isPacked    bool
	}{
		{"packed", "scan.nii.gz", packed, true},
		{"packed without saying so", "scan.nii", packed, true},
		{"not packed in spite of its name", "scan.nii.gz", plain, false},
		{"in parts", "scan.nii.gz", parts, true},
		{"with bytes after the end", "scan.nii.gz", append(bytes.Clone(packed), "tape padding"...), true},
		{"with zeros after the end", "scan.nii.gz", append(bytes.Clone(packed), make([]byte, 512)...), true},
		// Too few bytes for a header look like a file that was cut.
		{"with one byte after the end", "scan.nii.gz", append(bytes.Clone(packed), '\n'), true},
		{"with nine bytes after the end", "scan.nii.gz", append(bytes.Clone(packed), make([]byte, 9)...), true},
		{"in parts, with one byte after the end", "scan.nii.gz", append(bytes.Clone(parts), '\n'), true},
	} {
		t.Run(test.title, func(t *testing.T) {
			before := len(server.copies())
			id := server.upload(test.name, test.content)
			document := server.document(id)
			for path, text := range want.Metadata {
				if document.Metadata[path] != text {
					t.Errorf("%s differs from the one of the plain file", path)
				}
			}
			for _, path := range []string{"zarr.json", "0/zarr.json", "0/c/0/0/0/0/0", "0/c/1/0/0/0/0"} {
				if !bytes.Equal(server.object(id, document, path), server.object(reference, want, path)) {
					t.Errorf("%s differs from the one of the plain file", path)
				}
			}
			written := len(server.copies()) - before
			if test.isPacked != (written == 1) || written > 1 {
				t.Errorf("%d copies were written", written)
			}
		})
	}
}

func TestLensUnpacksNoMoreThanTheHeaderAnnounces(t *testing.T) {
	server := newLensTestServer(t)
	plain := lensTestSeries(t)
	bomb := lensTestGzip(t, append(bytes.Clone(plain), make([]byte, 64<<20)...))
	id := server.upload("bomb.nii.gz", bomb)
	document := server.document(id)
	if chunk := server.object(id, document, "0/c/1/0/0/0/0"); !bytes.Equal(chunk[:48], plain[352+48:]) {
		t.Error("the samples differ from those of the file")
	}
	copies := server.copies()
	if len(copies) != 1 {
		t.Fatalf("copies = %q, want one", copies)
	}
	content, err := os.ReadFile(filepath.Join(server.root, resourceDerivedDir, copies[0]))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(content, plain) {
		t.Errorf("the copy has %d bytes, want the %d the header announces", len(content), len(plain))
	}
}

// TestViewerLeavesUnpackingToTheLensEngine covers the order of the interface, which asks for
// the viewer first. The previous viewer unpacks without progress, without a limit and next
// to the files the engine works on.
func TestViewerLeavesUnpackingToTheLensEngine(t *testing.T) {
	for _, enabled := range []bool{true, false} {
		t.Run(fmt.Sprintf("engine %t", enabled), func(t *testing.T) {
			server := newLensTestServer(t, func(deps *ServerDeps) { deps.LensEngineEnabled = enabled })
			id := server.upload("scan.nii.gz", lensTestGzip(t, lensTestSeries(t)))
			target, _ := niftiDecompressedSidecarPath(niftiDecompressedSidecarIdentity{
				root: server.root, resourceID: id,
				sourceSHA256: uploadedResourceRecordForTest(t, server.memory, id).SHA256,
			})
			// Work that waits for its lock cannot end before the test looks.
			release := server.holdUnpacking(id)
			server.viewer(id)
			if _, unpacks := niftiDecompressInFlight.Load(target); unpacks == enabled {
				t.Errorf("the previous viewer unpacks the file: %t, want %t", unpacks, !enabled)
			}
			release()
			for deadline := time.Now().Add(20 * time.Second); ; time.Sleep(time.Millisecond) {
				if _, unpacks := niftiDecompressInFlight.Load(target); !unpacks {
					break
				}
				if time.Now().After(deadline) {
					t.Fatal("the previous viewer did not end its work")
				}
			}
		})
	}
}

func TestLensRefusesPackedFiles(t *testing.T) {
	const (
		header    = `422 {"error":"lens_unreadable","reason":"header"}`
		truncated = `422 {"error":"lens_unreadable","reason":"truncated"}`
		damaged   = `422 {"error":"lens_unreadable","reason":"damaged"}`
		noCoarse  = `415 {"error":"lens_unsupported","reason":"no_coarse_level"}`
		dataType  = `415 {"error":"lens_unsupported","reason":"data_type"}`
	)
	plain := lensTestSeries(t)
	packed := lensTestGzip(t, plain)
	withWrongSum := func(plain []byte) []byte {
		packed := lensTestGzip(t, plain)
		packed[len(packed)-5] ^= 0xff
		return packed
	}
	// The first part has the header and half of the samples.
	first, second := lensTestGzip(t, plain[:400]), lensTestGzip(t, plain[400:])
	// The unpacker hands out blocks of 32 KiB. After two full ones it has given all samples
	// before it reaches the checksum.
	blocks := lensTestNifti{
		datatype: 2, dims: []int64{(64<<10 - 352) / 2, 2}, samples: lensTestSamples(64<<10 - 352),
	}.write(t, 1)
	packedBlocks := lensTestGzip(t, blocks)
	large := lensTestNifti{datatype: 2, dims: []int64{1024, 1024, 4097}}.write(t, 1)
	complexNumbers := lensTestNifti{datatype: 32, dims: []int64{2, 2, 2}, samples: make([]byte, 64)}.write(t, 1)

	for name, test := range map[string]struct {
		content []byte
		want    string
	}{
		"cut":                        {packed[:len(packed)-50], truncated},
		"cut before the checksum":    {packed[:len(packed)-9], truncated},
		"cut at the checksum":        {packed[:len(packed)-8], truncated},
		"cut in the checksum":        {packed[:len(packed)-3], truncated},
		"cut by one byte":            {packed[:len(packed)-1], truncated},
		"cut after the last block":   {packedBlocks[:len(packedBlocks)-1], truncated},
		"too few samples":            {lensTestGzip(t, plain[:len(plain)-1]), truncated},
		"too few samples and a byte": {append(lensTestGzip(t, plain[:len(plain)-1]), '\n'), truncated},
		"cut in the second part":     {append(bytes.Clone(first), second[:len(second)-3]...), truncated},
		"without the second part":    {first, truncated},
		"bytes between the parts":    {slices.Concat(first, []byte("padding"), second), damaged},
		"wrong checksum":             {withWrongSum(plain), damaged},
		"wrong checksum and more":    {append(withWrongSum(plain), "tape padding"...), damaged},
		"wrong checksum and a byte":  {append(withWrongSum(plain), '\n'), damaged},
		"wrong checksum of a part":   {append(withWrongSum(plain[:400]), second...), damaged},
		"wrong checksum of blocks":   {withWrongSum(blocks), damaged},
		"wrong checksum, bytes left": {withWrongSum(append(bytes.Clone(plain), 0)), damaged},
		"wrong checksum, MiB left":   {withWrongSum(append(bytes.Clone(plain), make([]byte, 1<<20)...)), damaged},
		"only the first two bytes":   {[]byte{0x1f, 0x8b}, damaged},
		"half a header":              {lensTestGzip(t, plain[:100]), header},
		"a text":                     {lensTestGzip(t, []byte(strings.Repeat("no picture ", 100))), header},
		"packed twice":               {lensTestGzip(t, packed), header},
		"a volume over 4 GiB":        {lensTestGzip(t, large), noCoarse},
		"complex numbers":            {lensTestGzip(t, complexNumbers), dataType},
	} {
		t.Run(name, func(t *testing.T) {
			server := newLensTestServer(t)
			id := server.upload("scan.nii.gz", test.content)
			for range 2 {
				checkLensRefusal(t, server, id, test.want)
			}
			if copies := server.copies(); len(copies) != 0 {
				t.Errorf("%q is left over", copies)
			}
		})
	}
}

func TestLensAnswersWhileACopyIsWritten(t *testing.T) {
	server := newLensTestServer(t, withLensTestFormats(lensFormatNIfTI, lensFormatConverted))
	server.engine.patience = 10 * time.Millisecond
	id := server.upload("scan.nii.gz", lensTestGzip(t, lensTestSeries(t)))
	release := server.holdUnpacking(id)
	// The converted copy is for files that the engine cannot read, not for those that take a while.
	info, tiff, _ := lensTestCopy(t)
	server.copied(id, "libbioimage", "uint16", info, tiff)

	answer := server.get(id, "lens")
	if answer.Code != http.StatusAccepted || strings.TrimSpace(answer.Body.String()) != `{"status":"preparing"}` {
		t.Errorf("document = %d %s, want 202 and no progress", answer.Code, answer.Body)
	}
	if after := answer.Header().Get("Retry-After"); after != "1" {
		t.Errorf("Retry-After = %q, want 1", after)
	}
	if kept := answer.Header().Get("Cache-Control"); kept != "no-store" {
		t.Errorf("Cache-Control = %q, want no-store", kept)
	}
	address := lensContent(uploadedResourceRecordForTest(t, server.memory, id).SHA256)
	chunk := server.get(id, "lens/store/"+address+"/0/c/0/0/0/0/0")
	if chunk.Code != http.StatusServiceUnavailable || chunk.Header().Get("Retry-After") != "1" || chunk.Header().Get("X-Ultra-Lens") != "preparing" {
		t.Errorf("chunk = %d, Retry-After %q, want 503 and 1", chunk.Code, chunk.Header().Get("Retry-After"))
	}

	release()
	if document := server.waitForDocument(id); document.Store != "lens/store/"+address+"/" {
		t.Errorf("store = %q, want the address %s", document.Store, address)
	}
}

func TestLensWaitsForAFastCopy(t *testing.T) {
	server := newLensTestServer(t)
	server.engine.patience = 20 * time.Second
	id := server.upload("scan.nii.gz", lensTestGzip(t, lensTestSeries(t)))
	release := server.holdUnpacking(id)
	time.AfterFunc(50*time.Millisecond, release)
	start := time.Now()
	server.document(id) // fails on 202
	if waited := time.Since(start); waited > 10*time.Second {
		t.Errorf("the document came after %s, not when the copy was ready", waited)
	}
}

func TestLensReportsTheProgressOfACopy(t *testing.T) {
	var packed bytes.Buffer
	writer := gzip.NewWriter(&packed)
	if _, err := writer.Write(make([]byte, 420)); err != nil {
		t.Fatal(err)
	}
	if err := writer.Flush(); err != nil {
		t.Fatal(err)
	}
	job := &lensUnpackJob{volume: lensVolume{end: 1000}}
	source := io.MultiReader(&packed, &lensTestFailingReader{errors.New("the disk is gone")})
	if _, err := job.copy(io.Discard, source); err == nil {
		t.Error("the copy ended without an error")
	}
	if got := lensTestJSON(t, lensPreparing{job}.answer()); got != `{"progress":0.42,"status":"preparing"}` {
		t.Errorf("answer = %s, want a progress of 0.42", got)
	}
}

type lensTestFailingReader struct{ err error }

func (reader *lensTestFailingReader) Read([]byte) (int, error) { return 0, reader.err }

func TestLensUnpacksAFileOnceForAllWhoAsk(t *testing.T) {
	server := newLensTestServer(t)
	server.engine.patience = 10 * time.Millisecond
	plain := lensTestSeries(t)
	id := server.upload("scan.nii.gz", lensTestGzip(t, plain))
	release := server.holdUnpacking(id)

	together := func(ask func()) {
		var asking sync.WaitGroup
		for range 8 {
			asking.Go(ask)
		}
		asking.Wait()
	}
	together(func() {
		if got := server.get(id, "lens").Code; got != http.StatusAccepted {
			t.Errorf("document = %d, want 202", got)
		}
	})
	jobs := server.unpackJobs()
	if len(jobs) != 1 {
		t.Fatalf("%d jobs write a copy of one file", len(jobs))
	}
	release()
	together(func() {
		document := server.waitForDocument(id)
		if chunk := server.object(id, document, "0/c/0/0/0/0/0"); !bytes.Equal(chunk[:48], plain[352:352+48]) {
			t.Error("the samples differ from those of the file")
		}
	})
	if written := jobs[0].written.Load(); written != int64(len(plain)) || len(server.copies()) != 1 {
		t.Errorf("%d bytes were written into %d copies, want %d into one", written, len(server.copies()), len(plain))
	}
	// A copy can be read a moment before its job ends, and who looked just before that has
	// started another job, which finds nothing to do.
	for _, job := range server.unpackJobs() {
		<-job.done
	}
	if left := server.unpackJobs(); len(left) != 0 {
		t.Errorf("%d jobs are kept after the end", len(left))
	}
}

func TestLensUnpacksTwoFilesAtATime(t *testing.T) {
	server := newLensTestServer(t)
	server.engine.patience = 10 * time.Millisecond
	ids := make([]string, 3)
	releases := make([]func(), 3)
	for i := range ids {
		ids[i] = server.upload("scan.nii.gz", lensTestGzip(t, append(lensTestSeries(t), byte(i))))
		if i < 2 {
			releases[i] = server.holdUnpacking(ids[i])
		}
	}
	for _, id := range ids {
		if got := server.get(id, "lens").Code; got != http.StatusAccepted {
			t.Errorf("document = %d, want 202", got)
		}
	}
	time.Sleep(100 * time.Millisecond)
	if copies := server.copies(); len(copies) != 0 {
		t.Errorf("a third file was unpacked next to two others: %q", copies)
	}
	releases[0]()
	server.waitForDocument(ids[0])
	server.waitForDocument(ids[2])
	if got := server.get(ids[1], "lens").Code; got != http.StatusAccepted {
		t.Errorf("document of the held file = %d, want 202", got)
	}
	releases[1]()
	server.waitForDocument(ids[1])
}

func TestLensRemembersAFailureForAMinute(t *testing.T) {
	const failed = `422 {"error":"lens_unreadable","reason":"preparing"}`
	server := newLensTestServer(t)
	id := server.upload("scan.nii.gz", lensTestGzip(t, lensTestSeries(t)))
	// The directory for copies cannot be created while a file is in its place.
	inTheWay := filepath.Join(server.root, resourceDerivedDir)
	server.writeFile(inTheWay, nil)
	if got := server.answer(id, "lens"); got != failed {
		t.Errorf("document = %s, want %s", got, failed)
	}
	if err := os.Remove(inTheWay); err != nil {
		t.Fatal(err)
	}
	if got := server.answer(id, "lens"); got != failed {
		t.Errorf("document right after the failure = %s, want %s", got, failed)
	}

	jobs := server.unpackJobs()
	if len(jobs) != 1 {
		t.Fatalf("%d failures are remembered, want 1", len(jobs))
	}
	server.engine.unpacker.mu.Lock()
	jobs[0].failedAt = jobs[0].failedAt.Add(-lensFailureMemory)
	server.engine.unpacker.mu.Unlock()
	server.document(id)
	if left := server.unpackJobs(); len(left) != 0 {
		t.Errorf("%d jobs are kept after the end", len(left))
	}
}

// In a goroutine of its own a panic would end the whole process.
func TestLensReportsAPanicWhileACopyIsWritten(t *testing.T) {
	server := newLensTestServer(t)
	close(server.engine.unpacker.slots) // Whoever wants one of them panics.
	id := server.upload("scan.nii.gz", lensTestGzip(t, lensTestSeries(t)))
	if got := server.answer(id, "lens"); got != `422 {"error":"lens_unreadable","reason":"preparing"}` {
		t.Errorf("answer = %s", got)
	}
}

func TestLensFinishesACopyWhoeverStopsWaiting(t *testing.T) {
	server := newLensTestServer(t)
	server.engine.patience = time.Minute
	id := server.upload("scan.nii.gz", lensTestGzip(t, lensTestSeries(t)))
	release := server.holdUnpacking(id)
	gone, leave := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer leave()
	request := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+id+"/lens", nil).WithContext(gone)
	server.send(request, lensTestUser, lensTestOrg)
	release()
	server.document(id)
}

func TestLensUsesTheCopyOfThePreviousViewer(t *testing.T) {
	server := newLensTestServer(t)
	plain := append(lensTestSeries(t), "more than the header announces"...)
	packed := lensTestGzip(t, plain)
	id := server.upload("scan.nii.gz", packed)
	digest := uploadedResourceRecordForTest(t, server.memory, id).SHA256
	target, _ := niftiDecompressedSidecarPath(niftiDecompressedSidecarIdentity{
		root: server.root, resourceID: id, sourceSHA256: digest,
	})
	if err := buildAndPublishDecompressedNiftiSidecar(
		context.Background(), server.root, id, digest, server.stored(id), target,
	); err != nil {
		t.Fatal(err)
	}
	// Only the first bytes of the source are left, so nothing can be unpacked again.
	clear(packed[2:])
	server.writeFile(server.stored(id), packed)
	document := server.document(id)
	if chunk := server.object(id, document, "0/c/1/0/0/0/0"); !bytes.Equal(chunk[:48], plain[352+48:352+96]) {
		t.Error("the samples differ from those of the file")
	}
}

func TestLensNeedsTheCacheForPackedFiles(t *testing.T) {
	t.Setenv("ULTRA_CONTROL_NIFTI_DECOMPRESS_CACHE", "false")
	server := newLensTestServer(t)
	// By its name nobody can tell that the second one is packed, too.
	for name, support := range map[string]string{"scan.nii.gz": lensTestDisabled, "scan.nii": lensTestAsNifti} {
		id := server.upload(name, lensTestGzip(t, lensTestSeries(t)))
		_, descriptor := server.viewer(id)
		checkLensJSON(t, name, lensTestJSON(t, descriptor["lens"]), support)
		checkLensRefusal(t, server, id, `415 {"error":"lens_unsupported","reason":"disabled"}`)
	}
	if copies := server.copies(); len(copies) != 0 {
		t.Errorf("%q was written", copies)
	}
	server.document(server.upload("scan.nii", lensTestSeries(t)))
}

func TestLensCopiesAreFoundByTheirCleaner(t *testing.T) {
	server := newLensTestServer(t)
	id := server.upload("scan.nii.gz", lensTestGzip(t, lensTestSeries(t)))
	server.document(id)
	belongsToUpload, err := derivativeNameMatcher(id)
	if err != nil {
		t.Fatal(err)
	}
	copies := server.copies()
	if len(copies) != 1 || !belongsToUpload.MatchString(copies[0]) {
		t.Errorf("copies = %q, want one that is deleted with the upload", copies)
	}
}
