package httpapi

import (
	"context"
	"io"
	"math/rand/v2"
	"net"
	"net/http"
	"net/http/httptest"
	"testing"
	"testing/synctest"
	"time"
)

// lensTestStuckWriter is somebody who does not read the answer. The first part of it is stuck until
// the test lets go.
type lensTestStuckWriter struct {
	*httptest.ResponseRecorder
	stuck chan<- int // gets the status
	until <-chan struct{}
}

func (writer lensTestStuckWriter) Write([]byte) (int, error) {
	writer.stuck <- writer.Code
	<-writer.until
	return 0, io.ErrClosedPipe
}

func TestLensLeavesRoomBesideThoseWhoDoNotRead(t *testing.T) {
	server := newLensTestServer(t)
	id, document, coarser := server.wide()
	size := int64(len(server.object(id, document, coarser)))
	const readers = 100
	stuck, until := make(chan int), make(chan struct{})
	ended := make(chan struct{})
	for range readers {
		request := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+id+"/"+document.Store+coarser, nil)
		request.Header.Set("X-Ultra-User-Id", lensTestUser)
		request.Header.Set("X-Ultra-Org-Id", lensTestOrg)
		go func() {
			server.handler.ServeHTTP(lensTestStuckWriter{httptest.NewRecorder(), stuck, until}, request)
			ended <- struct{}{}
		}()
	}
	for i := range readers {
		if status := <-stuck; status != http.StatusOK {
			t.Errorf("reader %d gets %d", i, status)
		}
	}
	if used := server.engine.memory.used; used != readers*size {
		t.Errorf("%d bytes are counted for %d answers of %d", used, readers, size)
	}
	// Nobody else notices anything of them.
	server.object(id, document, "0/c/0/0/0/1/0")
	server.object(id, document, coarser)
	close(until)
	for range readers {
		<-ended
	}
	if used := server.engine.memory.used; used != 0 {
		t.Errorf("%d bytes are still counted", used)
	}
}

// lensTestPipes connects those who ask with a server inside the test. An operating system in between would
// keep a part of an answer, and send the rest in steps and with pauses of its own. A pipe keeps nothing, so
// whoever writes is stuck exactly as long as nobody reads.
type lensTestPipes chan net.Conn

func (pipes lensTestPipes) dial(context.Context, string, string) (net.Conn, error) {
	near, far := net.Pipe()
	pipes <- far
	return near, nil
}

func (pipes lensTestPipes) Accept() (net.Conn, error) {
	connection, isOpen := <-pipes
	if !isOpen {
		return nil, net.ErrClosed
	}
	return connection, nil
}

func (pipes lensTestPipes) Close() error {
	close(pipes)
	return nil
}

func (pipes lensTestPipes) Addr() net.Addr { return nil }

// TestLensLetsGoOfThoseWhoDoNotRead needs connections, because only these can be stuck. In synctest no time
// passes while anybody works, so it does not matter how fast the computer is.
func TestLensLetsGoOfThoseWhoDoNotRead(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const patience = time.Second
		const size = 1 << 20
		server := newLensTestServer(t, func(deps *ServerDeps) { deps.lens.sendPatience = patience })
		upload := func(largest byte) (path string) {
			samples := make([]byte, size)
			random := rand.New(rand.NewPCG(1, 2))
			for i := range samples {
				samples[i] = byte(random.Uint32()) & largest
			}
			id := server.upload("noise.nii", lensTestNifti{datatype: 2, dims: []int64{1024, 1024, 1}, samples: samples}.write(t, 1))
			return "/v2/uploads/" + id + "/" + server.document(id).Store + "0/c/0/0/0/0/0"
		}
		loud, quiet := upload(255), upload(63) // Only small numbers are packed for the way.
		pipes := make(lensTestPipes)
		listening := &http.Server{Handler: server.handler}
		go func() { _ = listening.Serve(pipes) }()
		defer listening.Close()
		dialer := &http.Transport{DisableKeepAlives: true, DialContext: pipes.dial}
		ask := func(path string) io.ReadCloser {
			request, err := http.NewRequestWithContext(t.Context(), http.MethodGet, "http://lens"+path, nil)
			if err != nil {
				t.Fatal(err)
			}
			request.Header.Set("X-Ultra-User-Id", lensTestUser)
			request.Header.Set("X-Ultra-Org-Id", lensTestOrg)
			answer, err := dialer.RoundTrip(request)
			if err != nil {
				t.Fatal(err)
			}
			if answer.StatusCode != http.StatusOK {
				t.Fatalf("status %d", answer.StatusCode)
			}
			return answer.Body
		}

		silent := ask(loud)
		defer silent.Close()
		time.Sleep(patience - time.Nanosecond)
		if server.engine.memory.tryAcquire(lensMemoryBytes) {
			t.Fatal("somebody who may still read is given up")
		}
		time.Sleep(time.Nanosecond)
		synctest.Wait()
		if !server.engine.memory.tryAcquire(lensMemoryBytes) {
			t.Fatal("the answer for somebody who does not read is still in memory")
		}
		server.engine.memory.release(lensMemoryBytes)
		if rest, err := io.ReadAll(silent); err == nil {
			t.Errorf("the answer has %d bytes and no error, although it was given up", len(rest))
		}

		// Somebody who is slow, but reads, gets all of it.
		for name, path := range map[string]string{"loud noise": loud, "quiet noise": quiet} {
			slow, got, part := ask(path), 0, make([]byte, 64<<10)
			defer slow.Close()
			begun := time.Now()
			for {
				count, err := io.ReadFull(slow, part)
				got += count
				if err != nil {
					break
				}
				time.Sleep(patience / 3) // A piece of the answer may have to wait for two of these.
			}
			if got != size || time.Since(begun) < patience {
				t.Errorf("%s: %d of %d bytes came in %s", name, got, size, time.Since(begun))
			}
		}
	})
}
