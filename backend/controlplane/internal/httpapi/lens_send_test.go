package httpapi

import (
	"context"
	"io"
	"math/rand/v2"
	"net"
	"net/http"
	"net/http/httptest"
	"testing"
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

// TestLensLetsGoOfThoseWhoDoNotRead needs real connections, because only these can be stuck.
func TestLensLetsGoOfThoseWhoDoNotRead(t *testing.T) {
	const patience = 600 * time.Millisecond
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
	listening := httptest.NewUnstartedServer(server.handler)
	// The system keeps a part of an answer for those who do not read. Here it should be a small one.
	listening.Config.ConnContext = func(ctx context.Context, connection net.Conn) context.Context {
		_ = connection.(*net.TCPConn).SetWriteBuffer(16 << 10)
		return ctx
	}
	listening.Start()
	defer listening.Close()
	ask := func(path string) io.ReadCloser {
		dialer := &http.Transport{DisableKeepAlives: true, DialContext: func(ctx context.Context, network, address string) (net.Conn, error) {
			connection, err := new(net.Dialer).DialContext(ctx, network, address)
			if err == nil {
				_ = connection.(*net.TCPConn).SetReadBuffer(16 << 10)
			}
			return connection, err
		}}
		request, err := http.NewRequestWithContext(t.Context(), http.MethodGet, listening.URL+path, nil)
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
	for begun := time.Now(); !server.engine.memory.tryAcquire(lensMemoryBytes); time.Sleep(10 * time.Millisecond) {
		if time.Since(begun) > 20*patience {
			t.Fatal("the answer for somebody who does not read is still in memory")
		}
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
			time.Sleep(patience / 10)
		}
		if got != size || time.Since(begun) < patience {
			t.Errorf("%s: %d of %d bytes came in %s", name, got, size, time.Since(begun))
		}
	}
}
