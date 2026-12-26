package httpapi

import (
	"bytes"
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// A transfer may take as long as it needs, but not stand still. The hours pass on the clock of the test.
func TestBisqueGetsTimeForEachStep(t *testing.T) {
	t.Parallel()
	const pieces, forever = 40, 10 * time.Hour
	const answering, pausing = bisqueAnswerTime - time.Second, bisqueStandstill - time.Second
	piece := bytes.Repeat([]byte("x"), 64<<10)
	const image = `<image uri="/data_service/00-scan" name="scan.png" resource_uniq="00-scan"/>`
	send := func(w http.ResponseWriter, pieces int, pause time.Duration) {
		for range pieces {
			_, _ = w.Write(piece)
			_ = http.NewResponseController(w).Flush()
			time.Sleep(pause)
		}
	}
	take := func(r *http.Request, pieces int, pause time.Duration) {
		for range pieces {
			_, _ = io.CopyN(io.Discard, r.Body, int64(len(piece)))
			time.Sleep(pause)
		}
	}
	for name, test := range map[string]struct {
		bisque func(w http.ResponseWriter, r *http.Request) // sends or gets the file
		upload bool
		status int
		takes  time.Duration
	}{
		"an import goes on": {func(w http.ResponseWriter, r *http.Request) {
			time.Sleep(answering)
			send(w, pieces, pausing)
		}, false, http.StatusOK, answering + pieces*pausing},
		"an import does not begin": {func(w http.ResponseWriter, r *http.Request) {
			time.Sleep(forever)
		}, false, http.StatusBadGateway, bisqueAnswerTime},
		"an import stops": {func(w http.ResponseWriter, r *http.Request) {
			send(w, pieces/2, 0)
			time.Sleep(forever)
		}, false, http.StatusBadGateway, bisqueStandstill},
		"an upload goes on": {func(w http.ResponseWriter, r *http.Request) {
			take(r, pieces/2, pausing)
			_, _ = io.Copy(io.Discard, r.Body)
			time.Sleep(answering)
			_, _ = io.WriteString(w, image)
		}, true, http.StatusOK, pieces/2*pausing + answering},
		"an upload stops": {func(w http.ResponseWriter, r *http.Request) {
			take(r, pieces/2, 0)
			time.Sleep(forever)
		}, true, http.StatusBadGateway, bisqueStandstill},
		"an upload is not answered": {func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			time.Sleep(forever)
		}, true, http.StatusBadGateway, bisqueAnswerTime},
	} {
		for _, protocol := range []string{"HTTP/1.1", "HTTP/2.0"} {
			t.Run(name+" "+protocol, func(t *testing.T) {
				t.Parallel()
				synctest.Test(t, func(t *testing.T) {
					bisque := bisqueInMemory(t, protocol, func(w http.ResponseWriter, r *http.Request) {
						if r.Proto != protocol {
							t.Errorf("asked with %s", r.Proto)
						}
						if strings.HasPrefix(r.URL.Path, "/data_service/") {
							_, _ = io.WriteString(w, image)
							return
						}
						test.bisque(w, r)
					})
					mem, root := libraryWithScan(t, bytes.Repeat(piece, pieces))
					route, body := "/v2/uploads/from-bisque", `{"resources":["/data_service/00-scan"]}`
					if test.upload {
						route, body = "/v2/bisque/upload", `{"file_ids":["scan"]}`
					}
					router := NewRouter(ServerDeps{Store: mem, UploadRoot: root, Bisque: bisque})
					// HTTP/2 sends larger pieces once it knows the server.
					if answer := asAda(router, http.MethodPost, "/v2/bisque/search", `{}`); answer.Code != http.StatusOK {
						t.Fatalf("search = %d %s", answer.Code, answer.Body)
					}
					start := time.Now()
					answer := asAda(router, http.MethodPost, route, body)
					if took := time.Since(start); took != test.takes || answer.Code != test.status {
						t.Errorf("answer = %d %s after %s, want %d after %s", answer.Code, answer.Body, took, test.status, test.takes)
					}
					if late := answer.Code == http.StatusBadGateway; late && strings.TrimSpace(answer.Body.String()) != `{"error":"BisQue timed out"}` {
						t.Errorf("answer = %s", answer.Body)
					}
					time.Sleep(2 * forever) // until BisQue is done as well
				})
			})
		}
	}
}

// http.Transport reads a body again when the connection was closed meanwhile, and the reader of an answer may be slow.
func TestOnlyTheTimeThatBisqueTakesCounts(t *testing.T) {
	t.Parallel()
	synctest.Test(t, func(t *testing.T) {
		var asked context.Context
		transport := bisqueTransport{roundTripperFunc(func(request *http.Request) (*http.Response, error) {
			asked = request.Context()
			_, _ = request.Body.Read(make([]byte, 1))
			again, err := request.GetBody()
			if err != nil {
				return nil, err
			}
			for range 10 {
				time.Sleep(bisqueStandstill - time.Second)
				_, _ = again.Read(make([]byte, 1))
			}
			return &http.Response{Body: io.NopCloser(readerFunc(func(p []byte) (int, error) { return len(p), asked.Err() }))}, asked.Err()
		})}
		request, err := http.NewRequest(http.MethodPost, "http://bisque.test", strings.NewReader("ten and more bytes"))
		if err != nil {
			t.Fatal(err)
		}
		answer, err := transport.RoundTrip(request)
		if err != nil {
			t.Fatalf("a body that is read again: %v", err)
		}
		for range 3 {
			time.Sleep(time.Hour)
			if _, err := answer.Body.Read(make([]byte, 1)); err != nil {
				t.Fatalf("an answer that is read slowly: %v", err)
			}
		}
		if err := answer.Body.Close(); err != nil || asked.Err() == nil {
			t.Errorf("closed with %v, the request goes on: %v", err, asked.Err() == nil)
		}
	})
}

type roundTripperFunc func(*http.Request) (*http.Response, error)

func (send roundTripperFunc) RoundTrip(request *http.Request) (*http.Response, error) {
	return send(request)
}

// libraryWithScan holds one file of ada, scan.png.
func libraryWithScan(t *testing.T, content []byte) (*store.MemoryStore, string) {
	t.Helper()
	mem, root := store.NewMemoryStore(), t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "scan.png"), content, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := mem.UpsertResource(t.Context(), domain.UpsertResourceInput{
		ResourceID: "scan", OriginalName: "scan.png", StoragePath: "scan.png", SourceType: "upload",
		OwnerUserID: "ada", OwnerOrgID: "lab", Status: domain.ResourceStatusActive,
	}); err != nil {
		t.Fatal(err)
	}
	return mem, root
}

// bisqueInMemory is a BisQue whose connections stay inside a bubble of synctest.
func bisqueInMemory(t *testing.T, protocol string, handler http.HandlerFunc) *BisqueService {
	ctx, cancel := context.WithCancel(t.Context())
	network := memoryNetwork{conns: make(chan net.Conn), ctx: ctx, cancel: cancel}
	server := httptest.NewUnstartedServer(handler)
	server.Listener = network
	server.EnableHTTP2 = protocol == "HTTP/2.0"
	server.StartTLS()
	t.Cleanup(server.Close)
	server.Client().Transport.(*http.Transport).DialContext = network.dial
	return bisqueAt(server)
}

// memoryNetwork is a net.Listener, and dial connects to it.
type memoryNetwork struct {
	conns  chan net.Conn
	ctx    context.Context
	cancel context.CancelFunc
}

func (network memoryNetwork) dial(ctx context.Context, _, _ string) (net.Conn, error) {
	near, far := net.Pipe()
	select {
	case network.conns <- far:
		return near, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func (network memoryNetwork) Accept() (net.Conn, error) {
	select {
	case conn := <-network.conns:
		return conn, nil
	case <-network.ctx.Done():
		return nil, net.ErrClosed
	}
}

func (network memoryNetwork) Close() error {
	network.cancel()
	return nil
}

func (network memoryNetwork) Addr() net.Addr {
	return &net.TCPAddr{IP: net.IPv4(127, 0, 0, 1), Port: 443}
}
