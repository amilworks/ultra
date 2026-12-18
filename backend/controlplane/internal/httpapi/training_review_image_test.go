package httpapi

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"image"
	"image/jpeg"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

// stalledImageClient stands in for a browser that stopped reading: its first
// write reports that the response started, then blocks until released.
type stalledImageClient struct {
	header  http.Header
	writing chan<- struct{}
	release <-chan struct{}
	started bool
}

func (c *stalledImageClient) Header() http.Header { return c.header }

func (c *stalledImageClient) WriteHeader(int) {}

func (c *stalledImageClient) Write(p []byte) (int, error) {
	if !c.started {
		c.started = true
		c.writing <- struct{}{}
	}
	<-c.release
	return len(p), nil
}

// A decode slot covers the decode and encode, not the network write: with
// every slot's derivative stuck on a client that stopped reading, another
// image still loads.
func TestReviewImageWritesDoNotHoldDecodeSlots(t *testing.T) {
	mem, bus, root := store.NewMemoryStore(), eventbus.NewMemoryBus(), t.TempDir()
	router := NewRouter(ServerDeps{Version: "test", Store: mem, Runs: runcontrol.NewService(mem, bus), UploadRoot: root})
	var source bytes.Buffer
	if err := jpeg.Encode(&source, image.NewRGBA(image.Rect(0, 0, 64, 48)), nil); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(source.Bytes())
	sha := hex.EncodeToString(sum[:])
	if err := os.WriteFile(filepath.Join(root, "frame.JPG"), source.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	if _, err := mem.UpsertResource(ctx, domain.UpsertResourceInput{ResourceID: "frame", OriginalName: "frame.JPG", ContentType: "image/jpeg", StoragePath: "frame.JPG", SizeBytes: int64(source.Len()), SHA256: sha, OwnerUserID: "reviewer", OwnerOrgID: "org", Status: "active"}); err != nil {
		t.Fatal(err)
	}
	frame, err := mem.CreateTrainingReviewFrame(ctx, domain.TrainingReviewFrame{ModelKey: store.TrainingSeedModelKey, ResourceID: "frame", OwnerUserID: "reviewer", SourceName: "frame.JPG", SourceSHA256: sha, Width: 64, Height: 48})
	if err != nil {
		t.Fatal(err)
	}
	imageRequest := func(ctx context.Context) *http.Request {
		r := httptest.NewRequest(http.MethodGet, "/v2/training/models/"+store.TrainingSeedModelKey+"/review/frames/"+frame.FrameID+"/image", nil).WithContext(ctx)
		r.Header.Set("X-Ultra-User-Id", "reviewer")
		r.Header.Set("X-Ultra-Org-Id", "org")
		return r
	}
	slots := cap(reviewImageDecodes)
	writing, release := make(chan struct{}, slots), make(chan struct{})
	var stalled sync.WaitGroup
	defer stalled.Wait()
	defer close(release)
	for i := 0; i < slots; i++ {
		stalled.Add(1)
		go func() {
			defer stalled.Done()
			router.ServeHTTP(&stalledImageClient{header: http.Header{}, writing: writing, release: release}, imageRequest(ctx))
		}()
	}
	for i := 0; i < slots; i++ {
		select {
		case <-writing:
		case <-time.After(10 * time.Second):
			t.Fatal("the stalled clients never received a response")
		}
	}
	waitCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, imageRequest(waitCtx))
	config, err := jpeg.DecodeConfig(bytes.NewReader(rec.Body.Bytes()))
	if rec.Code != http.StatusOK || err != nil || config.Width != 64 || config.Height != 48 {
		t.Fatalf("image behind %d stalled clients = %d (%v, %+v)", slots, rec.Code, err, config)
	}
	if rec.Header().Get("Content-Length") != strconv.Itoa(rec.Body.Len()) || rec.Header().Get("ETag") != reviewImageETag(frame) {
		t.Fatalf("image headers %v for %d bytes", rec.Header(), rec.Body.Len())
	}
}
