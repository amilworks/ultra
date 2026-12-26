package httpapi

import (
	"container/list"
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync"
)

// imageResponseCache is a bounded in-process LRU over the image service's repeatable
// read responses (tiles, atlases, thumbnails, slices). A DeepZoom pan/zoom and repeated
// 3D loads re-request the SAME engine outputs constantly; without this every one hits the
// Python sidecar's global decode lock. A cache hit is a memory copy — the engine is skipped
// entirely. Bounded by total bytes (LRU eviction) and a per-entry cap so an oversized
// response self-skips. Keyed on the upstream request + the served file's stat stamp, so a
// re-derived pyramid (new file) never serves stale bytes.
type imageResponseCache struct {
	mu       sync.Mutex
	ll       *list.List               // front = most-recently-used
	items    map[string]*list.Element // key -> *cacheItem element
	curBytes int64
	maxBytes int64
	maxEntry int64 // responses larger than this are served but not cached
	hits     uint64
	misses   uint64
}

type cacheItem struct {
	key  string
	resp *cachedResponse
	size int64
}

// cachedResponse is a captured success of the engine: content-type, the forwarded
// x-volume-*/x-image-* sidecar headers, and the body bytes.
type cachedResponse struct {
	contentType string
	headers     http.Header
	body        []byte
}

// newImageResponseCache builds a cache bounded to maxBytes total. Per-entry cap is
// max(1MiB, maxBytes/16) so one large atlas can't evict the whole working set.
func newImageResponseCache(maxBytes int64) *imageResponseCache {
	if maxBytes <= 0 {
		return nil
	}
	maxEntry := maxBytes / 16
	if maxEntry < (1 << 20) {
		maxEntry = 1 << 20
	}
	return &imageResponseCache{
		ll:       list.New(),
		items:    make(map[string]*list.Element),
		maxBytes: maxBytes,
		maxEntry: maxEntry,
	}
}

// newImageResponseCacheFromEnv reads ULTRA_CONTROL_IMAGE_CACHE_BYTES (default 512MiB;
// "0" disables, returning nil so the proxy streams uncached).
func newImageResponseCacheFromEnv() *imageResponseCache {
	maxBytes := int64(512 << 20)
	if raw := strings.TrimSpace(os.Getenv("ULTRA_CONTROL_IMAGE_CACHE_BYTES")); raw != "" {
		if v, err := strconv.ParseInt(raw, 10, 64); err == nil {
			maxBytes = v
		}
	}
	return newImageResponseCache(maxBytes)
}

// newSliceResponseCacheFromEnv builds a SEPARATE, smaller cache dedicated to /slice
// responses (default 128MiB; ULTRA_CONTROL_IMAGE_SLICE_CACHE_BYTES, "0" disables).
// A z-scrub generates many one-shot slice URLs; routing them to their own partition
// keeps them from evicting the DeepZoom viewer's hot tiles/atlas out of the main cache.
func newSliceResponseCacheFromEnv() *imageResponseCache {
	maxBytes := int64(128 << 20)
	if raw := strings.TrimSpace(os.Getenv("ULTRA_CONTROL_IMAGE_SLICE_CACHE_BYTES")); raw != "" {
		if v, err := strconv.ParseInt(raw, 10, 64); err == nil {
			maxBytes = v
		}
	}
	return newImageResponseCache(maxBytes)
}

func (c *imageResponseCache) get(key string) (*cachedResponse, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if el, ok := c.items[key]; ok {
		c.ll.MoveToFront(el)
		c.hits++
		return el.Value.(*cacheItem).resp, true
	}
	c.misses++
	return nil, false
}

func (c *imageResponseCache) put(key string, resp *cachedResponse, size int64) {
	if size > c.maxEntry {
		return // oversized: served, not cached
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if el, ok := c.items[key]; ok {
		item := el.Value.(*cacheItem)
		c.curBytes += size - item.size
		item.resp, item.size = resp, size
		c.ll.MoveToFront(el)
	} else {
		el := c.ll.PushFront(&cacheItem{key: key, resp: resp, size: size})
		c.items[key] = el
		c.curBytes += size
	}
	for c.curBytes > c.maxBytes && c.ll.Len() > 0 {
		oldest := c.ll.Back()
		item := oldest.Value.(*cacheItem)
		c.ll.Remove(oldest)
		delete(c.items, item.key)
		c.curBytes -= item.size
	}
}

// stats returns (hits, misses, entries, bytes) for observability/tests.
func (c *imageResponseCache) stats() (hits, misses uint64, entries int, bytes int64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.hits, c.misses, c.ll.Len(), c.curBytes
}

// imageCacheKey derives a stable cache key from the upstream endpoint+query and the served
// file's robust generation identity. Returns ("", false) when the file can't be identified
// without following links (then we don't cache, the safe default). Device, inode, ctime,
// size, and mtime prevent a same-size/same-mtime replacement from serving stale pixels.
func imageCacheKey(endpoint string, query url.Values) (string, bool) {
	path := query.Get("path")
	if path == "" {
		return "", false
	}
	fi, err := regularFileInfo(path)
	if err != nil {
		return "", false
	}
	generation, ok := fileGeneration(fi)
	if !ok {
		return "", false
	}
	stamp := generationCacheKey(path, generation)
	sum := sha256.Sum256([]byte(endpoint + "?" + query.Encode() + "|" + stamp))
	return hex.EncodeToString(sum[:]), true
}

// planeCache is where single planes are kept. A z-scrub asks for many of them once each; in a cache of their own they
// cannot push the viewer's tiles and atlases out of the main one. When it is switched off, planes share the main one.
func (deps ServerDeps) planeCache() *imageResponseCache {
	if deps.sliceCache != nil {
		return deps.sliceCache
	}
	return deps.imageCache
}

func writeCachedResponse(w http.ResponseWriter, resp *cachedResponse, marker string) {
	if resp.contentType != "" {
		w.Header().Set("Content-Type", resp.contentType)
	}
	for k, values := range resp.headers {
		for _, v := range values {
			w.Header().Add(k, v)
		}
	}
	w.Header().Set("Cache-Control", "private, max-age=3600")
	if marker != "" {
		w.Header().Set("X-Ultra-Cache", marker)
	}
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(resp.body)
}
