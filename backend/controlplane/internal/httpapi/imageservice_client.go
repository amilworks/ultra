package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"mime"
	"net"
	"net/http"
	"net/url"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"
)

// imageServiceClient asks one of the two services that read the files Go cannot: the image service (libbioimage)
// and the ngff-service (OME-Zarr). Both answer a GET that names a file on the shared disk. The control plane has
// authorized the request and resolved the path before; a browser never reaches a service itself.
type imageServiceClient struct {
	name string // as a person reads it in an error
	base string
}

func (deps ServerDeps) imageService() imageServiceClient {
	return imageServiceClient{name: "image service", base: strings.TrimRight(strings.TrimSpace(deps.ImageServiceURL), "/")}
}

func (deps ServerDeps) ngffService() imageServiceClient {
	return imageServiceClient{name: "OME-Zarr service", base: strings.TrimRight(strings.TrimSpace(deps.NgffServiceURL), "/")}
}

// imageServiceHTTPClient is tuned for a deep-zoom tile BURST against a possibly-REMOTE node:
//   - a warm keep-alive pool (MaxIdleConnsPerHost) so each viewport's tiles reuse
//     connections instead of paying a TCP/TLS handshake per tile (fast comms);
//   - a hard MaxConnsPerHost ceiling so the control plane can never flood the image
//     service — excess tile requests block on a free connection (backpressure) rather
//     than piling decode work onto the engine. Sized by ULTRA_CONTROL_IMAGE_SERVICE_MAX_CONNS.
var imageServiceHTTPClient = newImageServiceHTTPClient()

func newImageServiceHTTPClient() *http.Client {
	maxConns := 32
	if raw := strings.TrimSpace(os.Getenv("ULTRA_CONTROL_IMAGE_SERVICE_MAX_CONNS")); raw != "" {
		if v, err := strconv.Atoi(raw); err == nil && v > 0 {
			maxConns = v
		}
	}
	return &http.Client{
		Timeout: 60 * time.Second,
		Transport: &http.Transport{
			Proxy:               http.ProxyFromEnvironment,
			DialContext:         (&net.Dialer{Timeout: 5 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
			MaxIdleConns:        maxConns * 2,
			MaxIdleConnsPerHost: maxConns,
			MaxConnsPerHost:     maxConns,
			IdleConnTimeout:     90 * time.Second,
			TLSHandshakeTimeout: 5 * time.Second,
		},
	}
}

// publicError has a text for the client. The cause can name addresses and files, so only the log gets it.
type publicError struct {
	text  string
	cause error
}

func (e *publicError) Error() string { return e.text }
func (e *publicError) Unwrap() error { return e.cause }
func (e *publicError) LogValue() slog.Value {
	return slog.StringValue(e.text + ": " + slog.AnyValue(e.cause).Resolve().String())
}

type imageServiceError struct {
	publicError
	status     int    // what the service answered, 0 when it gave no answer that can be used
	retryAfter string // as the service sent it
}

// failed is the error for a service that gave no answer that can be used.
func (client imageServiceClient) failed(what string, cause error) *imageServiceError {
	var timeout net.Error
	if errors.As(cause, &timeout) && timeout.Timeout() {
		what = "timed out"
	}
	return &imageServiceError{publicError: publicError{text: client.name + " " + what, cause: cause}}
}

// imageServiceUndecodable reports whether the service said that it cannot decode the file (415/422), a lasting
// fact about the format, as opposed to an outage.
func imageServiceUndecodable(err error) bool {
	var refused *imageServiceError
	return errors.As(err, &refused) &&
		(refused.status == http.StatusUnsupportedMediaType || refused.status == http.StatusUnprocessableEntity)
}

// imageServiceLimits says what an answer may be. The browser believes the media type.
type imageServiceLimits struct {
	mediaTypes []string // empty when Go reads the answer itself
	maxBytes   int64
	volume     bool                    // counted in scalarVolumeInFlightBudget, which is its limit, until it is sent
	check      func(body []byte) error // sees the whole answer before any of it is sent
}

var (
	pictureLimits = imageServiceLimits{
		mediaTypes: []string{"image/png", "image/jpeg", "image/gif", "image/webp", "image/bmp"}, maxBytes: 256 << 20,
	}
	thumbnailLimits = imageServiceLimits{
		mediaTypes: []string{"image/png"}, maxBytes: thumbnailMaxEncodedBytes, check: validateThumbnailPNG,
	}
	volumeLimits = imageServiceLimits{mediaTypes: []string{"application/octet-stream"}, volume: true}
	jsonLimits   = imageServiceLimits{mediaTypes: []string{"application/json"}, maxBytes: 64 << 20}
)

// imageServiceAnswer is a success. Reading it fails, rather than ends, when the service breaks off or sends too much.
type imageServiceAnswer struct {
	client  imageServiceClient
	header  http.Header
	body    io.ReadCloser
	left    int64 // bytes that may still come
	release func()
}

func (answer *imageServiceAnswer) Read(into []byte) (int, error) {
	count, err := answer.body.Read(into)
	answer.left -= int64(count)
	if answer.left < 0 {
		return 0, answer.client.failed("sent too much", errors.New("the answer is above its limit"))
	}
	if err != nil && err != io.EOF {
		err = answer.client.failed("stopped answering", err)
	}
	return count, err
}

func (answer *imageServiceAnswer) Close() {
	answer.release()
	_ = answer.body.Close()
}

// get asks the service. The caller closes the answer.
func (client imageServiceClient) get(ctx context.Context, endpoint string, query url.Values, limits imageServiceLimits) (*imageServiceAnswer, error) {
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, client.base+endpoint+"?"+query.Encode(), nil)
	if err != nil {
		return nil, client.failed("is not reachable", err)
	}
	response, err := imageServiceHTTPClient.Do(request)
	if err != nil {
		return nil, client.failed("is not reachable", err)
	}
	answer := &imageServiceAnswer{
		client: client, header: response.Header, body: response.Body, left: limits.maxBytes, release: func() {},
	}
	if err := answer.admit(response, endpoint, limits); err != nil {
		answer.Close()
		return nil, err
	}
	return answer, nil
}

func (answer *imageServiceAnswer) admit(response *http.Response, endpoint string, limits imageServiceLimits) error {
	if response.StatusCode != http.StatusOK {
		detail, _ := io.ReadAll(io.LimitReader(response.Body, 2048))
		return &imageServiceError{
			publicError: publicError{
				text:  fmt.Sprintf("%s could not process this request (%d)", answer.client.name, response.StatusCode),
				cause: fmt.Errorf("%s: %s", endpoint, bytes.TrimSpace(detail)),
			},
			status: response.StatusCode, retryAfter: response.Header.Get("Retry-After"),
		}
	}
	if len(limits.mediaTypes) > 0 {
		contentType := response.Header.Get("Content-Type")
		mediaType, _, err := mime.ParseMediaType(contentType)
		if err != nil || !slices.Contains(limits.mediaTypes, mediaType) {
			return answer.client.failed("sent another kind of answer", fmt.Errorf("%s: the media type is %q", endpoint, contentType))
		}
	}
	if limits.volume {
		if response.ContentLength <= 0 {
			return answer.client.failed("did not say how large the volume is", errors.New(endpoint))
		}
		release, err := admitScalarVolume(response.ContentLength)
		if err != nil {
			return err
		}
		answer.left, answer.release = response.ContentLength, release
	}
	if response.ContentLength > answer.left {
		return answer.client.failed("sent too much", fmt.Errorf("%s: %d bytes", endpoint, response.ContentLength))
	}
	return nil
}

// getJSON reads an object that Go itself needs.
func (client imageServiceClient) getJSON(ctx context.Context, endpoint string, query url.Values) (map[string]any, error) {
	answer, err := client.get(ctx, endpoint, query, imageServiceLimits{maxBytes: jsonLimits.maxBytes})
	if err != nil {
		return nil, err
	}
	defer answer.Close()
	var object map[string]any
	if err := json.NewDecoder(answer).Decode(&object); err != nil {
		return nil, client.failed("sent an answer that cannot be read", fmt.Errorf("%s: %w", endpoint, err))
	}
	return object, nil
}

// proxy sends an answer of the service to the client, from the cache if it is there. When it returns an error, nothing
// has been sent yet and the caller answers.
func (client imageServiceClient) proxy(
	w http.ResponseWriter, r *http.Request, cache *imageResponseCache, endpoint string, query url.Values, limits imageServiceLimits,
) error {
	key, cacheable := "", false
	if cache != nil {
		key, cacheable = imageCacheKey(endpoint, query)
	}
	if cacheable {
		if kept, hit := cache.get(key); hit {
			writeCachedResponse(w, kept, "hit")
			return nil
		}
	}
	answer, err := client.get(r.Context(), endpoint, query, limits)
	if err != nil {
		return err
	}
	defer answer.Close()

	// What is read before the status goes out can still become an error. One byte more than allowed shows an answer
	// that is larger.
	marker, head := "", int64(0)
	if cacheable {
		marker, head = "miss", cache.maxEntry+1
	}
	if limits.check != nil {
		head = limits.maxBytes + 1
	}
	body, err := io.ReadAll(io.LimitReader(answer, head))
	if err != nil {
		return err
	}
	if limits.check != nil {
		if err := limits.check(body); err != nil {
			return client.failed("sent an answer that cannot be used", fmt.Errorf("%s: %w", endpoint, err))
		}
	}
	response := &cachedResponse{
		contentType: answer.header.Get("Content-Type"), headers: forwardedImageHeaders(answer.header), body: body,
	}
	if cacheable && int64(len(body)) <= cache.maxEntry {
		cache.put(key, response, int64(len(body)))
	}
	writeCachedResponse(w, response, marker)
	if _, err := io.Copy(w, answer); err != nil {
		if r.Context().Err() == nil { // a client that left is no failure
			slog.WarnContext(r.Context(), "an answer was cut off", "endpoint", endpoint, "error", err)
		}
		// The status is out. Only a broken connection still tells the client that this is not everything.
		panic(http.ErrAbortHandler)
	}
	return nil
}

// proxyPicture sends a picture that the service draws from the derived file, if there is one. When the service answers
// that it cannot, it draws from the original. A service that does not answer is not asked again.
func (client imageServiceClient) proxyPicture(
	w http.ResponseWriter, r *http.Request, cache *imageResponseCache, endpoint string, query url.Values, derivedPath, sourcePath string,
) {
	if derivedPath != "" {
		query.Set("path", derivedPath)
		err := client.proxy(w, r, cache, endpoint, query, pictureLimits)
		if err == nil {
			return
		}
		var refused *imageServiceError
		if !errors.As(err, &refused) || refused.status == 0 {
			writeImageServiceError(w, r, err)
			return
		}
	}
	query.Set("path", sourcePath)
	if err := client.proxy(w, r, cache, endpoint, query, pictureLimits); err != nil {
		writeImageServiceError(w, r, err)
	}
}

// forwardedImageHeaders are the facts about a picture or a volume, such as its size. The viewer builds its texture
// from them without a second request.
func forwardedImageHeaders(header http.Header) http.Header {
	forwarded := http.Header{}
	for key, values := range header {
		if lower := strings.ToLower(key); strings.HasPrefix(lower, "x-volume-") || strings.HasPrefix(lower, "x-image-") {
			forwarded[key] = values
		}
	}
	return forwarded
}

// writeImageServiceError answers with the reason and the status of the service: the viewer decides by the status
// whether it asks again.
func writeImageServiceError(w http.ResponseWriter, r *http.Request, err error) {
	writeError(w, imageServiceErrorStatus(w, r, err), err)
}

// imageServiceErrorStatus finds the status for an error of this file. It says when to ask again, if that helps.
func imageServiceErrorStatus(w http.ResponseWriter, r *http.Request, err error) int {
	status := http.StatusBadGateway
	var refused *imageServiceError
	switch {
	case errors.Is(err, errScalarVolumesBusy):
		status = http.StatusServiceUnavailable
		w.Header().Set("Retry-After", "1")
	case errors.Is(err, errScalarVolumeTooLarge):
		status = http.StatusRequestEntityTooLarge
	case errors.As(err, &refused) && refused.status >= http.StatusBadRequest:
		status = refused.status
		if refused.retryAfter != "" {
			w.Header().Set("Retry-After", refused.retryAfter)
		}
	}
	if status < http.StatusInternalServerError { // guardResponseWriter logs the others
		slog.WarnContext(r.Context(), "an image request was refused", "status", status, "error", err)
	}
	return status
}
