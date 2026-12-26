package httpapi

import (
	"context"
	"io"
	"net/http"
	"os"
	"time"
)

// BisQue gets time for each step. A transfer as a whole has no limit, because a large image can take hours.
// http.DefaultTransport limits the connection and the TLS handshake.
const (
	bisqueAnswerTime = 5 * time.Minute // until the answer begins, so also for storing a file that it was sent
	bisqueStandstill = time.Minute     // without a byte of a file or of an answer
)

// bisqueTransport ends a request with os.ErrDeadlineExceeded when BisQue takes too long for a step.
type bisqueTransport struct{ http.RoundTripper }

func (transport bisqueTransport) RoundTrip(request *http.Request) (*http.Response, error) {
	ctx, cancel := context.WithCancelCause(request.Context())
	late := time.AfterFunc(bisqueAnswerTime, func() { cancel(os.ErrDeadlineExceeded) })
	request = request.WithContext(ctx)
	if open := request.GetBody; open != nil {
		request.Body = bodyForBisque{request.Body, late}
		request.GetBody = func() (io.ReadCloser, error) {
			body, err := open()
			return bodyForBisque{body, late}, err
		}
	}
	response, err := transport.RoundTripper.RoundTrip(request)
	late.Stop()
	if err != nil {
		cancel(nil)
		return nil, lateOr(ctx, err)
	}
	response.Body = bodyFromBisque{response.Body, late, ctx, cancel}
	return response, nil
}

// bodyForBisque is read by the transport, which asks for a piece when BisQue took the one before.
type bodyForBisque struct {
	io.ReadCloser
	late *time.Timer
}

func (body bodyForBisque) Read(piece []byte) (int, error) {
	body.late.Reset(bisqueStandstill)
	// HTTP/2 asks for up to 512 KB. A slow BisQue would need too long for such a piece.
	n, err := body.ReadCloser.Read(piece[:min(len(piece), 32<<10)])
	if err == io.EOF {
		body.late.Reset(bisqueAnswerTime)
	}
	return n, err
}

type bodyFromBisque struct {
	io.ReadCloser
	late   *time.Timer
	ctx    context.Context
	cancel context.CancelCauseFunc
}

func (body bodyFromBisque) Read(piece []byte) (int, error) {
	body.late.Reset(bisqueStandstill)
	n, err := body.ReadCloser.Read(piece)
	body.late.Stop()
	return n, lateOr(body.ctx, err)
}

func (body bodyFromBisque) Close() error {
	defer body.cancel(nil)
	return body.ReadCloser.Close()
}

// lateOr says that the time was over, where HTTP/2 only says that the request was canceled.
func lateOr(ctx context.Context, err error) error {
	if err != nil && err != io.EOF && context.Cause(ctx) == os.ErrDeadlineExceeded {
		return os.ErrDeadlineExceeded
	}
	return err
}
