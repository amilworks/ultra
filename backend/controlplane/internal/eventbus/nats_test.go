package eventbus

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/testdb"
	"github.com/nats-io/nats.go"
)

func TestJobJSONMatchesPythonWorkerEnvelope(t *testing.T) {
	t.Parallel()
	payload, err := json.Marshal(Job{
		RunID:            "run-1",
		ThreadID:         "thread-1",
		UserID:           "user-1",
		Goal:             "Analyze the paper.",
		KnowledgeContext: domain.JSONMap{"paper_id": "arxiv:2509.26626"},
		SelectionContext: domain.JSONMap{"source": "chat"},
		ReasoningMode:    "deep",
		Benchmark:        domain.JSONMap{"suite": "paper-review"},
	})
	if err != nil {
		t.Fatalf("Marshal Job: %v", err)
	}
	var decoded map[string]any
	if err := json.Unmarshal(payload, &decoded); err != nil {
		t.Fatalf("Unmarshal Job: %v", err)
	}
	for _, key := range []string{
		"run_id",
		"thread_id",
		"user_id",
		"goal",
		"knowledge_context",
		"selection_context",
		"reasoning_mode",
		"benchmark",
	} {
		if _, ok := decoded[key]; !ok {
			t.Fatalf("job JSON missing %q in %s", key, payload)
		}
	}
}

func TestImageJobJSONMatchesQueueEnvelope(t *testing.T) {
	t.Parallel()

	payload, err := json.Marshal(ImageJob{
		JobID:       "imgjob_1",
		OwnerUserID: "user-1",
		OwnerOrgID:  "org-1",
		JobType:     "image.derive_pyramid",
		ResourceIDs: []string{"file-a"},
		Metadata:    domain.JSONMap{"src_path": "/uploads/file-a"},
	})
	if err != nil {
		t.Fatalf("Marshal ImageJob: %v", err)
	}
	var decoded map[string]any
	if err := json.Unmarshal(payload, &decoded); err != nil {
		t.Fatalf("Unmarshal ImageJob: %v", err)
	}
	for _, key := range []string{
		"job_id",
		"owner_user_id",
		"owner_org_id",
		"job_type",
		"resource_ids",
		"metadata",
	} {
		if _, ok := decoded[key]; !ok {
			t.Fatalf("image job JSON missing %q in %s", key, payload)
		}
	}
}

func TestNATSMessageIDForJobUsesRunID(t *testing.T) {
	t.Parallel()

	got := natsMessageIDForJob(Job{RunID: "run-abc", WorkflowKind: "deepagents"})

	if got != "job:run-abc" {
		t.Fatalf("natsMessageIDForJob() = %q, want job:run-abc", got)
	}
}

func TestNATSMessageIDForExplicitRequeueUsesDispatchID(t *testing.T) {
	t.Parallel()

	got := natsMessageIDForJob(Job{RunID: "run-abc", DispatchID: "dispatch-2"})

	if got != "job:run-abc:dispatch-2" {
		t.Fatalf("natsMessageIDForJob() = %q, want job:run-abc:dispatch-2", got)
	}
}

func TestNATSMessageIDForImageJobUsesJobID(t *testing.T) {
	t.Parallel()

	got := natsMessageIDForImageJob(ImageJob{JobID: "imgjob_abc", JobType: "image.derive_pyramid"})

	if got != "image-job:imgjob_abc" {
		t.Fatalf("natsMessageIDForImageJob() = %q, want image-job:imgjob_abc", got)
	}
}

func TestNATSBusPublishImageJobRequiresConfiguredSubject(t *testing.T) {
	t.Parallel()

	bus := &NATSBus{}

	err := bus.PublishImageJob(context.Background(), ImageJob{JobID: "imgjob_abc"})
	if err == nil {
		t.Fatal("PublishImageJob error = nil, want configuration error")
	}
}

func TestNATSMessageIDForRunEventUsesEventID(t *testing.T) {
	t.Parallel()

	got := natsMessageIDForRunEvent(domain.RunEventRecord{EventID: "evt-run-abc-1", RunID: "run-abc"})

	if got != "event:evt-run-abc-1" {
		t.Fatalf("natsMessageIDForRunEvent() = %q, want event:evt-run-abc-1", got)
	}
}

func TestNATSMessageIDForCancelUsesRunIDAndReason(t *testing.T) {
	t.Parallel()

	got := natsMessageIDForCancel(CancelSignal{RunID: "run-abc", Reason: "user"})

	if got != "cancel:run-abc:user" {
		t.Fatalf("natsMessageIDForCancel() = %q, want cancel:run-abc:user", got)
	}
}

// newTestBus is NewNATSBus with a small stream. The server sets MaxBytes aside when a stream is
// created, and deploy/nats/nats-server.conf has no room for 8 GiB next to those of a control plane.
func newTestBus(ctx context.Context, cfg NATSConfig) (*NATSBus, error) {
	cfg.StreamMaxBytes = 64 << 20
	return NewNATSBus(ctx, cfg)
}

func TestNATSBusPublishesJobAndRunEvent(t *testing.T) {
	url := testdb.NATSURL(t)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	suffix := fmt.Sprintf("%d", time.Now().UnixNano())
	stream := "ULTRA_TEST_PUBLISH_" + suffix
	jobsSubject := "ultra.test." + suffix + ".jobs"
	eventsSubject := "ultra.test." + suffix + ".events"
	cancelSubject := "ultra.test." + suffix + ".cancel"
	imageJobsSubject := "ultra.test." + suffix + ".image.jobs"
	bus, err := newTestBus(ctx, NATSConfig{
		URL:              url,
		Stream:           stream,
		JobsSubject:      jobsSubject,
		EventsSubject:    eventsSubject,
		CancelSubject:    cancelSubject,
		ImageJobsSubject: imageJobsSubject,
	})
	if err != nil {
		t.Fatalf("NewNATSBus: %v", err)
	}
	defer bus.Close()
	defer func() {
		_ = bus.js.DeleteStream(stream)
	}()

	if err := bus.PublishJob(ctx, Job{RunID: "run-1", ThreadID: "thread-1", UserID: "user-1", Goal: "test"}); err != nil {
		t.Fatalf("PublishJob: %v", err)
	}
	if err := bus.PublishRunEvent(ctx, domain.RunEventRecord{RunID: "run-1", EventKind: "run.accepted", Payload: domain.JSONMap{"ok": true}}); err != nil {
		t.Fatalf("PublishRunEvent: %v", err)
	}
}

func TestNATSBusRefusesAJobLargerThanTheServerAccepts(t *testing.T) {
	url := testdb.NATSURL(t)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	suffix := fmt.Sprintf("%d", time.Now().UnixNano())
	stream := "ULTRA_TEST_LARGE_" + suffix
	bus, err := newTestBus(ctx, NATSConfig{
		URL:           url,
		Stream:        stream,
		JobsSubject:   "ultra.test." + suffix + ".jobs",
		EventsSubject: "ultra.test." + suffix + ".events",
		CancelSubject: "ultra.test." + suffix + ".cancel",
	})
	if err != nil {
		t.Fatalf("NewNATSBus: %v", err)
	}
	defer bus.Close()
	defer func() {
		_ = bus.js.DeleteStream(stream)
	}()

	limit := int(bus.conn.MaxPayload())
	err = bus.PublishJob(ctx, Job{RunID: "run-large", Goal: strings.Repeat("a", limit)})
	if !errors.Is(err, ErrMessageTooLarge) || !strings.Contains(err.Error(), strconv.Itoa(limit)) {
		t.Fatalf("PublishJob above the limit = %v, want ErrMessageTooLarge with the limit of %d bytes", err, limit)
	}
	if err := bus.PublishJob(ctx, Job{RunID: "run-fits", Goal: strings.Repeat("a", limit-1024)}); err != nil {
		t.Fatalf("PublishJob below the limit: %v", err)
	}
}

// natsRelay passes connections on to the test server, until it is cut.
type natsRelay struct {
	net.Listener
	server string
	mu     sync.Mutex
	isCut  bool
	open   []net.Conn
}

func newNATSRelay(t *testing.T) *natsRelay {
	t.Helper()
	server, err := url.Parse(testdb.NATSURL(t))
	if err != nil {
		t.Fatal(err)
	}
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	relay := &natsRelay{Listener: listener, server: server.Host}
	t.Cleanup(func() { _ = relay.Close() })
	go func() {
		for {
			client, err := relay.Accept()
			if err != nil {
				return
			}
			relay.pass(client)
		}
	}()
	return relay
}

func (r *natsRelay) pass(client net.Conn) {
	r.mu.Lock()
	defer r.mu.Unlock()
	server, err := net.Dial("tcp", r.server)
	if err != nil || r.isCut {
		_ = client.Close()
		return
	}
	r.open = append(r.open, client, server)
	go func() { _, _ = io.Copy(server, client) }()
	go func() { _, _ = io.Copy(client, server) }()
}

func (r *natsRelay) cut(isCut bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.isCut = isCut
	for _, conn := range r.open {
		_ = conn.Close()
	}
	r.open = nil
}

func TestNATSBusWaitsOnlySoLongForNATS(t *testing.T) {
	relay := newNATSRelay(t)
	defer func(timeout time.Duration) { natsAnswerTimeout = timeout }(natsAnswerTimeout)
	natsAnswerTimeout = 200 * time.Millisecond

	ctx := context.Background()
	suffix := fmt.Sprintf("%d", time.Now().UnixNano())
	stream := "ULTRA_TEST_AWAY_" + suffix
	bus, err := NewNATSBus(ctx, NATSConfig{
		URL:                   "nats://" + relay.Addr().String(),
		Stream:                stream,
		StreamMaxBytes:        64 << 20,
		JobsSubject:           "ultra.test." + suffix + ".jobs",
		ImageJobsSubject:      "ultra.test." + suffix + ".image.jobs",
		TrainingJobsSubject:   "ultra.test." + suffix + ".training.jobs",
		EventsSubject:         "ultra.test." + suffix + ".events",
		CancelSubject:         "ultra.test." + suffix + ".cancel",
		TrainingWorkerDurable: "trainer",
	})
	if err != nil {
		t.Fatalf("NewNATSBus: %v", err)
	}
	defer bus.Close()
	defer func() {
		relay.cut(false)
		_ = bus.js.DeleteStream(stream)
	}()

	relay.cut(true)
	eventually := func(what string, happened func() bool) {
		t.Helper()
		for deadline := time.Now().Add(20 * time.Second); !happened(); time.Sleep(10 * time.Millisecond) {
			if time.Now().After(deadline) {
				t.Fatal(what)
			}
		}
	}
	eventually("the client did not notice that NATS is away", bus.conn.IsReconnecting)

	calls := map[string]func(context.Context) error{
		"PublishJob":          func(ctx context.Context) error { return bus.PublishJob(ctx, Job{RunID: "run"}) },
		"PublishImageJob":     func(ctx context.Context) error { return bus.PublishImageJob(ctx, ImageJob{JobID: "image"}) },
		"PublishTrainingJob":  func(ctx context.Context) error { return bus.PublishTrainingJob(ctx, TrainingJob{JobID: "training"}) },
		"PublishCancel":       func(ctx context.Context) error { return bus.PublishCancel(ctx, CancelSignal{RunID: "run"}) },
		"TrainingJobsWaiting": func(ctx context.Context) error { _, err := bus.TrainingJobsWaiting(ctx); return err },
		"QueueDiagnostics":    func(ctx context.Context) error { _, err := bus.QueueDiagnostics(ctx); return err },
	}
	timeRunsOut := func(ctx context.Context, name string, call func(context.Context) error) {
		t.Helper()
		ended := make(chan error, 1)
		go func() { ended <- call(ctx) }()
		select {
		case err := <-ended:
			if !errors.Is(err, context.DeadlineExceeded) {
				t.Errorf("%s while NATS is away = %v, want that its time ran out", name, err)
			}
		case <-time.After(5 * time.Second):
			t.Errorf("%s still waits for NATS", name)
		}
	}
	for name, call := range calls {
		timeRunsOut(ctx, name, call)
	}
	natsAnswerTimeout = time.Hour
	short, cancel := context.WithTimeout(ctx, time.Millisecond)
	defer cancel()
	timeRunsOut(short, "PublishJob for a caller with less time", calls["PublishJob"])

	// The client keeps the messages: that one was not confirmed does not mean it is lost.
	relay.cut(false)
	eventually("the messages did not arrive when NATS was back", func() bool {
		info, err := bus.js.StreamInfo(stream)
		return err == nil && info.State.Msgs == 4
	})
}

func TestNATSBusDeduplicatesPublishRetriesByDeterministicMessageID(t *testing.T) {
	url := testdb.NATSURL(t)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	suffix := fmt.Sprintf("%d", time.Now().UnixNano())
	stream := "ULTRA_TEST_DEDUP_" + suffix
	jobsSubject := "ultra.test." + suffix + ".jobs"
	eventsSubject := "ultra.test." + suffix + ".events"
	cancelSubject := "ultra.test." + suffix + ".cancel"
	imageJobsSubject := "ultra.test." + suffix + ".image.jobs"
	bus, err := newTestBus(ctx, NATSConfig{
		URL:              url,
		Stream:           stream,
		JobsSubject:      jobsSubject,
		EventsSubject:    eventsSubject,
		CancelSubject:    cancelSubject,
		ImageJobsSubject: imageJobsSubject,
	})
	if err != nil {
		t.Fatalf("NewNATSBus: %v", err)
	}
	defer bus.Close()
	defer func() {
		_ = bus.js.DeleteStream(stream)
	}()

	job := Job{RunID: "run-dedup", ThreadID: "thread-dedup", UserID: "user-1", Goal: "dedupe job"}
	if err := bus.PublishJob(ctx, job); err != nil {
		t.Fatalf("PublishJob first: %v", err)
	}
	if err := bus.PublishJob(ctx, job); err != nil {
		t.Fatalf("PublishJob retry: %v", err)
	}
	assertNATSStreamMessages(t, ctx, bus, 1)

	event := domain.RunEventRecord{EventID: "evt-run-dedup-1", RunID: "run-dedup", EventKind: "run.started"}
	if err := bus.PublishRunEvent(ctx, event); err != nil {
		t.Fatalf("PublishRunEvent first: %v", err)
	}
	if err := bus.PublishRunEvent(ctx, event); err != nil {
		t.Fatalf("PublishRunEvent retry: %v", err)
	}
	assertNATSStreamMessages(t, ctx, bus, 2)

	cancelSignal := CancelSignal{RunID: "run-dedup", Reason: "user"}
	if err := bus.PublishCancel(ctx, cancelSignal); err != nil {
		t.Fatalf("PublishCancel first: %v", err)
	}
	if err := bus.PublishCancel(ctx, cancelSignal); err != nil {
		t.Fatalf("PublishCancel retry: %v", err)
	}
	assertNATSStreamMessages(t, ctx, bus, 3)
}

func assertNATSStreamMessages(t *testing.T, ctx context.Context, bus *NATSBus, want uint64) {
	t.Helper()
	info, err := bus.js.StreamInfo(bus.cfg.Stream, nats.Context(ctx))
	if err != nil {
		t.Fatalf("StreamInfo: %v", err)
	}
	if info.State.Msgs != want {
		t.Fatalf("stream messages = %d, want %d", info.State.Msgs, want)
	}
}

func containsString(values []string, want string) bool {
	for _, value := range values {
		if value == want {
			return true
		}
	}
	return false
}

func stringSlicesEqual(left []string, right []string) bool {
	if len(left) != len(right) {
		return false
	}
	for i := range left {
		if left[i] != right[i] {
			return false
		}
	}
	return true
}

func TestNATSBusConnectionSurvivesOutagesAndDrainsOnClose(t *testing.T) {
	url := testdb.NATSURL(t)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	suffix := fmt.Sprintf("%d", time.Now().UnixNano())
	stream := "ULTRA_TEST_RESILIENCE_" + suffix
	bus, err := newTestBus(ctx, NATSConfig{
		URL:              url,
		Stream:           stream,
		JobsSubject:      "ultra.test." + suffix + ".jobs",
		EventsSubject:    "ultra.test." + suffix + ".events",
		CancelSubject:    "ultra.test." + suffix + ".cancel",
		ImageJobsSubject: "ultra.test." + suffix + ".image.jobs",
	})
	if err != nil {
		t.Fatalf("NewNATSBus: %v", err)
	}
	// This test needs the connection alone, and Close ends it: delete the stream before that.
	if err := bus.js.DeleteStream(stream); err != nil {
		t.Fatalf("DeleteStream: %v", err)
	}

	// The reconnect policy is the behavioral contract that prevents the
	// connection from dying permanently after a NATS outage longer than the
	// default 60 attempts x 2s window.
	opts := bus.conn.Opts
	if opts.MaxReconnect != -1 {
		t.Fatalf("MaxReconnect = %d, want -1 (retry forever)", opts.MaxReconnect)
	}
	if opts.ReconnectWait != natsReconnectWait {
		t.Fatalf("ReconnectWait = %s, want %s", opts.ReconnectWait, natsReconnectWait)
	}
	if opts.ClosedCB == nil || opts.DisconnectedErrCB == nil || opts.ReconnectedCB == nil || opts.AsyncErrorCB == nil {
		t.Fatal("connection state handlers must be installed for observability")
	}

	done := make(chan struct{})
	go func() {
		bus.Close()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(natsDrainTimeout + 3*time.Second):
		t.Fatal("Close did not complete within the drain budget")
	}
	if !bus.conn.IsClosed() {
		t.Fatal("connection is not closed after Close")
	}
	// Close must be safe to call again after the connection is gone.
	bus.Close()
}
