package app

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/testdb"
	"github.com/nats-io/nats.go"
)

// A chat that is longer than what the NATS server takes in one message, from the browser's request to the worker.
func TestALongChatReachesTheWorkerThatHoldsTheRun(t *testing.T) {
	databaseURL, natsURL := testdb.DatabaseURL(t), testdb.NATSURL(t)
	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Second)
	defer cancel()
	suffix := domain.NewID("long_chat")
	subjects := "ultra.test." + suffix
	cfg := integrationAppConfig(t, databaseURL, natsURL, "ULTRA_TEST_"+suffix, subjects+".jobs", subjects+".events", subjects+".cancel", "ultra-test-control-"+suffix)
	cfg.WorkerToken = "worker-secret"
	if err := MigratePostgres(ctx, cfg); err != nil {
		t.Fatal(err)
	}
	cleanupNATSStream(t, natsURL, cfg.NATSStream)
	application, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer application.Close()
	if err := application.Start(ctx); err != nil {
		t.Fatal(err)
	}
	call := func(method, path string, header map[string]string, body, answer any) {
		t.Helper()
		encoded, err := json.Marshal(body)
		if err != nil {
			t.Fatal(err)
		}
		request := httptest.NewRequestWithContext(ctx, method, path, bytes.NewReader(encoded))
		for name, value := range header {
			request.Header.Set(name, value)
		}
		recorder := httptest.NewRecorder()
		application.Handler.ServeHTTP(recorder, request)
		if recorder.Code != http.StatusOK {
			t.Fatalf("%s %s = %d %.300s", method, path, recorder.Code, recorder.Body)
		}
		if err := json.Unmarshal(recorder.Body.Bytes(), answer); err != nil {
			t.Fatal(err)
		}
	}
	conn, err := nats.Connect(natsURL)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	js, err := conn.JetStream()
	if err != nil {
		t.Fatal(err)
	}
	queue, err := js.PullSubscribe(cfg.NATSJobsSubject, "worker-"+suffix, nats.BindStream(cfg.NATSStream))
	if err != nil {
		t.Fatal(err)
	}

	const turns = 21
	chat := make([]domain.ThreadMessage, turns)
	for index := range chat {
		chat[index].Role = []string{"user", "assistant"}[index%2]
		chat[index].Content = strings.Repeat(string(rune('a'+index)), int(conn.MaxPayload()+2<<20)/turns)
	}
	var thread domain.ThreadRecord
	call(http.MethodPost, "/v2/threads", nil, map[string]any{"title": "Long chat"}, &thread)
	var run domain.RunRecord
	call(http.MethodPost, "/v2/threads/"+thread.ThreadID+"/runs", nil, map[string]any{"goal": "Go on.", "messages": chat}, &run)

	deliveries, err := queue.Fetch(1, nats.Context(ctx))
	if err != nil {
		t.Fatal(err)
	}
	var job eventbus.Job
	if err := json.Unmarshal(deliveries[0].Data, &job); err != nil {
		t.Fatal(err)
	}
	if job.RunID != run.RunID || job.Goal != "Go on." || !job.MessagesOmitted || len(job.Messages) != 0 {
		t.Fatalf("job = %.300s, want the one of the run without its messages", deliveries[0].Data)
	}

	worker := map[string]string{"X-Ultra-Worker-Token": cfg.WorkerToken}
	var lease domain.RunLeaseRecord
	call(http.MethodPost, "/v2/runs/"+job.RunID+"/lease", worker, map[string]any{"worker_id": "worker-1", "ttl_seconds": 60}, &lease)
	worker["X-Ultra-Run-Id"], worker["X-Ultra-Worker-Id"], worker["X-Ultra-Run-Lease-Token"] = lease.RunID, lease.WorkerID, lease.LeaseToken
	var whole eventbus.Job
	call(http.MethodGet, "/v2/runs/"+job.RunID+"/job", worker, nil, &whole)
	if len(whole.Messages) != turns {
		t.Fatalf("the worker got %d messages, want %d", len(whole.Messages), turns)
	}
	for index, message := range whole.Messages {
		if message.Role != chat[index].Role || message.Content != chat[index].Content {
			t.Fatalf("message %d = %s %.20s... of %d bytes, want the one that was sent", index, message.Role, message.Content, len(message.Content))
		}
	}
}
