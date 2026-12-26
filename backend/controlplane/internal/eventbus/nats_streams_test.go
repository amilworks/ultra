package eventbus

import (
	"context"
	"errors"
	"fmt"
	"os"
	"regexp"
	"strconv"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/testdb"
	"github.com/nats-io/nats.go"
)

type fakeNATSStreamManager struct {
	addErr      error
	infoErr     error
	updateErr   error
	info        *nats.StreamInfo
	updated     *nats.StreamConfig
	infoCalls   int
	updateCalls int
}

func (m *fakeNATSStreamManager) AddStream(*nats.StreamConfig, ...nats.JSOpt) (*nats.StreamInfo, error) {
	return nil, m.addErr
}

func (m *fakeNATSStreamManager) StreamInfo(stream string, _ ...nats.JSOpt) (*nats.StreamInfo, error) {
	m.infoCalls++
	if m.info != nil {
		return m.info, m.infoErr
	}
	return &nats.StreamInfo{Config: nats.StreamConfig{Name: stream}}, m.infoErr
}

func (m *fakeNATSStreamManager) UpdateStream(config *nats.StreamConfig, _ ...nats.JSOpt) (*nats.StreamInfo, error) {
	m.updateCalls++
	copied := *config
	copied.Subjects = append([]string(nil), config.Subjects...)
	m.updated = &copied
	return nil, m.updateErr
}

func TestNATSStreamConfigUsesLongDuplicateWindow(t *testing.T) {
	t.Parallel()

	stream := natsStreamConfig("ULTRA_TEST", []string{"ultra.test.jobs", "ultra.test.events"}, 0, 0)

	if stream.Duplicates < 24*time.Hour {
		t.Fatalf("duplicate window = %s, want at least 24h for long-run publish retries", stream.Duplicates)
	}
}

func TestNATSStreamSubjectsDoNotInventDataAgentSubject(t *testing.T) {
	t.Parallel()

	subjects := natsStreamSubjects(NATSConfig{
		JobsSubject:   "ultra.test.jobs",
		EventsSubject: "ultra.test.events",
		CancelSubject: "ultra.test.cancel",
	})

	for _, subject := range subjects {
		if subject == "ultra.data_agent.jobs" {
			t.Fatalf("subjects = %v, want no default image subject for a bus that did not configure one", subjects)
		}
	}
}

func TestQueueConsumerDiagnosticsMarksIdlePullConsumerMissing(t *testing.T) {
	t.Parallel()

	diagnostics := queueConsumerDiagnosticsFromInfo(
		QueueConsumerTarget{Name: "ultra-deepagents-worker", Role: "deepagents", Subject: "ultra.runs.jobs"},
		&nats.ConsumerInfo{
			Name: "ultra-deepagents-worker",
			Config: nats.ConsumerConfig{
				Durable:        "ultra-deepagents-worker",
				FilterSubject:  "ultra.runs.jobs",
				AckPolicy:      nats.AckExplicitPolicy,
				AckWait:        10 * time.Minute,
				MaxDeliver:     5,
				MaxAckPending:  4,
				DeliverSubject: "",
			},
			NumPending:     7,
			NumWaiting:     0,
			NumAckPending:  0,
			NumRedelivered: 2,
		},
	)

	if diagnostics.Active {
		t.Fatalf("active = true for idle pull consumer with no waiting pulls or in-flight messages: %+v", diagnostics)
	}
	if diagnostics.PendingMessages != 7 || diagnostics.RedeliveredMessages != 2 {
		t.Fatalf("diagnostics = %+v, want pending/redelivery counters preserved", diagnostics)
	}
}

func TestQueueConsumerDiagnosticsMarksPullConsumerActiveWhenPollingOrInFlight(t *testing.T) {
	t.Parallel()

	for name, info := range map[string]*nats.ConsumerInfo{
		"waiting pull request": {
			Name:       "ultra-deepagents-worker",
			Config:     nats.ConsumerConfig{Durable: "ultra-deepagents-worker", FilterSubject: "ultra.runs.jobs"},
			NumWaiting: 1,
		},
		"in-flight work": {
			Name:          "ultra-deepagents-worker",
			Config:        nats.ConsumerConfig{Durable: "ultra-deepagents-worker", FilterSubject: "ultra.runs.jobs"},
			NumAckPending: 2,
		},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			diagnostics := queueConsumerDiagnosticsFromInfo(
				QueueConsumerTarget{Name: "ultra-deepagents-worker", Role: "deepagents", Subject: "ultra.runs.jobs"},
				info,
			)
			if !diagnostics.Active {
				t.Fatalf("active = false for pull consumer with %s: %+v", name, diagnostics)
			}
		})
	}
}

func TestQueueConsumerDiagnosticsUsesPushBoundForPushConsumers(t *testing.T) {
	t.Parallel()

	baseInfo := nats.ConsumerInfo{
		Name: "ultra-control-event-ingest",
		Config: nats.ConsumerConfig{
			Durable:        "ultra-control-event-ingest",
			DeliverSubject: "ultra.runs.events.deliver.ultra-control-event-ingest",
			DeliverGroup:   "ultra-control-event-ingest",
			FilterSubject:  "ultra.runs.events",
			AckPolicy:      nats.AckExplicitPolicy,
		},
	}

	missing := baseInfo
	missing.PushBound = false
	missingDiagnostics := queueConsumerDiagnosticsFromInfo(
		QueueConsumerTarget{Name: "ultra-control-event-ingest", Role: "event_ingest", Subject: "ultra.runs.events"},
		&missing,
	)
	if missingDiagnostics.Active {
		t.Fatalf("active = true for unbound push consumer: %+v", missingDiagnostics)
	}

	bound := baseInfo
	bound.PushBound = true
	boundDiagnostics := queueConsumerDiagnosticsFromInfo(
		QueueConsumerTarget{Name: "ultra-control-event-ingest", Role: "event_ingest", Subject: "ultra.runs.events"},
		&bound,
	)
	if !boundDiagnostics.Active {
		t.Fatalf("active = false for push-bound consumer: %+v", boundDiagnostics)
	}
}

func TestNATSBusQueueConsumerTargetsIncludesRunEventPartitions(t *testing.T) {
	t.Parallel()

	bus := &NATSBus{cfg: NATSConfig{
		Stream:          "ULTRA_TEST",
		EventsSubject:   "ultra.test.events",
		EventConsumer:   "ultra-test-event-ingest",
		EventPartitions: 3,
		ConsumerTargets: []QueueConsumerTarget{
			{Name: "ultra-test-worker", Role: "deepagents", Subject: "ultra.test.jobs"},
			{Name: "ultra-test-event-ingest", Role: "event_ingest", Subject: "ultra.test.events"},
		},
	}}

	targets := bus.queueConsumerTargets()

	wantNames := []string{
		"ultra-test-worker",
		"ultra-test-event-ingest",
		"ultra-test-event-ingest-p-0",
		"ultra-test-event-ingest-p-1",
		"ultra-test-event-ingest-p-2",
	}
	if len(targets) != len(wantNames) {
		t.Fatalf("targets = %+v, want %d targets", targets, len(wantNames))
	}
	for index, want := range wantNames {
		if targets[index].Name != want {
			t.Fatalf("target %d name = %q, want %q (targets=%+v)", index, targets[index].Name, want, targets)
		}
	}
	if targets[2].Role != "event_ingest_partition" || targets[2].Subject != "ultra.test.events.p.0" {
		t.Fatalf("partition target = %+v, want partition role and subject", targets[2])
	}
}

func TestEnsureNATSStreamReturnsExistingStreamUpdateFailure(t *testing.T) {
	t.Parallel()

	updateErr := fmt.Errorf("update stream failed")
	manager := fakeNATSStreamManager{
		addErr:    nats.ErrStreamNameAlreadyInUse,
		updateErr: updateErr,
	}

	err := ensureNATSStream(context.Background(), &manager, natsStreamConfig("ULTRA_TEST", []string{"ultra.test.jobs"}, 0, 0))
	if !errors.Is(err, updateErr) {
		t.Fatalf("ensureNATSStream error = %v, want update error %v", err, updateErr)
	}
	if manager.updateCalls != 1 {
		t.Fatalf("update calls = %d, want 1", manager.updateCalls)
	}
}

func TestEnsureNATSStreamUpdatesSameStreamOnSubjectOverlap(t *testing.T) {
	t.Parallel()

	manager := fakeNATSStreamManager{
		addErr: fmt.Errorf("nats: subjects overlap with an existing stream"),
	}

	if err := ensureNATSStream(context.Background(), &manager, natsStreamConfig("ULTRA_TEST", []string{"ultra.test.jobs"}, 0, 0)); err != nil {
		t.Fatalf("ensureNATSStream: %v", err)
	}
	if manager.infoCalls != 1 {
		t.Fatalf("stream info calls = %d, want 1", manager.infoCalls)
	}
	if manager.updateCalls != 1 {
		t.Fatalf("update calls = %d, want 1", manager.updateCalls)
	}
}

func TestEnsureNATSStreamPreservesExistingSubjectsWhenUpdatingStream(t *testing.T) {
	t.Parallel()

	manager := fakeNATSStreamManager{
		addErr: nats.ErrStreamNameAlreadyInUse,
		info: &nats.StreamInfo{Config: nats.StreamConfig{
			Name:        "ULTRA_TEST",
			Description: "operator-managed stream",
			Subjects:    []string{"ultra.test.jobs", "ultra.test.events", "ultra.test.cancel", "ultra.test.image.jobs"},
			MaxAge:      2 * time.Hour,
			MaxMsgs:     10_000,
			Storage:     nats.MemoryStorage,
			Duplicates:  2 * time.Minute,
		}},
	}

	if err := ensureNATSStream(context.Background(), &manager, natsStreamConfig("ULTRA_TEST", []string{
		"ultra.test.jobs",
		"ultra.test.events",
		"ultra.test.cancel",
	}, 0, 0)); err != nil {
		t.Fatalf("ensureNATSStream: %v", err)
	}
	if manager.updated == nil {
		t.Fatalf("updated stream config = nil, want merged subjects")
	}
	want := []string{"ultra.test.jobs", "ultra.test.events", "ultra.test.cancel", "ultra.test.image.jobs"}
	if got := manager.updated.Subjects; !stringSlicesEqual(got, want) {
		t.Fatalf("updated subjects = %v, want %v", got, want)
	}
	if manager.updated.Description != "operator-managed stream" {
		t.Fatalf("updated description = %q, want existing stream description preserved", manager.updated.Description)
	}
	if manager.updated.MaxAge != 2*time.Hour || manager.updated.MaxMsgs != 10_000 {
		t.Fatalf("updated limits MaxAge=%s MaxMsgs=%d, want existing retention limits preserved", manager.updated.MaxAge, manager.updated.MaxMsgs)
	}
	if manager.updated.Storage != nats.MemoryStorage {
		t.Fatalf("updated storage = %s, want existing storage preserved", manager.updated.Storage)
	}
	if manager.updated.Duplicates < natsDuplicateWindow {
		t.Fatalf("updated duplicate window = %s, want at least %s", manager.updated.Duplicates, natsDuplicateWindow)
	}
}

func TestEnsureNATSStreamDoesNotHideForeignSubjectOverlap(t *testing.T) {
	t.Parallel()

	addErr := fmt.Errorf("nats: subjects overlap with an existing stream")
	manager := fakeNATSStreamManager{
		addErr:  addErr,
		infoErr: nats.ErrStreamNotFound,
	}

	err := ensureNATSStream(context.Background(), &manager, natsStreamConfig("ULTRA_TEST", []string{"ultra.test.jobs"}, 0, 0))
	if !errors.Is(err, addErr) {
		t.Fatalf("ensureNATSStream error = %v, want add error %v", err, addErr)
	}
	if manager.infoCalls != 1 {
		t.Fatalf("stream info calls = %d, want 1", manager.infoCalls)
	}
	if manager.updateCalls != 0 {
		t.Fatalf("update calls = %d, want 0", manager.updateCalls)
	}
}

func TestNATSServerFileFitsTheDefaultStream(t *testing.T) {
	t.Parallel()
	text, err := os.ReadFile("../../../../deploy/nats/nats-server.conf")
	if err != nil {
		t.Fatal(err)
	}
	match := regexp.MustCompile(`(?m)^\s*max_file_store: (\d+)GB$`).FindSubmatch(text)
	if match == nil {
		t.Fatal("max_file_store is not set in GB")
	}
	gigabytes, err := strconv.ParseInt(string(match[1]), 10, 64)
	if err != nil {
		t.Fatal(err)
	}
	if gigabytes<<30 <= defaultStreamMaxBytes {
		t.Fatalf("max_file_store is %d GB, and the stream sets aside %d bytes", gigabytes, defaultStreamMaxBytes)
	}
}

func TestNATSBusPreservesExistingStreamSubjectsWhenSecondaryProducerOmitsDataAgentSubject(t *testing.T) {
	url := testdb.NATSURL(t)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	suffix := fmt.Sprintf("%d", time.Now().UnixNano())
	stream := "ULTRA_TEST_SUBJECT_UNION_" + suffix
	jobsSubject := "ultra.test." + suffix + ".jobs"
	eventsSubject := "ultra.test." + suffix + ".events"
	cancelSubject := "ultra.test." + suffix + ".cancel"
	imageJobsSubject := "ultra.test." + suffix + ".image.jobs"
	fullBus, err := newTestBus(ctx, NATSConfig{
		URL:              url,
		Stream:           stream,
		JobsSubject:      jobsSubject,
		EventsSubject:    eventsSubject,
		CancelSubject:    cancelSubject,
		ImageJobsSubject: imageJobsSubject,
	})
	if err != nil {
		t.Fatalf("NewNATSBus full: %v", err)
	}
	defer fullBus.Close()
	defer func() {
		_ = fullBus.js.DeleteStream(stream)
	}()

	secondaryBus, err := newTestBus(ctx, NATSConfig{
		URL:           url,
		Stream:        stream,
		JobsSubject:   jobsSubject,
		EventsSubject: eventsSubject,
		CancelSubject: cancelSubject,
	})
	if err != nil {
		t.Fatalf("NewNATSBus secondary: %v", err)
	}
	defer secondaryBus.Close()

	info, err := fullBus.js.StreamInfo(stream, nats.Context(ctx))
	if err != nil {
		t.Fatalf("StreamInfo: %v", err)
	}
	if !containsString(info.Config.Subjects, imageJobsSubject) {
		t.Fatalf("stream subjects = %v, want preserved image subject %q", info.Config.Subjects, imageJobsSubject)
	}
	if err := fullBus.PublishImageJob(ctx, ImageJob{JobID: "imgjob-preserved"}); err != nil {
		t.Fatalf("PublishImageJob after secondary bus startup: %v", err)
	}
}

// A3: retention limits must propagate to EXISTING streams (the merge starts
// from the server's config, so without explicit handling MaxAge/MaxBytes
// added to natsStreamConfig would be silently dropped), and must be
// tighten-only (never loosen an operator-tuned limit).
func TestEnsureNATSStreamAppliesRetentionToExistingUnlimitedStream(t *testing.T) {
	t.Parallel()
	manager := fakeNATSStreamManager{
		addErr: nats.ErrStreamNameAlreadyInUse,
		info: &nats.StreamInfo{Config: nats.StreamConfig{
			Name:     "ULTRA_TEST",
			Subjects: []string{"ultra.test.jobs"},
			// Existing stream: unlimited (the live-production shape).
			MaxAge:   0,
			MaxBytes: 0,
		}},
	}
	desired := natsStreamConfig("ULTRA_TEST", []string{"ultra.test.jobs"}, 72*time.Hour, 8<<30)
	if err := ensureNATSStream(context.Background(), &manager, desired); err != nil {
		t.Fatalf("ensureNATSStream: %v", err)
	}
	if manager.updated == nil {
		t.Fatal("expected UpdateStream to be called")
	}
	if manager.updated.MaxAge != 72*time.Hour {
		t.Fatalf("merged MaxAge = %v, want 72h applied to unlimited stream", manager.updated.MaxAge)
	}
	if manager.updated.MaxBytes != 8<<30 {
		t.Fatalf("merged MaxBytes = %d, want 8GiB applied to unlimited stream", manager.updated.MaxBytes)
	}
}

func TestEnsureNATSStreamNeverLoosensOperatorTightenedRetention(t *testing.T) {
	t.Parallel()
	manager := fakeNATSStreamManager{
		addErr: nats.ErrStreamNameAlreadyInUse,
		info: &nats.StreamInfo{Config: nats.StreamConfig{
			Name:     "ULTRA_TEST",
			Subjects: []string{"ultra.test.jobs"},
			// Operator tuned tighter than our defaults.
			MaxAge:   36 * time.Hour,
			MaxBytes: 1 << 30,
		}},
	}
	desired := natsStreamConfig("ULTRA_TEST", []string{"ultra.test.jobs"}, 72*time.Hour, 8<<30)
	if err := ensureNATSStream(context.Background(), &manager, desired); err != nil {
		t.Fatalf("ensureNATSStream: %v", err)
	}
	if manager.updated.MaxAge != 36*time.Hour {
		t.Fatalf("merged MaxAge = %v, want operator's tighter 36h preserved", manager.updated.MaxAge)
	}
	if manager.updated.MaxBytes != 1<<30 {
		t.Fatalf("merged MaxBytes = %d, want operator's tighter 1GiB preserved", manager.updated.MaxBytes)
	}
}

// MaxAge below the 24h duplicate-tracking window would be rejected by the
// server and brick startup; the constructor must clamp it.
func TestNATSStreamConfigClampsMaxAgeToDuplicateWindow(t *testing.T) {
	t.Parallel()
	stream := natsStreamConfig("ULTRA_TEST", []string{"ultra.test.jobs"}, 2*time.Hour, 0)
	if stream.MaxAge != natsDuplicateWindow {
		t.Fatalf("MaxAge = %v, want clamped to duplicate window %v", stream.MaxAge, natsDuplicateWindow)
	}
	if stream.MaxBytes != defaultStreamMaxBytes {
		t.Fatalf("MaxBytes = %d, want default %d", stream.MaxBytes, defaultStreamMaxBytes)
	}
}
