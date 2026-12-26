package app

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/config"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/httpapi"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/resources"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
	"github.com/jackc/pgx/v5/pgxpool"
)

// Store is everything the server needs from a store. Both stores have all of it, so no
// feature depends on which one is in use.
type Store interface {
	httpapi.Store
	httpapi.NoteProposalExpiryStore
	httpapi.RunEventRetentionStore
	httpapi.BisquePersistentCredentialStore
	httpapi.TrainingRecoveryStore
}

type App struct {
	Handler   http.Handler
	Store     Store
	Bus       eventbus.Bus
	RunEvents eventbus.RunEventSource
	Runs      *runcontrol.Service
	// EndStreams ends the open event streams, which would hold up a stop for as long as
	// their clients stay.
	EndStreams func()

	cfg          config.Config
	files        *resources.Service
	trainingJobs eventbus.TrainingJobQueue
	natsBus      *eventbus.NATSBus // nil without NATS
	closeFns     []func()
}

func New(cfg config.Config) (_ *App, err error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	app := &App{cfg: cfg}
	defer func() {
		if err != nil {
			app.Close()
		}
	}()
	ctx := context.Background()
	storeBackend := "memory"
	var databaseDiagnostics httpapi.DatabaseDiagnosticsProvider
	if cfg.DatabaseURL != "" {
		poolConfig, err := postgresPoolConfig(cfg)
		if err != nil {
			return nil, err
		}
		// Serving pool only: bound every query server-side so one stuck/runaway query
		// (missing index, lock wait) can't hold a connection from the small pool
		// indefinitely and starve the service. Migrations go through postgresPoolConfig
		// WITHOUT this, so slow DDL (index builds) isn't aborted.
		applyStatementTimeout(poolConfig, cfg.DatabaseStatementTimeout)
		pool, err := pgxpool.NewWithConfig(ctx, poolConfig)
		if err != nil {
			return nil, err
		}
		app.closeFns = append(app.closeFns, pool.Close)
		if err := pingPostgres(ctx, pool); err != nil {
			return nil, err
		}
		if err := store.VerifyPostgresSchema(ctx, pool); err != nil {
			return nil, err
		}
		app.Store = store.NewPostgresStore(pool)
		databaseDiagnostics = httpapi.NewPostgresDatabaseDiagnostics(pool)
		storeBackend = "postgres"
	} else {
		app.Store = store.NewMemoryStore()
	}

	var imageJobs eventbus.ImageJobPublisher
	var queueDiagnostics eventbus.QueueDiagnosticsProvider
	runtime := httpapi.RuntimeSummary{
		AppVersion:              cfg.AppVersion,
		StoreBackend:            storeBackend,
		DispatchMode:            "local_memory",
		JobTransport:            "local_memory",
		EventTransport:          "local_memory",
		NATSConfigured:          false,
		NATSStream:              cfg.NATSStream,
		NATSJobsSubject:         cfg.NATSJobsSubject,
		NATSImageJobsSubject:    cfg.NATSImageJobsSubject,
		NATSEventsSubject:       cfg.NATSEventsSubject,
		NATSCancelSubject:       cfg.NATSCancelSubject,
		NATSEventConsumer:       cfg.NATSEventConsumer,
		ArtifactRoot:            cfg.ArtifactRoot,
		UploadRoot:              cfg.UploadRoot,
		RunRecoveryEnabled:      cfg.RunRecoveryEnabled,
		RunRecoveryIntervalSecs: cfg.RunRecoveryInterval.Seconds(),
		RunRecoveryBatchLimit:   cfg.RunRecoveryBatchLimit,
	}
	if cfg.NATSURL != "" {
		app.natsBus, err = eventbus.NewNATSBus(ctx, natsBusConfig(cfg))
		if err != nil {
			return nil, err
		}
		app.closeFns = append(app.closeFns, app.natsBus.Close)
		localEvents := eventbus.NewMemoryBus()
		app.Bus = eventbus.NewSplitBus(app.natsBus, localEvents)
		app.RunEvents = localEvents
		imageJobs = app.natsBus
		app.trainingJobs = app.natsBus
		queueDiagnostics = app.natsBus
		runtime.DispatchMode = "nats_jetstream"
		runtime.JobTransport = "nats_jetstream"
		runtime.EventTransport = "nats_jetstream_to_local_fanout"
		runtime.NATSConfigured = true
	} else {
		memBus := eventbus.NewMemoryBus()
		app.Bus = memBus
		app.RunEvents = memBus
		imageJobs = memBus
		app.trainingJobs = memBus
	}

	app.Runs = runcontrol.NewServiceWithOptions(app.Store, app.Bus, runcontrol.ServiceOptions{
		RuntimeFacts: runcontrol.RuntimeFactsConfig{
			ProductName:         "Ultra",
			AppName:             cfg.AppName,
			AppVersion:          cfg.AppVersion,
			Environment:         cfg.Environment,
			PublicURL:           configuredPublicURL(cfg),
			DefaultUserTimezone: cfg.DefaultUserTimezone,
		},
	})
	bisqueService := httpapi.NewBisqueService(httpapi.BisqueServiceConfig{
		RootURL:       cfg.BisqueRootURL,
		DevUsername:   cfg.BisqueUsername,
		DevPassword:   cfg.BisquePassword,
		AllowedRoots:  []string{cfg.BisqueRootURL},
		UploadRoot:    cfg.UploadRoot,
		MaxImportSize: cfg.BisqueMaxImportBytes,
	})
	bisqueCredentialStore := httpapi.NewBisqueCredentialStore()
	if strings.TrimSpace(cfg.SecretEncryptionKey) != "" {
		cipher, err := httpapi.NewBisqueCredentialCipherFromString(cfg.SecretEncryptionKey, cfg.SecretEncryptionKeyID)
		if err != nil {
			return nil, err
		}
		bisqueCredentialStore = httpapi.NewPersistentBisqueCredentialStore(app.Store, cipher, cfg.BisqueRootURL)
	}
	var workOSAuth *httpapi.WorkOSAuth
	if strings.EqualFold(strings.TrimSpace(cfg.AuthProvider), "workos") {
		workOSAuth, err = httpapi.NewWorkOSAuth(httpapi.WorkOSAuthConfig{
			Enabled:              true,
			ClientID:             cfg.WorkOSClientID,
			APIKey:               cfg.WorkOSAPIKey,
			RedirectURI:          cfg.WorkOSRedirectURI,
			PostLoginRedirectURI: cfg.WorkOSPostLoginRedirectURI,
			LogoutRedirectURI:    cfg.WorkOSLogoutRedirectURI,
			CookiePassword:       cfg.WorkOSCookiePassword,
			CookieSecure:         cfg.WorkOSCookieSecure,
			BaseURL:              cfg.WorkOSBaseURL,
			AdminEmails:          cfg.WorkOSAdminEmails,
		})
		if err != nil {
			return nil, err
		}
	}
	streamsEnd := make(chan struct{})
	app.EndStreams = sync.OnceFunc(func() { close(streamsEnd) })
	deps := httpapi.ServerDeps{
		Version:             cfg.AppVersion,
		Runs:                app.Runs,
		Store:               app.Store,
		Bus:                 app.RunEvents,
		ArtifactRoot:        cfg.ArtifactRoot,
		UploadRoot:          cfg.UploadRoot,
		ImageServiceURL:     cfg.ImageServiceURL,
		NgffServiceURL:      cfg.NgffServiceURL,
		DevAdminEnabled:     cfg.DevAdminEnabled,
		Runtime:             runtime,
		QueueDiagnostics:    queueDiagnostics,
		ImageJobs:           imageJobs,
		TrainingJobs:        app.trainingJobs,
		Bisque:              bisqueService,
		BisqueCredentials:   bisqueCredentialStore,
		WorkOS:              workOSAuth,
		WorkerToken:         cfg.WorkerToken,
		StreamsEnd:          streamsEnd,
		PublicURL:           explicitPublicURL(cfg),
		DatabaseDiagnostics: databaseDiagnostics,
	}
	if app.files, err = httpapi.NewResources(deps); err != nil {
		return nil, err
	}
	app.Handler = httpapi.NewRouter(deps)
	return app, nil
}

// Start repairs what an unclean stop left behind and starts the work that goes on next to
// the HTTP server. That work ends when ctx is done or with Close.
func (a *App) Start(ctx context.Context) error {
	ctx, stop := context.WithCancel(ctx)
	var background loops
	terminalRepair := a.files.NewTerminalRepair()
	a.closeFns = append(a.closeFns, func() {
		stop()
		background.Wait()
		terminalRepair.Close()
	})

	background.every(ctx, "note proposal expiry", 0, time.Minute, func(ctx context.Context) error {
		return httpapi.ExpireNoteProposals(ctx, a.Store, 200)
	})

	// Backfill filesystem publication fences before any background subscribers
	// or recovery loops can expose pre-upgrade deleted resources to a retried
	// worker. New deletes create the same fence transactionally in the handler.
	reconciled, err := a.files.ReconcileFences(ctx)
	if err != nil {
		return err
	}
	if reconciled > 0 {
		slog.InfoContext(ctx, "resource lifecycle fences reconciled", "resources", reconciled)
	}
	// Heal reversible marker/catalog crash boundaries of other replicas without
	// repeating the full terminal catalog backfill.
	background.every(ctx, "soft-delete fence repair", time.Minute, time.Minute, func(ctx context.Context) error {
		reconciled, err := a.files.RepairFences(ctx)
		if reconciled > 0 {
			slog.InfoContext(ctx, "resource lifecycle soft-delete fences reconciled", "resources", reconciled)
		}
		return err
	})
	background.every(ctx, "terminal resource repair", time.Minute, time.Minute, func(ctx context.Context) error {
		reconciled, err := terminalRepair.Pass(ctx)
		if reconciled > 0 {
			slog.InfoContext(ctx, "resource lifecycle terminal namespaces reconciled", "resources", reconciled)
		}
		return err
	})
	background.every(ctx, "upload recovery", 0, time.Minute, a.files.Recover)
	background.every(ctx, "upload sweep", 0, time.Hour, func(ctx context.Context) error {
		removed, err := a.files.Sweep(ctx)
		if removed > 0 {
			slog.InfoContext(ctx, "leftovers of uploads removed", "count", removed)
		}
		return err
	})

	if a.natsBus != nil {
		if err := a.natsBus.SubscribeAllRunEvents(ctx, a.ingestRunEvent); err != nil {
			return err
		}
	}

	if a.cfg.RunRecoveryEnabled {
		interval := cmp.Or(a.cfg.RunRecoveryInterval, 30*time.Second)
		// Do NOT run recovery immediately: right after a control-plane
		// restart every live worker's lease looks expired and its HTTP
		// heartbeat looks stale (both need the control plane up to refresh).
		// Judging them at t=0 spuriously requeues every in-flight run on
		// every deploy. Two renewal/heartbeat intervals is enough for all
		// live workers to have re-asserted themselves. Trainers get longer:
		// they renew only every 60 seconds and have hours of work to lose.
		first := max(cmp.Or(a.cfg.RunRecoveryFirstPassDelay, 2*time.Minute), interval)
		background.every(ctx, "run lease recovery", first, interval, func(ctx context.Context) error {
			return recoverExpiredRunLeases(ctx, a.Runs, a.cfg.RunRecoveryBatchLimit)
		})
		first = max(cmp.Or(a.cfg.RunRecoveryFirstPassDelay, 5*time.Minute), interval)
		background.every(ctx, "training job recovery", first, interval, func(ctx context.Context) error {
			return httpapi.RecoverTrainingJobs(ctx, a.Store, a.trainingJobs, a.cfg.UploadRoot, a.cfg.RunRecoveryBatchLimit)
		})
	}

	// Retention GC permanently reclaims artifacts of resources past their undelete window.
	// Off by default (it deletes data); an operator enables it after watching the
	// retention_backlog the admin overview reports.
	retentionInterval := cmp.Or(a.cfg.RetentionGCInterval, time.Hour)
	if a.cfg.RetentionGCEnabled {
		slog.InfoContext(ctx, "retention gc enabled",
			"interval", retentionInterval.String(), "batch", a.cfg.RetentionGCBatch)
		background.every(ctx, "retention gc", 0, retentionInterval, func(ctx context.Context) error {
			resources, bytes, err := a.files.Reclaim(ctx, a.cfg.RetentionGCBatch)
			if resources > 0 {
				slog.InfoContext(ctx, "retention gc run", "reclaimed_resources", resources, "reclaimed_bytes", bytes)
			}
			return err
		})
	}
	// Independently, prune per-token delta events for runs that completed long ago — bounds the
	// control_run_events trace table (~96% of a heavy run is deltas) without touching active runs or
	// the durable answer in control_thread_messages. Opt-in via the delta TTL.
	if a.cfg.RunEventDeltaRetention > 0 {
		slog.InfoContext(ctx, "run-event delta retention enabled",
			"retention", a.cfg.RunEventDeltaRetention.String(), "interval", retentionInterval.String(), "batch", a.cfg.RetentionGCBatch)
		background.every(ctx, "run-event delta prune", retentionInterval, retentionInterval, func(ctx context.Context) error {
			deleted, err := httpapi.PruneRunEventDeltas(ctx, a.Store, a.cfg.RunEventDeltaRetention, a.cfg.RetentionGCBatch)
			if deleted > 0 {
				slog.InfoContext(ctx, "run-event delta prune", "deleted_events", deleted)
			}
			return err
		})
	}
	return nil
}

// ingestRunEvent stores an event from a worker. A panic is an error like any other here:
// NATS would send the event again to the server that comes after this one.
func (a *App) ingestRunEvent(ctx context.Context, input domain.AppendRunEventInput) error {
	return recovered(func() error {
		_, err := a.Runs.IngestRunEvent(ctx, input)
		return err
	})
}

func natsBusConfig(cfg config.Config) eventbus.NATSConfig {
	return eventbus.NATSConfig{
		URL:                   cfg.NATSURL,
		Stream:                cfg.NATSStream,
		JobsSubject:           cfg.NATSJobsSubject,
		ImageJobsSubject:      cfg.NATSImageJobsSubject,
		TrainingJobsSubject:   cfg.NATSTrainingJobsSubject,
		EventsSubject:         cfg.NATSEventsSubject,
		CancelSubject:         cfg.NATSCancelSubject,
		EventConsumer:         cfg.NATSEventConsumer,
		EventPartitions:       cfg.NATSEventPartitions,
		StreamMaxAge:          cfg.NATSStreamMaxAge,
		StreamMaxBytes:        cfg.NATSStreamMaxBytes,
		TrainingWorkerDurable: cfg.NATSTrainingWorkerDurable,
		IngestErrorClassifier: classifyRunEventIngestError,
		ConsumerTargets: []eventbus.QueueConsumerTarget{
			{Name: cfg.NATSWorkerDurable, Role: "deepagents", Subject: cfg.NATSJobsSubject},
			{Name: cfg.NATSImageWorkerDurable, Role: "image", Subject: cfg.NATSImageJobsSubject},
			{Name: cfg.NATSTrainingWorkerDurable, Role: "training", Subject: cfg.NATSTrainingJobsSubject},
			{Name: cfg.NATSEventConsumer, Role: "event_ingest", Subject: cfg.NATSEventsSubject},
		},
	}
}

// classifyRunEventIngestError maps ingest-handler errors to retry classes so
// the eventbus worker applies the right budget: transient store outages retry
// indefinitely (terminating would permanently lose the event), deterministic
// poison terminates after a short window, and a missing predecessor bypasses
// the ordering gate after a bounded wait.
func classifyRunEventIngestError(err error) eventbus.IngestErrorClass {
	switch {
	case err == nil:
		return eventbus.IngestErrorUnknown
	case errors.Is(err, runcontrol.ErrRunEventPredecessorPending):
		return eventbus.IngestErrorPredecessorPending
	case errors.Is(err, runcontrol.ErrRunEventFanoutUnavailable):
		return eventbus.IngestErrorTransient
	case store.IsTransientIngestError(err):
		return eventbus.IngestErrorTransient
	case store.IsDeterministicIngestError(err):
		return eventbus.IngestErrorDeterministic
	default:
		return eventbus.IngestErrorUnknown
	}
}

func recoverExpiredRunLeases(ctx context.Context, runs *runcontrol.Service, limit int) error {
	result, err := runs.RecoverExpiredRunLeases(ctx, runcontrol.RecoverExpiredRunLeasesRequest{
		Reason: "automatic expired run lease recovery",
		Limit:  limit,
	})
	if len(result.RequeuedRuns) > 0 {
		runIDs := make([]string, 0, len(result.RequeuedRuns))
		for _, run := range result.RequeuedRuns {
			runIDs = append(runIDs, run.RunID)
		}
		slog.Info("run lease recovery requeued runs", "checked", result.Checked, "requeued", runIDs)
	}
	return err
}

func configuredPublicURL(cfg config.Config) string {
	if publicURL := strings.TrimRight(strings.TrimSpace(cfg.PublicURL), "/"); publicURL != "" {
		return publicURL
	}
	parsed, err := url.Parse(strings.TrimSpace(cfg.WorkOSPostLoginRedirectURI))
	if err != nil || parsed.Scheme == "" || parsed.Host == "" {
		return ""
	}
	return parsed.Scheme + "://" + parsed.Host
}

// explicitPublicURL is the origin used to make agent-facing LINKS absolute
// (Lens deep links on resource hits). Unlike configuredPublicURL it never
// infers an origin from the WorkOS redirect URI: an inferred origin is a guess
// about the host the browser is on, and a guess that is wrong (127.0.0.1 vs
// localhost, a proxy alias, a second hostname) yields foreign-origin links the
// SPA correctly refuses to treat as in-app navigation. A relative link is
// right on every host; an absolute one is only right when the operator has
// asserted the public origin via ULTRA_CONTROL_PUBLIC_URL. The configured
// value is normalized to a bare scheme://host origin: the SPA's deep-link
// parser requires pathname "/", so a path (or query/fragment) left on the
// value would silently defeat it, and a value that does not parse as an
// absolute URL yields no origin at all — no link beats a broken absolute one.
func explicitPublicURL(cfg config.Config) string {
	parsed, err := url.Parse(strings.TrimSpace(cfg.PublicURL))
	if err != nil || parsed.Scheme == "" || parsed.Host == "" {
		return ""
	}
	return parsed.Scheme + "://" + parsed.Host
}

func pingPostgres(ctx context.Context, pool *pgxpool.Pool) error {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	if err := pool.Ping(ctx); err != nil {
		return fmt.Errorf("postgres backend is not reachable: %w", err)
	}
	return nil
}

func postgresPoolConfig(cfg config.Config) (*pgxpool.Config, error) {
	poolConfig, err := pgxpool.ParseConfig(cfg.DatabaseURL)
	if err != nil {
		return nil, err
	}
	if cfg.DatabaseMaxConns > 0 {
		poolConfig.MaxConns = int32(cfg.DatabaseMaxConns)
	}
	if cfg.DatabaseMinConns > 0 {
		poolConfig.MinConns = int32(cfg.DatabaseMinConns)
	}
	if poolConfig.MinConns > poolConfig.MaxConns {
		return nil, fmt.Errorf("ULTRA_CONTROL_DATABASE_MIN_CONNS (%d) cannot exceed ULTRA_CONTROL_DATABASE_MAX_CONNS (%d)", poolConfig.MinConns, poolConfig.MaxConns)
	}
	return poolConfig, nil
}

// applyStatementTimeout sets a server-side per-query timeout on every connection the
// pool opens, via the standard Postgres statement_timeout runtime parameter. This
// bounds a single stuck/runaway query so it cannot hold a pooled connection forever
// and starve the small serving pool (MaxConns default 8) — the failure mode where a
// handful of wedged queries take the whole service offline. A no-op when timeout<=0
// (disabled, the default), so it never changes behavior unless an operator opts in.
// Applied to the serving pool only; never to migrations, whose DDL is legitimately slow.
func applyStatementTimeout(poolConfig *pgxpool.Config, timeout time.Duration) {
	if timeout <= 0 {
		return
	}
	if poolConfig.ConnConfig.RuntimeParams == nil {
		poolConfig.ConnConfig.RuntimeParams = map[string]string{}
	}
	poolConfig.ConnConfig.RuntimeParams["statement_timeout"] = strconv.FormatInt(timeout.Milliseconds(), 10)
}

// MigratePostgres applies the schema. It checks the settings of the server first: a deploy
// migrates before it replaces the running server, so a wrong setting stops it in time.
func MigratePostgres(ctx context.Context, cfg config.Config) error {
	pool, err := connectPostgres(ctx, cfg)
	if err != nil {
		return err
	}
	defer pool.Close()
	if err := store.ApplyPostgresSchema(ctx, pool); err != nil {
		return err
	}
	if err := store.BackfillPostgresResourceSearchIndexes(ctx, pool); err != nil {
		return err
	}
	return store.VerifyPostgresSchema(ctx, pool)
}

// ScanUploads enters the files of the upload folder that the database lacks.
func ScanUploads(ctx context.Context, cfg config.Config) (resources.ScanCounts, error) {
	pool, err := connectPostgres(ctx, cfg)
	if err != nil {
		return resources.ScanCounts{}, err
	}
	defer pool.Close()
	if err := store.VerifyPostgresSchema(ctx, pool); err != nil {
		return resources.ScanCounts{}, err
	}
	files, err := httpapi.NewResources(httpapi.ServerDeps{Store: store.NewPostgresStore(pool), UploadRoot: cfg.UploadRoot})
	if err != nil {
		return resources.ScanCounts{}, err
	}
	return files.Scan(ctx)
}

// connectPostgres opens the database for a command of an operator.
func connectPostgres(ctx context.Context, cfg config.Config) (*pgxpool.Pool, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if strings.TrimSpace(cfg.DatabaseURL) == "" {
		return nil, errors.New("ULTRA_CONTROL_DATABASE_URL or RUN_STORE_PATH is required for this command")
	}
	poolConfig, err := postgresPoolConfig(cfg)
	if err != nil {
		return nil, err
	}
	pool, err := pgxpool.NewWithConfig(ctx, poolConfig)
	if err != nil {
		return nil, err
	}
	if err := pingPostgres(ctx, pool); err != nil {
		pool.Close()
		return nil, err
	}
	return pool, nil
}

// Close stops the background work, waits for what it has in hand and gives back what New
// opened, the last thing first.
func (a *App) Close() {
	for index := len(a.closeFns) - 1; index >= 0; index-- {
		a.closeFns[index]()
	}
}
