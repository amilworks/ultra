package main

import (
	"context"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/app"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/config"
)

// shutdownTimeout is how long the running requests get to finish when the server stops.
const shutdownTimeout = 10 * time.Second

func main() {
	cfg := config.Load()
	logger := slog.New(slog.NewJSONHandler(os.Stdout, nil))
	// Route library logs (e.g. the NATS connection lifecycle handlers, which use
	// the package-level slog) through the same JSON handler and stdout as the
	// rest of the control plane, so an incident's disconnect/reconnect lines are
	// structured and land in the same stream.
	slog.SetDefault(logger)
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	switch controlCommand(os.Args) {
	case "migrate":
		if err := app.MigratePostgres(ctx, cfg); err != nil {
			logger.Error("control-plane migration failed", "error", err)
			os.Exit(1)
		}
		logger.Info("control-plane migration completed")
	case "scan-uploads":
		counts, err := app.ScanUploads(ctx, cfg)
		if err != nil {
			logger.Error("scan of the upload folder failed", "error", err)
			os.Exit(1)
		}
		logger.Info("scan of the upload folder completed",
			"folder", cfg.UploadRoot, "entered", counts.Entered, "known", counts.Known, "left_out", counts.LeftOut)
	case "serve":
		if err := serve(ctx, cfg, logger); err != nil {
			logger.Error("control plane failed", "error", err)
			os.Exit(1)
		}
	default:
		logger.Error("unknown command", "command", os.Args[1])
		os.Exit(2)
	}
}

// serve runs the server until ctx is done or the server fails, and cleans up in both cases.
func serve(ctx context.Context, cfg config.Config, logger *slog.Logger) error {
	application, err := app.New(cfg)
	if err != nil {
		return fmt.Errorf("application setup: %w", err)
	}
	defer application.Close()
	if err := application.Start(ctx); err != nil {
		return fmt.Errorf("application background setup: %w", err)
	}

	server := newControlHTTPServer(cfg, application.Handler)
	server.RegisterOnShutdown(application.EndStreams)

	errs := make(chan error, 1)
	go func() {
		logger.Info("starting control plane", "addr", cfg.HTTPAddr)
		errs <- server.ListenAndServe()
	}()

	select {
	case <-ctx.Done():
		logger.Info("shutting down", "signal", ctx.Err())
	case err := <-errs:
		return fmt.Errorf("server: %w", err)
	}

	deadline, cancel := context.WithTimeout(context.Background(), shutdownTimeout)
	defer cancel()
	if err := server.Shutdown(deadline); err != nil {
		logger.Warn("cut the requests that did not finish in time", "error", err)
		_ = server.Close()
	}
	return nil
}

func newControlHTTPServer(cfg config.Config, handler http.Handler) *http.Server {
	return &http.Server{
		Addr:              cfg.HTTPAddr,
		Handler:           handler,
		ReadHeaderTimeout: cfg.ReadHeaderTimeout,
		ReadTimeout:       cfg.ReadTimeout,
		WriteTimeout:      cfg.WriteTimeout,
		IdleTimeout:       cfg.IdleTimeout,
	}
}

func controlCommand(args []string) string {
	if len(args) < 2 {
		return "serve"
	}
	return args[1]
}
