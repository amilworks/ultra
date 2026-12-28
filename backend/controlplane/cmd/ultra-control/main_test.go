package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"net"
	"net/http"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/config"
)

func TestControlCommandRecognizesMigrate(t *testing.T) {
	t.Parallel()

	if got := controlCommand([]string{"ultra-control", "migrate"}); got != "migrate" {
		t.Fatalf("controlCommand() = %q, want migrate", got)
	}
}

func TestControlCommandDefaultsToServe(t *testing.T) {
	t.Parallel()

	if got := controlCommand([]string{"ultra-control"}); got != "serve" {
		t.Fatalf("controlCommand() = %q, want serve", got)
	}
}

func TestNewControlHTTPServerUsesHeaderTimeout(t *testing.T) {
	t.Parallel()

	server := newControlHTTPServer(config.Config{
		HTTPAddr:          "127.0.0.1:0",
		ReadHeaderTimeout: 7 * time.Second,
		ReadTimeout:       0,
		WriteTimeout:      0,
		IdleTimeout:       30 * time.Second,
	}, http.NewServeMux())

	if server.ReadHeaderTimeout != 7*time.Second {
		t.Fatalf("ReadHeaderTimeout = %s, want 7s", server.ReadHeaderTimeout)
	}
	if server.ReadTimeout != 0 {
		t.Fatalf("ReadTimeout = %s, want no whole-body timeout", server.ReadTimeout)
	}
}

func TestServeReturnsWhenItsAddressIsTaken(t *testing.T) {
	t.Parallel()

	taken, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer taken.Close()
	cfg := config.Config{HTTPAddr: taken.Addr().String(), UploadRoot: t.TempDir()}
	if err := serve(context.Background(), cfg, slog.New(slog.DiscardHandler)); !errors.Is(err, syscall.EADDRINUSE) {
		t.Fatalf("serve = %v, want that the address is in use", err)
	}
}

func TestServeEndsOpenEventStreamsWhenItStops(t *testing.T) {
	t.Parallel()

	free, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	address := free.Addr().String()
	free.Close()
	ctx, stop := context.WithCancel(context.Background())
	defer stop()
	served := make(chan error, 1)
	go func() {
		served <- serve(ctx, config.Config{HTTPAddr: address, UploadRoot: t.TempDir()}, slog.New(slog.DiscardHandler))
	}()
	for start := time.Now(); ; time.Sleep(10 * time.Millisecond) {
		if resp, err := http.Get("http://" + address + "/v1/health"); err == nil {
			resp.Body.Close()
			break
		} else if time.Since(start) > 5*time.Second {
			t.Fatalf("the server does not answer: %v", err)
		}
	}

	create := func(path, body, id string) string {
		t.Helper()
		resp, err := http.Post("http://"+address+path, "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		var record map[string]any
		if err := json.NewDecoder(resp.Body).Decode(&record); err != nil || resp.StatusCode != http.StatusOK {
			t.Fatalf("POST %s = %d %v, %v", path, resp.StatusCode, record, err)
		}
		return record[id].(string)
	}
	threadID := create("/v2/threads", `{"title":"an open chat"}`, "thread_id")
	runID := create("/v2/threads/"+threadID+"/runs", `{"goal":"say hello"}`, "run_id")
	stream, err := http.Get("http://" + address + "/v2/runs/" + runID + "/events?stream=true")
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Body.Close()
	events := bufio.NewReader(stream.Body)
	if line, err := events.ReadString('\n'); err != nil || line != "event: run_event\n" {
		t.Fatalf("the stream begins with %q, %v", line, err)
	}

	stop()
	start := time.Now()
	if _, err := io.ReadAll(events); err != nil {
		t.Errorf("the stream was cut: %v", err)
	}
	if err := <-served; err != nil {
		t.Errorf("serve: %v", err)
	}
	if took := time.Since(start); took > shutdownTimeout/2 {
		t.Errorf("the stop took %s with an open stream", took)
	}
}
