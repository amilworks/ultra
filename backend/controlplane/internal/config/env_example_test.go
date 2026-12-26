package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Whoever copies .env.example to .env must get a server that starts, with its data in
// Postgres and at the address in the README.
func TestEnvExampleStartsTheServer(t *testing.T) {
	for _, entry := range os.Environ() {
		name, _, _ := strings.Cut(entry, "=")
		if name == "ENVIRONMENT" || strings.HasPrefix(name, "ULTRA_") {
			t.Setenv(name, "")
		}
	}
	for name, value := range activeSettings(t, filepath.Join("..", "..", "..", "..", ".env.example")) {
		t.Setenv(name, value)
	}

	cfg := Load()

	if err := cfg.Validate(); err != nil {
		t.Fatalf("the server refuses .env.example: %v", err)
	}
	if cfg.DatabaseURL == "" || cfg.NATSURL == "" {
		t.Fatalf("DatabaseURL = %q, NATSURL = %q, want the containers of the start script", cfg.DatabaseURL, cfg.NATSURL)
	}
	if cfg.HTTPAddr != "127.0.0.1:8000" {
		t.Fatalf("HTTPAddr = %q, want the address that the README names", cfg.HTTPAddr)
	}
}

// activeSettings returns the NAME=value lines of an example file; lines that begin
// with "#" are switched off.
func activeSettings(t *testing.T, path string) map[string]string {
	t.Helper()
	content, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	settings := map[string]string{}
	for _, line := range strings.Split(string(content), "\n") {
		if name, value, found := strings.Cut(line, "="); found && !strings.HasPrefix(line, "#") {
			settings[name] = value
		}
	}
	return settings
}
