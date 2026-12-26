package config

import (
	"strings"
	"testing"
	"time"
)

func TestValidateNamesEveryVariableThatCannotBeRead(t *testing.T) {
	readWhereItIsUsed := Setting("ULTRA_CONTROL_TEST_SETTING", 3, AtLeast(1))
	wrong := map[string]string{
		"ULTRA_CONTROL_DATABASE_MAX_CONNS":       "postgres://ultra:secret@db", // the wrong line
		"ULTRA_CONTROL_NATS_STREAM_MAX_BYTES":    "8GB",
		"ULTRA_CONTROL_RUN_RECOVERY_BATCH_LIMIT": "0",
		"ULTRA_CONTROL_IDLE_TIMEOUT_SECONDS":     "-1",
		"ULTRA_CONTROL_RUN_RECOVERY_ENABLED":     "yes please",
		"ULTRA_CONTROL_TEST_SETTING":             "three",
	}
	for name, value := range wrong {
		t.Setenv(name, value)
	}

	err := Load().Validate()

	if err == nil {
		t.Fatal("Validate accepts values that cannot be read")
	}
	for name := range wrong {
		if !strings.Contains(err.Error(), name+" must be ") {
			t.Errorf("the message does not name %s: %v", name, err)
		}
	}
	if strings.Contains(err.Error(), "secret") {
		t.Errorf("the message has a value: %v", err)
	}
	if got := readWhereItIsUsed(); got != 3 {
		t.Errorf("the setting is %d, want its default", got)
	}
}

func TestLoadTakesTheDefaultForAnEmptyValue(t *testing.T) {
	t.Setenv("ULTRA_CONTROL_DATABASE_MAX_CONNS", " ")
	t.Setenv("ULTRA_CONTROL_RUN_RECOVERY_ENABLED", "")
	t.Setenv("ULTRA_CONTROL_IDLE_TIMEOUT_SECONDS", "")

	cfg := Load()

	if err := cfg.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
	if cfg.DatabaseMaxConns != 8 || !cfg.RunRecoveryEnabled || cfg.IdleTimeout != 2*time.Minute {
		t.Fatalf("DatabaseMaxConns = %d, RunRecoveryEnabled = %t, IdleTimeout = %s, want the defaults",
			cfg.DatabaseMaxConns, cfg.RunRecoveryEnabled, cfg.IdleTimeout)
	}
}

func TestLoadTakesZeroWhereItIsTheDefault(t *testing.T) {
	t.Setenv("ULTRA_CONTROL_DATABASE_MIN_CONNS", "0")
	t.Setenv("ULTRA_CONTROL_READ_TIMEOUT_SECONDS", "0")
	if err := Load().Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
}

func TestSwitchReadsTheWordsForOnAndOff(t *testing.T) {
	t.Parallel()
	for want, words := range map[bool]string{
		true:  "true True TRUE t 1 on yes Yes enabled",
		false: "false False FALSE f 0 off no No disabled",
	} {
		for _, word := range strings.Fields(words) {
			if got, err := Switch(word); err != nil || got != want {
				t.Errorf("Switch(%q) = %t, %v, want %t", word, got, err, want)
			}
		}
	}
	for _, word := range []string{"treu", "2", "yes please", "-"} {
		if _, err := Switch(word); err == nil {
			t.Errorf("Switch(%q) is accepted", word)
		}
	}
}

func TestSecondsReadsAWholeNumberFromItsLowest(t *testing.T) {
	t.Parallel()
	for raw, want := range map[string]time.Duration{"1": time.Second, "90": 90 * time.Second} {
		if got, err := Seconds(1)(raw); err != nil || got != want {
			t.Errorf("Seconds(1)(%q) = %s, %v, want %s", raw, got, err, want)
		}
	}
	for _, raw := range []string{"0", "-5", "1.5", "10s"} {
		if _, err := Seconds(1)(raw); err == nil {
			t.Errorf("Seconds(1)(%q) is accepted", raw)
		}
	}
}
