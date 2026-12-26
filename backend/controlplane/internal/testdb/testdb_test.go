package testdb

import (
	"runtime"
	"testing"
)

// verdict records how a test would have ended.
type verdict struct {
	testing.TB
	is string
}

func (v *verdict) Helper()               {}
func (v *verdict) Skipf(string, ...any)  { v.is = "skipped"; runtime.Goexit() }
func (v *verdict) Fatalf(string, ...any) { v.is = "failed"; runtime.Goexit() }

func TestAMissingServerSkipsUnlessItIsRequired(t *testing.T) {
	for _, server := range []struct {
		variable string
		address  func(testing.TB) string
	}{{databaseVariable, DatabaseURL}, {natsVariable, NATSURL}} {
		for _, c := range []struct{ value, require, want string }{
			{"", "", "skipped"},
			{" ", "0", "skipped"},
			{"", "1", "failed"},
			{"example://server", "1", "example://server"},
			{"example://server", "", "example://server"},
		} {
			t.Setenv(server.variable, c.value)
			t.Setenv(requireVariable, c.require)
			got := verdict{TB: t}
			done := make(chan struct{})
			go func() {
				defer close(done)
				got.is = server.address(&got)
			}()
			<-done
			if got.is != c.want {
				t.Errorf("%s=%q with %s=%q: %s, want %s", server.variable, c.value, requireVariable, c.require, got.is, c.want)
			}
		}
	}
}
