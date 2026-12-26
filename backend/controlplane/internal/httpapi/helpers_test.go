package httpapi

import (
	"bytes"
	"net/http"
	"testing"
)

type uploadFileFixture struct {
	token   string
	name    string
	path    string
	payload []byte
	sha     string
}

type testHelper interface {
	Helper()
	Fatalf(string, ...any)
}

// testFloatOmeTIFFBytes is a stack of samples that Go does not read.
func testFloatOmeTIFFBytes(t *testing.T, width int, height int, depth int) []byte {
	t.Helper()
	content := testOmeTIFFStackBytes(t, width, height, depth, 1, []string{"A"}, make([]uint16, width*height*depth))
	bitsPerSample := func(bits byte) []byte { return []byte{2, 1, 3, 0, 1, 0, 0, 0, bits, 0, 0, 0} }
	content = bytes.ReplaceAll(content, bitsPerSample(16), bitsPerSample(32))
	return bytes.Replace(content, []byte(`Type="uint16"`), []byte(`Type="float" `), 1)
}

func sliceContains(values []string, target string) bool {
	for _, value := range values {
		if value == target {
			return true
		}
	}
	return false
}

// writeTestUploadFile uploads a file as test-user and returns its ID.
func writeTestUploadFile(t *testing.T, router http.Handler, originalName string, data []byte) string {
	t.Helper()
	asTestUser := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		r.Header.Set("X-Ultra-User-Id", "test-user")
		r.Header.Set("X-Ultra-Org-Id", "test-org")
		router.ServeHTTP(w, r)
	})
	return uploadNamedFileForProxyTest(t, asTestUser, originalName, data)
}

func jsonArrayEquals(value any, want []string) bool {
	values, ok := value.([]any)
	if !ok || len(values) != len(want) {
		return false
	}
	for index, item := range values {
		if item != want[index] {
			return false
		}
	}
	return true
}
