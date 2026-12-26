package httpapi

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestScalarVolumeTellsWhenTheImageServiceIsBusy(t *testing.T) {
	t.Parallel()
	imageService := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/viewerinfo" {
			writeJSON(w, http.StatusOK, derivativeViewerInfoForTest(1, 1, 8, 32, 32, 0))
			return
		}
		w.Header().Set("Retry-After", "3")
		http.Error(w, "the residency budget is used up", http.StatusServiceUnavailable)
	}))
	defer imageService.Close()
	router, _, _, _ := newScene3dTestRouter(t, imageService.URL)
	fileID := uploadNamedFileForProxyTest(t, router, "stack.ome.tif", []byte("stack"))

	answer := getAsOwner(t, router, "/v2/uploads/"+fileID+"/scalar-volume", nil)

	if answer.Code != http.StatusServiceUnavailable || answer.Header().Get("Retry-After") != "3" {
		t.Fatalf("status = %d, Retry-After = %q, body = %s", answer.Code, answer.Header().Get("Retry-After"), answer.Body)
	}
	if strings.Contains(answer.Body.String(), "NIfTI") {
		t.Fatalf("the answer speaks of another format: %s", answer.Body)
	}
}
