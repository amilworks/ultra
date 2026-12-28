package httpapi

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestBisqueCredentialBackedSessionReportsLinkedStatus(t *testing.T) {
	t.Parallel()

	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/xml")
		if r.URL.Path == "/auth_service/session" {
			_, _ = w.Write([]byte(`<response><tag name="user" value="amil"/></response>`))
			return
		}
		_, _ = w.Write([]byte(`<response><image uri="` + bisque.URL + `/data_service/image/linked" name="linked.jpg" resource_uniq="linked"/></response>`))
	}))
	defer bisque.Close()

	credentialStore := NewBisqueCredentialStore()
	router := NewRouter(ServerDeps{
		Version:           "test-version",
		DevAdminEnabled:   true,
		BisqueCredentials: credentialStore,
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	loginReq := httptest.NewRequest(http.MethodPost, "/v2/auth/login", strings.NewReader(`{"username":"amil","password":"secret"}`))
	loginReq.Header.Set("Content-Type", "application/json")
	loginRec := httptest.NewRecorder()
	router.ServeHTTP(loginRec, loginReq)
	if loginRec.Code != http.StatusOK {
		t.Fatalf("login status = %d body=%s", loginRec.Code, loginRec.Body.String())
	}
	var loginSession map[string]any
	if err := json.Unmarshal(loginRec.Body.Bytes(), &loginSession); err != nil {
		t.Fatalf("decode login session: %v", err)
	}
	if loginSession["bisque_linked"] != true {
		t.Fatalf("login bisque_linked = %#v, want true for credential-backed session", loginSession["bisque_linked"])
	}
	if user, ok := loginSession["user"].(map[string]any); !ok || user["id"] != "bisque:amil" {
		t.Fatalf("login session user = %#v, want bisque:amil", loginSession["user"])
	}
	if len(loginRec.Result().Cookies()) == 0 {
		t.Fatalf("login should set a credential-backed dev session cookie")
	}

	sessionReq := httptest.NewRequest(http.MethodGet, "/v2/auth/session", nil)
	sessionReq.AddCookie(loginRec.Result().Cookies()[0])
	sessionRec := httptest.NewRecorder()
	router.ServeHTTP(sessionRec, sessionReq)
	if sessionRec.Code != http.StatusOK {
		t.Fatalf("session status = %d body=%s", sessionRec.Code, sessionRec.Body.String())
	}
	var session map[string]any
	if err := json.Unmarshal(sessionRec.Body.Bytes(), &session); err != nil {
		t.Fatalf("decode session: %v", err)
	}
	if session["bisque_linked"] != true {
		t.Fatalf("session bisque_linked = %#v, want true for credential-backed session", session["bisque_linked"])
	}
	if user, ok := session["user"].(map[string]any); !ok || user["id"] != "bisque:amil" {
		t.Fatalf("session user = %#v, want credential-backed bisque principal", session["user"])
	}
}

func TestLegacyBisqueIdentityCookieIsNotCredentialLinked(t *testing.T) {
	t.Parallel()

	router := NewRouter(ServerDeps{Version: "test-version", DevAdminEnabled: true})

	sessionReq := httptest.NewRequest(http.MethodGet, "/v2/auth/session", nil)
	sessionReq.AddCookie(&http.Cookie{Name: "ultra_dev_auth", Value: "bisque:amil"})
	sessionRec := httptest.NewRecorder()
	router.ServeHTTP(sessionRec, sessionReq)
	if sessionRec.Code != http.StatusOK {
		t.Fatalf("session status = %d body=%s", sessionRec.Code, sessionRec.Body.String())
	}
	var session map[string]any
	if err := json.Unmarshal(sessionRec.Body.Bytes(), &session); err != nil {
		t.Fatalf("decode session: %v", err)
	}
	if session["authenticated"] != true || session["mode"] != "bisque" {
		t.Fatalf("session = %#v, want local BisQue identity session", session)
	}
	if session["bisque_linked"] != false {
		t.Fatalf("session bisque_linked = %#v, want false for legacy identity-only cookie", session["bisque_linked"])
	}
	if user, ok := session["user"].(map[string]any); !ok || user["id"] != "bisque:amil" {
		t.Fatalf("legacy BisQue session user = %#v, want bisque:amil", session["user"])
	}
}

func TestV2ResourcesUseBisqueSessionCookiePrincipal(t *testing.T) {
	t.Parallel()

	uploadRoot := t.TempDir()
	credentialStore := NewBisqueCredentialStore()
	router := NewRouter(ServerDeps{
		Version:           "test-version",
		Store:             store.NewMemoryStore(),
		UploadRoot:        uploadRoot,
		BisqueCredentials: credentialStore,
	})

	loginReq := httptest.NewRequest(http.MethodPost, "/v2/auth/login", strings.NewReader(`{"username":"amil"}`))
	loginReq.Header.Set("Content-Type", "application/json")
	loginRec := httptest.NewRecorder()
	router.ServeHTTP(loginRec, loginReq)
	if loginRec.Code != http.StatusOK {
		t.Fatalf("login status = %d body=%s", loginRec.Code, loginRec.Body.String())
	}
	sessionCookie := loginRec.Result().Cookies()[0]

	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	part, err := writer.CreateFormFile("files", "field-image.png")
	if err != nil {
		t.Fatalf("CreateFormFile: %v", err)
	}
	pngBytes := testPNGBytes(t, 4, 3)
	if _, err := part.Write(pngBytes); err != nil {
		t.Fatalf("write multipart file: %v", err)
	}
	if err := writer.Close(); err != nil {
		t.Fatalf("close multipart writer: %v", err)
	}

	uploadReq := httptest.NewRequest(http.MethodPost, "/v2/uploads", &body)
	uploadReq.Header.Set("Content-Type", writer.FormDataContentType())
	uploadReq.AddCookie(sessionCookie)
	uploadRec := httptest.NewRecorder()
	router.ServeHTTP(uploadRec, uploadReq)
	if uploadRec.Code != http.StatusOK {
		t.Fatalf("upload status = %d body=%s", uploadRec.Code, uploadRec.Body.String())
	}
	var uploadResponse uploadFilesResponse
	if err := json.Unmarshal(uploadRec.Body.Bytes(), &uploadResponse); err != nil {
		t.Fatalf("decode upload response: %v", err)
	}
	if len(uploadResponse.Uploaded) != 1 {
		t.Fatalf("uploaded = %+v, want one file", uploadResponse.Uploaded)
	}
	uploaded := uploadResponse.Uploaded[0]
	if uploaded.Principal.UserID != "bisque:amil" {
		t.Fatalf("uploaded principal user = %q, want bisque:amil", uploaded.Principal.UserID)
	}

	listReq := httptest.NewRequest(http.MethodGet, "/v2/resources?limit=20", nil)
	listReq.AddCookie(sessionCookie)
	listRec := httptest.NewRecorder()
	router.ServeHTTP(listRec, listReq)
	if listRec.Code != http.StatusOK {
		t.Fatalf("list status = %d body=%s", listRec.Code, listRec.Body.String())
	}
	var listResponse resourcesResponse
	if err := json.Unmarshal(listRec.Body.Bytes(), &listResponse); err != nil {
		t.Fatalf("decode list response: %v", err)
	}
	if listResponse.Count != 1 || len(listResponse.Resources) != 1 || listResponse.Resources[0].FileID != uploaded.FileID {
		t.Fatalf("resources = %+v, want only BisQue user's upload", listResponse)
	}

	otherReq := httptest.NewRequest(http.MethodGet, "/v2/resources?limit=20", nil)
	otherReq.AddCookie(&http.Cookie{Name: "ultra_dev_auth", Value: "bisque:other"})
	otherRec := httptest.NewRecorder()
	router.ServeHTTP(otherRec, otherReq)
	if otherRec.Code != http.StatusOK {
		t.Fatalf("other list status = %d body=%s", otherRec.Code, otherRec.Body.String())
	}
	var otherResponse resourcesResponse
	if err := json.Unmarshal(otherRec.Body.Bytes(), &otherResponse); err != nil {
		t.Fatalf("decode other list response: %v", err)
	}
	if otherResponse.Count != 0 || len(otherResponse.Resources) != 0 {
		t.Fatalf("other resources = %+v, want no BisQue user's upload", otherResponse)
	}

	displayReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+uploaded.FileID+"/display", nil)
	displayReq.AddCookie(sessionCookie)
	displayRec := httptest.NewRecorder()
	router.ServeHTTP(displayRec, displayReq)
	if displayRec.Code != http.StatusOK || !bytes.Equal(displayRec.Body.Bytes(), pngBytes) {
		t.Fatalf("display status = %d bytes=%d, want same-user image bytes", displayRec.Code, displayRec.Body.Len())
	}

	otherDisplayReq := httptest.NewRequest(http.MethodGet, "/v2/uploads/"+uploaded.FileID+"/display", nil)
	otherDisplayReq.AddCookie(&http.Cookie{Name: "ultra_dev_auth", Value: "bisque:other"})
	otherDisplayRec := httptest.NewRecorder()
	router.ServeHTTP(otherDisplayRec, otherDisplayReq)
	if otherDisplayRec.Code != http.StatusNotFound {
		t.Fatalf("other display status = %d body=%s, want 404", otherDisplayRec.Code, otherDisplayRec.Body.String())
	}
}

func TestV2BisqueImportIsExplicitlyNotConfigured(t *testing.T) {
	t.Parallel()

	router := NewRouter(ServerDeps{
		Version: "test-version",
		Runs:    runcontrol.NewService(store.NewMemoryStore(), eventbus.NewMemoryBus()),
		Store:   store.NewMemoryStore(),
	})

	req := httptest.NewRequest(http.MethodPost, "/v2/uploads/from-bisque", strings.NewReader(`{"resources":["https://bisque.example.org/data_service/image/1"]}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusNotImplemented {
		t.Fatalf("BisQue import status = %d body=%s, want 501 not configured", rec.Code, rec.Body.String())
	}
	var response map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode BisQue import response: %v", err)
	}
	if response["status"] != "not_configured" || response["service"] != "bisque" {
		t.Fatalf("BisQue import response = %#v, want explicit BisQue not-configured payload", response)
	}
}

// nphMexDeepXML mirrors the live deep view of a finished module run: a <mex>
// with a status value attr, a module type uri, and nested inputs/outputs where
// the Segmentation output points at the resulting image resource.
func nphMexDeepXML(root string) string {
	return `<mex uri="` + root + `/data_service/00-MEX" resource_uniq="00-MEX" name="nph_prediction_V2" ` +
		`type="` + root + `/data_service/00-MODULE" value="FINISHED" created="2026-06-12T01:07:16">` +
		`<tag name="inputs">` +
		`<tag name="resource_url" type="image" value="` + root + `/data_service/00-INPUT"/>` +
		`<tag name="threshold" type="number" value="0.05"/>` +
		`<tag name="mex_url" type="system-input"/>` +
		`</tag>` +
		`<tag name="outputs">` +
		`<tag name="Segmentation" type="image" value="` + root + `/data_service/00-SEG"><template/></tag>` +
		`</tag>` +
		`<tag name="start-time" value="2026-06-12 01:07:16"/>` +
		`</mex>`
}

func TestV2BisqueModuleRunExtractsStatusAndOutputs(t *testing.T) {
	t.Parallel()

	var gotView string
	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotView = r.URL.Query().Get("view")
		w.Header().Set("Content-Type", "application/xml")
		_, _ = w.Write([]byte(nphMexDeepXML(bisque.URL)))
	}))
	defer bisque.Close()

	router := NewRouter(ServerDeps{
		Version: "test-version",
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	req := httptest.NewRequest(http.MethodPost, "/v2/bisque/module-run", strings.NewReader(`{"mex_uri":"`+bisque.URL+`/data_service/00-MEX"}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("module-run status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	if gotView != "deep" {
		t.Fatalf("view = %q, want deep so nested outputs are present", gotView)
	}
	var run BisqueResource
	if err := json.Unmarshal(rec.Body.Bytes(), &run); err != nil {
		t.Fatalf("decode module run: %v", err)
	}
	if run.Status != "FINISHED" {
		t.Fatalf("status = %q, want FINISHED (the mex value attr)", run.Status)
	}
	if run.ModuleName != "nph_prediction_V2" || run.ModuleURI != bisque.URL+"/data_service/00-MODULE" {
		t.Fatalf("module = %q / %q", run.ModuleName, run.ModuleURI)
	}
	if run.ImageServiceURL != "" {
		t.Fatalf("a mex must not get an image_service_url: %q", run.ImageServiceURL)
	}
	// Outputs: the Segmentation result resource is extracted with a viewable link.
	if len(run.Outputs) != 1 {
		t.Fatalf("outputs = %+v, want one (Segmentation)", run.Outputs)
	}
	seg := run.Outputs[0]
	if seg.Name != "Segmentation" || seg.Type != "image" || seg.ResourceURI != bisque.URL+"/data_service/00-SEG" {
		t.Fatalf("segmentation output = %+v", seg)
	}
	if seg.ResourceUniq != "00-SEG" {
		t.Fatalf("segmentation resource_uniq = %q, want 00-SEG", seg.ResourceUniq)
	}
	if seg.ClientViewURL != bisque.URL+"/client_service/view?resource="+bisque.URL+"/data_service/00-SEG" {
		t.Fatalf("segmentation client_view_url = %q", seg.ClientViewURL)
	}
	// Inputs: resource_url resolved as a resource; threshold stays a scalar.
	var inputImage, threshold *BisqueMexParam
	for i := range run.Inputs {
		switch run.Inputs[i].Name {
		case "resource_url":
			inputImage = &run.Inputs[i]
		case "threshold":
			threshold = &run.Inputs[i]
		}
	}
	if inputImage == nil || inputImage.ResourceURI != bisque.URL+"/data_service/00-INPUT" {
		t.Fatalf("input resource_url not resolved: %+v", inputImage)
	}
	if threshold == nil || threshold.ResourceURI != "" || threshold.Value != "0.05" {
		t.Fatalf("threshold should be a scalar param: %+v", threshold)
	}
}

func TestV2BisqueModuleRunRejectsNonMexResource(t *testing.T) {
	t.Parallel()

	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/xml")
		_, _ = w.Write([]byte(`<image uri="` + bisque.URL + `/data_service/00-IMG" name="scan.png" resource_uniq="00-IMG"/>`))
	}))
	defer bisque.Close()

	router := NewRouter(ServerDeps{
		Version: "test-version",
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	req := httptest.NewRequest(http.MethodPost, "/v2/bisque/module-run", strings.NewReader(`{"mex_uniq":"00-IMG"}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("status = %d body=%s, want 400 for non-mex resource", rec.Code, rec.Body.String())
	}
}

type fakeBisqueUploadServer struct {
	mu          sync.Mutex
	uploads     []string
	datasetXML  []string
	uploadCount int
}

func newFakeBisqueUploadServer(t *testing.T) (*httptest.Server, *fakeBisqueUploadServer) {
	t.Helper()
	state := &fakeBisqueUploadServer{}
	var server *httptest.Server
	server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/xml")
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/import/transfer":
			if err := r.ParseMultipartForm(32 << 20); err != nil {
				t.Errorf("parse multipart upload: %v", err)
			}
			file, header, err := r.FormFile("file")
			if err != nil {
				t.Errorf("missing multipart file field: %v", err)
				return
			}
			defer func() {
				_ = file.Close()
			}()
			state.mu.Lock()
			state.uploadCount++
			uniq := fmt.Sprintf("00-PUSH%d", state.uploadCount)
			state.uploads = append(state.uploads, header.Filename)
			state.mu.Unlock()
			_, _ = w.Write([]byte(`<resource type="uploaded"><image uri="` + server.URL + `/data_service/` + uniq + `" name="` + header.Filename + `" resource_uniq="` + uniq + `"/></resource>`))
		case r.Method == http.MethodPost && r.URL.Path == "/data_service/dataset":
			body, err := io.ReadAll(r.Body)
			if err != nil {
				t.Errorf("read dataset body: %v", err)
			}
			state.mu.Lock()
			state.datasetXML = append(state.datasetXML, string(body))
			state.mu.Unlock()
			var dataset bisqueDatasetXML
			if err := xml.Unmarshal(body, &dataset); err != nil {
				t.Errorf("decode dataset XML: %v", err)
			}
			_, _ = w.Write([]byte(`<dataset uri="` + server.URL + `/data_service/00-DATASET" name="` + dataset.Name + `" resource_uniq="00-DATASET"/>`))
		case r.URL.Path == "/auth_service/session":
			_, _ = w.Write([]byte(`<session><tag name="user" value="amil"/></session>`))
		default:
			_, _ = w.Write([]byte(`<resource/>`))
		}
	}))
	t.Cleanup(server.Close)
	return server, state
}

func TestV2BisqueCreateDatasetPostsMemberXML(t *testing.T) {
	t.Parallel()

	bisque, state := newFakeBisqueUploadServer(t)
	router := NewRouter(ServerDeps{
		Version: "test-version",
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			DevUsername:   "ada",
			DevPassword:   "secret",
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	payload := `{"name":"analysis outputs","resource_uris":["` + bisque.URL + `/data_service/00-A","` + bisque.URL + `/data_service/00-B","` + bisque.URL + `/data_service/00-A"]}`
	req := httptest.NewRequest(http.MethodPost, "/v2/bisque/datasets", strings.NewReader(payload))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("create dataset status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	if len(state.datasetXML) != 1 {
		t.Fatalf("dataset posts = %d, want 1", len(state.datasetXML))
	}
	var dataset bisqueDatasetXML
	if err := xml.Unmarshal([]byte(state.datasetXML[0]), &dataset); err != nil {
		t.Fatalf("decode dataset XML: %v", err)
	}
	if dataset.Name != "analysis outputs" {
		t.Fatalf("dataset name = %q", dataset.Name)
	}
	if len(dataset.Members) != 2 {
		t.Fatalf("dataset members = %+v, want duplicate URI removed", dataset.Members)
	}
	if dataset.Members[0].URI != bisque.URL+"/data_service/00-A" || dataset.Members[0].Type != "object" || dataset.Members[0].Index != 0 {
		t.Fatalf("first member = %+v", dataset.Members[0])
	}
	if dataset.Members[1].URI != bisque.URL+"/data_service/00-B" || dataset.Members[1].Index != 1 {
		t.Fatalf("second member = %+v", dataset.Members[1])
	}
	var response BisqueDatasetRecord
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if response.ResourceUniq != "00-DATASET" || response.MemberCount != 2 || response.Name != "analysis outputs" {
		t.Fatalf("dataset response = %+v", response)
	}
	if response.ClientViewURL == "" {
		t.Fatalf("dataset response missing client view URL: %+v", response)
	}
}

func TestV2BisquePushRejectsDatasetMembersOutsideAllowedRoots(t *testing.T) {
	t.Parallel()

	bisque, _ := newFakeBisqueUploadServer(t)
	router := NewRouter(ServerDeps{
		Version: "test-version",
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			DevUsername:   "ada",
			DevPassword:   "secret",
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	payload := `{"name":"bad","resource_uris":["https://evil.example.com/data_service/00-A"]}`
	req := httptest.NewRequest(http.MethodPost, "/v2/bisque/datasets", strings.NewReader(payload))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("dataset status = %d body=%s, want 400 for disallowed member root", rec.Code, rec.Body.String())
	}
}

func TestV2BisquePushFolderCreatesDataset(t *testing.T) {
	t.Parallel()

	bisque, state := newFakeBisqueUploadServer(t)
	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		UploadRoot: uploadRoot,
		Store:      store.NewMemoryStore(),
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			DevUsername:   "ada",
			DevPassword:   "secret",
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    uploadRoot,
			MaxImportSize: 8 << 20,
		}),
	})

	login := httptest.NewRequest(http.MethodPost, "/v2/auth/login", strings.NewReader(`{"username":"amil"}`))
	login.Header.Set("Content-Type", "application/json")
	loginRec := httptest.NewRecorder()
	router.ServeHTTP(loginRec, login)
	if loginRec.Code != http.StatusOK {
		t.Fatalf("login status = %d body=%s", loginRec.Code, loginRec.Body.String())
	}
	sessionCookie := loginRec.Result().Cookies()[0]

	fileIDs := make([]string, 0, 2)
	for _, name := range []string{"scan-a.png", "scan-b.png"} {
		var body bytes.Buffer
		writer := multipart.NewWriter(&body)
		part, err := writer.CreateFormFile("files", name)
		if err != nil {
			t.Fatalf("CreateFormFile: %v", err)
		}
		if _, err := part.Write(testPNGBytes(t, 4, 3)); err != nil {
			t.Fatalf("write multipart file: %v", err)
		}
		if err := writer.Close(); err != nil {
			t.Fatalf("close multipart writer: %v", err)
		}
		uploadReq := httptest.NewRequest(http.MethodPost, "/v2/uploads", &body)
		uploadReq.Header.Set("Content-Type", writer.FormDataContentType())
		uploadReq.AddCookie(sessionCookie)
		uploadRec := httptest.NewRecorder()
		router.ServeHTTP(uploadRec, uploadReq)
		if uploadRec.Code != http.StatusOK {
			t.Fatalf("upload status = %d body=%s", uploadRec.Code, uploadRec.Body.String())
		}
		var uploadResponse uploadFilesResponse
		if err := json.Unmarshal(uploadRec.Body.Bytes(), &uploadResponse); err != nil {
			t.Fatalf("decode upload response: %v", err)
		}
		fileIDs = append(fileIDs, uploadResponse.Uploaded[0].FileID)
	}

	collectionReq := httptest.NewRequest(http.MethodPost, "/v2/resource-collections", strings.NewReader(`{"name":"NIfTI Batch","collection_type":"folder"}`))
	collectionReq.Header.Set("Content-Type", "application/json")
	collectionReq.AddCookie(sessionCookie)
	collectionRec := httptest.NewRecorder()
	router.ServeHTTP(collectionRec, collectionReq)
	if collectionRec.Code != http.StatusOK && collectionRec.Code != http.StatusCreated {
		t.Fatalf("create collection status = %d body=%s", collectionRec.Code, collectionRec.Body.String())
	}
	var collectionResponse resourceCollectionResponse
	if err := json.Unmarshal(collectionRec.Body.Bytes(), &collectionResponse); err != nil {
		t.Fatalf("decode collection response: %v", err)
	}
	collectionID := collectionResponse.Collection.CollectionID

	addPayload := `{"resource_ids":["` + strings.Join(fileIDs, `","`) + `"]}`
	addReq := httptest.NewRequest(http.MethodPost, "/v2/resource-collections/"+collectionID+"/resources", strings.NewReader(addPayload))
	addReq.Header.Set("Content-Type", "application/json")
	addReq.AddCookie(sessionCookie)
	addRec := httptest.NewRecorder()
	router.ServeHTTP(addRec, addReq)
	if addRec.Code != http.StatusOK {
		t.Fatalf("add members status = %d body=%s", addRec.Code, addRec.Body.String())
	}

	pushReq := httptest.NewRequest(http.MethodPost, "/v2/bisque/push", strings.NewReader(`{"collection_ids":["`+collectionID+`"]}`))
	pushReq.Header.Set("Content-Type", "application/json")
	pushReq.AddCookie(sessionCookie)
	pushRec := httptest.NewRecorder()
	router.ServeHTTP(pushRec, pushReq)
	if pushRec.Code != http.StatusOK {
		t.Fatalf("push status = %d body=%s, want 200", pushRec.Code, pushRec.Body.String())
	}
	var pushResponse bisquePushResponse
	if err := json.Unmarshal(pushRec.Body.Bytes(), &pushResponse); err != nil {
		t.Fatalf("decode push response: %v", err)
	}
	if pushResponse.Count != 2 || len(pushResponse.Uploads) != 2 {
		t.Fatalf("push uploads = %+v, want both folder members uploaded", pushResponse)
	}
	if len(pushResponse.Datasets) != 1 {
		t.Fatalf("push datasets = %+v, want one dataset", pushResponse.Datasets)
	}
	dataset := pushResponse.Datasets[0]
	if dataset.Name != "NIfTI Batch" || dataset.MemberCount != 2 || dataset.CollectionID != collectionID || dataset.ResourceUniq != "00-DATASET" {
		t.Fatalf("dataset = %+v", dataset)
	}
	if len(state.uploads) != 2 {
		t.Fatalf("BisQue uploads = %v, want two transfers", state.uploads)
	}
	if len(state.datasetXML) != 1 {
		t.Fatalf("dataset posts = %d, want 1", len(state.datasetXML))
	}
	var datasetDoc bisqueDatasetXML
	if err := xml.Unmarshal([]byte(state.datasetXML[0]), &datasetDoc); err != nil {
		t.Fatalf("decode dataset XML: %v", err)
	}
	if datasetDoc.Name != "NIfTI Batch" || len(datasetDoc.Members) != 2 {
		t.Fatalf("dataset XML = %+v", datasetDoc)
	}
	for i, member := range datasetDoc.Members {
		want := fmt.Sprintf("%s/data_service/00-PUSH%d", bisque.URL, i+1)
		if member.URI != want || member.Type != "object" {
			t.Fatalf("dataset member %d = %+v, want %s", i, member, want)
		}
	}
}

func TestV2BisquePushUploadsLooseFilesWithOptionalDataset(t *testing.T) {
	t.Parallel()

	bisque, state := newFakeBisqueUploadServer(t)
	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		UploadRoot: uploadRoot,
		Store:      store.NewMemoryStore(),
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			DevUsername:   "ada",
			DevPassword:   "secret",
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    uploadRoot,
			MaxImportSize: 8 << 20,
		}),
	})

	login := httptest.NewRequest(http.MethodPost, "/v2/auth/login", strings.NewReader(`{"username":"amil"}`))
	login.Header.Set("Content-Type", "application/json")
	loginRec := httptest.NewRecorder()
	router.ServeHTTP(loginRec, login)
	sessionCookie := loginRec.Result().Cookies()[0]

	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	part, err := writer.CreateFormFile("files", "result.png")
	if err != nil {
		t.Fatalf("CreateFormFile: %v", err)
	}
	if _, err := part.Write(testPNGBytes(t, 4, 3)); err != nil {
		t.Fatalf("write multipart file: %v", err)
	}
	if err := writer.Close(); err != nil {
		t.Fatalf("close multipart writer: %v", err)
	}
	uploadReq := httptest.NewRequest(http.MethodPost, "/v2/uploads", &body)
	uploadReq.Header.Set("Content-Type", writer.FormDataContentType())
	uploadReq.AddCookie(sessionCookie)
	uploadRec := httptest.NewRecorder()
	router.ServeHTTP(uploadRec, uploadReq)
	if uploadRec.Code != http.StatusOK {
		t.Fatalf("upload status = %d body=%s", uploadRec.Code, uploadRec.Body.String())
	}
	var uploadResponse uploadFilesResponse
	if err := json.Unmarshal(uploadRec.Body.Bytes(), &uploadResponse); err != nil {
		t.Fatalf("decode upload response: %v", err)
	}
	fileID := uploadResponse.Uploaded[0].FileID

	pushReq := httptest.NewRequest(http.MethodPost, "/v2/bisque/push", strings.NewReader(`{"file_ids":["`+fileID+`"],"dataset_name":"Loose Results"}`))
	pushReq.Header.Set("Content-Type", "application/json")
	pushReq.AddCookie(sessionCookie)
	pushRec := httptest.NewRecorder()
	router.ServeHTTP(pushRec, pushReq)
	if pushRec.Code != http.StatusOK {
		t.Fatalf("push status = %d body=%s, want 200", pushRec.Code, pushRec.Body.String())
	}
	var pushResponse bisquePushResponse
	if err := json.Unmarshal(pushRec.Body.Bytes(), &pushResponse); err != nil {
		t.Fatalf("decode push response: %v", err)
	}
	if pushResponse.Count != 1 || len(pushResponse.Uploads) != 1 || pushResponse.Uploads[0].FileID != fileID {
		t.Fatalf("push response uploads = %+v", pushResponse)
	}
	if len(pushResponse.Datasets) != 1 || pushResponse.Datasets[0].Name != "Loose Results" || pushResponse.Datasets[0].MemberCount != 1 {
		t.Fatalf("push response datasets = %+v", pushResponse.Datasets)
	}
	if len(state.uploads) != 1 || len(state.datasetXML) != 1 {
		t.Fatalf("BisQue calls = uploads %v datasets %d", state.uploads, len(state.datasetXML))
	}
}

func TestV2BisquePushRequiresLinkedAccount(t *testing.T) {
	t.Parallel()

	bisque, _ := newFakeBisqueUploadServer(t)
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		UploadRoot: t.TempDir(),
		Store:      store.NewMemoryStore(),
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	pushReq := httptest.NewRequest(http.MethodPost, "/v2/bisque/push", strings.NewReader(`{"file_ids":["file_missing"]}`))
	pushReq.Header.Set("Content-Type", "application/json")
	pushRec := httptest.NewRecorder()
	router.ServeHTTP(pushRec, pushReq)
	if pushRec.Code != http.StatusBadRequest {
		t.Fatalf("push status = %d body=%s, want 400 when no BisQue account is linked", pushRec.Code, pushRec.Body.String())
	}
	if !strings.Contains(pushRec.Body.String(), "link your BisQue account") {
		t.Fatalf("push error body = %s, want linking guidance", pushRec.Body.String())
	}
}

func TestWorkerBisqueSessionRejectedWhenRunOwnerDiffers(t *testing.T) {
	t.Parallel()

	var mu sync.Mutex
	gotAuths := []string{}
	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		gotAuths = append(gotAuths, r.Header.Get("Authorization"))
		mu.Unlock()
		w.Header().Set("Content-Type", "application/xml")
		_, _ = w.Write([]byte(`<resource><image uri="` + bisque.URL + `/data_service/00-abc" name="scan.png" resource_uniq="00-abc"/></resource>`))
	}))
	defer bisque.Close()

	memory := store.NewMemoryStore()
	cipher, err := NewBisqueCredentialCipher(bytes.Repeat([]byte{9}, 32), "test-key")
	if err != nil {
		t.Fatalf("NewBisqueCredentialCipher: %v", err)
	}
	credentialStore := NewPersistentBisqueCredentialStore(memory, cipher, bisque.URL)
	victimSession, err := credentialStore.PutLinked(context.Background(), BisqueCredentialLinkInput{
		Credentials: BisqueCredentials{Username: "victim", Password: "victim-secret"},
		UserID:      "workos:user_victim",
		OrgID:       "workos-org",
		RootURL:     bisque.URL,
	})
	if err != nil {
		t.Fatalf("PutLinked: %v", err)
	}
	thread, err := memory.CreateThread(context.Background(), domain.CreateThreadInput{Title: "attacker"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	attackerRun, err := memory.CreateRun(context.Background(), domain.CreateRunInput{
		ThreadID: thread.ThreadID,
		UserID:   "workos:user_attacker",
		Goal:     "cross-user session use",
		Metadata: testRunAuthorityMetadata("workos:user_attacker", "workos-org", bisque.URL, ""),
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	victimThread, err := memory.CreateThread(context.Background(), domain.CreateThreadInput{Title: "victim"})
	if err != nil {
		t.Fatalf("CreateThread victim: %v", err)
	}
	victimRun, err := memory.CreateRun(context.Background(), domain.CreateRunInput{
		ThreadID: victimThread.ThreadID,
		UserID:   "workos:user_victim",
		Goal:     "legitimate run",
		Metadata: testRunAuthorityMetadata("workos:user_victim", "workos-org", bisque.URL, victimSession),
	})
	if err != nil {
		t.Fatalf("CreateRun victim: %v", err)
	}
	attackerLease := startTestWorkerRunLease(t, memory, attackerRun.RunID, "worker-attacker")
	victimLease := startTestWorkerRunLease(t, memory, victimRun.RunID, "worker-victim")

	router := NewRouter(ServerDeps{
		Version:           "test-version",
		Store:             memory,
		WorkerToken:       "worker-secret",
		WorkOS:            testWorkOSAuth(t, WorkOSAuthConfig{}),
		BisqueCredentials: credentialStore,
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	search := func(runID string, workerID string, leaseToken string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, "/v2/bisque/search", strings.NewReader(`{"resource_type":"image","limit":1}`))
		req.Header.Set("Content-Type", "application/json")
		setTestWorkerRunHeaders(req, runID, workerID, leaseToken, victimSession)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}

	victimAuth := "Basic " + base64.StdEncoding.EncodeToString([]byte("victim:victim-secret"))
	if rec := search(attackerRun.RunID, "worker-attacker", attackerLease.LeaseToken); rec.Code != http.StatusUnauthorized {
		t.Fatalf("attacker search status = %d body=%s, want 401", rec.Code, rec.Body.String())
	}
	if rec := search(victimRun.RunID, "worker-victim", victimLease.LeaseToken); rec.Code != http.StatusOK {
		t.Fatalf("victim search status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	mu.Lock()
	ownerAuth := gotAuths[len(gotAuths)-1]
	mu.Unlock()
	if ownerAuth != victimAuth {
		t.Fatalf("run owner did not get their own linked credentials, Authorization = %q", ownerAuth)
	}
}

func TestBisqueLinkedDetectionIsDurableWithoutSessionCookie(t *testing.T) {
	t.Parallel()

	persistent := store.NewMemoryStore()
	cipher, err := NewBisqueCredentialCipher(bytes.Repeat([]byte{5}, 32), "test-key")
	if err != nil {
		t.Fatalf("NewBisqueCredentialCipher: %v", err)
	}
	credentialStore := NewPersistentBisqueCredentialStore(persistent, cipher, "https://bisque.example.test")
	sessionID, err := credentialStore.PutLinked(context.Background(), BisqueCredentialLinkInput{
		Credentials: BisqueCredentials{Username: "amil", Password: "bean123"},
		UserID:      "workos:user_amil",
		OrgID:       "workos-org",
		RootURL:     "https://bisque.example.test",
	})
	if err != nil {
		t.Fatalf("PutLinked: %v", err)
	}
	deps := ServerDeps{BisqueCredentials: credentialStore}

	// A run-creation request from the linked user that carries NO bisque session
	// cookie (cookie expired / different browser). Linked status must still be
	// detected by account identity, and the run job must still carry the session.
	req := httptest.NewRequest(http.MethodPost, "/v2/threads/t/runs", nil)
	linked := requestPrincipal{UserID: "workos:user_amil", OrgID: "workos-org"}

	if !deps.hasLinkedBisqueSession(req, linked) {
		t.Fatalf("linked user must be detected as linked without a session cookie")
	}
	if got := deps.resolveBisqueSessionForRequest(req, linked); got != sessionID {
		t.Fatalf("session for the run = %q, want durable session %q", got, sessionID)
	}

	// A different user with no linked account gets neither linked status nor a session.
	other := requestPrincipal{UserID: "workos:user_other", OrgID: "workos-org"}
	if deps.hasLinkedBisqueSession(req, other) {
		t.Fatalf("unlinked user must not be detected as linked")
	}
	if got := deps.resolveBisqueSessionForRequest(req, other); got != "" {
		t.Fatalf("session for an unlinked user = %q, want none", got)
	}
}

func TestGetActiveBisqueCredentialForUserMemoryStore(t *testing.T) {
	t.Parallel()

	memory := store.NewMemoryStore()
	if _, err := memory.UpsertBisqueCredential(context.Background(), domain.UpsertBisqueCredentialInput{
		UserID:   "workos:user_amil",
		OrgID:    "workos-org",
		RootURL:  "https://bisque.example.test",
		Username: "amil",
		Status:   "active",
	}); err != nil {
		t.Fatalf("UpsertBisqueCredential: %v", err)
	}
	record, found, err := memory.GetActiveBisqueCredentialForUser(context.Background(), "workos:user_amil", "workos-org")
	if err != nil || !found {
		t.Fatalf("GetActiveBisqueCredentialForUser found=%v err=%v, want found", found, err)
	}
	if record.Username != "amil" || strings.TrimSpace(record.SessionID) == "" {
		t.Fatalf("record = %+v, want amil with a session id", record)
	}
	if _, found, _ := memory.GetActiveBisqueCredentialForUser(context.Background(), "workos:user_other", "workos-org"); found {
		t.Fatalf("another user must not resolve a credential")
	}
}

func TestPersistentBisqueCredentialsSurviveCredentialStoreRestart(t *testing.T) {
	t.Parallel()

	var gotAuth string
	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		w.Header().Set("Content-Type", "application/xml")
		if r.URL.Path == "/auth_service/session" {
			_, _ = w.Write([]byte(`<response><tag name="user" value="linked-user"/></response>`))
			return
		}
		_, _ = w.Write([]byte(`<response><image uri="` + bisque.URL + `/data_service/image/persistent" name="persistent.jpg" resource_uniq="persistent"/></response>`))
	}))
	defer bisque.Close()

	persistent := store.NewMemoryStore()
	cipher, err := NewBisqueCredentialCipher(bytes.Repeat([]byte{7}, 32), "test-key")
	if err != nil {
		t.Fatalf("NewBisqueCredentialCipher: %v", err)
	}
	firstCredentialStore := NewPersistentBisqueCredentialStore(persistent, cipher, bisque.URL)
	router := NewRouter(ServerDeps{
		Version:           "test-version",
		BisqueCredentials: firstCredentialStore,
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			DevUsername:   "fallback-user",
			DevPassword:   "fallback-secret",
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	login := httptest.NewRequest(http.MethodPost, "/v2/auth/login", strings.NewReader(`{"username":"linked-user","password":"linked-secret"}`))
	login.Header.Set("Content-Type", "application/json")
	loginRec := httptest.NewRecorder()
	router.ServeHTTP(loginRec, login)
	if loginRec.Code != http.StatusOK {
		t.Fatalf("login status = %d body=%s", loginRec.Code, loginRec.Body.String())
	}
	linkedCookie := loginRec.Result().Cookies()[0]

	restartedCredentialStore := NewPersistentBisqueCredentialStore(persistent, cipher, bisque.URL)
	restartedRouter := NewRouter(ServerDeps{
		Version:           "test-version",
		BisqueCredentials: restartedCredentialStore,
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			DevUsername:   "fallback-user",
			DevPassword:   "fallback-secret",
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})
	gotAuth = ""
	req := httptest.NewRequest(http.MethodPost, "/v2/bisque/search", strings.NewReader(`{"resource_type":"image","limit":1}`))
	req.Header.Set("Content-Type", "application/json")
	req.AddCookie(linkedCookie)
	rec := httptest.NewRecorder()
	restartedRouter.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("search status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	wantAuth := "Basic " + base64.StdEncoding.EncodeToString([]byte("linked-user:linked-secret"))
	if gotAuth != wantAuth {
		t.Fatalf("Authorization = %q, want persistent linked credentials after credential-store restart", gotAuth)
	}
}

func TestPersistentBisqueCredentialsStoreEncryptedPasswordOnly(t *testing.T) {
	t.Parallel()

	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/xml")
		if r.URL.Path == "/auth_service/session" {
			_, _ = w.Write([]byte(`<response><tag name="user" value="linked-user"/></response>`))
			return
		}
		_, _ = w.Write([]byte(`<response><image uri="` + bisque.URL + `/data_service/image/linked" name="linked.jpg" resource_uniq="linked"/></response>`))
	}))
	defer bisque.Close()

	persistent := store.NewMemoryStore()
	cipher, err := NewBisqueCredentialCipher(bytes.Repeat([]byte{9}, 32), "test-key")
	if err != nil {
		t.Fatalf("NewBisqueCredentialCipher: %v", err)
	}
	credentialStore := NewPersistentBisqueCredentialStore(persistent, cipher, bisque.URL)
	router := NewRouter(ServerDeps{
		Version:           "test-version",
		BisqueCredentials: credentialStore,
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	login := httptest.NewRequest(http.MethodPost, "/v2/auth/login", strings.NewReader(`{"username":"linked-user","password":"linked-secret"}`))
	login.Header.Set("Content-Type", "application/json")
	loginRec := httptest.NewRecorder()
	router.ServeHTTP(loginRec, login)
	if loginRec.Code != http.StatusOK {
		t.Fatalf("login status = %d body=%s", loginRec.Code, loginRec.Body.String())
	}
	sessionID := linkedBisqueSessionIDFromCookie(t, loginRec.Result().Cookies())

	record, found, err := persistent.GetBisqueCredentialBySessionID(context.Background(), sessionID)
	if err != nil {
		t.Fatalf("GetBisqueCredentialBySessionID: %v", err)
	}
	if !found {
		t.Fatalf("missing persisted BisQue credential record")
	}
	if record.PasswordCiphertext == "" || record.PasswordNonce == "" {
		t.Fatalf("persisted record must include ciphertext and nonce: %#v", record)
	}
	if strings.Contains(record.PasswordCiphertext, "linked-secret") || strings.Contains(fmt.Sprint(record.Metadata), "linked-secret") {
		t.Fatalf("persisted BisQue credential leaked plaintext secret: %#v", record)
	}

	recovered, ok, err := credentialStore.GetWithContext(context.Background(), sessionID)
	if err != nil {
		t.Fatalf("GetWithContext: %v", err)
	}
	if !ok || recovered.Username != "linked-user" || recovered.Password != "linked-secret" {
		t.Fatalf("recovered credentials = %#v/%v, want decrypted linked credentials", recovered, ok)
	}
}

func TestBisqueUnlinkDeletesPersistentCredentials(t *testing.T) {
	t.Parallel()

	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/xml")
		if r.URL.Path == "/auth_service/session" {
			_, _ = w.Write([]byte(`<response><tag name="user" value="linked-user"/></response>`))
			return
		}
		_, _ = w.Write([]byte(`<response><image uri="` + bisque.URL + `/data_service/image/linked" name="linked.jpg" resource_uniq="linked"/></response>`))
	}))
	defer bisque.Close()

	persistent := store.NewMemoryStore()
	cipher, err := NewBisqueCredentialCipher(bytes.Repeat([]byte{8}, 32), "test-key")
	if err != nil {
		t.Fatalf("NewBisqueCredentialCipher: %v", err)
	}
	credentialStore := NewPersistentBisqueCredentialStore(persistent, cipher, bisque.URL)
	router := NewRouter(ServerDeps{
		Version:           "test-version",
		BisqueCredentials: credentialStore,
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	login := httptest.NewRequest(http.MethodPost, "/v2/auth/login", strings.NewReader(`{"username":"linked-user","password":"linked-secret"}`))
	login.Header.Set("Content-Type", "application/json")
	loginRec := httptest.NewRecorder()
	router.ServeHTTP(loginRec, login)
	if loginRec.Code != http.StatusOK {
		t.Fatalf("login status = %d body=%s", loginRec.Code, loginRec.Body.String())
	}
	linkedCookie := loginRec.Result().Cookies()[0]

	unlink := httptest.NewRequest(http.MethodPost, "/v2/bisque/unlink", nil)
	unlink.AddCookie(linkedCookie)
	unlinkRec := httptest.NewRecorder()
	router.ServeHTTP(unlinkRec, unlink)
	if unlinkRec.Code != http.StatusOK {
		t.Fatalf("unlink status = %d body=%s, want 200", unlinkRec.Code, unlinkRec.Body.String())
	}

	restartedCredentialStore := NewPersistentBisqueCredentialStore(persistent, cipher, bisque.URL)
	sessionReq := httptest.NewRequest(http.MethodGet, "/v2/auth/session", nil)
	sessionReq.AddCookie(linkedCookie)
	sessionRec := httptest.NewRecorder()
	NewRouter(ServerDeps{
		Version:           "test-version",
		BisqueCredentials: restartedCredentialStore,
	}).ServeHTTP(sessionRec, sessionReq)
	if sessionRec.Code != http.StatusOK {
		t.Fatalf("session status = %d body=%s", sessionRec.Code, sessionRec.Body.String())
	}
	var session map[string]any
	if err := json.Unmarshal(sessionRec.Body.Bytes(), &session); err != nil {
		t.Fatalf("decode session: %v", err)
	}
	if session["authenticated"] != false || session["bisque_linked"] != false {
		t.Fatalf("session after unlink = %#v, want unauthenticated and not linked", session)
	}
}

func TestCreateRunPassesBisqueSessionOnlyInTransientJobMetadata(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	cipher, err := NewBisqueCredentialCipher(bytes.Repeat([]byte{7}, 32), "create-run-key")
	if err != nil {
		t.Fatalf("NewBisqueCredentialCipher: %v", err)
	}
	const bisqueRoot = "https://bisque.example.org"
	credentialStore := NewPersistentBisqueCredentialStore(mem, cipher, bisqueRoot)
	router := NewRouter(ServerDeps{
		Version:           "test-version",
		Runs:              runcontrol.NewService(mem, bus),
		Store:             mem,
		BisqueCredentials: credentialStore,
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL: bisqueRoot, AllowedRoots: []string{bisqueRoot},
		}),
	})

	sessionID, err := credentialStore.PutLinked(context.Background(), BisqueCredentialLinkInput{
		Credentials: BisqueCredentials{Username: "linked-user", Password: "linked-secret"},
		UserID:      "bisque:linked-user",
		OrgID:       "local-org",
		RootURL:     bisqueRoot,
		Metadata:    domain.JSONMap{"source": "test"},
	})
	if err != nil {
		t.Fatalf("PutLinked: %v", err)
	}
	sessionCookie := &http.Cookie{Name: "ultra_dev_auth", Value: "bisque_session:" + sessionID}

	threadReq := httptest.NewRequest(http.MethodPost, "/v2/threads", strings.NewReader(`{"title":"BisQue linked run"}`))
	threadReq.Header.Set("Content-Type", "application/json")
	threadReq.AddCookie(sessionCookie)
	threadRec := httptest.NewRecorder()
	router.ServeHTTP(threadRec, threadReq)
	if threadRec.Code != http.StatusOK {
		t.Fatalf("thread status = %d body=%s", threadRec.Code, threadRec.Body.String())
	}
	var thread domain.ThreadRecord
	if err := json.Unmarshal(threadRec.Body.Bytes(), &thread); err != nil {
		t.Fatalf("decode thread: %v", err)
	}

	runReq := httptest.NewRequest(http.MethodPost, "/v2/threads/"+thread.ThreadID+"/runs", strings.NewReader(`{"goal":"Use bqapi to inspect selected images","selected_tool_names":["bisque"]}`))
	runReq.Header.Set("Content-Type", "application/json")
	runReq.AddCookie(sessionCookie)
	runRec := httptest.NewRecorder()
	router.ServeHTTP(runRec, runReq)
	if runRec.Code != http.StatusOK {
		t.Fatalf("run status = %d body=%s", runRec.Code, runRec.Body.String())
	}
	var run domain.RunRecord
	if err := json.Unmarshal(runRec.Body.Bytes(), &run); err != nil {
		t.Fatalf("decode run: %v", err)
	}
	if _, exposed := run.Metadata["bisque_session_id"]; exposed {
		t.Fatalf("run metadata exposed BisQue session reference: %#v", run.Metadata)
	}
	if _, bound := run.Metadata[domain.BisqueAccountBindingMetadataKey]; !bound {
		t.Fatalf("run metadata is missing non-secret BisQue account binding: %#v", run.Metadata)
	}
	storedRun, err := mem.GetRun(context.Background(), run.RunID)
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	if _, exposed := storedRun.Metadata["bisque_session_id"]; exposed {
		t.Fatalf("stored run metadata exposed BisQue session reference: %#v", storedRun.Metadata)
	}

	select {
	case job := <-bus.Jobs():
		if job.Metadata["bisque_session_id"] != sessionID {
			t.Fatalf("job bisque_session_id = %#v, want transient session id", job.Metadata["bisque_session_id"])
		}
		if strings.Contains(fmt.Sprint(job.Metadata), "linked-secret") {
			t.Fatalf("job metadata leaked BisQue password: %#v", job.Metadata)
		}
	case <-time.After(time.Second):
		t.Fatalf("timed out waiting for run job")
	}
}

func TestV2BisqueImportDownloadsResourceIntoUploadStore(t *testing.T) {
	t.Parallel()

	pngBytes := testPNGBytes(t, 3, 2)
	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/data_service/image/abc":
			w.Header().Set("Content-Type", "application/xml")
			_, _ = w.Write([]byte(`<image uri="` + bisque.URL + `/data_service/image/abc" name="prairie.png" resource_uniq="abc" />`))
		case "/blob_service/abc":
			w.Header().Set("Content-Type", "image/png")
			_, _ = w.Write(pngBytes)
		default:
			t.Fatalf("unexpected BisQue path %s", r.URL.Path)
		}
	}))
	defer bisque.Close()

	uploadRoot := t.TempDir()
	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		UploadRoot: uploadRoot,
		Store:      mem,
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			DevUsername:   "ada",
			DevPassword:   "secret",
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    uploadRoot,
			MaxImportSize: 8 << 20,
		}),
	})

	req := httptest.NewRequest(http.MethodPost, "/v2/uploads/from-bisque", strings.NewReader(`{"resources":["`+bisque.URL+`/data_service/image/abc"]}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("import status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	var body struct {
		FileCount int `json:"file_count"`
		Uploaded  []struct {
			FileID       string `json:"file_id"`
			OriginalName string `json:"original_name"`
			SourceURI    string `json:"source_uri"`
		} `json:"uploaded"`
		Imports []struct {
			Status      string `json:"status"`
			ResourceURI string `json:"resource_uri"`
			Uploaded    struct {
				FileID string `json:"file_id"`
			} `json:"uploaded"`
			ClientViewURL   string `json:"client_view_url"`
			ImageServiceURL string `json:"image_service_url"`
		} `json:"imports"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode import response: %v", err)
	}
	if body.FileCount != 1 || len(body.Uploaded) != 1 || len(body.Imports) != 1 {
		t.Fatalf("import body = %+v, want one imported upload", body)
	}
	if body.Uploaded[0].OriginalName != "prairie.png" {
		t.Fatalf("original name = %q, want prairie.png", body.Uploaded[0].OriginalName)
	}
	if body.Uploaded[0].SourceURI != bisque.URL+"/data_service/image/abc" {
		t.Fatalf("source_uri = %q", body.Uploaded[0].SourceURI)
	}
	if body.Imports[0].Status != "imported" || body.Imports[0].Uploaded.FileID == "" {
		t.Fatalf("import row = %+v", body.Imports[0])
	}
	if body.Imports[0].ClientViewURL == "" || body.Imports[0].ImageServiceURL == "" {
		t.Fatalf("import links missing: %+v", body.Imports[0])
	}
	files := filesInFolder(t, uploadRoot)
	if len(files) != 1 || !strings.HasPrefix(files[0], body.Uploaded[0].FileID+"__") {
		t.Fatalf("stored files = %v, want the imported one", files)
	}
	data, err := os.ReadFile(filepath.Join(uploadRoot, files[0]))
	if err != nil {
		t.Fatalf("read imported upload: %v", err)
	}
	if !bytes.Equal(data, pngBytes) {
		t.Fatalf("imported bytes changed: got %d want %d", len(data), len(pngBytes))
	}

	events := recordedResourceEvents(t, mem, body.Uploaded[0].FileID)
	foundImportEvent := false
	for _, event := range events {
		if event.EventType != "resource.imported" {
			continue
		}
		if event.Metadata["source_type"] == "bisque_import" &&
			event.Metadata["source_uri"] == bisque.URL+"/data_service/image/abc" &&
			event.Metadata["bisque_resource_uri"] == body.Imports[0].ResourceURI &&
			event.Metadata["bisque_resource_uniq"] == "abc" &&
			event.Metadata["import_status"] == "imported" {
			foundImportEvent = true
			break
		}
	}
	if !foundImportEvent {
		t.Fatalf("resource events = %+v, want resource.imported audit metadata with BisQue source provenance", events)
	}
}

func TestV2BisqueUploadPostsLocalUploadToBisque(t *testing.T) {
	t.Parallel()

	var postedBytes []byte
	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/import/transfer" {
			t.Fatalf("upload path = %q, want /import/transfer", r.URL.Path)
		}
		if got := r.Header.Get("Authorization"); got == "" {
			t.Fatalf("upload request missing Authorization")
		}
		reader, err := r.MultipartReader()
		if err != nil {
			t.Fatalf("multipart reader: %v", err)
		}
		for {
			part, err := reader.NextPart()
			if errors.Is(err, io.EOF) {
				break
			}
			if err != nil {
				t.Fatalf("multipart next: %v", err)
			}
			if part.FormName() == "file" {
				postedBytes, _ = io.ReadAll(part)
			}
		}
		w.Header().Set("Content-Type", "application/xml")
		_, _ = w.Write([]byte(`<response><image uri="` + bisque.URL + `/data_service/image/uploaded" name="analysis.png" resource_uniq="uploaded"/></response>`))
	}))
	defer bisque.Close()

	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Store:      store.NewMemoryStore(),
		UploadRoot: uploadRoot,
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			DevUsername:   "ada",
			DevPassword:   "secret",
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    uploadRoot,
			MaxImportSize: 8 << 20,
		}),
	})
	fileID := writeTestUploadFile(t, router, "analysis.png", []byte("plot-bytes"))

	req := httptest.NewRequest(http.MethodPost, "/v2/bisque/upload", strings.NewReader(`{"file_ids":["`+fileID+`"]}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Ultra-User-Id", "test-user")
	req.Header.Set("X-Ultra-Org-Id", "test-org")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("upload status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	if string(postedBytes) != "plot-bytes" {
		t.Fatalf("posted bytes = %q, want plot-bytes", string(postedBytes))
	}
	var body map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode upload response: %v", err)
	}
	if body["count"].(float64) != 1 {
		t.Fatalf("upload count = %#v, want 1", body["count"])
	}
	results := body["uploads"].([]any)
	first := results[0].(map[string]any)
	if first["resource_uri"] != bisque.URL+"/data_service/image/uploaded" {
		t.Fatalf("uploaded resource uri = %#v", first)
	}
}

func TestV2BisqueUploadParsesBQAPIUploadedWrapper(t *testing.T) {
	t.Parallel()

	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/import/transfer" {
			t.Fatalf("upload path = %q, want /import/transfer", r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/xml")
		_, _ = w.Write([]byte(`<resource type="uploaded"><image uri="` + bisque.URL + `/data_service/image/wrapped" name="wrapped.png" resource_uniq="wrapped"/></resource>`))
	}))
	defer bisque.Close()

	uploadRoot := t.TempDir()
	router := NewRouter(ServerDeps{
		Version:    "test-version",
		Store:      store.NewMemoryStore(),
		UploadRoot: uploadRoot,
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			DevUsername:   "ada",
			DevPassword:   "secret",
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    uploadRoot,
			MaxImportSize: 8 << 20,
		}),
	})
	fileID := writeTestUploadFile(t, router, "wrapped.png", []byte("plot-bytes"))

	req := httptest.NewRequest(http.MethodPost, "/v2/bisque/upload", strings.NewReader(`{"file_ids":["`+fileID+`"]}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Ultra-User-Id", "test-user")
	req.Header.Set("X-Ultra-Org-Id", "test-org")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("upload status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	var body struct {
		Uploads []BisqueUploadRecord `json:"uploads"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode upload response: %v", err)
	}
	if len(body.Uploads) != 1 {
		t.Fatalf("upload count = %d, want 1", len(body.Uploads))
	}
	if body.Uploads[0].ResourceURI != bisque.URL+"/data_service/image/wrapped" || body.Uploads[0].ResourceUniq != "wrapped" {
		t.Fatalf("wrapped upload parsed as %+v", body.Uploads[0])
	}
}

func TestV2BisqueUploadPostsArtifactToBisque(t *testing.T) {
	t.Parallel()

	var postedBytes []byte
	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/import/transfer" {
			t.Fatalf("upload path = %q, want /import/transfer", r.URL.Path)
		}
		reader, err := r.MultipartReader()
		if err != nil {
			t.Fatalf("multipart reader: %v", err)
		}
		for {
			part, err := reader.NextPart()
			if errors.Is(err, io.EOF) {
				break
			}
			if err != nil {
				t.Fatalf("multipart next: %v", err)
			}
			if part.FormName() == "file" {
				postedBytes, _ = io.ReadAll(part)
			}
		}
		w.Header().Set("Content-Type", "application/xml")
		_, _ = w.Write([]byte(`<response><file uri="` + bisque.URL + `/data_service/file/report" name="report.md" resource_uniq="report"/></response>`))
	}))
	defer bisque.Close()

	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	artifactRoot := t.TempDir()
	router := NewRouter(ServerDeps{
		Version:      "test-version",
		Runs:         service,
		Store:        mem,
		ArtifactRoot: artifactRoot,
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			DevUsername:   "ada",
			DevPassword:   "secret",
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			MaxImportSize: 8 << 20,
		}),
	})
	thread, err := service.CreateThread(ctx, runcontrol.CreateThreadRequest{UserID: "user-1", Title: "artifact upload"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, runcontrol.CreateRunRequest{ThreadID: thread.ThreadID, UserID: "user-1", Goal: "artifact upload"})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	reportPath := filepath.Join(artifactRoot, run.RunID, "report.md")
	if err := os.MkdirAll(filepath.Dir(reportPath), 0o755); err != nil {
		t.Fatalf("mkdir artifact dir: %v", err)
	}
	if err := os.WriteFile(reportPath, []byte("report-bytes"), 0o644); err != nil {
		t.Fatalf("write artifact: %v", err)
	}
	artifact, err := mem.CreateArtifact(ctx, domain.CreateArtifactInput{
		RunID:    run.RunID,
		ThreadID: thread.ThreadID,
		Kind:     "report",
		Path:     "report.md",
		MimeType: "text/markdown",
		Title:    "Report",
	})
	if err != nil {
		t.Fatalf("CreateArtifact: %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v2/bisque/upload", strings.NewReader(`{"artifact_ids":["`+artifact.ArtifactID+`"]}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Ultra-User-Id", "user-1")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("upload status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	if string(postedBytes) != "report-bytes" {
		t.Fatalf("posted bytes = %q, want report-bytes", string(postedBytes))
	}
	var body map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode upload response: %v", err)
	}
	if body["count"].(float64) != 1 {
		t.Fatalf("upload count = %#v, want 1", body["count"])
	}
	first := body["uploads"].([]any)[0].(map[string]any)
	if first["artifact_id"] != artifact.ArtifactID || first["resource_uri"] != bisque.URL+"/data_service/file/report" {
		t.Fatalf("upload result = %#v", first)
	}
}

func linkedBisqueSessionIDFromCookie(t *testing.T, cookies []*http.Cookie) string {
	t.Helper()
	for _, cookie := range cookies {
		if cookie.Name != "ultra_dev_auth" {
			continue
		}
		value := cookie.Value
		if decoded, err := url.QueryUnescape(value); err == nil {
			value = decoded
		}
		sessionID, ok := strings.CutPrefix(value, "bisque_session:")
		if !ok {
			t.Fatalf("auth cookie = %q, want bisque_session cookie", value)
		}
		if strings.TrimSpace(sessionID) == "" {
			t.Fatalf("auth cookie has empty BisQue session id")
		}
		return strings.TrimSpace(sessionID)
	}
	t.Fatalf("missing ultra_dev_auth cookie")
	return ""
}
