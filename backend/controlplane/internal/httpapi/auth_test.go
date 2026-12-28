package httpapi

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/eventbus"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/runcontrol"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func TestHealthAndPublicConfig(t *testing.T) {
	t.Parallel()

	router := NewRouter(ServerDeps{
		Version: "test-version",
		noteModelFeatures: noteModelFeatureConfig{
			initialized: true, readEnabled: true, proposalEnabled: true, requireExpectedRevision: true,
		},
	})

	healthReq := httptest.NewRequest(http.MethodGet, "/v1/health", nil)
	healthRec := httptest.NewRecorder()
	router.ServeHTTP(healthRec, healthReq)

	if healthRec.Code != http.StatusOK {
		t.Fatalf("health status = %d, want 200", healthRec.Code)
	}
	var health map[string]string
	if err := json.Unmarshal(healthRec.Body.Bytes(), &health); err != nil {
		t.Fatalf("decode health: %v", err)
	}
	if health["status"] != "ok" {
		t.Fatalf("health status body = %q, want ok", health["status"])
	}
	if health["ts"] == "" {
		t.Fatalf("health response must include ts")
	}

	configReq := httptest.NewRequest(http.MethodGet, "/v2/config/public", nil)
	configRec := httptest.NewRecorder()
	router.ServeHTTP(configRec, configReq)

	if configRec.Code != http.StatusOK {
		t.Fatalf("config status = %d, want 200", configRec.Code)
	}
	var config map[string]any
	if err := json.Unmarshal(configRec.Body.Bytes(), &config); err != nil {
		t.Fatalf("decode config: %v", err)
	}
	if config["app_version"] != "test-version" {
		t.Fatalf("app_version = %v, want test-version", config["app_version"])
	}
	if config["admin_enabled"] != false {
		t.Fatalf("admin_enabled = %v, want false without explicit local admin deps", config["admin_enabled"])
	}
	features, ok := config["features"].(map[string]any)
	if !ok {
		t.Fatalf("features = %#v, want object", config["features"])
	}
	if features["model_notes_read"] != true || features["model_notes_proposals"] != true {
		t.Fatalf("Notes public features = %#v, want read/proposals true", features)
	}
}

func TestPublicConfigReportsEffectiveModelNotesProposalAvailability(t *testing.T) {
	t.Parallel()
	router := NewRouter(ServerDeps{
		noteModelFeatures: noteModelFeatureConfig{
			initialized: true, readEnabled: true, proposalEnabled: true, requireExpectedRevision: false,
		},
	})
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v2/config/public", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d body=%s", rec.Code, rec.Body.String())
	}
	var config struct {
		Features map[string]bool `json:"features"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &config); err != nil {
		t.Fatalf("decode config: %v", err)
	}
	if !config.Features["model_notes_read"] || config.Features["model_notes_proposals"] {
		t.Fatalf("effective Notes features = %#v", config.Features)
	}
}

func TestPublicConfigIncludesBisqueProductionLinks(t *testing.T) {
	t.Parallel()

	router := NewRouter(ServerDeps{
		Version: "test-version",
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL: "https://bisque2.ece.ucsb.edu",
		}),
	})

	req := httptest.NewRequest(http.MethodGet, "/v2/config/public", nil)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("config status = %d, want 200 body=%s", rec.Code, rec.Body.String())
	}
	var config map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &config); err != nil {
		t.Fatalf("decode config: %v", err)
	}
	if config["bisque_root"] != "https://bisque2.ece.ucsb.edu" {
		t.Fatalf("bisque_root = %#v", config["bisque_root"])
	}
	if config["bisque_browser_url"] != "https://bisque2.ece.ucsb.edu/client_service/" {
		t.Fatalf("bisque_browser_url = %#v", config["bisque_browser_url"])
	}
	links, ok := config["bisque_urls"].(map[string]any)
	if !ok {
		t.Fatalf("bisque_urls = %#v, want object", config["bisque_urls"])
	}
	if links["home"] != "https://bisque2.ece.ucsb.edu/client_service/" {
		t.Fatalf("home link = %#v", links["home"])
	}
	if links["images"] != "https://bisque2.ece.ucsb.edu/client_service/browser?resource=/data_service/image" {
		t.Fatalf("images link = %#v", links["images"])
	}
	if links["datasets"] != "https://bisque2.ece.ucsb.edu/client_service/browser?resource=/data_service/dataset" {
		t.Fatalf("datasets link = %#v", links["datasets"])
	}
	if links["tables"] != "https://bisque2.ece.ucsb.edu/client_service/browser?resource=/data_service/table" {
		t.Fatalf("tables link = %#v", links["tables"])
	}
}

func TestDevAuthSessionIsLocalUntilLogout(t *testing.T) {
	t.Parallel()

	router := NewRouter(ServerDeps{Version: "test-version", DevAdminEnabled: true})

	sessionReq := httptest.NewRequest(http.MethodGet, "/v2/auth/session", nil)
	sessionRec := httptest.NewRecorder()
	router.ServeHTTP(sessionRec, sessionReq)
	if sessionRec.Code != http.StatusOK {
		t.Fatalf("default session status = %d body=%s", sessionRec.Code, sessionRec.Body.String())
	}
	var defaultSession map[string]any
	if err := json.Unmarshal(sessionRec.Body.Bytes(), &defaultSession); err != nil {
		t.Fatalf("decode default session: %v", err)
	}
	if defaultSession["authenticated"] != true || defaultSession["mode"] != "guest" {
		t.Fatalf("default session = %#v, want local guest session", defaultSession)
	}
	if defaultSession["is_admin"] != true {
		t.Fatalf("default session is_admin = %#v, want local dev admin access", defaultSession["is_admin"])
	}
	user, ok := defaultSession["user"].(map[string]any)
	if !ok || user["role"] != "admin" {
		t.Fatalf("default session user = %#v, want admin role", defaultSession["user"])
	}

	logoutReq := httptest.NewRequest(http.MethodPost, "/v2/auth/logout", nil)
	logoutRec := httptest.NewRecorder()
	router.ServeHTTP(logoutRec, logoutReq)
	if logoutRec.Code != http.StatusOK {
		t.Fatalf("logout status = %d body=%s", logoutRec.Code, logoutRec.Body.String())
	}
	var logoutSession map[string]any
	if err := json.Unmarshal(logoutRec.Body.Bytes(), &logoutSession); err != nil {
		t.Fatalf("decode logout session: %v", err)
	}
	if logoutSession["authenticated"] != false {
		t.Fatalf("logout session = %#v, want unauthenticated response", logoutSession)
	}

	signedOutReq := httptest.NewRequest(http.MethodGet, "/v2/auth/session", nil)
	for _, cookie := range logoutRec.Result().Cookies() {
		signedOutReq.AddCookie(cookie)
	}
	signedOutRec := httptest.NewRecorder()
	router.ServeHTTP(signedOutRec, signedOutReq)
	var signedOutSession map[string]any
	if err := json.Unmarshal(signedOutRec.Body.Bytes(), &signedOutSession); err != nil {
		t.Fatalf("decode session after logout: %v", err)
	}
	if signedOutSession["authenticated"] != false {
		t.Fatalf("session after logout = %#v, want signed out", signedOutSession)
	}
}

func TestDevAuthSessionCanDisableLocalAdmin(t *testing.T) {
	t.Parallel()

	router := NewRouter(ServerDeps{Version: "test-version", DevAdminEnabled: false})

	sessionReq := httptest.NewRequest(http.MethodGet, "/v2/auth/session", nil)
	sessionRec := httptest.NewRecorder()
	router.ServeHTTP(sessionRec, sessionReq)
	if sessionRec.Code != http.StatusOK {
		t.Fatalf("session status = %d body=%s", sessionRec.Code, sessionRec.Body.String())
	}
	var session map[string]any
	if err := json.Unmarshal(sessionRec.Body.Bytes(), &session); err != nil {
		t.Fatalf("decode session: %v", err)
	}
	if session["is_admin"] != false {
		t.Fatalf("session is_admin = %#v, want disabled local admin", session["is_admin"])
	}
	user, ok := session["user"].(map[string]any)
	if !ok || user["role"] != "researcher" {
		t.Fatalf("session user = %#v, want researcher role", session["user"])
	}
}

func TestV2HealthConfigAndAuthRoutes(t *testing.T) {
	t.Parallel()

	router := NewRouter(ServerDeps{Version: "test-version", DevAdminEnabled: true})

	for _, path := range []string{"/v2/health", "/v2/config/public", "/v2/auth/session"} {
		req := httptest.NewRequest(http.MethodGet, path, nil)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("%s status = %d body=%s", path, rec.Code, rec.Body.String())
		}
	}

	loginReq := httptest.NewRequest(http.MethodPost, "/v2/auth/login", strings.NewReader(`{"username":"local-user"}`))
	loginReq.Header.Set("Content-Type", "application/json")
	loginRec := httptest.NewRecorder()
	router.ServeHTTP(loginRec, loginReq)
	if loginRec.Code != http.StatusOK {
		t.Fatalf("login status = %d body=%s", loginRec.Code, loginRec.Body.String())
	}

	logoutReq := httptest.NewRequest(http.MethodPost, "/v2/auth/logout", nil)
	logoutRec := httptest.NewRecorder()
	router.ServeHTTP(logoutRec, logoutReq)
	if logoutRec.Code != http.StatusOK {
		t.Fatalf("logout status = %d body=%s", logoutRec.Code, logoutRec.Body.String())
	}
}

func TestV2AccountRequestCreatesPendingAccountWithoutAuthenticating(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{Version: "test-version", Store: mem, DevAdminEnabled: true})

	req := httptest.NewRequest(http.MethodPost, "/v2/auth/request-account", strings.NewReader(`{
		"name":"Ada Lovelace",
		"email":"Ada@Example.ORG",
		"affiliation":"Analytical Engine Lab"
	}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("request account status = %d body=%s, want 202", rec.Code, rec.Body.String())
	}
	var response map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode request account response: %v", err)
	}
	if response["authenticated"] != false || response["account_status"] != "pending" {
		t.Fatalf("request account response = %#v, want unauthenticated pending status", response)
	}
	cookie := findCookie(rec.Result().Cookies(), "ultra_dev_auth")
	if cookie == nil {
		t.Fatalf("request account should set signed-out dev auth cookie")
	}
	if cookie.Value != "signed_out" {
		t.Fatalf("request account dev auth cookie = %q, want signed_out", cookie.Value)
	}
	sessionReq := httptest.NewRequest(http.MethodGet, "/v2/auth/session", nil)
	sessionReq.AddCookie(cookie)
	sessionRec := httptest.NewRecorder()
	router.ServeHTTP(sessionRec, sessionReq)
	var session map[string]any
	if err := json.Unmarshal(sessionRec.Body.Bytes(), &session); err != nil {
		t.Fatalf("decode signed-out session: %v", err)
	}
	if session["authenticated"] != false {
		t.Fatalf("signed-out request account session = %#v, want unauthenticated", session)
	}

	users, err := mem.ListUsers(context.Background(), 10, "ada@example.org")
	if err != nil {
		t.Fatalf("ListUsers: %v", err)
	}
	if len(users) != 1 {
		t.Fatalf("users = %+v, want one pending request", users)
	}
	got := users[0]
	if got.Email != "ada@example.org" || got.DisplayName != "Ada Lovelace" || got.Status != "pending" {
		t.Fatalf("pending user = %+v, want normalized pending Ada account", got)
	}
	if got.Metadata["affiliation"] != "Analytical Engine Lab" || got.Metadata["source"] != "account_request" {
		t.Fatalf("pending user metadata = %#v, want affiliation/source", got.Metadata)
	}
}

func TestV2AuthLoginWithPasswordRequiresBisqueVerifier(t *testing.T) {
	t.Parallel()

	router := NewRouter(ServerDeps{
		Version:           "test-version",
		BisqueCredentials: NewBisqueCredentialStore(),
	})

	req := httptest.NewRequest(http.MethodPost, "/v2/auth/login", strings.NewReader(`{"username":"fake-user","password":"not-real"}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusNotImplemented {
		t.Fatalf("login status = %d body=%s, want 501 without BisQue verifier", rec.Code, rec.Body.String())
	}
	if cookie := findCookie(rec.Result().Cookies(), "ultra_dev_auth"); cookie != nil {
		t.Fatalf("failed password login should not set auth cookie, got %#v", cookie)
	}
}

func TestV2AuthLoginAcceptsLocalBootstrapAdminAndSeedsDefinedUsers(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:           "test-version",
		Store:             mem,
		BisqueCredentials: NewBisqueCredentialStore(),
		DevAdminEnabled:   false,
	})

	users, err := mem.ListUsers(context.Background(), 20, "")
	if err != nil {
		t.Fatalf("ListUsers: %v", err)
	}
	byID := map[string]domain.UserAccount{}
	for _, user := range users {
		byID[user.UserID] = user
	}
	admin := byID["bisque:admin"]
	if admin.UserID == "" || admin.Role != "admin" || admin.Status != "active" {
		t.Fatalf("bootstrap admin = %+v, want active admin account", admin)
	}
	amil := byID["bisque:amil"]
	if amil.UserID == "" || amil.Role != "researcher" || amil.Status != "active" {
		t.Fatalf("bootstrap amil = %+v, want active researcher account", amil)
	}

	req := httptest.NewRequest(http.MethodPost, "/v2/auth/login", strings.NewReader(`{"username":"admin","password":"admin"}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("bootstrap admin login status = %d body=%s, want 200", rec.Code, rec.Body.String())
	}
	var session map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &session); err != nil {
		t.Fatalf("decode bootstrap admin session: %v", err)
	}
	if session["authenticated"] != true || session["username"] != "admin" || session["is_admin"] != true {
		t.Fatalf("bootstrap admin session = %#v, want authenticated admin session", session)
	}
	if session["bisque_linked"] != false {
		t.Fatalf("bootstrap admin bisque_linked = %#v, want false without BisQue verifier", session["bisque_linked"])
	}
	user, ok := session["user"].(map[string]any)
	if !ok || user["id"] != "bisque:admin" || user["role"] != "admin" {
		t.Fatalf("bootstrap admin user = %#v, want bisque:admin admin role", session["user"])
	}
}

func TestV2AuthLoginRejectsBisqueAuthRedirect(t *testing.T) {
	t.Parallel()

	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/auth_service/login" {
			w.Header().Set("Content-Type", "text/html")
			_, _ = w.Write([]byte(`<html><body>login</body></html>`))
			return
		}
		if r.Header.Get("Authorization") == "Basic "+base64.StdEncoding.EncodeToString([]byte("real-user:real-secret")) {
			w.Header().Set("Content-Type", "application/xml")
			if r.URL.Path == "/auth_service/session" {
				_, _ = w.Write([]byte(`<response><tag name="user" value="real-user"/></response>`))
				return
			}
			_, _ = w.Write([]byte(`<response><image uri="` + bisque.URL + `/data_service/image/ok" name="ok.jpg" resource_uniq="ok"/></response>`))
			return
		}
		http.Redirect(w, r, bisque.URL+"/auth_service/login", http.StatusFound)
	}))
	defer bisque.Close()

	router := NewRouter(ServerDeps{
		Version:           "test-version",
		BisqueCredentials: NewBisqueCredentialStore(),
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	req := httptest.NewRequest(http.MethodPost, "/v2/auth/login", strings.NewReader(`{"username":"fake-user","password":"not-real"}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadGateway {
		t.Fatalf("fake login status = %d body=%s, want 502 after auth redirect", rec.Code, rec.Body.String())
	}
	if cookie := findCookie(rec.Result().Cookies(), "ultra_dev_auth"); cookie == nil || cookie.Value != "signed_out" {
		t.Fatalf("fake login cookie = %#v, want signed_out", cookie)
	}

	validReq := httptest.NewRequest(http.MethodPost, "/v2/auth/login", strings.NewReader(`{"username":"real-user","password":"real-secret"}`))
	validReq.Header.Set("Content-Type", "application/json")
	validRec := httptest.NewRecorder()
	router.ServeHTTP(validRec, validReq)
	if validRec.Code != http.StatusOK {
		t.Fatalf("valid login status = %d body=%s, want 200", validRec.Code, validRec.Body.String())
	}
}

func TestV2AuthLoginRejectsApprovedUserWhenBisqueSessionDoesNotConfirmIdentity(t *testing.T) {
	t.Parallel()

	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/xml")
		if r.URL.Path == "/auth_service/session" {
			_, _ = w.Write([]byte(`<response/>`))
			return
		}
		_, _ = w.Write([]byte(`<response><image uri="` + bisque.URL + `/data_service/image/public" name="public.jpg" resource_uniq="public"/></response>`))
	}))
	defer bisque.Close()

	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:           "test-version",
		Store:             mem,
		BisqueCredentials: NewBisqueCredentialStore(),
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	req := httptest.NewRequest(http.MethodPost, "/v2/auth/login", strings.NewReader(`{"username":"amil","password":"definitely-wrong"}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code == http.StatusOK {
		t.Fatalf("unconfirmed BisQue session login status = %d body=%s, want rejection", rec.Code, rec.Body.String())
	}
	if cookie := findCookie(rec.Result().Cookies(), "ultra_dev_auth"); cookie == nil || cookie.Value != "signed_out" {
		t.Fatalf("unconfirmed BisQue session login cookie = %#v, want signed_out", cookie)
	}
}

func TestV2AuthLoginRequiresApprovedUltraAccountWhenStoreConfigured(t *testing.T) {
	t.Parallel()

	var bisque *httptest.Server
	bisque = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/xml")
		if r.URL.Path == "/auth_service/session" {
			_, _ = w.Write([]byte(`<response><tag name="user" value="verified"/></response>`))
			return
		}
		_, _ = w.Write([]byte(`<response><image uri="` + bisque.URL + `/data_service/image/ok" name="ok.jpg" resource_uniq="ok"/></response>`))
	}))
	defer bisque.Close()

	mem := store.NewMemoryStore()
	router := NewRouter(ServerDeps{
		Version:           "test-version",
		Store:             mem,
		BisqueCredentials: NewBisqueCredentialStore(),
		Bisque: NewBisqueService(BisqueServiceConfig{
			RootURL:       bisque.URL,
			AllowedRoots:  []string{bisque.URL},
			HTTPClient:    bisque.Client(),
			UploadRoot:    t.TempDir(),
			MaxImportSize: 8 << 20,
		}),
	})

	req := httptest.NewRequest(http.MethodPost, "/v2/auth/login", strings.NewReader(`{"username":"fake-user@example.org","password":"not-real"}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusForbidden {
		t.Fatalf("unapproved login status = %d body=%s, want 403", rec.Code, rec.Body.String())
	}
	if cookie := findCookie(rec.Result().Cookies(), "ultra_dev_auth"); cookie == nil || cookie.Value != "signed_out" {
		t.Fatalf("unapproved login cookie = %#v, want signed_out", cookie)
	}
	var denied map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &denied); err != nil {
		t.Fatalf("decode denied login: %v", err)
	}
	if denied["authenticated"] != false || denied["account_status"] != "pending" {
		t.Fatalf("denied login = %#v, want unauthenticated pending", denied)
	}

	users, err := mem.ListUsers(context.Background(), 10, "fake-user@example.org")
	if err != nil {
		t.Fatalf("ListUsers: %v", err)
	}
	if len(users) != 1 || users[0].Status != "pending" {
		t.Fatalf("users = %+v, want pending account created for review", users)
	}

	if _, err := mem.CreateUser(context.Background(), domain.CreateUserInput{
		UserID:      "bisque:approved@example.org",
		Email:       "approved@example.org",
		DisplayName: "Approved Scientist",
		Role:        "researcher",
		Status:      "active",
		OrgID:       "local-org",
	}); err != nil {
		t.Fatalf("CreateUser approved: %v", err)
	}
	approvedReq := httptest.NewRequest(http.MethodPost, "/v2/auth/login", strings.NewReader(`{"username":"approved@example.org","password":"real-secret"}`))
	approvedReq.Header.Set("Content-Type", "application/json")
	approvedRec := httptest.NewRecorder()
	router.ServeHTTP(approvedRec, approvedReq)
	if approvedRec.Code != http.StatusOK {
		t.Fatalf("approved login status = %d body=%s, want 200", approvedRec.Code, approvedRec.Body.String())
	}
}

func TestV2CurrentUserProfileRoundTrip(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	service := runcontrol.NewService(mem, eventbus.NewMemoryBus())
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem})

	// GET before any profile exists still returns the principal identity.
	getReq := httptest.NewRequest(http.MethodGet, "/v2/me", nil)
	getReq.Header.Set("X-Ultra-User-Id", "ada")
	getReq.Header.Set("X-Ultra-Role", "researcher")
	getRec := httptest.NewRecorder()
	router.ServeHTTP(getRec, getReq)
	if getRec.Code != http.StatusOK {
		t.Fatalf("GET /v2/me status = %d body=%s", getRec.Code, getRec.Body.String())
	}

	// PATCH writes a profile, creating the account on demand.
	body := `{"display_name":"Ada Lovelace","title":"Principal Investigator","institution":"Analytical Engine Lab","research_interests":"symbolic computation","bio":"Studies general-purpose computation."}`
	patchReq := httptest.NewRequest(http.MethodPatch, "/v2/me", strings.NewReader(body))
	patchReq.Header.Set("Content-Type", "application/json")
	patchReq.Header.Set("X-Ultra-User-Id", "ada")
	patchReq.Header.Set("X-Ultra-Role", "researcher")
	patchRec := httptest.NewRecorder()
	router.ServeHTTP(patchRec, patchReq)
	if patchRec.Code != http.StatusOK {
		t.Fatalf("PATCH /v2/me status = %d body=%s", patchRec.Code, patchRec.Body.String())
	}
	var patched struct {
		User struct {
			UserID      string `json:"user_id"`
			DisplayName string `json:"display_name"`
		} `json:"user"`
		Profile domain.UserProfile `json:"profile"`
	}
	if err := json.Unmarshal(patchRec.Body.Bytes(), &patched); err != nil {
		t.Fatalf("decode PATCH response: %v body=%s", err, patchRec.Body.String())
	}
	if patched.User.UserID != "ada" || patched.User.DisplayName != "Ada Lovelace" {
		t.Fatalf("patched user = %+v, want ada / Ada Lovelace", patched.User)
	}
	if patched.Profile.Title != "Principal Investigator" || patched.Profile.Institution != "Analytical Engine Lab" {
		t.Fatalf("patched profile = %+v, want PI / Analytical Engine Lab", patched.Profile)
	}
	if patched.Profile.ResearchInterests != "symbolic computation" {
		t.Fatalf("patched research interests = %q", patched.Profile.ResearchInterests)
	}

	// GET now reflects the saved profile, and a partial PATCH preserves other fields.
	partialReq := httptest.NewRequest(http.MethodPatch, "/v2/me", strings.NewReader(`{"bio":"Updated bio only."}`))
	partialReq.Header.Set("Content-Type", "application/json")
	partialReq.Header.Set("X-Ultra-User-Id", "ada")
	partialRec := httptest.NewRecorder()
	router.ServeHTTP(partialRec, partialReq)
	if partialRec.Code != http.StatusOK {
		t.Fatalf("partial PATCH status = %d body=%s", partialRec.Code, partialRec.Body.String())
	}
	var partial struct {
		Profile domain.UserProfile `json:"profile"`
	}
	if err := json.Unmarshal(partialRec.Body.Bytes(), &partial); err != nil {
		t.Fatalf("decode partial PATCH: %v", err)
	}
	if partial.Profile.Bio != "Updated bio only." {
		t.Fatalf("bio = %q, want updated", partial.Profile.Bio)
	}
	if partial.Profile.Title != "Principal Investigator" {
		t.Fatalf("title = %q, want preserved across partial patch", partial.Profile.Title)
	}

	// A different principal must not see ada's profile.
	otherReq := httptest.NewRequest(http.MethodGet, "/v2/me", nil)
	otherReq.Header.Set("X-Ultra-User-Id", "grace")
	otherRec := httptest.NewRecorder()
	router.ServeHTTP(otherRec, otherReq)
	if otherRec.Code != http.StatusOK {
		t.Fatalf("GET /v2/me other status = %d", otherRec.Code)
	}
	var other struct {
		Profile domain.UserProfile `json:"profile"`
	}
	if err := json.Unmarshal(otherRec.Body.Bytes(), &other); err != nil {
		t.Fatalf("decode other: %v", err)
	}
	if other.Profile.Title != "" || other.Profile.Bio != "" {
		t.Fatalf("other principal profile = %+v, want empty", other.Profile)
	}
}

func TestV2TokenUsageReturnsAggregatedStatsAndDailySeries(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	service := runcontrol.NewService(mem, eventbus.NewMemoryBus())
	router := NewRouter(ServerDeps{Version: "test-version", Runs: service, Store: mem})
	ctx := context.Background()
	today := domain.Now().UTC().Truncate(24 * time.Hour)
	yesterday := today.AddDate(0, 0, -1)

	// One run yesterday, two runs today → today is the peak day and the streak
	// spans both days.
	for index, usage := range []domain.RecordRunTokenUsageInput{
		{UserID: "ada", OccurredAt: yesterday, InputTokens: 100, OutputTokens: 20, TotalTokens: 120},
		{UserID: "ada", OccurredAt: today, InputTokens: 200, OutputTokens: 40, TotalTokens: 240},
		{UserID: "ada", OccurredAt: today, InputTokens: 50, OutputTokens: 10, TotalTokens: 60},
		// A different user's spend must never leak into ada's totals.
		{UserID: "grace", OccurredAt: today, InputTokens: 9000, OutputTokens: 9000, TotalTokens: 18000},
	} {
		usage.RunID = "run-" + strconv.Itoa(index)
		usage.UsageEventID = "model-call-1"
		if _, _, err := mem.RecordRunTokenUsage(ctx, usage); err != nil {
			t.Fatalf("RecordRunTokenUsage: %v", err)
		}
		if _, _, err := mem.FinalizeRunTokenUsage(ctx, domain.FinalizeRunTokenUsageInput{RunID: usage.RunID, CompletedAt: usage.OccurredAt}); err != nil {
			t.Fatalf("FinalizeRunTokenUsage: %v", err)
		}
	}

	req := httptest.NewRequest(http.MethodGet, "/v2/me/token-usage?days=30", nil)
	req.Header.Set("X-Ultra-User-Id", "ada")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("token usage status = %d body=%s", rec.Code, rec.Body.String())
	}

	var resp struct {
		Days    int `json:"days"`
		Summary struct {
			LifetimeTotalTokens int64 `json:"lifetime_total_tokens"`
			PeakDailyTotal      int64 `json:"peak_daily_total"`
			CurrentStreakDays   int   `json:"current_streak_days"`
			LongestStreakDays   int   `json:"longest_streak_days"`
			ActiveDays          int   `json:"active_days"`
		} `json:"summary"`
		Daily []struct {
			Day         string `json:"day"`
			TotalTokens int64  `json:"total_tokens"`
			RunCount    int64  `json:"run_count"`
		} `json:"daily"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode token usage: %v body=%s", err, rec.Body.String())
	}
	if resp.Days != 30 {
		t.Fatalf("days = %d, want 30", resp.Days)
	}
	if resp.Summary.LifetimeTotalTokens != 420 {
		t.Fatalf("lifetime total = %d, want 420 (120+240+60)", resp.Summary.LifetimeTotalTokens)
	}
	if resp.Summary.PeakDailyTotal != 300 {
		t.Fatalf("peak daily = %d, want 300 (today 240+60)", resp.Summary.PeakDailyTotal)
	}
	if resp.Summary.CurrentStreakDays != 2 {
		t.Fatalf("current streak = %d, want 2", resp.Summary.CurrentStreakDays)
	}
	if resp.Summary.LongestStreakDays != 2 {
		t.Fatalf("longest streak = %d, want 2", resp.Summary.LongestStreakDays)
	}
	if resp.Summary.ActiveDays != 2 || len(resp.Daily) != 2 {
		t.Fatalf("active days = %d / daily rows = %d, want 2/2", resp.Summary.ActiveDays, len(resp.Daily))
	}
	todayKey := today.Format("2006-01-02")
	var sawToday bool
	for _, point := range resp.Daily {
		if point.Day == todayKey {
			sawToday = true
			if point.TotalTokens != 300 || point.RunCount != 2 {
				t.Fatalf("today point = %+v, want total 300 run_count 2", point)
			}
		}
	}
	if !sawToday {
		t.Fatalf("daily series missing today %q: %+v", todayKey, resp.Daily)
	}
}

func TestV2UserRoutesAreScopedToRequestPrincipal(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	artifactRoot := t.TempDir()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{
		Version:      "test-version",
		Runs:         service,
		Store:        mem,
		Bus:          bus,
		ArtifactRoot: artifactRoot,
	})

	aliceThread, err := service.CreateThread(ctx, runcontrol.CreateThreadRequest{
		UserID:          "alice",
		Title:           "alice thread",
		InitialMessages: []domain.ThreadMessage{{Role: "user", Content: "secret prompt"}},
	})
	if err != nil {
		t.Fatalf("CreateThread alice: %v", err)
	}
	aliceRun, err := service.CreateRun(ctx, runcontrol.CreateRunRequest{
		ThreadID: aliceThread.ThreadID,
		UserID:   "alice",
		Goal:     "secret run",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "secret run"}},
	})
	if err != nil {
		t.Fatalf("CreateRun alice: %v", err)
	}
	if _, err := mem.AppendRunEvent(ctx, domain.AppendRunEventInput{
		RunID:     aliceRun.RunID,
		ThreadID:  aliceThread.ThreadID,
		EventKind: "message.delta",
		Message:   "private trace",
	}); err != nil {
		t.Fatalf("AppendRunEvent alice: %v", err)
	}
	reportPath := filepath.Join(artifactRoot, aliceRun.RunID, "report.md")
	if err := os.MkdirAll(filepath.Dir(reportPath), 0o755); err != nil {
		t.Fatalf("MkdirAll artifact: %v", err)
	}
	if err := os.WriteFile(reportPath, []byte("alice report"), 0o644); err != nil {
		t.Fatalf("WriteFile artifact: %v", err)
	}
	aliceArtifact, err := mem.CreateArtifact(ctx, domain.CreateArtifactInput{
		RunID:    aliceRun.RunID,
		ThreadID: aliceThread.ThreadID,
		Kind:     "report",
		Path:     "report.md",
		MimeType: "text/markdown",
	})
	if err != nil {
		t.Fatalf("CreateArtifact alice: %v", err)
	}

	bobThread, err := service.CreateThread(ctx, runcontrol.CreateThreadRequest{UserID: "bob", Title: "bob thread"})
	if err != nil {
		t.Fatalf("CreateThread bob: %v", err)
	}
	if _, err := service.CreateRun(ctx, runcontrol.CreateRunRequest{
		ThreadID: bobThread.ThreadID,
		UserID:   "bob",
		Goal:     "bob run",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "bob run"}},
	}); err != nil {
		t.Fatalf("CreateRun bob: %v", err)
	}

	listThreads := httptest.NewRequest(http.MethodGet, "/v2/threads?limit=20", nil)
	listThreads.Header.Set("X-Ultra-User-Id", "bob")
	listThreadsRec := httptest.NewRecorder()
	router.ServeHTTP(listThreadsRec, listThreads)
	if listThreadsRec.Code != http.StatusOK {
		t.Fatalf("bob list threads status = %d body=%s", listThreadsRec.Code, listThreadsRec.Body.String())
	}
	var threadList struct {
		TotalCount int                   `json:"total_count"`
		Threads    []domain.ThreadRecord `json:"threads"`
	}
	if err := json.Unmarshal(listThreadsRec.Body.Bytes(), &threadList); err != nil {
		t.Fatalf("decode bob thread list: %v", err)
	}
	if threadList.TotalCount != 1 || len(threadList.Threads) != 1 || threadList.Threads[0].UserID != "bob" {
		t.Fatalf("bob thread list = %+v, want only bob thread", threadList)
	}

	for _, tc := range []struct {
		name   string
		method string
		path   string
		body   string
	}{
		{name: "get thread", method: http.MethodGet, path: "/v2/threads/" + aliceThread.ThreadID},
		{name: "list messages", method: http.MethodGet, path: "/v2/threads/" + aliceThread.ThreadID + "/messages"},
		{name: "create run", method: http.MethodPost, path: "/v2/threads/" + aliceThread.ThreadID + "/runs", body: `{"goal":"steal work"}`},
		{name: "get run", method: http.MethodGet, path: "/v2/runs/" + aliceRun.RunID},
		{name: "list events", method: http.MethodGet, path: "/v2/runs/" + aliceRun.RunID + "/events?limit=10"},
		{name: "cancel run", method: http.MethodPost, path: "/v2/runs/" + aliceRun.RunID + "/cancel", body: `{"reason":"not mine"}`},
		{name: "acquire lease", method: http.MethodPost, path: "/v2/runs/" + aliceRun.RunID + "/lease", body: `{"worker_id":"not-mine","ttl_seconds":60}`},
		{name: "list artifacts", method: http.MethodGet, path: "/v2/runs/" + aliceRun.RunID + "/artifacts"},
		{name: "download artifact path", method: http.MethodGet, path: "/v2/runs/" + aliceRun.RunID + "/artifacts/download?path=report.md"},
		{name: "get artifact", method: http.MethodGet, path: "/v2/artifacts/" + aliceArtifact.ArtifactID},
		{name: "download artifact", method: http.MethodGet, path: "/v2/artifacts/" + aliceArtifact.ArtifactID + "/download"},
	} {
		body := strings.NewReader(tc.body)
		req := httptest.NewRequest(tc.method, tc.path, body)
		req.Header.Set("X-Ultra-User-Id", "bob")
		if tc.body != "" {
			req.Header.Set("Content-Type", "application/json")
		}
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != http.StatusNotFound {
			t.Fatalf("%s status = %d body=%s, want 404 for another user's object", tc.name, rec.Code, rec.Body.String())
		}
	}
}

func TestV2WorkerTokenAuthorizesRunStatusAndLeaseLifecycle(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{
		Version:     "test-version",
		Runs:        service,
		Store:       mem,
		WorkerToken: "trace-worker-secret",
	})

	thread, err := service.CreateThread(context.Background(), runcontrol.CreateThreadRequest{
		UserID: "user-1",
		Title:  "worker token",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(context.Background(), runcontrol.CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "worker token run",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "worker token run"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}

	// Without any identity the run must stay hidden (anti-enumeration).
	anonymous := httptest.NewRequest(http.MethodGet, "/v2/runs/"+run.RunID, nil)
	anonymousRec := httptest.NewRecorder()
	router.ServeHTTP(anonymousRec, anonymous)
	if anonymousRec.Code != http.StatusNotFound {
		t.Fatalf("anonymous run status = %d, want 404", anonymousRec.Code)
	}

	// A wrong worker token must be rejected, not fall through to user scoping.
	wrongToken := httptest.NewRequest(http.MethodGet, "/v2/runs/"+run.RunID, nil)
	wrongToken.Header.Set("Authorization", "Bearer wrong-secret")
	wrongTokenRec := httptest.NewRecorder()
	router.ServeHTTP(wrongTokenRec, wrongToken)
	if wrongTokenRec.Code != http.StatusUnauthorized {
		t.Fatalf("wrong token run status = %d, want 401", wrongTokenRec.Code)
	}

	// The worker token grants run visibility without user scoping.
	status := httptest.NewRequest(http.MethodGet, "/v2/runs/"+run.RunID, nil)
	status.Header.Set("Authorization", "Bearer trace-worker-secret")
	statusRec := httptest.NewRecorder()
	router.ServeHTTP(statusRec, status)
	if statusRec.Code != http.StatusOK {
		t.Fatalf("worker token run status = %d body=%s", statusRec.Code, statusRec.Body.String())
	}
	var fetched domain.RunRecord
	if err := json.Unmarshal(statusRec.Body.Bytes(), &fetched); err != nil {
		t.Fatalf("decode run: %v", err)
	}
	if fetched.RunID != run.RunID || fetched.Status != domain.RunStatusQueued {
		t.Fatalf("fetched run = %+v, want queued %s", fetched, run.RunID)
	}

	claim := httptest.NewRequest(http.MethodPost, "/v2/runs/"+run.RunID+"/lease", strings.NewReader(`{"worker_id":"worker-a","ttl_seconds":60}`))
	claim.Header.Set("Content-Type", "application/json")
	claim.Header.Set("X-Ultra-Worker-Token", "trace-worker-secret")
	claimRec := httptest.NewRecorder()
	router.ServeHTTP(claimRec, claim)
	if claimRec.Code != http.StatusOK {
		t.Fatalf("worker token claim status = %d body=%s", claimRec.Code, claimRec.Body.String())
	}
	var lease domain.RunLeaseRecord
	if err := json.Unmarshal(claimRec.Body.Bytes(), &lease); err != nil {
		t.Fatalf("decode lease: %v", err)
	}

	renewBody := `{"lease_token":"` + lease.LeaseToken + `","ttl_seconds":120}`
	renew := httptest.NewRequest(http.MethodPatch, "/v2/runs/"+run.RunID+"/lease", strings.NewReader(renewBody))
	renew.Header.Set("Content-Type", "application/json")
	renew.Header.Set("Authorization", "Bearer trace-worker-secret")
	renewRec := httptest.NewRecorder()
	router.ServeHTTP(renewRec, renew)
	if renewRec.Code != http.StatusOK {
		t.Fatalf("worker token renew status = %d body=%s", renewRec.Code, renewRec.Body.String())
	}

	releaseBody := `{"lease_token":"` + lease.LeaseToken + `"}`
	release := httptest.NewRequest(http.MethodDelete, "/v2/runs/"+run.RunID+"/lease", strings.NewReader(releaseBody))
	release.Header.Set("Content-Type", "application/json")
	release.Header.Set("Authorization", "Bearer trace-worker-secret")
	releaseRec := httptest.NewRecorder()
	router.ServeHTTP(releaseRec, release)
	if releaseRec.Code != http.StatusOK {
		t.Fatalf("worker token release status = %d body=%s", releaseRec.Code, releaseRec.Body.String())
	}
}

func TestV2WorkerTokenBypassesWorkOSGateForWorkerEndpoints(t *testing.T) {
	t.Parallel()

	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{
		Version:     "test-version",
		Runs:        service,
		Store:       mem,
		WorkerToken: "trace-worker-secret",
		WorkOS:      testWorkOSAuth(t, WorkOSAuthConfig{}),
	})

	thread, err := service.CreateThread(context.Background(), runcontrol.CreateThreadRequest{
		UserID: "user-1",
		Title:  "workos worker token",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(context.Background(), runcontrol.CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "workos worker token run",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "workos worker token run"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}

	// Without a worker token the WorkOS gate rejects the unauthenticated call.
	anonymous := httptest.NewRequest(http.MethodGet, "/v2/runs/"+run.RunID, nil)
	anonymousRec := httptest.NewRecorder()
	router.ServeHTTP(anonymousRec, anonymous)
	if anonymousRec.Code != http.StatusUnauthorized {
		t.Fatalf("anonymous status under workos = %d, want 401", anonymousRec.Code)
	}

	status := httptest.NewRequest(http.MethodGet, "/v2/runs/"+run.RunID, nil)
	status.Header.Set("Authorization", "Bearer trace-worker-secret")
	statusRec := httptest.NewRecorder()
	router.ServeHTTP(statusRec, status)
	if statusRec.Code != http.StatusOK {
		t.Fatalf("worker token status under workos = %d body=%s", statusRec.Code, statusRec.Body.String())
	}

	claim := httptest.NewRequest(http.MethodPost, "/v2/runs/"+run.RunID+"/lease", strings.NewReader(`{"worker_id":"worker-a","ttl_seconds":60}`))
	claim.Header.Set("Content-Type", "application/json")
	claim.Header.Set("Authorization", "Bearer trace-worker-secret")
	claimRec := httptest.NewRecorder()
	router.ServeHTTP(claimRec, claim)
	if claimRec.Code != http.StatusOK {
		t.Fatalf("worker token claim under workos = %d body=%s", claimRec.Code, claimRec.Body.String())
	}

	heartbeat := httptest.NewRequest(http.MethodPost, "/v2/workers/heartbeat", strings.NewReader(`{"worker_id":"worker-a","status":"busy"}`))
	heartbeat.Header.Set("Content-Type", "application/json")
	heartbeat.Header.Set("Authorization", "Bearer trace-worker-secret")
	heartbeatRec := httptest.NewRecorder()
	router.ServeHTTP(heartbeatRec, heartbeat)
	if heartbeatRec.Code != http.StatusOK {
		t.Fatalf("worker token heartbeat under workos = %d body=%s", heartbeatRec.Code, heartbeatRec.Body.String())
	}
}

func TestV2WorkerTokenReadsRunOwnerProfile(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	mem := store.NewMemoryStore()
	service := runcontrol.NewService(mem, eventbus.NewMemoryBus())
	router := NewRouter(ServerDeps{
		Version:     "test-version",
		Runs:        service,
		Store:       mem,
		WorkerToken: "trace-worker-secret",
		WorkOS:      testWorkOSAuth(t, WorkOSAuthConfig{}),
	})

	if _, err := mem.CreateUser(ctx, domain.CreateUserInput{UserID: "user-1", Role: "researcher", Status: "active"}); err != nil {
		t.Fatalf("CreateUser: %v", err)
	}
	if _, err := mem.UpdateUserProfile(ctx, domain.UpdateUserProfileInput{
		UserID: "user-1",
		Profile: domain.UserProfile{
			DisplayName:       "Ada Lovelace",
			ResearchInterests: "symbolic computation",
		},
	}); err != nil {
		t.Fatalf("UpdateUserProfile: %v", err)
	}
	thread, err := service.CreateThread(ctx, runcontrol.CreateThreadRequest{UserID: "user-1", Title: "worker profile"})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, runcontrol.CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "profile run",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "profile run"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}

	// Anonymous (no worker token) is rejected by the WorkOS gate.
	anon := httptest.NewRequest(http.MethodGet, "/v2/runs/"+run.RunID+"/user-profile", nil)
	anonRec := httptest.NewRecorder()
	router.ServeHTTP(anonRec, anon)
	if anonRec.Code != http.StatusUnauthorized {
		t.Fatalf("anonymous profile status = %d, want 401", anonRec.Code)
	}

	// The worker token resolves the run owner's profile without a WorkOS session.
	req := httptest.NewRequest(http.MethodGet, "/v2/runs/"+run.RunID+"/user-profile", nil)
	req.Header.Set("X-Ultra-Worker-Token", "trace-worker-secret")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("worker profile status = %d body=%s", rec.Code, rec.Body.String())
	}
	var resp struct {
		User struct {
			UserID string `json:"user_id"`
		} `json:"user"`
		Profile domain.UserProfile `json:"profile"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode profile: %v body=%s", err, rec.Body.String())
	}
	if resp.User.UserID != "user-1" {
		t.Fatalf("profile user = %q, want user-1", resp.User.UserID)
	}
	if resp.Profile.DisplayName != "Ada Lovelace" || resp.Profile.ResearchInterests != "symbolic computation" {
		t.Fatalf("worker-read profile = %+v, want Ada / symbolic computation", resp.Profile)
	}
}

func TestV2WorkerTokenBypassesWorkOSGateForRunEvents(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	mem := store.NewMemoryStore()
	bus := eventbus.NewMemoryBus()
	service := runcontrol.NewService(mem, bus)
	router := NewRouter(ServerDeps{
		Version:     "test-version",
		Runs:        service,
		Store:       mem,
		WorkerToken: "trace-worker-secret",
		WorkOS:      testWorkOSAuth(t, WorkOSAuthConfig{}),
	})

	thread, err := service.CreateThread(ctx, runcontrol.CreateThreadRequest{
		UserID: "user-1",
		Title:  "workos worker token run events",
	})
	if err != nil {
		t.Fatalf("CreateThread: %v", err)
	}
	run, err := service.CreateRun(ctx, runcontrol.CreateRunRequest{
		ThreadID: thread.ThreadID,
		UserID:   "user-1",
		Goal:     "workos worker token run events",
		Messages: []domain.ThreadMessage{{Role: "user", Content: "workos worker token run events"}},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	for idx := 0; idx < 3; idx++ {
		if _, err := mem.AppendRunEvent(ctx, domain.AppendRunEventInput{
			RunID:     run.RunID,
			ThreadID:  thread.ThreadID,
			EventKind: "message.delta",
			Message:   "chunk",
			Payload:   domain.JSONMap{"idx": idx},
		}); err != nil {
			t.Fatalf("AppendRunEvent %d: %v", idx, err)
		}
	}

	anonymous := httptest.NewRequest(http.MethodGet, "/v2/runs/"+run.RunID+"/events?limit=10&after_sequence=0", nil)
	anonymousRec := httptest.NewRecorder()
	router.ServeHTTP(anonymousRec, anonymous)
	if anonymousRec.Code != http.StatusUnauthorized {
		t.Fatalf("anonymous events under workos = %d, want 401", anonymousRec.Code)
	}

	wrongToken := httptest.NewRequest(http.MethodGet, "/v2/runs/"+run.RunID+"/events?limit=10&after_sequence=0", nil)
	wrongToken.Header.Set("Authorization", "Bearer wrong-secret")
	wrongTokenRec := httptest.NewRecorder()
	router.ServeHTTP(wrongTokenRec, wrongToken)
	if wrongTokenRec.Code != http.StatusUnauthorized {
		t.Fatalf("wrong worker token events under workos = %d, want 401", wrongTokenRec.Code)
	}

	req := httptest.NewRequest(http.MethodGet, "/v2/runs/"+run.RunID+"/events?limit=10&after_sequence=0", nil)
	req.Header.Set("X-Ultra-Worker-Token", "trace-worker-secret")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("worker token events under workos = %d body=%s", rec.Code, rec.Body.String())
	}

	var response runEventsResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode events: %v", err)
	}
	if response.RunID != run.RunID || response.Count != 4 {
		t.Fatalf("response run/count = %s/%d, want %s/4", response.RunID, response.Count, run.RunID)
	}
	for idx, event := range response.Events {
		if event.Sequence != int64(idx+1) {
			t.Fatalf("event %d sequence = %d, want %d", idx, event.Sequence, idx+1)
		}
	}
}
