package httpapi

import (
	"context"
	"errors"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

type localBootstrapAccount struct {
	Username    string
	Password    string
	UserID      string
	DisplayName string
	Role        string
	Status      string
	OrgID       string
	Metadata    domain.JSONMap
}

const bisqueSessionCookieName = "ultra_bisque_session"

func handleAuthSession(deps ServerDeps) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if deps.WorkOS.Enabled() {
			session, err := deps.workOSSessionResponseForRequest(w, r)
			if err != nil {
				writeStoreError(w, err)
				return
			}
			writeJSON(w, http.StatusOK, session)
			return
		}
		session := devAuthSessionFromRequest(r, deps.DevAdminEnabled, deps.BisqueCredentials)
		writeJSON(w, http.StatusOK, session)
	}
}

func (deps ServerDeps) handleAccountRequest(w http.ResponseWriter, r *http.Request) {
	if deps.WorkOS.Enabled() {
		writeError(w, http.StatusForbidden, errors.New("account requests are disabled when WorkOS auth is enabled"))
		return
	}
	var payload struct {
		Name        string `json:"name"`
		Email       string `json:"email"`
		Affiliation string `json:"affiliation"`
	}
	if !decodeJSON(w, r, &payload) {
		return
	}
	name := strings.TrimSpace(payload.Name)
	email := normalizeAuthEmail(payload.Email)
	affiliation := strings.TrimSpace(payload.Affiliation)
	if name == "" || email == "" || affiliation == "" {
		writeError(w, http.StatusBadRequest, errors.New("name, email, and affiliation are required"))
		return
	}
	user, found, err := deps.Store.GetUserByEmail(r.Context(), email)
	if err != nil {
		writeStoreError(w, err)
		return
	}
	if !found {
		user, err = deps.Store.CreateUser(r.Context(), domain.CreateUserInput{
			Email:       email,
			DisplayName: name,
			Role:        "researcher",
			Status:      "pending",
			OrgID:       "local-org",
			Metadata: domain.JSONMap{
				"source":      "account_request",
				"affiliation": affiliation,
			},
		})
		if err != nil {
			if errors.Is(err, store.ErrConflict) {
				user, found, err = deps.Store.GetUserByEmail(r.Context(), email)
				if err != nil {
					writeStoreError(w, err)
					return
				}
			}
			if err != nil {
				writeStoreError(w, err)
				return
			}
		}
	}
	status := normalizeAccountStatus(user.Status)
	if status == "" {
		status = "pending"
	}
	setDevAuthCookie(w, "signed_out")
	writeJSON(w, http.StatusAccepted, map[string]any{
		"authenticated":   false,
		"provider":        deps.authProviderName(),
		"mode":            deps.authProviderName(),
		"account_status":  status,
		"account_email":   email,
		"account_user_id": user.UserID,
		"message":         accountStatusMessage(status),
	})
}

func handleAuthLogin(deps ServerDeps) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var payload struct {
			Username string `json:"username"`
			Password string `json:"password"`
		}
		if deps.WorkOS.Enabled() {
			if !decodeOptionalJSON(w, r, &payload) {
				return
			}
			if strings.TrimSpace(payload.Username) != "" || strings.TrimSpace(payload.Password) != "" {
				deps.handleWorkOSBisqueLink(w, r, payload.Username, payload.Password)
				return
			}
			deps.WorkOS.handleLogin(w, r)
			return
		}
		if !decodeJSON(w, r, &payload) {
			return
		}
		username := strings.TrimSpace(payload.Username)
		if username == "" {
			username = "local-user"
		}
		if bootstrap, ok := localBootstrapAccountForCredential(username, payload.Password); ok {
			account, err := deps.ensureLocalBootstrapAccount(r.Context(), bootstrap)
			if err != nil {
				writeStoreError(w, err)
				return
			}
			setDevAuthCookie(w, "bisque:"+bootstrap.Username)
			session := devAuthSession(bootstrap.Username, "bisque", nil, deps.DevAdminEnabled)
			applyLocalAccountToDevSession(session, account)
			session["bisque_linked"] = false
			writeJSON(w, http.StatusOK, session)
			return
		}
		if deps.BisqueCredentials != nil && strings.TrimSpace(payload.Password) != "" {
			if deps.Bisque == nil {
				writeBisqueNotConfigured(w)
				return
			}
			credentials := BisqueCredentials{
				Username: username,
				Password: payload.Password,
			}
			if err := deps.Bisque.VerifyCredentials(r.Context(), credentials); err != nil {
				setDevAuthCookie(w, "signed_out")
				writeBisqueError(w, err)
				return
			}
			account, ok := deps.enforceLocalLoginApproval(w, r, username)
			if !ok {
				return
			}
			principal := namedPrincipal(r)
			principal.UserID = firstNonEmpty(principal.UserID, devPrincipalUserID(username, "bisque"))
			sessionID, err := deps.BisqueCredentials.PutLinked(r.Context(), BisqueCredentialLinkInput{
				Credentials:    credentials,
				UserID:         principal.UserID,
				OrgID:          principal.OrgID,
				RootURL:        deps.bisqueRootURL(),
				LastVerifiedAt: domain.Now(),
				Metadata: domain.JSONMap{
					"source": "settings_link_account",
				},
			})
			if err != nil {
				writeError(w, http.StatusInternalServerError, err)
				return
			}
			setDevAuthCookie(w, "bisque_session:"+sessionID)
			session := devAuthSession(username, "bisque", nil, deps.DevAdminEnabled)
			if strings.TrimSpace(account.UserID) != "" {
				applyLocalAccountToDevSession(session, account)
			}
			session["bisque_linked"] = true
			writeJSON(w, http.StatusOK, session)
			return
		} else {
			setDevAuthCookie(w, "bisque:"+username)
		}
		writeJSON(w, http.StatusOK, devAuthSession(username, "bisque", nil, deps.DevAdminEnabled))
	}
}

func (deps ServerDeps) handleBisqueUnlink(w http.ResponseWriter, r *http.Request) {
	if deps.BisqueCredentials != nil {
		if sessionID := bisqueSessionIDFromRequest(r); sessionID != "" {
			if err := deps.BisqueCredentials.Unlink(r.Context(), sessionID); err != nil {
				writeError(w, http.StatusInternalServerError, err)
				return
			}
		}
	}
	if deps.WorkOS.Enabled() {
		clearBisqueSessionCookie(w, deps.WorkOS.cookieSecure)
		if snapshot, ok := deps.workOSAccount(w, r); ok {
			writeJSON(w, http.StatusOK, snapshot.sessionResponse())
		}
		return
	}
	setDevAuthCookie(w, "signed_out")
	writeJSON(w, http.StatusOK, map[string]any{
		"authenticated": false,
		"user":          nil,
		"bisque_linked": false,
	})
}

func handleAuthLogout(deps ServerDeps) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if deps.WorkOS.Enabled() {
			clearBisqueSessionCookie(w, deps.WorkOS.cookieSecure)
			deps.WorkOS.handleLogout(w, r)
			return
		}
		if deps.BisqueCredentials != nil {
			if sessionID := bisqueSessionIDFromRequest(r); sessionID != "" {
				deps.BisqueCredentials.Delete(sessionID)
			}
		}
		setDevAuthCookie(w, "signed_out")
		writeJSON(w, http.StatusOK, map[string]any{
			"authenticated": false,
			"user":          nil,
			"bisque_linked": false,
		})
	}
}

// localBootstrapAccounts returns the built-in dev-auth accounts. The admin
// password is read from ULTRA_CONTROL_DEV_ADMIN_PASSWORD so beta/production
// deployments can set a real credential without a code change; it defaults to
// "admin" to preserve local-dev behavior. Only the admin account carries a
// password, so it is the sole credential-loginable bootstrap account.
func localBootstrapAccounts() []localBootstrapAccount {
	adminPassword := strings.TrimSpace(os.Getenv("ULTRA_CONTROL_DEV_ADMIN_PASSWORD"))
	if adminPassword == "" {
		adminPassword = "admin"
	}
	return []localBootstrapAccount{
		{
			Username:    "admin",
			Password:    adminPassword,
			UserID:      "bisque:admin",
			DisplayName: "Admin",
			Role:        "admin",
			Status:      "active",
			OrgID:       "local-org",
			Metadata: domain.JSONMap{
				"source": "local_bootstrap",
			},
		},
		{
			Username:    "amil",
			UserID:      "bisque:amil",
			DisplayName: "amil",
			Role:        "researcher",
			Status:      "active",
			OrgID:       "local-org",
			Metadata: domain.JSONMap{
				"source": "local_bootstrap",
			},
		},
	}
}

func localBootstrapAccountForCredential(username string, password string) (localBootstrapAccount, bool) {
	username = strings.ToLower(strings.TrimSpace(username))
	password = strings.TrimSpace(password)
	if username == "" || password == "" {
		return localBootstrapAccount{}, false
	}
	for _, account := range localBootstrapAccounts() {
		if strings.EqualFold(strings.TrimSpace(account.Username), username) &&
			account.Password != "" &&
			account.Password == password {
			return account, true
		}
	}
	return localBootstrapAccount{}, false
}

func (deps ServerDeps) ensureLocalBootstrapAccounts(ctx context.Context) error {
	for _, bootstrap := range localBootstrapAccounts() {
		if _, err := deps.ensureLocalBootstrapAccount(ctx, bootstrap); err != nil {
			return err
		}
	}
	return nil
}

func (deps ServerDeps) ensureLocalBootstrapAccount(ctx context.Context, bootstrap localBootstrapAccount) (domain.UserAccount, error) {
	if account, found, err := deps.Store.GetUserByID(ctx, bootstrap.UserID); err != nil || found {
		return account, err
	}
	account, err := deps.Store.CreateUser(ctx, domain.CreateUserInput{
		UserID:      bootstrap.UserID,
		DisplayName: bootstrap.DisplayName,
		Role:        bootstrap.Role,
		Status:      bootstrap.Status,
		OrgID:       bootstrap.OrgID,
		Metadata:    bootstrap.Metadata,
	})
	if err != nil {
		if errors.Is(err, store.ErrConflict) {
			if account, found, getErr := deps.Store.GetUserByID(ctx, bootstrap.UserID); getErr != nil || found {
				return account, getErr
			}
		}
		return domain.UserAccount{}, err
	}
	return account, nil
}

func (deps ServerDeps) enforceLocalLoginApproval(w http.ResponseWriter, r *http.Request, username string) (domain.UserAccount, bool) {
	if deps.Store == nil { // no accounts, and nobody to approve them
		return domain.UserAccount{}, true
	}
	account, found, err := deps.lookupOrCreateLocalLoginAccount(r.Context(), username)
	if err != nil {
		writeStoreError(w, err)
		return domain.UserAccount{}, false
	}
	status := normalizeAccountStatus(account.Status)
	if status == "" {
		status = "pending"
	}
	if isActiveAccount(account) {
		return account, true
	}
	setDevAuthCookie(w, "signed_out")
	writeJSON(w, http.StatusForbidden, map[string]any{
		"authenticated":   false,
		"provider":        "local",
		"mode":            "local",
		"account_status":  status,
		"account_email":   account.Email,
		"account_user_id": account.UserID,
		"message":         accountStatusMessage(status),
		"pending_created": !found,
	})
	return domain.UserAccount{}, false
}

func (deps ServerDeps) lookupOrCreateLocalLoginAccount(ctx context.Context, username string) (domain.UserAccount, bool, error) {
	normalizedUsername := strings.TrimSpace(username)
	email := normalizeAuthEmail(normalizedUsername)
	if email != "" {
		if account, found, err := deps.Store.GetUserByEmail(ctx, email); err != nil || found {
			return account, found, err
		}
	}
	userID := devPrincipalUserID(normalizedUsername, "bisque")
	if account, found, err := deps.Store.GetUserByID(ctx, userID); err != nil || found {
		return account, found, err
	}
	input := domain.CreateUserInput{
		UserID:      userID,
		DisplayName: normalizedUsername,
		Role:        "researcher",
		Status:      "pending",
		OrgID:       "local-org",
		Metadata: domain.JSONMap{
			"source": "bisque_login",
		},
	}
	if email != "" {
		input.Email = email
	}
	account, err := deps.Store.CreateUser(ctx, input)
	if err != nil {
		if errors.Is(err, store.ErrConflict) {
			if email != "" {
				if account, found, getErr := deps.Store.GetUserByEmail(ctx, email); getErr != nil || found {
					return account, found, getErr
				}
			}
			return deps.Store.GetUserByID(ctx, userID)
		}
		return domain.UserAccount{}, false, err
	}
	return account, false, nil
}

func devAuthSessionFromRequest(r *http.Request, adminEnabled bool, credentials *BisqueCredentialStore) map[string]any {
	cookie, err := r.Cookie("ultra_dev_auth")
	if err == nil {
		value := strings.TrimSpace(cookie.Value)
		if decoded, decodeErr := url.QueryUnescape(value); decodeErr == nil {
			value = decoded
		}
		if value == "signed_out" {
			return map[string]any{
				"authenticated": false,
				"user":          nil,
				"bisque_linked": false,
			}
		}
		if sessionID, ok := strings.CutPrefix(value, "bisque_session:"); ok {
			sessionID = strings.TrimSpace(sessionID)
			if credentials != nil {
				if linked, found, _ := credentials.GetWithContext(r.Context(), sessionID); found {
					username := strings.TrimSpace(linked.Username)
					if username == "" {
						username = "local-user"
					}
					session := devAuthSession(username, "bisque", nil, adminEnabled)
					session["bisque_linked"] = true
					return session
				}
			}
			return map[string]any{
				"authenticated": false,
				"user":          nil,
				"bisque_linked": false,
			}
		}
		if username, ok := strings.CutPrefix(value, "bisque:"); ok {
			username = strings.TrimSpace(username)
			if username == "" {
				username = "local-user"
			}
			return devAuthSession(username, "bisque", nil, adminEnabled)
		}
	}
	return devAuthSession("Guest", "guest", map[string]any{
		"name":        "Guest",
		"email":       "",
		"affiliation": "",
	}, adminEnabled)
}

func bisqueSessionIDFromRequest(r *http.Request) string {
	if sessionID := cookieValueFromRequest(r, bisqueSessionCookieName); sessionID != "" {
		return sessionID
	}
	cookie, err := r.Cookie("ultra_dev_auth")
	if err != nil {
		return ""
	}
	value := strings.TrimSpace(cookie.Value)
	if decoded, decodeErr := url.QueryUnescape(value); decodeErr == nil {
		value = decoded
	}
	sessionID, ok := strings.CutPrefix(value, "bisque_session:")
	if !ok {
		return ""
	}
	return strings.TrimSpace(sessionID)
}

func (deps ServerDeps) hasLinkedBisqueSession(r *http.Request, principal requestPrincipal) bool {
	if deps.BisqueCredentials == nil {
		return false
	}
	if sessionID := bisqueSessionIDFromRequest(r); sessionID != "" {
		if _, found, err := deps.BisqueCredentials.GetWithContext(r.Context(), sessionID); found && err == nil {
			return true
		}
	}
	// Linked status is a durable property of the account, not the session
	// cookie: a user who linked BisQue stays linked after the cookie expires.
	if strings.TrimSpace(principal.UserID) == "" {
		return false
	}
	_, _, ok := deps.BisqueCredentials.ResolveLinkedSessionForUser(r.Context(), principal.UserID, principal.OrgID)
	return ok
}

func devAuthSession(username string, mode string, guestProfile map[string]any, adminEnabled bool) map[string]any {
	role := "researcher"
	if adminEnabled {
		role = "admin"
	}
	session := map[string]any{
		"authenticated": true,
		"username":      username,
		"user": map[string]any{
			"id":       devPrincipalUserID(username, mode),
			"username": username,
			"org_id":   "local-org",
			"role":     role,
		},
		"mode":          mode,
		"is_admin":      adminEnabled,
		"bisque_linked": false,
	}
	if guestProfile != nil {
		session["guest_profile"] = guestProfile
	}
	return session
}

func applyLocalAccountToDevSession(session map[string]any, account domain.UserAccount) {
	role := strings.TrimSpace(account.Role)
	if role == "" {
		role = "researcher"
	}
	session["is_admin"] = strings.EqualFold(role, "admin")
	if user, ok := session["user"].(map[string]any); ok {
		if userID := strings.TrimSpace(account.UserID); userID != "" {
			user["id"] = userID
		}
		if orgID := strings.TrimSpace(account.OrgID); orgID != "" {
			user["org_id"] = orgID
		}
		user["role"] = role
	}
}

func setDevAuthCookie(w http.ResponseWriter, value string) {
	http.SetCookie(w, &http.Cookie{
		Name:     "ultra_dev_auth",
		Value:    url.QueryEscape(value),
		Path:     "/",
		SameSite: http.SameSiteLaxMode,
		MaxAge:   int((24 * time.Hour).Seconds()),
	})
}

func setBisqueSessionCookie(w http.ResponseWriter, sessionID string, secure bool) {
	http.SetCookie(w, &http.Cookie{
		Name:     bisqueSessionCookieName,
		Value:    url.QueryEscape(strings.TrimSpace(sessionID)),
		Path:     "/",
		HttpOnly: true,
		Secure:   secure,
		SameSite: http.SameSiteLaxMode,
		MaxAge:   int((30 * 24 * time.Hour).Seconds()),
	})
}

func clearBisqueSessionCookie(w http.ResponseWriter, secure bool) {
	http.SetCookie(w, &http.Cookie{
		Name:     bisqueSessionCookieName,
		Value:    "",
		Path:     "/",
		HttpOnly: true,
		Secure:   secure,
		SameSite: http.SameSiteLaxMode,
		MaxAge:   -1,
	})
}

func cookieValueFromRequest(r *http.Request, name string) string {
	cookie, err := r.Cookie(name)
	if err != nil {
		return ""
	}
	value := strings.TrimSpace(cookie.Value)
	if decoded, decodeErr := url.QueryUnescape(value); decodeErr == nil {
		value = decoded
	}
	return strings.TrimSpace(value)
}
