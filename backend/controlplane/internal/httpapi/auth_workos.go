package httpapi

import (
	"context"
	"errors"
	"net/http"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/store"
)

func (deps ServerDeps) handleWorkOSCallback(w http.ResponseWriter, r *http.Request) {
	if !deps.WorkOS.Enabled() {
		writeError(w, http.StatusNotFound, errors.New("WorkOS auth is not configured"))
		return
	}
	deps.WorkOS.handleCallback(w, r)
}

func (deps ServerDeps) handleWorkOSBisqueLink(w http.ResponseWriter, r *http.Request, username string, password string) {
	username = strings.TrimSpace(username)
	if username == "" || password == "" {
		writeError(w, http.StatusBadRequest, errors.New("BisQue username and password are required"))
		return
	}
	snapshot, ok := deps.workOSAccount(w, r)
	if !ok {
		return
	}
	if deps.BisqueCredentials == nil {
		writeError(w, http.StatusInternalServerError, errors.New("BisQue credential store is not configured"))
		return
	}
	credentials := BisqueCredentials{Username: username, Password: password}
	if deps.Bisque == nil {
		writeBisqueNotConfigured(w)
		return
	}
	if err := deps.Bisque.VerifyCredentials(r.Context(), credentials); err != nil {
		writeBisqueError(w, err)
		return
	}
	sessionID, err := deps.BisqueCredentials.PutLinked(r.Context(), BisqueCredentialLinkInput{
		Credentials:    credentials,
		UserID:         snapshot.Principal.UserID,
		OrgID:          snapshot.Principal.OrgID,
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
	setBisqueSessionCookie(w, sessionID, deps.WorkOS.cookieSecure)
	session := snapshot.sessionResponse()
	session["bisque_linked"] = true
	writeJSON(w, http.StatusOK, session)
}

func (deps ServerDeps) workOSSessionResponseForRequest(w http.ResponseWriter, r *http.Request) (map[string]any, error) {
	snapshot, authenticated := deps.WorkOS.authenticateRequest(w, r)
	if !authenticated {
		return map[string]any{
			"authenticated": false,
			"user":          nil,
			"mode":          "workos",
			"provider":      "workos",
			"bisque_linked": false,
		}, nil
	}
	resolvedSnapshot, account, approved, err := deps.resolveWorkOSAccount(r.Context(), snapshot)
	if err != nil {
		return nil, err
	}
	if !approved {
		return workOSAccountDeniedResponse(snapshot, account), nil
	}
	session := resolvedSnapshot.sessionResponse()
	session["bisque_linked"] = deps.hasLinkedBisqueSession(r, resolvedSnapshot.Principal)
	return session, nil
}

func (deps ServerDeps) resolveWorkOSAccount(ctx context.Context, snapshot workOSSessionSnapshot) (workOSSessionSnapshot, domain.UserAccount, bool, error) {
	account, found, err := deps.Store.GetUserByID(ctx, snapshot.Principal.UserID)
	if err != nil {
		return snapshot, domain.UserAccount{}, false, err
	}
	if !found && strings.TrimSpace(snapshot.Email) != "" {
		account, found, err = deps.Store.GetUserByEmail(ctx, snapshot.Email)
		if err != nil {
			return snapshot, domain.UserAccount{}, false, err
		}
	}
	if !found {
		account, err = deps.Store.CreateUser(ctx, domain.CreateUserInput{
			UserID:      snapshot.Principal.UserID,
			Email:       snapshot.Email,
			DisplayName: workOSDisplayName(snapshot),
			Role:        "researcher",
			Status:      "active",
			OrgID:       snapshot.Principal.OrgID,
			Metadata: domain.JSONMap{
				"source":       "workos_authkit",
				"workos_id":    snapshot.UserID,
				"workos_email": snapshot.Email,
			},
		})
		if err != nil {
			if errors.Is(err, store.ErrConflict) {
				account, found, err = deps.Store.GetUserByID(ctx, snapshot.Principal.UserID)
				if err == nil && !found && strings.TrimSpace(snapshot.Email) != "" {
					account, found, err = deps.Store.GetUserByEmail(ctx, snapshot.Email)
				}
				if err == nil && found {
					return deps.applyAdminEmailOverride(applyUltraAccountToWorkOSSnapshot(snapshot, account)), account, isActiveAccount(account), nil
				}
			}
			return snapshot, domain.UserAccount{}, false, err
		}
	}
	resolved := deps.applyAdminEmailOverride(applyUltraAccountToWorkOSSnapshot(snapshot, account))
	return resolved, account, isActiveAccount(account), nil
}

// applyAdminEmailOverride makes the ULTRA_CONTROL_ADMIN_EMAILS allowlist the
// final authority on the admin role, winning over the stored account role. This
// is the bootstrap path: a fresh WorkOS account is created with role
// "researcher" and there is no in-app role editor, so without this an operator
// could never get the first admin into the console.
func (deps ServerDeps) applyAdminEmailOverride(snapshot workOSSessionSnapshot) workOSSessionSnapshot {
	if deps.WorkOS.isAdminEmail(snapshot.Email) {
		snapshot.Principal.Role = "admin"
	}
	return snapshot
}

func applyUltraAccountToWorkOSSnapshot(snapshot workOSSessionSnapshot, account domain.UserAccount) workOSSessionSnapshot {
	snapshot.Principal.UserID = firstNonEmpty(strings.TrimSpace(account.UserID), snapshot.Principal.UserID)
	snapshot.Principal.OrgID = firstNonEmpty(strings.TrimSpace(account.OrgID), snapshot.Principal.OrgID)
	snapshot.Principal.Role = firstNonEmpty(strings.TrimSpace(account.Role), snapshot.Principal.Role, "researcher")
	snapshot.AccountStatus = normalizeAccountStatus(account.Status)
	if email := normalizeAuthEmail(account.Email); email != "" {
		snapshot.Email = email
	}
	if displayName := strings.TrimSpace(account.DisplayName); displayName != "" && snapshot.FirstName == "" && snapshot.LastName == "" {
		snapshot.FirstName = displayName
	}
	return snapshot
}

func workOSAccountDeniedResponse(snapshot workOSSessionSnapshot, account domain.UserAccount) map[string]any {
	status := normalizeAccountStatus(account.Status)
	if status == "" {
		status = "pending"
	}
	email := firstNonEmpty(normalizeAuthEmail(account.Email), normalizeAuthEmail(snapshot.Email))
	userID := firstNonEmpty(strings.TrimSpace(account.UserID), snapshot.Principal.UserID)
	return map[string]any{
		"authenticated":   false,
		"user":            nil,
		"mode":            "workos",
		"provider":        "workos",
		"bisque_linked":   false,
		"account_status":  status,
		"account_email":   email,
		"account_user_id": userID,
		"message":         accountStatusMessage(status),
	}
}

func isActiveAccount(account domain.UserAccount) bool {
	return normalizeAccountStatus(account.Status) == "active"
}

func normalizeAccountStatus(status string) string {
	return strings.ToLower(strings.TrimSpace(status))
}

func normalizeAuthEmail(email string) string {
	return strings.ToLower(strings.TrimSpace(email))
}

func accountStatusMessage(status string) string {
	switch normalizeAccountStatus(status) {
	case "active":
		return "Your account is approved."
	case "disabled":
		return "Your account has been disabled. Contact an administrator for access."
	case "rejected":
		return "Your account request was not approved. Contact an administrator for details."
	default:
		return "Your account request is pending administrator approval."
	}
}

func workOSDisplayName(snapshot workOSSessionSnapshot) string {
	return strings.TrimSpace(strings.Join([]string{snapshot.FirstName, snapshot.LastName}, " "))
}

func (deps ServerDeps) authProviderName() string {
	if deps.WorkOS.Enabled() {
		return "workos"
	}
	return "local"
}
