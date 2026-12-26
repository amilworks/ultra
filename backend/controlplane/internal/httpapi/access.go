package httpapi

import (
	"context"
	"crypto/subtle"
	"errors"
	"net/http"
	"net/url"
	"strings"
	"unicode"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// access says who may call a route.
type access uint8

const (
	user   access = 1 << iota // whoever is signed in
	admin                     // whoever is signed in and has the admin role
	worker                    // a process that has the worker token
)

// caller is who makes a request: an account, or a worker on behalf of the account it names.
type caller struct {
	requestPrincipal
	worker bool
}

type callerContextKey struct{}

// allow lets these callers through and puts the one who asks into the request's context. A
// request with a worker token is a worker's and nobody else's: one with a wrong token ends
// here, whoever is signed in. Where no token is configured, as in development, there are no
// workers to tell apart and their routes are open to users.
func (deps ServerDeps) allow(who access) func(http.Handler) http.Handler {
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			token := workerTokenFromRequest(r)
			by := caller{worker: token != ""}
			switch {
			case by.worker && !deps.isWorkerToken(token):
				writeError(w, http.StatusUnauthorized, errors.New("invalid worker token"))
				return
			case by.worker && who&worker == 0:
				writeError(w, http.StatusUnauthorized, errors.New("worker credential is not authorized for this endpoint"))
				return
			case by.worker:
				by.requestPrincipal = namedPrincipal(r)
			case who == worker && deps.WorkerToken != "":
				writeError(w, http.StatusUnauthorized, errors.New("worker credentials required"))
				return
			default:
				var signedIn bool
				if by.requestPrincipal, signedIn = deps.signedInPrincipal(w, r); !signedIn {
					return
				}
				if who&admin != 0 && !deps.isAdmin(by.requestPrincipal) {
					writeError(w, http.StatusForbidden, errors.New("admin role required"))
					return
				}
			}
			next.ServeHTTP(w, r.WithContext(context.WithValue(r.Context(), callerContextKey{}, by)))
		})
	}
}

// callerFromRequest is who allow let through. On a public route that is nobody.
func callerFromRequest(r *http.Request) caller {
	by, _ := r.Context().Value(callerContextKey{}).(caller)
	return by
}

// principalFromRequest is the account whose data the request may reach.
func principalFromRequest(r *http.Request) requestPrincipal {
	return callerFromRequest(r).requestPrincipal
}

func workerTokenFromRequest(r *http.Request) string {
	if token := strings.TrimSpace(r.Header.Get("X-Ultra-Worker-Token")); token != "" {
		return token
	}
	authorization := strings.TrimSpace(r.Header.Get("Authorization"))
	const bearerPrefix = "bearer "
	if len(authorization) > len(bearerPrefix) && strings.EqualFold(authorization[:len(bearerPrefix)], bearerPrefix) {
		return strings.TrimSpace(authorization[len(bearerPrefix):])
	}
	return ""
}

func (deps ServerDeps) isWorkerToken(token string) bool {
	return deps.WorkerToken != "" && subtle.ConstantTimeCompare([]byte(token), []byte(deps.WorkerToken)) == 1
}

// isAdmin reports whether an account may do what takes an admin. With local sign-in every
// account may.
func (deps ServerDeps) isAdmin(principal requestPrincipal) bool {
	return !deps.WorkOS.Enabled() || strings.EqualFold(principal.Role, "admin")
}

// signedInPrincipal finds the account that makes a request. When there is none that may come
// in, it answers the request itself.
func (deps ServerDeps) signedInPrincipal(w http.ResponseWriter, r *http.Request) (requestPrincipal, bool) {
	if !deps.WorkOS.Enabled() {
		return deps.localPrincipal(r), true
	}
	session, ok := deps.workOSAccount(w, r)
	return session.Principal, ok
}

// workOSAccount finds the approved account of a WorkOS session, or answers the request.
func (deps ServerDeps) workOSAccount(w http.ResponseWriter, r *http.Request) (workOSSessionSnapshot, bool) {
	snapshot, authenticated := deps.WorkOS.authenticateRequest(w, r)
	if !authenticated {
		writeError(w, http.StatusUnauthorized, errors.New("authentication required"))
		return workOSSessionSnapshot{}, false
	}
	resolved, account, approved, err := deps.resolveWorkOSAccount(r.Context(), snapshot)
	if err != nil {
		writeStoreError(w, err)
		return workOSSessionSnapshot{}, false
	}
	if !approved {
		writeJSON(w, http.StatusForbidden, workOSAccountDeniedResponse(snapshot, account))
		return workOSSessionSnapshot{}, false
	}
	return resolved, true
}

// localPrincipal is who asks with local sign-in: the user the headers name, or the one who
// signed in with the development form, or "local-user".
func (deps ServerDeps) localPrincipal(r *http.Request) requestPrincipal {
	principal := namedPrincipal(r)
	if principal.UserID == "" {
		signedIn, _ := deps.devCookiePrincipalUserID(r)
		principal.UserID = firstNonEmpty(signedIn, "local-user")
	}
	return principal
}

// namedPrincipal is the account that the headers name. Only a worker, and with local sign-in
// anybody, may name one.
func namedPrincipal(r *http.Request) requestPrincipal {
	return requestPrincipal{
		UserID: strings.TrimSpace(r.Header.Get("X-Ultra-User-Id")),
		OrgID:  firstNonEmpty(strings.TrimSpace(r.Header.Get("X-Ultra-Org-Id")), "local-org"),
		Role:   firstNonEmpty(strings.TrimSpace(r.Header.Get("X-Ultra-Role")), "researcher"),
	}
}

type requestPrincipal struct {
	UserID string
	OrgID  string
	Role   string
}

func (p requestPrincipal) record() principalRecord {
	return principalRecord{
		UserID: p.UserID,
		OrgID:  p.OrgID,
		Role:   p.Role,
	}
}

func (deps ServerDeps) devCookiePrincipalUserID(r *http.Request) (string, bool) {
	cookie, err := r.Cookie("ultra_dev_auth")
	if err != nil {
		return "", false
	}
	value := strings.TrimSpace(cookie.Value)
	if decoded, decodeErr := url.QueryUnescape(value); decodeErr == nil {
		value = decoded
	}
	if value == "" || value == "signed_out" {
		return "", false
	}
	if username, ok := strings.CutPrefix(value, "bisque:"); ok {
		return devPrincipalUserID(username, "bisque"), true
	}
	if sessionID, ok := strings.CutPrefix(value, "bisque_session:"); ok {
		sessionID = strings.TrimSpace(sessionID)
		if deps.BisqueCredentials == nil || sessionID == "" {
			return "", false
		}
		credentials, found, err := deps.BisqueCredentials.GetWithContext(r.Context(), sessionID)
		if err != nil || !found {
			return "", false
		}
		return devPrincipalUserID(credentials.Username, "bisque"), true
	}
	return "", false
}

func devPrincipalUserID(username string, mode string) string {
	if mode == "bisque" {
		return "bisque:" + devPrincipalIDSegment(username, "local-user")
	}
	return "local-user"
}

func devPrincipalIDSegment(value string, fallback string) string {
	value = strings.ToLower(strings.TrimSpace(value))
	if value == "" {
		value = strings.ToLower(strings.TrimSpace(fallback))
	}
	var b strings.Builder
	lastDash := false
	for _, r := range value {
		switch {
		case unicode.IsLetter(r), unicode.IsDigit(r), r == '_', r == '.', r == '@':
			b.WriteRune(r)
			lastDash = false
		case r == '-' || unicode.IsSpace(r):
			if !lastDash && b.Len() > 0 {
				b.WriteRune('-')
				lastDash = true
			}
		}
	}
	segment := strings.Trim(b.String(), "-")
	if segment == "" {
		return "local-user"
	}
	return segment
}

func metadataWithPrincipal(metadata domain.JSONMap, principal requestPrincipal) domain.JSONMap {
	merged := domain.JSONMap{}
	for key, value := range metadata {
		merged[key] = value
	}
	merged["principal"] = domain.JSONMap{
		"user_id": principal.UserID,
		"org_id":  principal.OrgID,
		"role":    principal.Role,
	}
	merged["principal_user_id"] = principal.UserID
	merged["org_id"] = principal.OrgID
	merged["principal_role"] = principal.Role
	return merged
}
