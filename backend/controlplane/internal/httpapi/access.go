package httpapi

import (
	"context"
	"crypto/subtle"
	"errors"
	"net/http"
	"strings"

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

// runForWorkerOrUser loads a run for a worker, or for the user it belongs to. When there is
// none, it answers the request.
func (deps ServerDeps) runForWorkerOrUser(w http.ResponseWriter, r *http.Request, runID string) (domain.RunRecord, bool) {
	by := callerFromRequest(r)
	var run domain.RunRecord
	var err error
	if by.worker {
		run, err = deps.Store.GetRun(r.Context(), runID)
	} else {
		run, err = deps.Store.GetRunForUser(r.Context(), runID, by.UserID)
	}
	if err != nil {
		writeStoreError(w, err)
		return domain.RunRecord{}, false
	}
	return run, true
}
