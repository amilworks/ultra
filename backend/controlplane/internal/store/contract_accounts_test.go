package store

import (
	"encoding/json"
	"slices"
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

func organizationID(org domain.Organization) string { return org.OrgID }

func accountID(user domain.UserAccount) string { return user.UserID }

func workerID(worker domain.WorkerHeartbeatRecord) string { return worker.WorkerID }

var accountContract = []contractCase{
	{"an organization id is given once", func(c contract) {
		orgID := domain.NewID("org")
		created, err := c.store.CreateOrganization(c.Context(), domain.CreateOrganizationInput{
			OrgID: orgID, Name: "Allen Institute", Status: "active", Metadata: domain.JSONMap{"source": "admin_console"},
		})
		c.must(err)
		if created.OrgID != orgID || created.Name != "Allen Institute" || created.Status != "active" {
			c.Fatalf("created organization = %+v", created)
		}
		found, ok, err := c.store.GetOrganization(c.Context(), " "+orgID+" ")
		c.must(err)
		if !ok || found.OrgID != orgID || found.Metadata["source"] != "admin_console" {
			c.Fatalf("organization = %+v, %v", found, ok)
		}
		if _, ok, err := c.store.GetOrganization(c.Context(), "missing-"+orgID); err != nil || ok {
			c.Fatalf("unknown organization found = %v, %v", ok, err)
		}
		_, err = c.store.CreateOrganization(c.Context(), domain.CreateOrganizationInput{OrgID: orgID, Name: "Another"})
		c.refuses(err, ErrConflict)
	}},

	{"organizations of the same moment are listed by id", func(c contract) {
		name := domain.NewID("Institute")
		ids := make([]string, 0, 5)
		for range cap(ids) {
			org, err := c.store.CreateOrganization(c.Context(), domain.CreateOrganizationInput{OrgID: domain.NewID("org"), Name: name})
			c.must(err)
			ids = append(ids, org.OrgID)
		}
		c.sameMoment("organizations", ids)
		listed, err := c.store.ListOrganizations(c.Context(), 0, name)
		c.must(err)
		c.listsByID(idsOf(listed, organizationID), ids)
	}},

	{"an e-mail address belongs to one user", func(c contract) {
		address := domain.NewID("Ada") + "@example.org"
		user, err := c.store.CreateUser(c.Context(), domain.CreateUserInput{
			Email: address, DisplayName: "Ada Lovelace", Role: "admin", OrgID: "local-org", Metadata: domain.JSONMap{"source": "admin_console"},
		})
		c.must(err)
		if user.UserID == "" || user.Email != strings.ToLower(address) || user.Status != "active" || user.Metadata["source"] != "admin_console" {
			c.Fatalf("created user = %+v", user)
		}
		_, err = c.store.CreateUser(c.Context(), domain.CreateUserInput{Email: strings.ToUpper(address)})
		c.refuses(err, ErrConflict)
	}},

	{"a disabled user stays in the list", func(c contract) {
		user, err := c.store.CreateUser(c.Context(), domain.CreateUserInput{Email: domain.NewID("leaving") + "@example.org"})
		c.must(err)
		disabled, err := c.store.UpdateUserStatus(c.Context(), user.UserID, "disabled")
		c.must(err)
		if disabled.Status != "disabled" || !disabled.UpdatedAt.After(user.UpdatedAt) {
			c.Fatalf("disabled user = %+v, created as %+v", disabled, user)
		}
		listed, err := c.store.ListUsers(c.Context(), 10, user.Email)
		c.must(err)
		if len(listed) != 1 || listed[0].Status != "disabled" {
			c.Fatalf("users = %+v", listed)
		}
	}},

	{"users of the same moment are listed by id", func(c contract) {
		name := domain.NewID("Ada")
		ids := make([]string, 0, 5)
		for range cap(ids) {
			user, err := c.store.CreateUser(c.Context(), domain.CreateUserInput{DisplayName: name})
			c.must(err)
			ids = append(ids, user.UserID)
		}
		c.sameMoment("users", ids)
		listed, err := c.store.ListUsers(c.Context(), 0, strings.ToLower(name))
		c.must(err)
		c.listsByID(idsOf(listed, accountID), ids)
	}},

	{"a search for accounts takes % and _ literally", func(c contract) {
		suffix := domain.NewID("")
		for _, name := range []string{"cell_lab" + suffix, "cellxlab" + suffix, "50%lab" + suffix, "50 lab" + suffix} {
			_, err := c.store.CreateOrganization(c.Context(), domain.CreateOrganizationInput{OrgID: name, Name: "Lab"})
			c.must(err)
			_, err = c.store.CreateUser(c.Context(), domain.CreateUserInput{UserID: name})
			c.must(err)
		}
		for _, name := range []string{"cell_lab" + suffix, "50%lab" + suffix} {
			orgs, err := c.store.ListOrganizations(c.Context(), 10, name)
			c.must(err)
			c.lists(idsOf(orgs, organizationID), name)
			users, err := c.store.ListUsers(c.Context(), 10, name)
			c.must(err)
			c.lists(idsOf(users, accountID), name)
		}
	}},

	{"a profile leaves the other metadata alone", func(c contract) {
		user, err := c.store.CreateUser(c.Context(), domain.CreateUserInput{Metadata: domain.JSONMap{"existing": "kept"}})
		c.must(err)
		account, err := c.store.UpdateUserProfile(c.Context(), domain.UpdateUserProfileInput{
			UserID:  user.UserID,
			Profile: domain.UserProfile{DisplayName: "Grace Hopper", Title: "Rear Admiral", Institution: "US Navy", ResearchInterests: "compilers"},
		})
		c.must(err)
		if account.DisplayName != "Grace Hopper" {
			c.Fatalf("display name = %q", account.DisplayName)
		}
		stored, ok, err := c.store.GetUserByID(c.Context(), user.UserID)
		c.must(err)
		profile, err := json.Marshal(stored.Metadata["profile"])
		c.must(err)
		want := `{"display_name":"Grace Hopper","institution":"US Navy","research_interests":"compilers","title":"Rear Admiral"}`
		if !ok || stored.Metadata["existing"] != "kept" || string(profile) != want {
			c.Fatalf("user = %+v, %v", stored, ok)
		}
	}},

	{"a worker's beats keep its start", func(c contract) {
		worker := domain.NewID("worker")
		started := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
		_, err := c.store.UpsertWorkerHeartbeat(c.Context(), domain.UpsertWorkerHeartbeatInput{
			WorkerID: worker, WorkerKind: "deepagents", Status: "idle", Version: "v1",
			StartedAt: started, LastHeartbeatAt: started.Add(10 * time.Second),
		})
		c.must(err)
		for _, claimed := range []time.Time{{}, started.Add(time.Minute)} {
			beat, err := c.store.UpsertWorkerHeartbeat(c.Context(), domain.UpsertWorkerHeartbeatInput{
				WorkerID: worker, WorkerKind: "deepagents", Status: "busy", CurrentRunID: "run_123", Version: "v2",
				StartedAt: claimed, LastHeartbeatAt: started.Add(70 * time.Second), Metadata: domain.JSONMap{"active_tasks": float64(1)},
			})
			c.must(err)
			if !beat.StartedAt.Equal(started) {
				c.Fatalf("started at = %s, want %s", beat.StartedAt, started)
			}
		}
		beat, ok, err := c.store.GetWorkerHeartbeat(c.Context(), worker)
		c.must(err)
		if !ok || beat.Status != "busy" || beat.CurrentRunID != "run_123" || beat.Version != "v2" || beat.Metadata["active_tasks"] != float64(1) {
			c.Fatalf("heartbeat = %+v, %v", beat, ok)
		}
		if _, ok, err := c.store.GetWorkerHeartbeat(c.Context(), "missing-"+worker); err != nil || ok {
			c.Fatalf("unknown worker found = %v, %v", ok, err)
		}
	}},

	{"a beat that names no time is from now", func(c contract) {
		worker := domain.NewID("worker")
		sent, err := c.store.UpsertWorkerHeartbeat(c.Context(), domain.UpsertWorkerHeartbeatInput{WorkerID: worker})
		c.must(err)
		if age := sent.ReadAt.Sub(sent.LastHeartbeatAt); age < 0 || age > time.Minute || sent.StartedAt.After(sent.LastHeartbeatAt) {
			c.Errorf("a new heartbeat is %s old: %+v", age, sent)
		}
		time.Sleep(time.Millisecond)
		read, _, err := c.store.GetWorkerHeartbeat(c.Context(), worker)
		c.must(err)
		listed, err := c.store.ListWorkerHeartbeats(c.Context(), 0)
		c.must(err)
		listed = slices.DeleteFunc(listed, func(beat domain.WorkerHeartbeatRecord) bool { return beat.WorkerID != worker })
		for _, beat := range append(listed, read) {
			if !beat.LastHeartbeatAt.Equal(sent.LastHeartbeatAt) || !beat.ReadAt.After(sent.ReadAt) {
				c.Errorf("heartbeat = %+v, want that of %+v read later", beat, sent)
			}
		}
		if len(listed) != 1 {
			c.Errorf("the worker is listed %d times", len(listed))
		}
	}},

	{"heartbeats of the same moment are listed by worker", func(c contract) {
		at := time.Now()
		ids := make([]string, 0, 5)
		for range cap(ids) {
			ids = append(ids, domain.NewID("worker"))
			_, err := c.store.UpsertWorkerHeartbeat(c.Context(), domain.UpsertWorkerHeartbeatInput{
				WorkerID: ids[len(ids)-1], WorkerKind: "deepagents", Status: "idle", LastHeartbeatAt: at,
			})
			c.must(err)
		}
		listed, err := c.store.ListWorkerHeartbeats(c.Context(), 0)
		c.must(err)
		c.listsByID(only(idsOf(listed, workerID), ids), ids)
	}},

	{"linking BisQue again brings the same session back", func(c contract) {
		user := newSomeone()
		link := func(orgID string, username string) domain.BisqueCredentialRecord {
			record, err := c.store.UpsertBisqueCredential(c.Context(), domain.UpsertBisqueCredentialInput{
				UserID: user.userID, OrgID: orgID, RootURL: "https://bisque.example.org/", Username: username,
			})
			c.must(err)
			return record
		}
		first := link(user.orgID, "ada")
		c.must(c.store.DeleteBisqueCredentialBySessionID(c.Context(), first.SessionID))
		if _, ok, err := c.store.GetActiveBisqueCredentialForUser(c.Context(), user.userID, user.orgID); err != nil || ok {
			c.Fatalf("unlinked credential is active = %v, %v", ok, err)
		}

		again := link(user.orgID, "grace")
		if again.SessionID != first.SessionID || again.Username != "grace" || again.Status != "active" || !again.CreatedAt.Equal(first.CreatedAt) {
			c.Fatalf("linked again = %+v, first %+v", again, first)
		}
		if other := link(newSomeone().orgID, "ada"); other.SessionID == first.SessionID {
			c.Fatal("two organizations share a session")
		}
		active, ok, err := c.store.GetActiveBisqueCredentialForUser(c.Context(), user.userID, user.orgID)
		c.must(err)
		if !ok || active.SessionID != first.SessionID {
			c.Fatalf("active credential = %+v, %v", active, ok)
		}
	}},

	{"the tokens of a model call count once", func(c contract) {
		userID, runID := domain.NewID("user"), domain.NewID("run")
		// Early on the 6th in UTC, still the 5th where it happened.
		occurred := time.Date(2031, 4, 5, 18, 30, 0, 0, time.FixedZone("PDT", -7*60*60))
		day := time.Date(2031, 4, 6, 0, 0, 0, 0, time.UTC)
		for _, first := range []bool{true, false} {
			usage, inserted, err := c.store.RecordRunTokenUsage(c.Context(), domain.RecordRunTokenUsageInput{
				RunID: runID, UsageEventID: "model-call-1", UserID: userID, Model: "deepseek_v4",
				InputTokens: 100, OutputTokens: 20, TotalTokens: 120, OccurredAt: occurred,
			})
			c.must(err)
			if inserted != first || usage.TotalTokens != 120 {
				c.Fatalf("usage = %+v, inserted %v, want %v", usage, inserted, first)
			}
			_, finalized, err := c.store.FinalizeRunTokenUsage(c.Context(), domain.FinalizeRunTokenUsageInput{RunID: runID, CompletedAt: occurred})
			c.must(err)
			if finalized != first {
				c.Fatalf("finalized = %v, want %v", finalized, first)
			}
		}
		daily, err := c.store.ListUserTokenUsageDaily(c.Context(), userID, time.Time{})
		c.must(err)
		if len(daily) != 1 || !daily[0].Day.Equal(day) || daily[0].TotalTokens != 120 || daily[0].RunCount != 1 {
			c.Fatalf("daily usage = %+v", daily)
		}
		stats, err := c.store.GetUserTokenUsageStats(c.Context(), userID)
		c.must(err)
		if stats.InputTokens != 100 || stats.OutputTokens != 20 || stats.TotalTokens != 120 || stats.PeakDailyTotal != 120 ||
			stats.LastActiveDay == nil || !stats.LastActiveDay.Equal(day) {
			c.Fatalf("usage = %+v", stats)
		}
	}},
}
