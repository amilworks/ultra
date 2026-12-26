package store

import (
	"context"
	"errors"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// The worker of a canceled job may still be at work and report later. Its report must not bring the job
// back, and a repeated report without a result must not take the result away.
func TestDataAgentJobStaysFinished(t *testing.T) {
	t.Run("memory", func(t *testing.T) { testDataAgentJobStaysFinished(t, NewMemoryStore()) })
	t.Run("postgres", func(t *testing.T) { testDataAgentJobStaysFinished(t, appendEventTestStore(t)) })
}

func testDataAgentJobStaysFinished(t *testing.T, s interface {
	CreateDataAgentJob(context.Context, domain.CreateDataAgentJobInput) (domain.DataAgentJobRecord, error)
	UpdateDataAgentJob(context.Context, domain.UpdateDataAgentJobInput) (domain.DataAgentJobRecord, domain.DataAgentJobEventRecord, error)
	ControlDataAgentJob(context.Context, domain.ControlDataAgentJobInput) (domain.DataAgentJobRecord, domain.DataAgentJobEventRecord, error)
	GetDataAgentJobForUser(context.Context, string, string, string) (domain.DataAgentJobRecord, error)
	UpsertResource(context.Context, domain.UpsertResourceInput) (domain.ResourceRecord, error)
}) {
	ctx := t.Context()
	userID := domain.NewID("user")
	resource, err := s.UpsertResource(ctx, domain.UpsertResourceInput{ResourceID: domain.NewID("file"), OriginalName: "scan.nii", OwnerUserID: userID, Status: "active"})
	if err != nil {
		t.Fatal(err)
	}
	newJob := func() string {
		t.Helper()
		job, err := s.CreateDataAgentJob(ctx, domain.CreateDataAgentJobInput{
			JobID: domain.NewID("job"), OwnerUserID: userID, JobType: "caption_resources", ResourceIDs: []string{resource.ResourceID},
		})
		if err != nil {
			t.Fatal(err)
		}
		return job.JobID
	}
	report := func(jobID, status string, result domain.JSONMap) error {
		_, _, err := s.UpdateDataAgentJob(ctx, domain.UpdateDataAgentJobInput{JobID: jobID, OwnerUserID: userID, Status: status, OutputSummary: result})
		return err
	}
	stored := func(jobID string) domain.DataAgentJobRecord {
		t.Helper()
		job, err := s.GetDataAgentJobForUser(ctx, jobID, userID, "")
		if err != nil {
			t.Fatal(err)
		}
		return job
	}

	canceled := newJob()
	if _, _, err := s.ControlDataAgentJob(ctx, domain.ControlDataAgentJobInput{JobID: canceled, OwnerUserID: userID, Action: "cancel"}); err != nil {
		t.Fatal(err)
	}
	for _, late := range []string{"running", "succeeded"} {
		if err := report(canceled, late, nil); !errors.Is(err, ErrConflict) {
			t.Errorf("a canceled job reported as %s: err = %v, want ErrConflict", late, err)
		}
	}
	if job := stored(canceled); job.Status != "canceled" {
		t.Errorf("a canceled job is now %s", job.Status)
	}

	finished := newJob()
	if err := report(finished, "succeeded", domain.JSONMap{"captions": "7"}); err != nil {
		t.Fatal(err)
	}
	for range 2 { // the queue delivers a report more than once
		if err := report(finished, "succeeded", domain.JSONMap{}); err != nil {
			t.Errorf("a repeated report: %v", err)
		}
	}
	if job := stored(finished); job.Status != "succeeded" || job.OutputSummary["captions"] != "7" {
		t.Errorf("a finished job is now %s with result %v", job.Status, job.OutputSummary)
	}
	working := newJob()
	for _, result := range []domain.JSONMap{{"captions": "3"}, {}} {
		if err := report(working, "running", result); err != nil {
			t.Fatal(err)
		}
	}
	if job := stored(working); job.OutputSummary["captions"] != "3" {
		t.Errorf("a progress report without a result left %v", job.OutputSummary)
	}
}
