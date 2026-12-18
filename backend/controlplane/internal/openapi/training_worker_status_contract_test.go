package openapi

import "testing"

// The worker status receipt is fenced by X-Ultra-Training-Lease only for
// review jobs (and whenever it is sent). The Python worker also posts a
// pre-lease "failed" for a queued job, so the header must not be required, and
// the worker authenticates with the worker-token security scheme.
func TestTrainingWorkerStatusContractMatchesTheServer(t *testing.T) {
	t.Parallel()
	swagger, err := GetSwagger()
	if err != nil {
		t.Fatalf("GetSwagger: %v", err)
	}
	path := swagger.Paths.Find("/v2/training/jobs/{job_id}/status")
	if path == nil || path.Patch == nil {
		t.Fatal("PATCH /v2/training/jobs/{job_id}/status is not documented")
	}
	operation := path.Patch
	lease := operation.Parameters.GetByInAndName("header", "X-Ultra-Training-Lease")
	if lease == nil || lease.Required {
		t.Fatalf("X-Ultra-Training-Lease must be documented and optional: %+v", lease)
	}
	if operation.Parameters.GetByInAndName("header", "X-Ultra-Worker-Token") != nil {
		t.Fatal("the worker token is a security scheme (header or Bearer), not a required parameter")
	}
	if operation.Security == nil || len(*operation.Security) != 1 || (*operation.Security)[0]["UltraWorkerToken"] == nil {
		t.Fatalf("status receipts must require the worker token scheme: %+v", operation.Security)
	}
	for _, code := range []string{"200", "400", "401", "404", "409"} {
		if operation.Responses.Value(code) == nil {
			t.Fatalf("status receipt response %s is not documented", code)
		}
	}
	dispatch := swagger.Components.Schemas["V2TrainingReviewPoolDispatch"]
	if dispatch == nil {
		t.Fatal("V2TrainingReviewPoolDispatch is missing")
	}
	if _, exists := dispatch.Value.Properties["confirm_launch"]; exists {
		t.Fatal("confirm_launch is not enforced by the server and must not be documented as a control")
	}
}
