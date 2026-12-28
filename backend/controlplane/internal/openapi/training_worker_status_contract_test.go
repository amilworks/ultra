package openapi_test

import "testing"

// A worker reports under the lease that it holds. Before it takes a job it can
// only say why it does not: with an event and the status "failed".
func TestTrainingWorkerRoutesDocumentTheLease(t *testing.T) {
	t.Parallel()
	document := apiDocument(t)
	for route, required := range map[string]bool{
		"events": false, "status": false,
		"benchmark-result": true, "gold-result": true, "status-result": true,
	} {
		path := document.Paths.Find("/v2/training/jobs/{job_id}/" + route)
		operation, parameters := path.Post, path.Parameters
		if route == "status" {
			operation, parameters = path.Patch, path.Patch.Parameters
		}
		lease := parameters.GetByInAndName("header", "X-Ultra-Training-Lease")
		if lease == nil || lease.Required != required {
			t.Errorf("%s: X-Ultra-Training-Lease = %+v, want required: %t", route, lease, required)
		}
		if operation.Responses.Value("409") == nil {
			t.Errorf("%s: the answer to a worker without the lease is not documented", route)
		}
	}
}

// The worker authenticates with the worker-token security scheme.
func TestTrainingWorkerStatusContractMatchesTheServer(t *testing.T) {
	t.Parallel()
	document := apiDocument(t)
	path := document.Paths.Find("/v2/training/jobs/{job_id}/status")
	if path == nil || path.Patch == nil {
		t.Fatal("PATCH /v2/training/jobs/{job_id}/status is not documented")
	}
	operation := path.Patch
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
	dispatch := document.Components.Schemas["V2TrainingReviewPoolDispatch"]
	if dispatch == nil {
		t.Fatal("V2TrainingReviewPoolDispatch is missing")
	}
	if _, exists := dispatch.Value.Properties["confirm_launch"]; exists {
		t.Fatal("confirm_launch is not enforced by the server and must not be documented as a control")
	}
}
