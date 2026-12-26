package openapi_test

import "testing"

func TestImageChannelContract(t *testing.T) {
	t.Parallel()

	document := apiDocument(t)
	for path, requiredParams := range map[string][]string{
		"/v2/uploads/{file_id}/slice":                                  {"axis", "x", "y", "z", "level", "c", "channel", "channels", "channel_colors", "cache_key", "t", "time", "timepoint"},
		"/v2/uploads/{file_id}/tiles/{axis}/{level}/{tile_x}/{tile_y}": {"size", "c", "channel", "channels", "channel_colors", "cache_key"},
		"/v2/uploads/{file_id}/atlas":                                  {"t", "level", "grid_rows", "grid_cols", "scale", "c", "channel", "channels", "channel_colors"},
	} {
		operation := document.Paths.Find(path).Get
		for _, name := range requiredParams {
			if operation.Parameters.GetByInAndName("query", name) == nil {
				t.Errorf("%s missing query parameter %q", path, name)
			}
		}
		if operation.Responses.Value("422") == nil {
			t.Errorf("%s missing 422 response", path)
		}
		if operation.Responses.Value("404") == nil {
			t.Errorf("%s missing authorization-safe 404 response", path)
		}
	}
	for _, path := range []string{
		"/v2/uploads/{file_id}/slice",
		"/v2/uploads/{file_id}/tiles/{axis}/{level}/{tile_x}/{tile_y}",
		"/v2/uploads/{file_id}/atlas",
	} {
		response := document.Paths.Find(path).Get.Responses.Value("200")
		if response == nil || response.Value == nil || response.Value.Content.Get("image/png") == nil {
			t.Errorf("%s 200 response is not image/png", path)
		}
	}

	tileOperation := document.Paths.Find("/v2/uploads/{file_id}/tiles/{axis}/{level}/{tile_x}/{tile_y}").Get
	tileAxis := tileOperation.Parameters.GetByInAndName("path", "axis").Schema.Value
	if len(tileAxis.Enum) != 1 || tileAxis.Enum[0] != "z" {
		t.Fatalf("tile axis enum = %v, want [z]", tileAxis.Enum)
	}
	sizeSchema := tileOperation.Parameters.GetByInAndName("query", "size").Schema.Value
	if sizeSchema.Max == nil || *sizeSchema.Max != 1024 {
		t.Fatalf("tile size maximum = %v, want 1024", sizeSchema.Max)
	}
}

func TestImageAliasesMediaAndStatusTruth(t *testing.T) {
	t.Parallel()

	document := apiDocument(t)
	for path, aliases := range map[string][]string{
		"/v2/uploads/{file_id}/scalar-volume": {"c", "channel", "t", "time", "timepoint"},
		"/v2/uploads/{file_id}/histogram":     {"c", "channel", "channels", "t", "time", "timepoint"},
	} {
		operation := document.Paths.Find(path).Get
		for _, alias := range aliases {
			if operation.Parameters.GetByInAndName("query", alias) == nil {
				t.Errorf("%s missing selector alias %q", path, alias)
			}
		}
	}

	for path, mediaTypes := range map[string][]string{
		"/v2/uploads/{file_id}/preview":     {"image/png", "image/jpeg"},
		"/v2/uploads/{file_id}/display":     {"image/png", "image/jpeg"},
		"/v2/uploads/{file_id}/slice":       {"image/png", "image/jpeg"},
		"/v2/resources/{file_id}/thumbnail": {"image/png"},
	} {
		response := document.Paths.Find(path).Get.Responses.Value("200")
		for _, mediaType := range mediaTypes {
			if response == nil || response.Value == nil || response.Value.Content.Get(mediaType) == nil {
				t.Errorf("%s 200 response is missing %s", path, mediaType)
			}
		}
		for _, status := range []string{"404", "422"} {
			if document.Paths.Find(path).Get.Responses.Value(status) == nil {
				t.Errorf("%s missing %s response", path, status)
			}
		}
	}

	for path, statuses := range map[string][]string{
		"/v2/uploads/{file_id}/scalar-volume": {"400", "404", "415", "422", "502", "503"},
		"/v2/uploads/{file_id}/histogram":     {"400", "404", "415", "422", "502"},
	} {
		for _, status := range statuses {
			if document.Paths.Find(path).Get.Responses.Value(status) == nil {
				t.Errorf("%s missing truthful status %s", path, status)
			}
		}
	}
	if document.Paths.Find("/v2/uploads/{file_id}/scalar-volume").Get.Responses.Value("501") != nil {
		t.Error("scalar-volume advertises unreachable 501 response")
	}
	for path, status := range map[string]string{
		"/v2/uploads/{file_id}/slice":  "400",
		"/v2/uploads/{file_id}/viewer": "503",
	} {
		if document.Paths.Find(path).Get.Responses.Value(status) == nil {
			t.Errorf("%s missing truthful status %s", path, status)
		}
	}
	if document.Paths.Find("/v2/uploads/{file_id}/slice").Get.Responses.Value("500") == nil {
		t.Error("slice responses omit runtime upstream 500")
	}
	for _, path := range []string{
		"/v2/uploads/{file_id}/preview",
		"/v2/uploads/{file_id}/display",
	} {
		if document.Paths.Find(path).Get.Responses.Value("206") == nil {
			t.Errorf("%s missing range response 206", path)
		}
		for _, status := range []string{"200", "206"} {
			response := document.Paths.Find(path).Get.Responses.Value(status)
			if response == nil || response.Value == nil || response.Value.Content.Get("*/*") == nil {
				t.Errorf("%s %s response is missing wildcard binary media coverage", path, status)
			}
		}
	}
	scalarResponse := document.Paths.Find("/v2/uploads/{file_id}/scalar-volume").Get.Responses.Value("200")
	if scalarResponse == nil || scalarResponse.Value == nil || scalarResponse.Value.Headers["x-volume-time-count"] == nil {
		t.Error("scalar-volume 200 response omits required x-volume-time-count header")
	}
	if document.Paths.Find("/v2/uploads/{file_id}/display").Get.Parameters.GetByInAndName("query", "cache_key") == nil {
		t.Error("display parameters omit runtime cache_key")
	}
}

func TestPyramidDerivationContract(t *testing.T) {
	t.Parallel()

	document := apiDocument(t)
	item := document.Paths.Find("/v2/uploads/{file_id}/derive-pyramid")
	if item == nil || item.Post == nil {
		t.Fatal("the document is missing POST /v2/uploads/{file_id}/derive-pyramid")
	}
	response := item.Post.Responses.Value("202")
	if response == nil || response.Value == nil || response.Value.Content.Get("application/json") == nil {
		t.Fatal("derive-pyramid 202 response is missing application/json")
	}
	for _, status := range []string{"422", "502"} {
		if item.Post.Responses.Value(status) == nil {
			t.Fatalf("derive-pyramid responses omit runtime %s", status)
		}
	}
	notConfigured := item.Post.Responses.Value("501")
	if notConfigured == nil || notConfigured.Value == nil {
		t.Fatal("derive-pyramid responses omit 501")
	}
	schema := notConfigured.Value.Content.Get("application/json")
	if schema == nil || schema.Schema == nil || schema.Schema.Ref != "#/components/schemas/V2NotConfiguredResponse" {
		t.Fatalf("derive-pyramid 501 schema = %#v, want V2NotConfiguredResponse", schema)
	}
}
