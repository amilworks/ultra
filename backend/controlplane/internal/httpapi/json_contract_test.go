package httpapi

import (
	"encoding/json"
	"maps"
	"testing"
)

// withoutEachKey calls check once for every key in a document, while the key is missing.
func withoutEachKey(value any, check func(key string)) {
	switch value := value.(type) {
	case map[string]any:
		for key, item := range maps.Clone(value) {
			delete(value, key)
			check(key)
			value[key] = item
			withoutEachKey(item, check)
		}
	case []any:
		for _, item := range value {
			withoutEachKey(item, check)
		}
	}
}

func TestReadJSONObjectRefusesWhatIsNotSaid(t *testing.T) {
	t.Parallel()

	type evidence struct {
		Method   string  `json:"method"`
		Value    float64 `json:"value"`
		Channel  int     `json:"channel"`
		Planes   []int   `json:"planes"`
		Revision *int    `json:"revision,omitempty"`
	}
	const complete = `{"method":"otsu","value":0,"channel":0,"planes":[0,4]}`
	tests := []struct {
		name, document string
		read, exact    bool
	}{
		{"complete", complete, true, true},
		{"with an optional key", `{"method":"otsu","value":0,"channel":0,"planes":[],"revision":3}`, true, true},
		{"with another key", `{"method":"otsu","value":0,"channel":0,"planes":[0],"note":null}`, true, false},
		{"a whole number written as a fraction", `{"method":"otsu","value":1.5e3,"channel":2.0,"planes":[0]}`, true, true},
		{"without its value", `{"method":"otsu","channel":0,"planes":[0]}`, false, false},
		{"in other letters", `{"method":"otsu","Value":0,"channel":0,"planes":[0]}`, false, false},
		{"with a null", `{"method":"otsu","value":null,"channel":0,"planes":[0]}`, false, false},
		{"with a null in a list", `{"method":"otsu","value":0,"channel":0,"planes":[null,4]}`, false, false},
		{"with an optional null", `{"method":"otsu","value":0,"channel":0,"planes":[0],"revision":null}`, false, false},
		{"with a text for a number", `{"method":"otsu","value":"0","channel":0,"planes":[0]}`, false, false},
		{"with a fraction for a whole number", `{"method":"otsu","value":0,"channel":0.5,"planes":[0]}`, false, false},
		{"a list", `[]`, false, false},
		{"nothing", `null`, false, false},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var value any
			if err := json.Unmarshal([]byte(test.document), &value); err != nil {
				t.Fatal(err)
			}
			if _, err := readJSONObject(value, &evidence{}); (err == nil) != test.read {
				t.Errorf("readJSONObject = %v, want success = %t", err, test.read)
			}
			if ok := readExactJSONObject(value, &evidence{}); ok != test.exact {
				t.Errorf("readExactJSONObject = %t, want %t", ok, test.exact)
			}
		})
	}
}

func TestReadJSONObjectLooksInsideObjects(t *testing.T) {
	t.Parallel()

	type found struct {
		Method string `json:"method"`
	}
	type mask struct {
		found
		Source struct {
			File   string `json:"file"`
			Planes []int  `json:"planes"`
		} `json:"source"`
	}
	for document, problem := range map[string]string{
		`{"method":"otsu","source":{"file":"a","planes":[1]}}`:      "",
		`{"source":{"file":"a","planes":[1]}}`:                      "method is missing",
		`{"method":"otsu","source":null}`:                           "source is missing",
		`{"method":"otsu","source":[]}`:                             "source: not an object",
		`{"method":"otsu","source":{"planes":[1]}}`:                 "source: file is missing",
		`{"method":"otsu","source":{"file":"a","planes":[1,null]}}`: "source: planes is missing",
	} {
		var value any
		if err := json.Unmarshal([]byte(document), &value); err != nil {
			t.Fatal(err)
		}
		var read mask
		_, err := readJSONObject(value, &read)
		if problem != "" {
			if err == nil || err.Error() != problem {
				t.Errorf("%s: error = %v, want %q", document, err, problem)
			}
			continue
		}
		if err != nil || read.Method != "otsu" || read.Source.File != "a" || len(read.Source.Planes) != 1 {
			t.Errorf("%s: read as %+v, %v", document, read, err)
		}
	}

	inside := map[string]any{"file": "a", "planes": []any{1}, "note": 1}
	if readExactJSONObject(map[string]any{"method": "otsu", "source": inside}, &mask{}) {
		t.Error("an unknown key inside an object was not noticed")
	}
}
