package httpapi

import (
	"encoding/json"
	"testing"
)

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
			if _, ok := readJSONObject(value, &evidence{}); ok != test.read {
				t.Errorf("readJSONObject = %t, want %t", ok, test.read)
			}
			if ok := readExactJSONObject(value, &evidence{}); ok != test.exact {
				t.Errorf("readExactJSONObject = %t, want %t", ok, test.exact)
			}
		})
	}
}
