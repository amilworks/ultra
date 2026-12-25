// Package samples names the number types in which files hold their samples.
package samples

// Number is a type of samples.
type Number uint8

const (
	Uint8 Number = iota + 1
	Int8
	Uint16
	Int16
	Uint32
	Int32
	Uint64
	Int64
	Float32
	Float64
)

var numbers = [...]struct {
	name  string
	bytes int64
}{
	Uint8:   {"uint8", 1},
	Int8:    {"int8", 1},
	Uint16:  {"uint16", 2},
	Int16:   {"int16", 2},
	Uint32:  {"uint32", 4},
	Int32:   {"int32", 4},
	Uint64:  {"uint64", 8},
	Int64:   {"int64", 8},
	Float32: {"float32", 4},
	Float64: {"float64", 8},
}

// String is the name Zarr v3 has for the type.
func (number Number) String() string { return numbers[number].name }

// Bytes is the size of one sample.
func (number Number) Bytes() int64 { return numbers[number].bytes }

// IsFloat reports whether samples can be without a value.
func (number Number) IsFloat() bool { return number == Float32 || number == Float64 }
