package samples

import (
	"strconv"
	"strings"
	"testing"
)

func TestTheNameOfATypeSaysHowLargeItIs(t *testing.T) {
	for number := Uint8; number <= Float64; number++ {
		bits, err := strconv.ParseInt(strings.TrimLeft(number.String(), "abcdefghijklmnopqrstuvwxyz"), 10, 64)
		if err != nil || bits != 8*number.Bytes() {
			t.Errorf("%s has %d bytes", number, number.Bytes())
		}
		if number.IsFloat() != strings.HasPrefix(number.String(), "float") {
			t.Errorf("%s: IsFloat is %t", number, number.IsFloat())
		}
	}
}
