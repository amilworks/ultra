package coarse

import (
	"encoding/binary"
	"fmt"
	"testing"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/samples"
)

// speedSize is that of a band of a scan.
var speedSize = [3]int64{512, 512, 8}

func BenchmarkAverage(b *testing.B) {
	for _, number := range []samples.Number{samples.Uint8, samples.Int16, samples.Float32} {
		// The numbers rise along each row, over and over.
		base := make([]byte, speedSize[0]*speedSize[1]*speedSize[2]*number.Bytes())
		for i := range base {
			base[i] = byte(i / int(number.Bytes()))
		}
		measureSpeed(b, number, base, Average)
	}
}

func BenchmarkMostFrequent(b *testing.B) {
	for _, number := range []samples.Number{samples.Uint8, samples.Uint16} {
		// This is a mask with a ball in each cube of 32 samples.
		base := make([]byte, speedSize[0]*speedSize[1]*speedSize[2]*number.Bytes())
		for i := range speedSize[0] * speedSize[1] * speedSize[2] {
			x, y, z := i%speedSize[0], i/speedSize[0]%speedSize[1], i/speedSize[0]/speedSize[1]
			dx, dy, dz := x%32-16, y%32-16, z-4
			if dx*dx+dy*dy+dz*dz < 12*12 {
				base[i*number.Bytes()] = byte(1 + x/32 + y/32*16)
			}
		}
		measureSpeed(b, number, base, MostFrequent)
	}
}

func measureSpeed(b *testing.B, number samples.Number, base []byte, rule Rule) {
	numbers := Numbers{Type: number, Order: binary.LittleEndian}
	into := make([]byte, len(base))
	for _, factor := range [][3]int64{{2, 2, 2}, {2, 2, 1}, {4, 4, 1}, {8, 8, 8}} {
		b.Run(fmt.Sprintf("%v/%dx%dx%d", number, factor[0], factor[1], factor[2]), func(b *testing.B) {
			b.SetBytes(int64(len(base)))
			b.ReportAllocs()
			for b.Loop() {
				Reduce(into, base, numbers, speedSize, factor, rule)
			}
		})
	}
}
