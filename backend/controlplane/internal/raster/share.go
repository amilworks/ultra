package raster

import (
	"runtime"
	"sync"
)

const (
	// mostHands is how many processors work on one picture. More of them wait for the memory.
	mostHands = 8
	// handful is the number of pixels that is worth another processor. It takes about a millisecond.
	handful = 1 << 18
)

// shareRows does the work for all rows of a picture with so many pixels. If the picture is large,
// several processors do it, each for rows of its own from first up to but not including end. If one
// of them panics, so does shareRows.
func shareRows(rows, pixels int, work func(first, end int)) {
	hands := min(pixels/handful, rows, mostHands, runtime.GOMAXPROCS(0))
	if hands < 2 {
		work(0, rows)
		return
	}
	var all sync.WaitGroup
	causes := make([]any, hands)
	for hand := range hands {
		all.Go(func() {
			defer func() { causes[hand] = recover() }()
			work(rows*hand/hands, rows*(hand+1)/hands)
		})
	}
	all.Wait()
	for _, cause := range causes {
		if cause != nil {
			panic(cause)
		}
	}
}
