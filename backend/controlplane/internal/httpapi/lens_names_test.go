package httpapi

import (
	"testing"
)

func TestLensDoesNotShowTheFoldersOfAPicture(t *testing.T) {
	for name, want := range map[string]string{
		"/home/somebody/data/cells.tif":    "cells.tif",
		`C:\Users\Somebody\cells 2.czi #1`: "cells 2.czi #1",
		`D:/scans/cells.lif`:               "cells.lif",
		`\\server\share\plate.nd2`:         "plate.nd2",
		"~/data/GFP.tif":                   "GFP.tif",
		"file:///home/somebody/DAPI.tif":   "DAPI.tif",
		`c:\DAPI`:                          "DAPI",
		"C: phase contrast":                "C: phase contrast",
		"red/green":                        "red/green",
		"Control/treated":                  "Control/treated",
		" Scene 1 ":                        "Scene 1",
		"/":                                "",
		"":                                 "",
	} {
		if got := lensForeignName(name); got != want {
			t.Errorf("%q becomes %q, want %q", name, got, want)
		}
	}
}
