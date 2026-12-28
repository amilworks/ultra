package tiffmeta

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

// Both claims are only a little above the limits, so that this test does no harm if they are gone.
func TestOMEMetadataDoesNotFollowEveryClaim(t *testing.T) {
	describe := func(claims string) (*OME, error) {
		text := `<OME><Image><Pixels SizeX="4" SizeY="4" ` + claims + `</Pixels></Image></OME>`
		// A TIFF whose only page has only a description. The text begins at byte 26.
		file := append([]byte("II*\x00"), 8, 0, 0, 0, 1, 0, 14, 1, 2, 0)
		file = binary.LittleEndian.AppendUint32(file, uint32(len(text)))
		file = append(file, 26, 0, 0, 0, 0, 0, 0, 0)
		path := filepath.Join(t.TempDir(), "claims.ome.tif")
		if err := os.WriteFile(path, append(file, text...), 0o600); err != nil {
			t.Fatal(err)
		}
		return ReadOME(path)
	}
	for channels, isFine := range map[int]bool{maxChannels: true, maxChannels + 1: false} {
		meta, err := describe(fmt.Sprintf(`SizeC="%d">`, channels))
		if (err == nil) != isFine {
			t.Errorf("%d channels: %v", channels, err)
		}
		if isFine && err == nil && len(meta.ChannelNames) != channels {
			t.Errorf("%d channels have %d names", channels, len(meta.ChannelNames))
		}
	}
	const half = maxPlanes/2 + 10
	meta, err := describe(fmt.Sprintf(`DimensionOrder="XYCZT" SizeT="%d">`+
		`<TiffData PlaneCount="%d"/><TiffData IFD="%d" FirstT="%d" PlaneCount="%d"/><TiffData IFD="7" FirstT="9"/>`,
		2*half, half, half, half, half))
	if err != nil {
		t.Fatal(err)
	}
	if len(meta.TiffData) != maxPlanes {
		t.Errorf("%d planes are kept", len(meta.TiffData))
	}
	for _, plane := range []int{0, half, 2*half - 1} {
		if got := meta.Page(Plane{T: plane}); got != plane {
			t.Errorf("time %d is on page %d", plane, got)
		}
	}
}
