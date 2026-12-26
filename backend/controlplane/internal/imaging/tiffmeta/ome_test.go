package tiffmeta

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

// The second claim is only a little above the limit, so that this test does no harm if the limit is gone.
func TestOMEMetadataDoesNotFollowEveryClaim(t *testing.T) {
	describe := func(channels int) (*OME, error) {
		text := fmt.Sprintf(`<OME><Image><Pixels SizeX="4" SizeY="4" SizeC="%d"></Pixels></Image></OME>`, channels)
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
		meta, err := describe(channels)
		if (err == nil) != isFine {
			t.Errorf("%d channels: %v", channels, err)
		}
		if isFine && err == nil && len(meta.ChannelNames) != channels {
			t.Errorf("%d channels have %d names", channels, len(meta.ChannelNames))
		}
	}
}
