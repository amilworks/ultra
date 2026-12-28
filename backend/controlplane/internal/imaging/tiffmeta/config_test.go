package tiffmeta

import (
	"encoding/binary"
	"testing"
)

// endless is a file with zeros behind its content, as many as somebody reads.
type endless []byte

func (file endless) ReadAt(into []byte, offset int64) (int, error) {
	clear(into)
	if offset < int64(len(file)) {
		copy(into, file[offset:])
	}
	return len(into), nil
}

// The second claim is only a little above the limit, so that this test does no harm if the limit is gone.
func TestTheListsOfATIFFHeaderHaveALimit(t *testing.T) {
	const most = maxConfigBytes / 8
	for strips, isFine := range map[uint32]bool{most - 100: true, most: false} {
		file := append([]byte("II*\x00"), 8, 0, 0, 0, 7, 0)
		for _, field := range [][3]uint32{
			{256, 1, 40}, {257, 1, strips}, {258, 1, 8}, {262, 1, 1}, // width, height, bits, black is zero
			{273, strips, 4096}, {278, 1, 1}, {279, strips, 4096}, // places, rows and lengths of the strips
		} {
			file = binary.LittleEndian.AppendUint16(file, uint16(field[0]))
			file = binary.LittleEndian.AppendUint16(file, 4) // 32-bit numbers
			file = binary.LittleEndian.AppendUint32(file, field[1])
			file = binary.LittleEndian.AppendUint32(file, field[2])
		}
		config, err := DecodeConfig(endless(file))
		if (err == nil) != isFine {
			t.Errorf("%d strips: %v", strips, err)
		}
		if isFine && (config.Width != 40 || config.Height != int(strips)) {
			t.Errorf("%d strips: the size is %d x %d", strips, config.Width, config.Height)
		}
	}
}
