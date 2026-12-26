// Package nifti reads the volumes in NIfTI-1 and NIfTI-2 files, packed with gzip or not.
package nifti

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"strings"
)

// Both headers are followed by four bytes that say whether extensions come before the voxels.
const (
	header1Size     = 348
	header1ReadSize = header1Size + 4
	Header2Size     = 540
	Header2ReadSize = Header2Size + 4
)

// HeaderVersion inspects sizeof_hdr (int32 at offset 0) to distinguish
// NIfTI-1 (348) from NIfTI-2 (540), tolerating either byte order. It is the
// single source of truth for which parser a header goes to.
func HeaderVersion(data []byte) (binary.ByteOrder, int, error) {
	if len(data) < 4 {
		return binary.LittleEndian, 0, errors.New("NIfTI header is too small")
	}
	for _, order := range []binary.ByteOrder{binary.LittleEndian, binary.BigEndian} {
		switch order.Uint32(data[0:4]) {
		case header1Size:
			return order, 1, nil
		case Header2Size:
			return order, 2, nil
		}
	}
	return binary.LittleEndian, 0, errors.New("NIfTI header size is invalid")
}

// ReadHeader reads a full NIfTI header from a stream, sized to its
// version, and reports how many bytes it consumed — which the streaming slab
// reader needs so its skip-to-voxels math stays correct (NIfTI-1: 352; NIfTI-2:
// 544). It always reads the NIfTI-1 amount first, then tops up for NIfTI-2, so a
// NIfTI-1 file with a small vox_offset is never over-read.
func ReadHeader(r io.Reader) (header []byte, consumed int, err error) {
	buf := make([]byte, header1ReadSize)
	if _, err = io.ReadFull(r, buf); err != nil {
		return nil, 0, err
	}
	if _, version, verr := HeaderVersion(buf); verr == nil && version == 2 {
		more := make([]byte, Header2ReadSize-header1ReadSize)
		if _, err = io.ReadFull(r, more); err != nil {
			return nil, 0, fmt.Errorf("read NIfTI-2 header: %w", err)
		}
		return append(buf, more...), Header2ReadSize, nil
	}
	return buf, header1ReadSize, nil
}

func int16At(order binary.ByteOrder, data []byte) int {
	return int(int16(order.Uint16(data)))
}

func int32At(order binary.ByteOrder, data []byte) int {
	return int(int32(order.Uint32(data)))
}

func int64At(order binary.ByteOrder, data []byte) int64 {
	return int64(order.Uint64(data))
}

func float32At(order binary.ByteOrder, data []byte) float32 {
	return math.Float32frombits(order.Uint32(data))
}

func float64At(order binary.ByteOrder, data []byte) float64 {
	return math.Float64frombits(order.Uint64(data))
}

// IsGzip reports whether the name says that the file is packed.
func IsGzip(path string) bool {
	return strings.HasSuffix(strings.ToLower(strings.TrimSpace(path)), ".gz")
}

func finite(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0)
}
