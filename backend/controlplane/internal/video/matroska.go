package video

import (
	"encoding/binary"
	"math"
	"slices"
)

// Matroska is described in RFC 9559, and EBML, of which its elements are made, in RFC 8794. WebM is a
// smaller Matroska.

// The elements that are looked at, by their numbers.
const (
	idSegment      = 0x18538067
	idInfo         = 0x1549A966
	idTracks       = 0x1654AE6B
	idCluster      = 0x1F43B675
	idCues         = 0x1C53BB6B
	idSeekHead     = 0x114D9B74
	idTags         = 0x1254C367
	idAttachments  = 0x1941A469
	idChapters     = 0x1043A770
	idScale        = 0x2AD7B1
	idDuration     = 0x4489
	idTrack        = 0xAE
	idNumber       = 0xD7
	idType         = 0x83
	idCodec        = 0x86
	idPrivate      = 0x63A2
	idLasts        = 0x23E383
	idEncodings    = 0x6D80
	idVideo        = 0xE0
	idWidth        = 0xB0
	idHeight       = 0xBA
	idShownWidth   = 0x54B0
	idShownHeight  = 0x54BA
	idShownUnit    = 0x54B2
	idCropBottom   = 0x54AA
	idCropTop      = 0x54BB
	idCropLeft     = 0x54CC
	idCropRight    = 0x54DD
	idColour       = 0x55B0
	idMatrix       = 0x55B1
	idRange        = 0x55B9
	idTransfer     = 0x55BA
	idPrimaries    = 0x55BB
	idTime         = 0xE7
	idSimpleBlock  = 0xA3
	idGroup        = 0xA0
	idBlock        = 0xA1
	idBlockLasts   = 0x9B
	idProjection   = 0x7670
	idPoseYaw      = 0x7673
	idPosePitch    = 0x7674
	idPoseRoll     = 0x7675
	idReference    = 0xFB
	maxHeaderBytes = 16 << 20
)

// sinceUnknown is the size of an element whose end was not known when it was written.
const sinceUnknown = -1

// element is where an element of the file is.
type element struct {
	id           uint32
	offset, size int64
}

// elementAt reads the beginning of an element.
func (in *input) elementAt(from, end int64) (element, error) {
	start, err := in.at(from, min(12, end-from))
	if err != nil {
		return element{}, err
	}
	id, idBytes := vint(start, 4, true)
	if idBytes == 0 {
		return element{}, damaged("a part without a name")
	}
	size, sizeBytes := vint(start[idBytes:], 8, false)
	if sizeBytes == 0 {
		return element{}, damaged("a part without a size")
	}
	found := element{uint32(id), from + int64(idBytes+sizeBytes), int64(size)}
	if size == 1<<(7*sizeBytes)-1 {
		found.size = sinceUnknown
	}
	return found, nil
}

// vint reads a number that says with its first bits how many bytes it has. If it is a name, those bits
// belong to it. It returns 0 bytes if there is none.
func vint(from []byte, most int, isName bool) (value uint64, count int) {
	if len(from) == 0 {
		return 0, 0
	}
	for count = 1; from[0]&(0x80>>(count-1)) == 0; count++ {
		if count == most {
			return 0, 0
		}
	}
	if count > len(from) {
		return 0, 0
	}
	value = uint64(from[0])
	if !isName {
		value &= 0x7f >> (count - 1)
	}
	for _, next := range from[1:count] {
		value = value<<8 | uint64(next)
	}
	return value, count
}

// part is an element in memory.
type part struct {
	id      uint32
	content []byte
}

func partsOf(content []byte) (parts []part) {
	for len(content) > 0 && len(parts) < maxBoxes {
		id, idBytes := vint(content, 4, true)
		if idBytes == 0 {
			break
		}
		size, sizeBytes := vint(content[idBytes:], 8, false)
		start := idBytes + sizeBytes
		if sizeBytes == 0 || size > uint64(len(content)-start) {
			break
		}
		parts = append(parts, part{uint32(id), content[start : start+int(size)]})
		content = content[start+int(size):]
	}
	return parts
}

// number is the value of a part, which has up to eight bytes.
func (part part) number() (value int64) {
	for _, next := range part.content[:min(len(part.content), 8)] {
		value = value<<8 | int64(next)
	}
	return max(value, 0)
}

func (part part) float() float64 {
	switch len(part.content) {
	case 4:
		return float64(math.Float32frombits(binary.BigEndian.Uint32(part.content)))
	case 8:
		return math.Float64frombits(binary.BigEndian.Uint64(part.content))
	}
	return 0
}

// recording is what was read of a Matroska file so far.
type recording struct {
	in *input
	// scale is how many nanoseconds a unit of time has.
	scale    int64
	duration float64
	tracks   []part
	track    *recordedTrack
	hasSound bool
	samples  []sample
}

type recordedTrack struct {
	number, lasts int64
	codec         string
	config        []byte
	video         []part
	isPacked      bool
}

func openMatroska(in *input) (*File, error) {
	head, err := in.elementAt(0, in.size)
	if err != nil {
		return nil, err
	}
	if head.size < 0 || head.size > in.size-head.offset {
		return nil, damaged("its head")
	}
	from := head.offset + head.size
	for {
		if from >= in.size {
			return nil, damaged("it has no pictures")
		}
		body, err := in.elementAt(from, in.size)
		if err != nil {
			return nil, err
		}
		if body.id == idSegment {
			end := in.size
			if body.size >= 0 {
				end = min(end, body.offset+min(body.size, in.size))
			}
			reading := &recording{in: in, scale: 1_000_000}
			if err := reading.segment(body.offset, end); err != nil {
				return nil, err
			}
			return reading.file()
		}
		if body.size < 0 || body.size > in.size-body.offset {
			return nil, damaged("a part without a size")
		}
		from = body.offset + body.size
	}
}

// segment walks through all of a file but its head. A recording that was cut short ends somewhere in a
// picture, and what is there before it is shown.
func (reading *recording) segment(from, end int64) error {
	for from < end {
		found, err := reading.in.elementAt(from, end)
		if err != nil {
			return reading.unless(err)
		}
		if found.id == idCluster {
			if from, err = reading.cluster(found, end); err != nil {
				return reading.unless(err)
			}
			continue
		}
		if found.size < 0 || found.size > end-found.offset {
			return reading.unless(damaged("a part without a size"))
		}
		if found.id == idInfo || found.id == idTracks {
			if found.size > maxHeaderBytes {
				return damaged("its head is too large")
			}
			content, err := reading.in.copied(found.offset, found.size)
			if err != nil {
				return err
			}
			if err := reading.head(found.id, content); err != nil {
				return err
			}
		}
		from = found.offset + found.size
	}
	return nil
}

// unless forgives damage once there are pictures.
func (reading *recording) unless(err error) error {
	if len(reading.samples) > 0 && isDamaged(err) {
		return nil
	}
	return err
}

func (reading *recording) head(id uint32, content []byte) error {
	for _, part := range partsOf(content) {
		switch {
		case id == idInfo && part.id == idScale:
			reading.scale = max(part.number(), 1)
		case id == idInfo && part.id == idDuration:
			reading.duration = part.float()
		case id == idTracks && part.id == idTrack:
			reading.addTrack(partsOf(part.content))
		}
	}
	if id == idTracks && reading.track == nil {
		return unsupported("a file without pictures")
	}
	return nil
}

func (reading *recording) addTrack(parts []part) {
	track, kind := &recordedTrack{}, int64(0)
	for _, part := range parts {
		switch part.id {
		case idNumber:
			track.number = part.number()
		case idType:
			kind = part.number()
		case idCodec:
			track.codec = string(part.content)
		case idPrivate:
			track.config = part.content
		case idLasts:
			track.lasts = part.number()
		case idVideo:
			track.video = partsOf(part.content)
		case idEncodings:
			track.isPacked = true
		}
	}
	const isVideo, isSound = 1, 2
	reading.hasSound = reading.hasSound || kind == isSound
	if kind == isVideo && reading.track == nil {
		reading.track = track
	}
}

// cluster reads some pictures that follow each other. It returns where the next part begins. While
// somebody records, nobody knows how large a cluster will be. It ends where another part of its kind begins.
func (reading *recording) cluster(cluster element, end int64) (int64, error) {
	if reading.track == nil {
		return 0, damaged("pictures before anything is said about them")
	}
	if cluster.size >= 0 {
		end = min(end, cluster.offset+min(cluster.size, reading.in.size))
	}
	from, since := cluster.offset, int64(0)
	for from < end {
		found, err := reading.in.elementAt(from, end)
		if err != nil {
			return 0, err
		}
		if cluster.size < 0 && isOutside(found.id) {
			return from, nil
		}
		if found.size < 0 || found.size > end-found.offset {
			return 0, damaged("a picture is missing, as if the file was cut short")
		}
		switch found.id {
		case idTime:
			content, err := reading.in.at(found.offset, min(found.size, 8))
			if err != nil {
				return 0, err
			}
			since = part{content: content}.number()
		case idSimpleBlock:
			err = reading.block(found, since, nil)
		case idGroup:
			err = reading.group(found, since)
		}
		if err != nil {
			return 0, err
		}
		from = found.offset + found.size
	}
	return from, nil
}

func isOutside(id uint32) bool {
	return slices.Contains([]uint32{
		idCluster, idCues, idTags, idInfo, idTracks, idSeekHead, idAttachments, idChapters, idSegment,
	}, id)
}

// grouped is what a group says of its picture.
type grouped struct {
	isDependent bool
	lasts       int64
}

func (reading *recording) group(group element, since int64) error {
	var picture *element
	about := &grouped{}
	for from, end := group.offset, group.offset+group.size; from < end; {
		found, err := reading.in.elementAt(from, end)
		if err != nil {
			return err
		}
		if found.size < 0 || found.size > end-found.offset {
			return damaged("a part without a size")
		}
		switch found.id {
		case idBlock:
			picture = &found
		case idReference:
			about.isDependent = true
		case idBlockLasts:
			content, err := reading.in.at(found.offset, min(found.size, 8))
			if err != nil {
				return err
			}
			about.lasts = part{content: content}.number()
		}
		from = found.offset + found.size
	}
	if picture == nil {
		return nil
	}
	return reading.block(*picture, since, about)
}

// block adds a picture. about is nil if the block says itself whether it needs others.
func (reading *recording) block(found element, since int64, about *grouped) error {
	start, err := reading.in.at(found.offset, min(found.size, 16))
	if err != nil {
		return err
	}
	track, header := vint(start, 8, false)
	if header == 0 || len(start) < header+3 {
		return damaged("a picture without a head")
	}
	if int64(track) != reading.track.number {
		return nil
	}
	flags := start[header+2]
	if flags&6 != 0 {
		return unsupported("several pictures in one")
	}
	if len(reading.samples) == maxFrames {
		return unsupported("so many pictures")
	}
	added := sample{
		shown: since + int64(int16(binary.BigEndian.Uint16(start[header:]))),
		// Some pictures of VP8 are only there for others to refer to.
		isHidden: flags&8 != 0 || reading.track.codec == "V_VP8" && len(start) > header+3 && start[header+3]&16 == 0,
	}
	if about != nil {
		added.IsKey, added.lasts = !about.isDependent, about.lasts
	} else {
		added.IsKey = flags&128 != 0
	}
	if err := added.put(found.offset+int64(header+3), found.size-int64(header+3), reading.in.size); err != nil {
		return err
	}
	reading.samples = append(reading.samples, added)
	return nil
}

// file puts together what was read.
func (reading *recording) file() (*File, error) {
	track := reading.track
	if track == nil || len(reading.samples) == 0 {
		return nil, damaged("it has no pictures")
	}
	if track.isPacked {
		return nil, unsupported("pictures that are packed once more")
	}
	first := reading.samples[0]
	start, err := reading.in.at(first.Offset, min(first.Size, 64))
	if err != nil {
		return nil, err
	}
	video := func(id uint32) int64 {
		for _, part := range track.video {
			if part.id == id {
				return part.number()
			}
		}
		return 0
	}
	file := &File{HasSound: reading.hasSound}
	var picture coding
	switch track.codec {
	case "V_VP8":
		picture, err = readVP8(start)
	case "V_VP9":
		picture, err = readVP9(start)
	case "V_AV1":
		picture, err = readAV1(track.config)
	case "V_MPEG4/ISO/AVC":
		picture, err = readAVC(track.config)
	case "V_MPEGH/ISO/HEVC":
		picture, err = readHEVC(track.config)
	case "V_MJPEG":
		file.Stills = &Stills{IsPacked: true}
		picture = coding{width: video(idWidth), height: video(idHeight), aspect: [2]int64{1, 1}, colour: Colour{Bits: 8}}
	default:
		return nil, unsupported("pictures of the kind " + printable(track.codec))
	}
	if err != nil {
		return nil, err
	}
	if video(idCropBottom) != 0 || video(idCropTop) != 0 || video(idCropLeft) != 0 || video(idCropRight) != 0 {
		return nil, unsupported("pictures with edges that are cut off")
	}
	file.Codec, file.Config = picture.codec, picture.config
	file.Width, file.Height, file.Colour = picture.width, picture.height, picture.colour
	file.Aspect = picture.aspect
	size, shown := [2]int64{file.Width, file.Height}, [2]int64{video(idShownWidth), video(idShownHeight)}
	switch video(idShownUnit) {
	case 0: // pixels
		file.Aspect = shapeOf(shown, size, file.Aspect)
	case 1, 2, 3: // centimetres, inches, or only a ratio such as 16 to 9
		if shown[0] >= 1 && shown[1] >= 1 && max(shown[0], shown[1]) <= maxEdge {
			larger := max(size[0]/shown[0], size[1]/shown[1], 1)
			file.Aspect = shapeOf([2]int64{shown[0] * larger, shown[1] * larger}, size, file.Aspect)
		}
	}
	for _, part := range track.video {
		switch part.id {
		case idColour:
			file.Colour = file.Colour.saidByParts(partsOf(part.content))
		case idProjection:
			file.Turned = turnedByPose(partsOf(part.content))
		}
	}
	// Times are in nanoseconds if a unit is not a whole part of a second.
	unit := int64(1)
	if file.Scale = 1_000_000_000 / reading.scale; 1_000_000_000%reading.scale != 0 {
		file.Scale, unit = 1_000_000_000, reading.scale
	}
	latest := maxShown / reading.scale
	for i := range reading.samples {
		sample := &reading.samples[i]
		if sample.shown > latest || sample.shown < -latest || sample.lasts > latest {
			return nil, damaged("the time of a picture")
		}
		sample.shown *= unit
		if sample.lasts *= unit; sample.lasts == 0 && track.lasts <= maxShown {
			sample.lasts = track.lasts / (1_000_000_000 / file.Scale)
		}
	}
	return file, file.arrange(reading.samples, nil)
}

// maxShown is the latest time, in nanoseconds. That is more than thirty years.
const maxShown = 1 << 60

// turnedByPose reads how often the pictures are turned to the right. The file says it in degrees, to the left.
// All others than quarter turns are ignored, as in MP4 files.
func turnedByPose(parts []part) int {
	var yaw, pitch, roll float64
	for _, part := range parts {
		switch part.id {
		case idPoseYaw:
			yaw = part.float()
		case idPosePitch:
			pitch = part.float()
		case idPoseRoll:
			roll = part.float()
		}
	}
	quarters := -roll / 90
	if yaw != 0 || pitch != 0 || quarters != math.Trunc(quarters) || math.Abs(quarters) > 4 {
		return 0
	}
	return (int(quarters) + 4) % 4
}

// shapeOf is the shape of a pixel if a picture of one size is shown in another one. Most files say how wide
// it is shown in whole pixels, so what is off by less than one means nothing.
func shapeOf(shown, size, otherwise [2]int64) [2]int64 {
	if shown[0] < 1 || shown[1] < 1 || shown[0] > maxEdge*16 || shown[1] > maxEdge*16 || size[0] < 1 || size[1] < 1 {
		return otherwise
	}
	across, down := shown[0]*size[1], shown[1]*size[0]
	if off := across - down; max(off, -off) < max(shown[0], shown[1], size[0], size[1]) {
		return [2]int64{1, 1}
	}
	a, b := across, down
	for b != 0 {
		a, b = b, a%b
	}
	return [2]int64{across / a, down / a}
}

func (colour Colour) saidByParts(parts []part) Colour {
	for _, part := range parts {
		number := int(min(part.number(), 255))
		switch part.id {
		case idMatrix:
			colour.say(0, 0, number)
		case idTransfer:
			colour.say(0, number, unspecified)
		case idPrimaries:
			colour.say(number, 0, unspecified)
		case idRange:
			if number == 1 || number == 2 {
				colour.IsFull = number == 2
			}
		}
	}
	return colour
}
