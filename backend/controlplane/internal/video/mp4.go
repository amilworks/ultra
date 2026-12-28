package video

import (
	"encoding/binary"
	"math"
)

// The boxes of an MP4 file are described in ISO 14496-12, those of a MOV file in the QuickTime File
// Format Specification of Apple. They are nearly the same.

const (
	// maxIndexBytes is how large the index may be. maxFrames pictures and the sound beside them need less.
	maxIndexBytes = 64 << 20
	// maxBoxes is how many boxes next to each other are looked at in the index, and maxParts in the file. A
	// recording may have four for every picture.
	maxBoxes = 1 << 16
	maxParts = 4 * maxFrames
)

// isMP4 reports whether a file begins like one. MOV files may begin with any of a few boxes.
func isMP4(start []byte) bool {
	switch string(start[4:8]) {
	case "ftyp", "moov", "mdat", "wide", "free", "skip", "pnot":
		return true
	}
	return false
}

// box is one of the parts of a file, which have a name and may have others in them.
type box struct {
	name string
	// start is where it begins in the file. offset and size are those of its content.
	start, offset, size int64
}

// eachBox walks through the boxes of a part of the file.
func (in *input) eachBox(from, end int64, visit func(box) error) error {
	for count := 0; from+8 <= end; count++ {
		if count == maxParts {
			return unsupported("so many parts")
		}
		start, err := in.at(from, min(16, end-from))
		if err != nil {
			return err
		}
		size, header := int64(binary.BigEndian.Uint32(start)), int64(8)
		name := string(start[4:8])
		switch size {
		case 0:
			size = end - from
		case 1:
			if len(start) < 16 {
				return damaged("a part without a size")
			}
			size, header = int64(binary.BigEndian.Uint64(start[8:])), 16
		}
		if size < header || size > end-from {
			if name == "mdat" && size > end-from {
				size = end - from // The rest is missing. Pictures that are not there are found out later.
			} else {
				return damaged("a part without a size")
			}
		}
		if err := visit(box{name, from, from + header, size - header}); err != nil {
			return err
		}
		from += size
	}
	return nil
}

// inner is a box in memory.
type inner struct {
	name    string
	content []byte
}

// boxesIn lists the boxes in the content of another one. What does not fit is left out: some programs
// write a few bytes after the last box.
func boxesIn(content []byte) (boxes []inner) {
	for len(content) >= 8 && len(boxes) < maxBoxes {
		size, header := uint64(binary.BigEndian.Uint32(content)), uint64(8)
		name := string(content[4:8])
		if size == 1 && len(content) >= 16 {
			size, header = binary.BigEndian.Uint64(content[8:]), 16
		} else if size == 0 {
			size = uint64(len(content))
		}
		if size < header || size > uint64(len(content)) {
			break
		}
		boxes = append(boxes, inner{name, content[header:size]})
		content = content[size:]
	}
	return boxes
}

// find follows the names of boxes. It is nil if one of them is not there.
func find(content []byte, names ...string) []byte {
	for _, name := range names {
		found := false
		for _, part := range boxesIn(content) {
			if part.name == name {
				content, found = part.content, true
				break
			}
		}
		if !found {
			return nil
		}
	}
	return content
}

// table is a list of rows of 32-bit numbers, after a version and a count.
type table struct {
	rows    []byte
	width   int
	version byte
}

func tableOf(content []byte, columns int) (table, error) {
	if len(content) < 8 {
		return table{}, nil
	}
	count, width := int64(binary.BigEndian.Uint32(content[4:])), 4*columns
	if count*int64(width) > int64(len(content)-8) {
		return table{}, damaged("a list is shorter than it says")
	}
	return table{content[8 : 8+count*int64(width)], width, content[0]}, nil
}

func (table table) len() int { return len(table.rows) / max(table.width, 1) }

func (table table) at(row, column int) uint32 {
	return binary.BigEndian.Uint32(table.rows[row*table.width+4*column:])
}

func openMP4(in *input) (*File, error) {
	var index []byte
	var moments []box
	err := in.eachBox(0, in.size, func(part box) (err error) {
		switch part.name {
		case "moov":
			if part.size > maxIndexBytes {
				return damaged("its index is too large")
			}
			if index == nil {
				index, err = in.copied(part.offset, part.size)
			}
		case "moof":
			moments = append(moments, part)
		}
		return err
	})
	switch {
	case err != nil && (index == nil || !isDamaged(err)):
		return nil, err // What is wrong behind the index is only a part that is missing.
	case index == nil:
		return nil, damaged("it has no index, as if its recording was cut short")
	}
	if packed := find(index, "cmov"); packed != nil {
		return nil, unsupported("a packed index")
	}
	var chosen *track
	hasSound := false
	for _, part := range boxesIn(index) {
		if part.name != "trak" {
			continue
		}
		track := newTrack(part.content)
		hasSound = hasSound || track.kind == "soun"
		if track.kind == "vide" && (chosen == nil || !chosen.isEnabled && track.isEnabled) {
			chosen = track
		}
	}
	if chosen == nil {
		return nil, unsupported("a file without pictures")
	}
	file, err := chosen.file()
	if err != nil {
		return nil, err
	}
	file.HasSound = hasSound
	frames, err := chosen.frames(in, find(index, "mvex"), moments)
	if err != nil {
		return nil, err
	}
	end := int64(0)
	for _, frame := range frames {
		end = max(end, frame.shown+frame.lasts)
	}
	return file, file.arrange(frames, chosen.scenes(movieScale(index), end))
}

// copied reads a part that is kept.
func (in *input) copied(offset, count int64) ([]byte, error) {
	part, err := in.at(offset, count)
	if err != nil {
		return nil, err
	}
	return append([]byte(nil), part...), nil
}

// movieScale is how many units of time the whole file has in a second.
func movieScale(index []byte) int64 {
	header := find(index, "mvhd")
	switch {
	case len(header) >= 24 && header[0] == 1:
		return int64(binary.BigEndian.Uint32(header[20:]))
	case len(header) >= 16:
		return int64(binary.BigEndian.Uint32(header[12:]))
	}
	return 0
}

// track is one of the series in a file: pictures, sound, or notes on them.
type track struct {
	content, samples []byte
	kind             string
	number           uint32
	isEnabled        bool
	turned           int
	scale            int64
}

func newTrack(content []byte) *track {
	found := &track{content: content, samples: find(content, "mdia", "minf", "stbl")}
	if handler := find(content, "mdia", "hdlr"); len(handler) >= 12 {
		found.kind = string(handler[8:12])
	}
	if media := find(content, "mdia", "mdhd"); len(media) >= 24 && media[0] == 1 {
		found.scale = int64(binary.BigEndian.Uint32(media[20:]))
	} else if len(media) >= 16 {
		found.scale = int64(binary.BigEndian.Uint32(media[12:]))
	}
	// In version 1 there are 64 bits for each time, one before the number and two before the matrix.
	header := find(content, "tkhd")
	number, matrix := 12, 40
	if len(header) > 0 && header[0] == 1 {
		number, matrix = 20, 52
	}
	if len(header) >= matrix+36 {
		found.isEnabled = header[3]&1 == 1
		found.number = binary.BigEndian.Uint32(header[number:])
		found.turned = turnedBy(header[matrix:])
	}
	return found
}

// turnedBy reads how often the pictures are turned to the right. The matrix says where the edges go. All
// others than those of quarter turns are ignored, as browsers do with most of them.
func turnedBy(matrix []byte) int {
	number := func(at int) int32 { return int32(binary.BigEndian.Uint32(matrix[4*at:])) }
	a, b, c, d := number(0), number(1), number(3), number(4)
	switch {
	case a == 0 && d == 0 && b > 0 && c < 0:
		return 1
	case a < 0 && d < 0 && b == 0 && c == 0:
		return 2
	case a == 0 && d == 0 && b < 0 && c > 0:
		return 3
	}
	return 0
}

// file reads how the pictures are coded.
func (track *track) file() (*File, error) {
	list := find(track.samples, "stsd")
	if len(list) < 8 {
		return nil, damaged("nothing says how it is coded")
	}
	entries := boxesIn(list[8:])
	if len(entries) == 0 {
		return nil, damaged("nothing says how it is coded")
	}
	for _, other := range entries[1:] {
		if other.name != entries[0].name || string(other.content) != string(entries[0].content) {
			return nil, unsupported("pictures that are not all coded alike")
		}
	}
	const header = 78
	entry := entries[0]
	if len(entry.content) < header {
		return nil, damaged("nothing says how it is coded")
	}
	if track.isElsewhere(int(binary.BigEndian.Uint16(entry.content[6:]))) {
		return nil, unsupported("pictures in another file")
	}
	parts := boxesIn(entry.content[header:])
	about := func(name string) []byte {
		for _, part := range parts {
			if part.name == name {
				return part.content
			}
		}
		return nil
	}
	width := int64(binary.BigEndian.Uint16(entry.content[24:]))
	height := int64(binary.BigEndian.Uint16(entry.content[26:]))
	file := &File{Turned: track.turned, Scale: track.scale}
	var picture coding
	var err error
	switch entry.name {
	case "avc1", "avc3":
		picture, err = readAVC(about("avcC"))
	case "hvc1", "hev1":
		picture, err = readHEVC(about("hvcC"))
	case "vp08", "vp09":
		picture, err = readVPConfig(entry.name, about("vpcC"), width, height)
	case "av01":
		picture, err = readAV1(about("av1C"))
	case "dvh1", "dvhe", "dva1", "dvav":
		return nil, unsupported("Dolby Vision")
	case "encv":
		return nil, unsupported("encrypted pictures")
	default:
		stills, known := stillsOf(entry.name, entry.content, width, height)
		if !known {
			return nil, unsupported("pictures of the kind " + printable(entry.name))
		}
		file.Stills = stills
		picture = coding{width: width, height: height, aspect: [2]int64{1, 1}, colour: Colour{Bits: 8}}
	}
	if err != nil {
		return nil, err
	}
	file.Codec, file.Config = picture.codec, picture.config
	file.Width, file.Height = picture.width, picture.height
	file.Aspect, file.Colour = picture.aspect, picture.colour
	if pixel := about("pasp"); len(pixel) >= 8 {
		across, down := int64(binary.BigEndian.Uint32(pixel)), int64(binary.BigEndian.Uint32(pixel[4:]))
		if across > 0 && down > 0 {
			file.Aspect = [2]int64{across, down}
		}
	}
	file.Colour = file.Colour.saidBy(about("colr"))
	return file, nil
}

// isElsewhere reports whether the pictures are in another file: ISO 14496-12, section 8.7.2. number is that of
// the row that says it, from 1 on.
func (track *track) isElsewhere(number int) bool {
	list := find(track.content, "mdia", "minf", "dinf", "dref")
	if len(list) < 8 {
		return false
	}
	places := boxesIn(list[8:])
	const isHere = 1
	return number >= 1 && number <= len(places) && len(places[number-1].content) >= 4 &&
		places[number-1].content[3]&isHere == 0
}

// saidBy adds what the container says about the colours to what the coding says. Browsers believe the
// container first.
func (colour Colour) saidBy(box []byte) Colour {
	if len(box) < 10 || string(box[:4]) != "nclx" && string(box[:4]) != "nclc" {
		return colour
	}
	part := func(at int) int { return int(binary.BigEndian.Uint16(box[at:])) }
	colour.say(part(4), part(6), part(8))
	if string(box[:4]) == "nclx" && len(box) >= 11 {
		colour.IsFull = box[10]&128 != 0
	}
	return colour
}

// printable keeps what is safe to say of a name in a file.
func printable(name string) string {
	safe := []byte(name)
	for i, letter := range safe {
		if letter < ' ' || letter > '~' {
			safe[i] = '?'
		}
	}
	return string(safe)
}

// readVPConfig reads what a file says of VP8 and VP9: "VP Codec ISO Media File Format Binding". It is
// the same in MP4 and in Matroska, there without the version.
func readVPConfig(name string, config []byte, width, height int64) (coding, error) {
	if len(config) < 4+6 {
		return coding{}, damaged("the configuration of VP9")
	}
	config = config[4:]
	picture := coding{width: width, height: height, aspect: [2]int64{1, 1}}
	picture.colour = Colour{Bits: int(config[2] >> 4), IsFull: config[2]&1 == 1}
	picture.colour.say(int(config[3]), int(config[4]), int(config[5]))
	picture.colour.Across, picture.colour.Down = shared([...]uint32{1, 1, 2, 3, 1, 1, 1, 1}[config[2]>>1&7], false)
	if name == "vp08" {
		picture.codec = "vp8"
	} else {
		picture.codec = nameVP9(int(config[0]), picture.colour.Bits)
	}
	return picture, nil
}

// frames lists the pictures of the track, from the index and from the parts that a recording adds to
// it while it goes on. A recording that was cut short is shown as far as it goes.
func (track *track) frames(in *input, extends []byte, moments []box) ([]sample, error) {
	frames, err := track.listed(in.size)
	if err != nil {
		return nil, err
	}
	next := int64(0)
	if len(frames) > 0 {
		next = track.total()
	}
	usual := track.usual(extends)
	for _, moment := range moments {
		if moment.size > maxIndexBytes {
			return nil, damaged("its index is too large")
		}
		content, err := in.copied(moment.offset, moment.size)
		if err != nil {
			return nil, err
		}
		frames, next, err = track.added(frames, next, usual, content, moment.start, in.size)
		if isDamaged(err) && len(frames) > 0 {
			break
		}
		if err != nil {
			return nil, err
		}
	}
	if len(frames) == 0 {
		return nil, damaged("it has no pictures")
	}
	return frames, nil
}

// total is how long the listed pictures last.
func (track *track) total() (total int64) {
	lasting, err := tableOf(find(track.samples, "stts"), 2)
	if err != nil {
		return 0
	}
	for run := range lasting.len() {
		total += int64(lasting.at(run, 0)) * int64(lasting.at(run, 1))
	}
	return total
}

// listed reads the tables of the index: ISO 14496-12, sections 8.6 and 8.7.
func (track *track) listed(fileSize int64) ([]sample, error) {
	sizes := find(track.samples, "stsz")
	if len(sizes) < 12 {
		if find(track.samples, "stz2") != nil {
			return nil, unsupported("sizes of a few bits")
		}
		return nil, nil
	}
	same, count := int64(binary.BigEndian.Uint32(sizes[4:])), int(binary.BigEndian.Uint32(sizes[8:]))
	if count > maxFrames {
		return nil, unsupported("so many pictures")
	}
	if same == 0 && count > (len(sizes)-12)/4 {
		return nil, damaged("a list is shorter than it says")
	}
	if count == 0 {
		return nil, nil
	}
	frames := make([]sample, count)
	for i := range frames {
		if frames[i].Size = same; same == 0 {
			frames[i].Size = int64(binary.BigEndian.Uint32(sizes[12+4*i:]))
		}
	}
	if err := track.place(frames, fileSize); err != nil {
		return nil, err
	}
	if err := track.time(frames); err != nil {
		return nil, err
	}
	keys := find(track.samples, "stss")
	if keys == nil {
		for i := range frames {
			frames[i].IsKey = true
		}
		return frames, nil
	}
	whole, err := tableOf(keys, 1)
	if err != nil {
		return nil, err
	}
	for i := range whole.len() {
		if at := whole.at(i, 0); at >= 1 && int64(at) <= int64(count) {
			frames[at-1].IsKey = true
		}
	}
	return frames, nil
}

// place finds out where the pictures are. They lie one after the other in groups, and the tables say how
// many are in each group and where it begins.
func (track *track) place(frames []sample, fileSize int64) error {
	groups, err := tableOf(find(track.samples, "stsc"), 3)
	if err != nil {
		return err
	}
	starts, isLong := find(track.samples, "stco"), false
	if starts == nil {
		starts, isLong = find(track.samples, "co64"), true
	}
	columns := 1
	if isLong {
		columns = 2
	}
	places, err := tableOf(starts, columns)
	if err != nil {
		return err
	}
	next, run := 0, 0
	for group := 0; group < places.len() && next < len(frames); group++ {
		for run+1 < groups.len() && int64(groups.at(run+1, 0)) <= int64(group)+1 {
			run++
		}
		if groups.len() == 0 {
			break
		}
		offset := int64(places.at(group, 0))
		if isLong {
			offset = offset<<32 | int64(places.at(group, 1))
		}
		for range groups.at(run, 1) {
			if next == len(frames) {
				break
			}
			frame := &frames[next]
			if err := frame.put(offset, frame.Size, fileSize); err != nil {
				return err
			}
			offset += frame.Size
			next++
		}
	}
	if next < len(frames) {
		return damaged("nothing says where its pictures are")
	}
	return nil
}

func (frame *Frame) put(offset, size, fileSize int64) error {
	if size > maxFrameBytes {
		return damaged("a picture is too large")
	}
	if offset < 0 || offset > fileSize || size > fileSize-offset {
		return damaged("a picture is missing, as if the file was cut short")
	}
	frame.Offset, frame.Size = offset, size
	return nil
}

// time finds out when each picture is shown.
func (track *track) time(frames []sample) error {
	lasting, err := tableOf(find(track.samples, "stts"), 2)
	if err != nil {
		return err
	}
	shifts, err := tableOf(find(track.samples, "ctts"), 2)
	if err != nil {
		return err
	}
	now, next := int64(0), 0
	for run := 0; run < lasting.len() && next < len(frames); run++ {
		lasts := int64(lasting.at(run, 1))
		for range lasting.at(run, 0) {
			if next == len(frames) {
				break
			}
			frames[next].shown, frames[next].lasts = now, lasts
			now += lasts
			next++
		}
	}
	if next < len(frames) {
		return damaged("nothing says when its pictures are shown")
	}
	next = 0
	for run := 0; run < shifts.len() && next < len(frames); run++ {
		// Version 0 has no numbers below 0, but files that are older than version 1 write them.
		shift := int64(int32(shifts.at(run, 1)))
		for range shifts.at(run, 0) {
			if next == len(frames) {
				break
			}
			frames[next].shown += shift
			next++
		}
	}
	return nil
}

// scenes reads which parts of the track are shown: ISO 14496-12, section 8.6.6. An empty part delays the
// pictures beside the sound, and means nothing here.
func (track *track) scenes(movie, end int64) (scenes []scene) {
	list := find(track.content, "edts", "elst")
	if len(list) < 8 {
		return nil
	}
	width := 12
	if list[0] == 1 {
		width = 20
	}
	rows := list[8:]
	for range min(int64(binary.BigEndian.Uint32(list[4:])), int64(len(rows)/width), maxBoxes) {
		lasts, from := int64(binary.BigEndian.Uint32(rows)), int64(int32(binary.BigEndian.Uint32(rows[4:])))
		if width == 20 {
			lasts, from = int64(binary.BigEndian.Uint64(rows)), int64(binary.BigEndian.Uint64(rows[8:]))
		}
		rows = rows[width:]
		if from < 0 || from >= end {
			continue
		}
		until := end
		if movie > 0 && lasts > 0 && lasts < math.MaxInt64/2/max(track.scale, 1) {
			until = min(until, from+(lasts*track.scale+movie-1)/movie)
		}
		// The film has a coarser unit of time than its pictures. So a scene that ends where the next one
		// begins seems to end later.
		if last := len(scenes) - 1; last >= 0 && movie > 0 && scenes[last].from <= from {
			if over := scenes[last].until - from; over > 0 && over <= (track.scale+movie-1)/movie {
				scenes[last].until = from
			}
		}
		scenes = append(scenes, scene{from, until})
	}
	return scenes
}

// usually is what the pictures that are added have in common.
type usually struct {
	lasts, size int64
	flags       uint32
}

func (track *track) usual(extends []byte) (usual usually) {
	for _, part := range boxesIn(extends) {
		if part.name == "trex" && len(part.content) >= 24 &&
			binary.BigEndian.Uint32(part.content[4:]) == track.number {
			usual.lasts = int64(binary.BigEndian.Uint32(part.content[12:]))
			usual.size = int64(binary.BigEndian.Uint32(part.content[16:]))
			usual.flags = binary.BigEndian.Uint32(part.content[20:])
		}
	}
	return usual
}

// added reads the pictures that a part of a recording adds: ISO 14496-12, section 8.8. start is where the
// part begins in the file. With an error it returns those before what is wrong.
func (track *track) added(
	frames []sample, next int64, usual usually, moment []byte, start, fileSize int64,
) ([]sample, int64, error) {
	for _, part := range boxesIn(moment) {
		header := find(part.content, "tfhd")
		if part.name != "traf" || len(header) < 8 || binary.BigEndian.Uint32(header[4:]) != track.number {
			continue
		}
		numbers := &numberReader{from: header[8:]}
		flags, base, usual := binary.BigEndian.Uint32(header)&0xffffff, start, usual
		if flags&1 != 0 {
			base = int64(numbers.long())
		}
		if flags&2 != 0 {
			numbers.next()
		}
		if flags&8 != 0 {
			usual.lasts = int64(numbers.next())
		}
		if flags&16 != 0 {
			usual.size = int64(numbers.next())
		}
		if flags&32 != 0 {
			usual.flags = numbers.next()
		}
		if since := find(part.content, "tfdt"); len(since) >= 12 && since[0] == 1 {
			next = int64(binary.BigEndian.Uint64(since[4:]))
		} else if len(since) >= 8 {
			next = int64(binary.BigEndian.Uint32(since[4:]))
		}
		if next < 0 || next > forever || numbers.isOver {
			return frames, 0, damaged("the time of a part")
		}
		offset := base
		for _, run := range boxesIn(part.content) {
			if run.name != "trun" || len(run.content) < 8 {
				continue
			}
			var err error
			if frames, next, offset, err = addRun(frames, next, usual, run.content, base, offset, fileSize); err != nil {
				return frames, 0, err
			}
		}
	}
	return frames, next, nil
}

func addRun(
	frames []sample, next int64, usual usually, run []byte, base, offset, fileSize int64,
) ([]sample, int64, int64, error) {
	flags, count := binary.BigEndian.Uint32(run)&0xffffff, binary.BigEndian.Uint32(run[4:])
	numbers := &numberReader{from: run[8:]}
	if flags&1 != 0 {
		offset = base + int64(int32(numbers.next()))
	}
	first := usual.flags
	if flags&4 != 0 {
		first = numbers.next()
	}
	if int64(len(frames))+int64(count) > maxFrames {
		return nil, 0, 0, unsupported("so many pictures")
	}
	for i := range count {
		lasts, size, about := usual.lasts, usual.size, usual.flags
		if i == 0 {
			about = first
		}
		if flags&0x100 != 0 {
			lasts = int64(numbers.next())
		}
		if flags&0x200 != 0 {
			size = int64(numbers.next())
		}
		if flags&0x400 != 0 {
			about = numbers.next()
		}
		frame := sample{shown: next, lasts: lasts}
		if flags&0x800 != 0 {
			frame.shown += int64(int32(numbers.next()))
		}
		if numbers.isOver {
			return frames, 0, 0, damaged("a list is shorter than it says")
		}
		// It says of the others that they need another picture.
		const needsOthers = 1 << 16
		frame.IsKey = about&needsOthers == 0
		if err := frame.put(offset, size, fileSize); err != nil {
			return frames, 0, 0, err
		}
		frames = append(frames, frame)
		offset += size
		next += lasts
	}
	return frames, next, offset, nil
}

// numberReader reads one 32-bit number after the other. After the end there are only zeros.
type numberReader struct {
	from   []byte
	isOver bool
}

func (in *numberReader) next() uint32 {
	if len(in.from) < 4 {
		in.isOver = true
		return 0
	}
	number := binary.BigEndian.Uint32(in.from)
	in.from = in.from[4:]
	return number
}

func (in *numberReader) long() uint64 {
	high := uint64(in.next())
	return high<<32 | uint64(in.next())
}
