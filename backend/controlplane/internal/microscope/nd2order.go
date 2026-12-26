package microscope

import (
	"fmt"
	"math"
)

// nd2Order says which frame shows what. The frames are counted through everything that the microscope
// repeated.
type nd2Order struct {
	times, slices int64
	positions     []string // their names
	// stride is how many frames further the next time point, position and slice is.
	stride [3]int64

	seconds float64 // between two time points, or 0
	depth   float64 // micrometres between two slices, or 0
}

func (order *nd2Order) frame(t, position, z int64) int64 {
	return t*order.stride[0] + position*order.stride[1] + z*order.stride[2]
}

// The kinds of loops, by their number in the file.
const (
	nd2TimeLoop     = 1
	nd2PositionLoop = 2
	nd2DepthLoop    = 4
	nd2ChannelLoop  = 6 // which takes one frame for all channels
	nd2PhasesLoop   = 8 // several loops over time, one after the other
)

// nd2Loop is something that the microscope repeated.
type nd2Loop struct {
	kind, count int64
	depth       int // how many loops are around it
	names       []string
	step        float64 // seconds or micrometres
}

// newND2Order reads the loops of a recording, of which the outermost is the slowest. The file has so many
// frames.
func newND2Order(experiment nd2Group, frames int64) (*nd2Order, error) {
	loops, err := nd2Loops(experiment, 0, nil)
	if err != nil {
		return nil, err
	}
	order := &nd2Order{times: 1, slices: 1, positions: []string{""}}
	stride := int64(1)
	for i := len(loops) - 1; i >= 0; i-- {
		loop := loops[i]
		if loop.count > maxPlanes/stride {
			return nil, errPlanes
		}
		if i == 0 {
			// Somebody may have ended the recording before it was complete.
			loop.count = min(loop.count, ceilDivide(frames, stride))
		}
		axis := 0
		switch loop.kind {
		case nd2TimeLoop, nd2PhasesLoop:
			order.times, order.seconds = loop.count, loop.step
		case nd2PositionLoop:
			axis, order.positions = 1, loop.names[:loop.count]
		case nd2DepthLoop:
			axis, order.slices, order.depth = 2, loop.count, loop.step
		}
		if order.stride[axis] != 0 {
			return nil, unsupported("an ND2 file that repeats an axis")
		}
		order.stride[axis] = stride
		stride *= loop.count
	}
	if frames > stride {
		// Something was repeated that is not known here. Nobody could say what a frame shows.
		return nil, unsupported("an ND2 file with more frames than it describes")
	}
	if len(order.positions) > maxPictures {
		return nil, errPictures
	}
	if len(order.positions) == 1 {
		order.positions = []string{""} // The picture is the whole file.
	}
	return order, nil
}

// nd2Loops adds a loop, and those inside of it, to a list.
func nd2Loops(experiment nd2Group, depth int, loops []nd2Loop) ([]nd2Loop, error) {
	loop, err := newND2Loop(experiment)
	if err != nil || loop.count == 0 {
		return loops, err
	}
	loop.depth = depth
	last := len(loops) - 1
	switch {
	case loop.kind == nd2ChannelLoop:
		depth-- // It does not count.
	case last < 0 || loops[last].depth < depth:
		loops = append(loops, loop)
	case loops[last].depth == depth && loops[last].kind == loop.kind && loops[last].count < loop.count:
		// Different positions can have loops of their own. All are stored like the longest.
		loops[last] = loop
	}
	for _, inside := range experiment.get("ppNextLevelEx").group {
		if loops, err = nd2Loops(inside.group, depth+1, loops); err != nil {
			return nil, err
		}
	}
	return loops, nil
}

// newND2Loop reads a loop. If there is none its count is 0.
func newND2Loop(experiment nd2Group) (nd2Loop, error) {
	parameters := experiment.get("uLoopPars").group
	loop := nd2Loop{kind: experiment.whole("eType"), count: parameters.whole("uiCount")}
	if parameters == nil || loop.kind == 0 {
		return nd2Loop{}, nil
	}
	switch loop.kind {
	case nd2ChannelLoop:
		loop.count = 1
	case nd2TimeLoop:
		loop.step = nd2Period(parameters)
	case nd2PhasesLoop:
		loop.count, loop.step = nd2Phases(parameters)
	case nd2PositionLoop:
		loop.names = nd2Positions(parameters, experiment.get("pItemValid"))
		loop.count = int64(len(loop.names))
	case nd2DepthLoop:
		loop.step = math.Abs(parameters.get("dZStep").number)
		if loop.step == 0 && loop.count > 1 {
			loop.step = math.Abs(parameters.get("dZHigh").number-parameters.get("dZLow").number) / float64(loop.count-1)
		}
	default:
		return nd2Loop{}, unsupported(fmt.Sprintf("an ND2 file with a loop of kind %d", loop.kind))
	}
	if loop.count < 0 {
		return nd2Loop{}, damaged("a loop has a wrong length")
	}
	return loop, nil
}

// nd2Period returns the seconds between two time points: those that were measured, or else those that
// somebody asked for.
func nd2Period(parameters nd2Group) float64 {
	const milliseconds = 1000 // in a second
	for _, name := range [...]string{"dAvgPeriodDiff", "dPeriod"} {
		if period := parameters.get(name).number; period > 0 {
			return period / milliseconds
		}
	}
	return 0
}

// nd2Phases puts loops over time together that follow each other. Their time points have a distance only
// if it is the same in all of them.
func nd2Phases(parameters nd2Group) (count int64, step float64) {
	isValid := nd2Flags(parameters.get("pPeriodValid"))
	for i, phase := range parameters.get("pPeriod").group {
		if i < len(isValid) && !isValid[i] {
			continue
		}
		length := phase.group.whole("uiCount")
		if length < 0 {
			return -1, 0
		}
		if period := nd2Period(phase.group); count == 0 {
			step = period
		} else if math.Abs(period-step) > step/100 {
			step = 0
		}
		count += length
	}
	return count, step
}

// nd2Positions returns the names of the positions that were recorded. Somebody may have left out some of
// those on the list.
func nd2Positions(parameters nd2Group, isRecorded nd2Value) []string {
	isValid := nd2Flags(isRecorded)
	var names []string
	for i, point := range parameters.get("Points").group {
		if i < len(isValid) && !isValid[i] {
			continue
		}
		name := point.group.text("dPosName")
		if name == "" {
			name = point.group.text("pPosName")
		}
		if name == "" {
			name = fmt.Sprintf("Position %d", i+1)
		}
		names = append(names, name)
	}
	return names
}

// nd2Flags reads a list of yes and no, for which there are two ways to write it.
func nd2Flags(value nd2Value) []bool {
	flags := make([]bool, 0, len(value.raw)+len(value.group))
	for _, flag := range value.raw {
		flags = append(flags, flag != 0)
	}
	for _, flag := range value.group {
		flags = append(flags, flag.number != 0)
	}
	return flags
}
