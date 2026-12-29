/** Where one is in the data: the direction of the slice, the slices and the time. */
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { ViewerPanelGroup, ViewerStepSlider } from "@/components/viewer/ViewerPanel";
import { viewportOf } from "../../model/overlay";
import { slicesText, sliceSpoken, steppable, timeSpoken, timeText } from "../../model/position";
import type { Axis } from "../../model/source";
import { chooseDirection, setSlice, setTime } from "../../model/state";
import { goByHand } from "../../session/commands";
import { useStore } from "../../store";
import { useLens } from "../context";
import { PlayButton, Speed } from "./Play";

export function Position() {
  const { session } = useLens();
  const { file } = session;
  const view = useStore(session.state, (state) => state.view);
  const directions = useStore(session.state, (state) => steppable(file, state));
  const hasTime = file.opened.info.times > 1;
  if (directions.length === 0 && !hasTime) return null;
  return (
    <ViewerPanelGroup title="Position" action={<Speed />}>
      {view === "2d" && file.hasDepth ? <Direction /> : null}
      {directions.map(({ axis, slider }) => (
        <SliceSlider key={axis} axis={axis} label={view === "2d" ? "Slice" : slider} />
      ))}
      {hasTime ? <TimeSlider /> : null}
    </ViewerPanelGroup>
  );
}

function Direction() {
  const { session } = useLens();
  const across = useStore(session.state, (state) => state.across);
  return (
    <ToggleGroup
      type="single"
      aria-label="Direction"
      className="w-full"
      value={String(across)}
      onValueChange={(axis) => {
        // The one in use can be pressed again, which means nothing here.
        if (axis) session.apply(chooseDirection(Number(axis) as Axis));
      }}
    >
      {session.file.directions.map(({ axis, slice }) => (
        <ToggleGroupItem key={axis} value={String(axis)} className="flex-1">
          {slice}
        </ToggleGroupItem>
      ))}
    </ToggleGroup>
  );
}

function SliceSlider({ axis, label }: { axis: Axis; label: string }) {
  const { session, portal, say } = useLens();
  const { file } = session;
  const index = useStore(session.state, ({ point }) => point[axis]);
  const isPlaying = useStore(session.player.playing, (course) => course === axis);
  // A thick picture, or one drawn from a coarser level, stands for several slices.
  const slices = useStore(session.report, (report) => {
    const plane = viewportOf(report, axis)?.plane;
    return plane ? slicesText(plane.slices) : null;
  });
  return (
    <ViewerStepSlider
      label={label}
      index={index}
      count={file.size[axis]}
      note={slices}
      start={<PlayButton course={axis} label={label} />}
      isPlaying={isPlaying}
      container={portal}
      onHold={() => session.player.onHand(axis)}
      onIndexChange={(slice) => goByHand(session, axis, setSlice(axis, slice))}
      onSilentChange={(slice) => say(sliceSpoken(file, axis, slice), true)}
    />
  );
}

function TimeSlider() {
  const { session, portal, say } = useLens();
  const { file } = session;
  const time = useStore(session.state, (state) => state.time);
  const isPlaying = useStore(session.player.playing, (course) => course === "time");
  return (
    <ViewerStepSlider
      label="Time"
      index={time}
      count={file.opened.info.times}
      note={timeText(file, time)}
      start={<PlayButton course="time" label="Time" />}
      isPlaying={isPlaying}
      container={portal}
      onHold={() => session.player.onHand("time")}
      onIndexChange={(next) => goByHand(session, "time", setTime(next))}
      onSilentChange={(next) => say(timeSpoken(file, next), true)}
    />
  );
}
