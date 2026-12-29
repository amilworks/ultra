/** The button that plays what a slider stands for, and how fast that goes. */
import { useEffect } from "react";
import { Pause, Play } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Tip } from "@/components/ui/tooltip";
import { speedOf, speedsFor, speedText, type Course } from "../../model/course";
import { setSpeed } from "../../model/state";
import { play } from "../../session/commands";
import { useStore, useWhole } from "../../store";
import { useLens } from "../context";
import { focusStage, isFocusNowhere } from "../focus";

export function PlayButton({ course, label }: { course: Course; label: string }) {
  const { session, portal, say } = useLens();
  const isPlaying = useStore(session.player.playing, (playing) => playing === course);
  const [word, Icon] = isPlaying ? (["Pause", Pause] as const) : (["Play", Play] as const);
  return (
    <Tip label={word} container={portal}>
      <Button
        type="button"
        variant="ghost"
        size="icon-sm"
        aria-label={`${label}, ${word.toLowerCase()}`}
        onClick={() => say(play(session, course) ?? "")}
      >
        <Icon aria-hidden="true" />
      </Button>
    </Tip>
  );
}

/** Only there while something plays. */
export function Speed() {
  const { controller, session, portal } = useLens();
  const { file } = session;
  const course = useWhole(session.player.playing);
  const speeds = useStore(session.state, (state) =>
    course === null
      ? null
      : { present: speedOf(file, state, course), all: speedsFor(file, state, course) },
  );
  const isThere = course !== null;
  useEffect(() => {
    if (!isThere) return;
    // The focus may leave with it. Then the keys go on from the picture. If another file opens
    // instead, the viewer knows where it was.
    return () => {
      const isOpen = controller.status.get().kind === "open";
      if (portal && isOpen && isFocusNowhere(portal)) focusStage(portal, session);
    };
  }, [isThere, controller, portal, session]);
  if (course === null || !speeds) return null;
  return (
    <Select
      value={String(speeds.present)}
      onValueChange={(speed) => session.apply(setSpeed(Number(speed)))}
    >
      <SelectTrigger size="sm" aria-label="Speed" className="tabular-nums">
        <SelectValue />
      </SelectTrigger>
      <SelectContent container={portal} position="popper" align="end">
        <SelectGroup>
          {speeds.all.map((speed) => (
            <SelectItem key={speed} value={String(speed)}>
              {speedText(file, course, speed)}
            </SelectItem>
          ))}
        </SelectGroup>
      </SelectContent>
    </Select>
  );
}
