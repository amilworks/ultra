/** What is cut away from the volume, so that one can look inside. */
import { useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { ViewerPanelFold, ViewerRangeSlider } from "@/components/viewer/ViewerPanel";
import type { SliceDirection } from "../../model/source";
import { isCut, resetCut, setCut } from "../../model/state";
import { cutSummary } from "../../model/summary";
import { useStore } from "../../store";
import { useLens } from "../context";

export function Cutaway() {
  const { session } = useLens();
  const { file } = session;
  const [isOpen, setOpen] = useState(false);
  const name = useRef<HTMLButtonElement>(null);
  const { view, canReset, summary } = useStore(session.state, (state) => ({
    view: state.view,
    canReset: isCut(state, file),
    summary: cutSummary(file, state),
  }));
  if (view !== "volume") return null;
  const reset = () => {
    session.apply(resetCut());
    // The button is gone now.
    name.current?.focus();
  };
  return (
    <ViewerPanelFold
      title="Cutaway"
      nameRef={name}
      summary={summary}
      action={
        canReset ? (
          <Button type="button" variant="ghost" size="xs" className="-mr-2" onClick={reset}>
            Reset
          </Button>
        ) : null
      }
      open={isOpen}
      onOpenChange={setOpen}
    >
      <div className="grid gap-2">
        {file.directions.map((direction) => (
          <CutSlider key={direction.axis} {...direction} />
        ))}
      </div>
    </ViewerPanelFold>
  );
}

function CutSlider({ axis, slider }: SliceDirection) {
  const { session } = useLens();
  const count = session.file.size[axis];
  const [first, last] = useStore(session.state, ({ volume }) => volume.cut[axis]);
  // A handle that is drawn past the other one moves both ends, one after the other.
  const moveEnd = (end: 0 | 1, slice: number) =>
    session.apply((state, file) => {
      const cut = state.volume.cut[axis];
      return setCut(axis, end === 0 ? [slice - 1, cut[1]] : [cut[0], slice - 1])(state, file);
    });
  return (
    <ViewerRangeSlider
      label={slider}
      startName={`${slider}, first`}
      endName={`${slider}, last`}
      start={first + 1}
      end={last + 1}
      display={`${first + 1}–${last + 1}`}
      min={1}
      max={count}
      gap={0}
      valueText={(slice) => `${slice} of ${count}`}
      onStartChange={(slice) => moveEnd(0, slice)}
      onEndChange={(slice) => moveEnd(1, slice)}
    />
  );
}
