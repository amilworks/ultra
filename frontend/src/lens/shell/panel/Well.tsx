/** Which picture of a plate is open: its well, and the field in it. */
import { useMemo, useState } from "react";
import { ChevronLeft, ChevronRight, type LucideIcon } from "lucide-react";
import { NumberField } from "@/components/ui/number-field";
import { RepeatButton } from "@/components/ui/repeat-button";
import { Tip } from "@/components/ui/tooltip";
import {
  ViewerPanelGroup,
  ViewerPanelSelect,
  ViewerStepSlider,
} from "@/components/viewer/ViewerPanel";
import {
  acquisitionsIn,
  fieldsWith,
  inWell,
  wellBeside,
  wellName,
  wellOf,
  wellTyped,
  wishOf,
  type Plate,
} from "../../model/plate";
import { useWhole } from "../../store";
import { useLens } from "../context";
import { KEEPS_FOCUS } from "../focus";
import { hasMap, WellMap } from "./WellMap";

export function Well({ plate }: { plate: Plate }) {
  const { controller, picture } = useLens();
  const [pointed, setPointed] = useState<string | null>(null);
  // It may still be on its way. One can go on from there.
  const asked = useWhole(controller.asked) ?? picture;
  const well = wellOf(asked);
  const go = (next: string) => {
    if (next !== well) controller.openPicture(inWell(next, asked));
  };
  const longest = useMemo(
    () => Math.max(...plate.wells.map((one) => wellName(one).length)),
    [plate.wells],
  );
  const isOther = pointed !== null && pointed !== well;
  const from = { plate, asked };
  return (
    <ViewerPanelGroup
      {...KEEPS_FOCUS}
      title="Well"
      action={
        <div className="flex min-w-0 items-center gap-2">
          {isOther ? (
            <span aria-hidden="true" className="truncate text-caption text-muted-foreground">
              {wellName(pointed)}
              {plate.wells.includes(pointed) ? null : ", no picture"}
            </span>
          ) : null}
          <NumberField
            aria-label="Well"
            value={wellName(well)}
            digits={Math.min(Math.max(longest, 3), 8)}
            onEnter={(typed) => go(wellTyped(plate, typed) ?? well)}
          />
          <div className="flex pointer-coarse:gap-2">
            <Step {...from} name="Previous" shortcut="P" step={-1} Icon={ChevronLeft} />
            <Step {...from} name="Next" shortcut="N" step={1} Icon={ChevronRight} />
          </div>
        </div>
      }
    >
      {hasMap(plate) ? (
        <WellMap
          plate={plate}
          open={well}
          onOpen={go}
          onPoint={setPointed}
          // Held, a key waits for each picture, so that all of them are seen.
          takesNext={() => controller.isThere}
        />
      ) : null}
      <Fields plate={plate} asked={asked} />
    </ViewerPanelGroup>
  );
}

function Step({ name, shortcut, step, Icon, plate, asked }: {
  name: string;
  shortcut: string;
  step: 1 | -1;
  Icon: LucideIcon;
  plate: Plate;
  asked: string;
}) {
  const { controller, portal } = useLens();
  const next = wellBeside(plate, asked, step, controller.lost);
  return (
    <Tip label={name} shortcut={shortcut} container={portal}>
      <RepeatButton
        variant="ghost"
        size="icon-sm"
        aria-label={`Well, ${name.toLowerCase()}`}
        aria-keyshortcuts={shortcut.toLowerCase()}
        disabled={next === null}
        onStep={() => next !== null && controller.openPicture(next)}
      >
        <Icon aria-hidden="true" />
      </RepeatButton>
    </Tip>
  );
}

/** The fields of the open well. While another one is on its way, they stand for those of that one,
 * which nobody knows yet. */
function Fields({ plate, asked }: { plate: Plate; asked: string }) {
  const { controller, picture, portal } = useLens();
  const last = inWell(wellOf(picture), asked);
  const open = plate.fields.some(({ path }) => path === last) ? last : picture;
  const { acquisition, number } = wishOf(plate, open);
  const acquisitions = acquisitionsIn(plate);
  const fields = fieldsWith(plate, open);
  const go = (path: string | undefined) => {
    if (path !== undefined && path !== open) controller.openPicture(inWell(wellOf(asked), path));
  };
  const choose = (id: string) => {
    const others = plate.fields.filter((field) => field.acquisition === id);
    go((others[number] ?? others[0])?.path);
  };
  return (
    <>
      {acquisitions.length > 1 ? (
        <ViewerPanelSelect
          label="Acquisition"
          value={acquisition}
          options={acquisitions.map(({ id, name }) => ({ value: id, label: name }))}
          onValueChange={choose}
          container={portal}
        />
      ) : null}
      {fields.length > 1 ? (
        <ViewerStepSlider
          label="Field"
          index={number}
          count={fields.length}
          onIndexChange={(next) => go(fields[next]?.path)}
          container={portal}
        />
      ) : null}
    </>
  );
}
