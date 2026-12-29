/** Saves a video of the stage: through the slices, through time, or once around a volume. */
import { useEffect, useId, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Field } from "@/components/ui/field";
import { NumberField } from "@/components/ui/number-field";
import { Problem } from "@/components/ui/problem";
import { Progress } from "@/components/ui/progress";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { downloadBlob, exportFileStem } from "@/components/viewer/captureView";
import { speedsFor, speedText, stepsAlong, type Course } from "../../model/course";
import {
  countOf,
  plansFor,
  planText,
  progressText,
  videoName,
  type Plan,
} from "../../model/video";
import { useLens } from "../context";
import { film } from "./film";

export interface VideoDialogProps {
  /** The name of the file. */
  name: string;
  /** What is filmed. */
  stage: Element;
  /** What goes on in it at first. */
  course: Course | null;
  onClose: () => void;
}

export function VideoDialog({ name, stage, course: wanted, onClose }: VideoDialogProps) {
  const { session, picture: image, say } = useLens();
  const { file } = session;
  // Nothing else can be set while the dialog is open.
  const [before] = useState(() => session.state.get());
  const [plans] = useState(() => plansFor(file, before));
  const [plan, setPlan] = useState(() => plans.find((one) => one.course === wanted) ?? plans[0]);
  const [step, setStep] = useState<"choosing" | "making" | "failed">("choosing");
  const [done, setDone] = useState(0);
  const end = useRef<AbortController | null>(null);
  useEffect(() => () => end.current?.abort(), []);

  const { course } = plan;
  const isMaking = step === "making";
  const make = async () => {
    // A key still presses the button while it waits.
    if (isMaking) return;
    const mine = new AbortController();
    end.current = mine;
    setDone(0);
    setStep("making");
    try {
      const video = await film(session, stage, plan, mine.signal, setDone);
      downloadBlob(video, `${exportFileStem(name)}-${videoName(file, before, image, plan)}.mp4`);
      say("Saved");
      onClose();
    } catch {
      if (!mine.signal.aborted) setStep("failed");
    }
  };

  return (
    <Dialog open onOpenChange={onClose}>
      <DialogContent
        // With everything in it, it is higher than a phone that is held sideways.
        className="max-h-dvh overflow-y-auto"
        aria-describedby={undefined}
        onInteractOutside={(event) => {
          // A press beside it is no reason to throw everything away.
          if (isMaking) event.preventDefault();
        }}
      >
        <DialogHeader>
          <DialogTitle>Save video</DialogTitle>
        </DialogHeader>
        {isMaking ? (
          <Progress label={progressText(plan, done)} max={countOf(plan)} value={done} />
        ) : (
          <div className="grid gap-4">
            {step === "failed" ? <Problem title="The video couldn’t be made" /> : null}
            {plans.length > 1 ? (
              <ToggleGroup
                type="single"
                aria-label="What moves"
                className="w-full"
                value={String(course)}
                onValueChange={(chosen) => {
                  const next = plans.find((one) => String(one.course) === chosen);
                  if (next) setPlan(next);
                }}
              >
                {plans.map((one) => (
                  <ToggleGroupItem key={one.course} value={String(one.course)} className="flex-1">
                    {one.label}
                  </ToggleGroupItem>
                ))}
              </ToggleGroup>
            ) : null}
            {course === "turn" ? null : <Choices plan={plan} course={course} onPlan={setPlan} />}
            <p className="text-caption text-muted-foreground tabular-nums">{planText(plan)}</p>
          </div>
        )}
        <DialogFooter>
          <Button type="button" variant="outline" onClick={onClose}>
            Cancel
          </Button>
          {/* It stays, or the second press of a double click would meet Cancel in its place. */}
          <Button type="button" aria-disabled={isMaking} onClick={() => void make()}>
            {step === "failed" ? "Try again" : "Save video"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

/** From where to where, and how fast. */
function Choices({
  plan,
  course,
  onPlan,
}: {
  plan: Plan;
  course: Course;
  onPlan: (plan: Plan) => void;
}) {
  const { session } = useLens();
  const { file } = session;
  const { first, last, rate } = plan;
  const id = useId();
  const steps = stepsAlong(file, course);
  const take = (key: "first" | "last") => (typed: string) => {
    const number = Number.parseInt(typed.replace(/[,\s](?=\d{3})/g, ""), 10);
    if (!Number.isFinite(number)) return;
    const wanted = Math.min(Math.max(number, 1), steps) - 1;
    // The other end goes along.
    onPlan({
      ...plan,
      first: key === "first" ? wanted : Math.min(first, wanted),
      last: key === "last" ? wanted : Math.max(last, wanted),
    });
  };
  return (
    // Beside numbers of five digits there is no room for the speed, which then has its own line.
    // Its least width is that of a long one, so that nothing moves when another speed is chosen.
    <div className="flex flex-wrap gap-x-2.5 gap-y-3">
      <Field label="From" htmlFor={`${id}first`} className="flex-1">
        <NumberField
          id={`${id}first`}
          inputMode="numeric"
          className="h-(--control) min-w-min rounded-(--corner)"
          value={String(first + 1)}
          digits={String(steps).length}
          end={`/${steps}`}
          onEnter={take("first")}
        />
      </Field>
      <Field label="To" htmlFor={`${id}last`} className="flex-1">
        <NumberField
          id={`${id}last`}
          inputMode="numeric"
          className="h-(--control) min-w-min rounded-(--corner)"
          value={String(last + 1)}
          digits={String(steps).length}
          end={`/${steps}`}
          onEnter={take("last")}
        />
      </Field>
      <Field label="Speed" htmlFor={`${id}speed`} className="min-w-37 flex-1 max-md:basis-full">
        <Select
          value={String(rate)}
          onValueChange={(speed) => onPlan({ ...plan, rate: Number(speed) })}
        >
          <SelectTrigger id={`${id}speed`} className="w-full tabular-nums">
            <SelectValue />
          </SelectTrigger>
          <SelectContent position="popper" align="end">
            <SelectGroup>
              {speedsFor(file, session.state.get(), course).map((speed) => (
                <SelectItem key={speed} value={String(speed)}>
                  {speedText(file, course, speed)}
                </SelectItem>
              ))}
            </SelectGroup>
          </SelectContent>
        </Select>
      </Field>
    </div>
  );
}
