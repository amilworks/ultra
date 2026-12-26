import {
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type ComponentProps,
  type FocusEvent,
  type ReactNode,
  type Ref,
} from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { NumberField } from "@/components/ui/number-field";
import { RepeatButton } from "@/components/ui/repeat-button";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Tip } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";

/* The panel beside the picture, where the controls for the data are. One group per question, one row or one
   slider per control, so every viewer reads the same. */

export function ViewerPanel({ className, ...props }: ComponentProps<"aside">) {
  return <aside className={cn("viewer-panel", className)} {...props} />;
}

export function ViewerPanelGroup({
  title,
  action,
  className,
  children,
  ...props
}: Omit<ComponentProps<"section">, "title"> & { title: string; action?: ReactNode }) {
  const headingId = useId();
  return (
    <section
      aria-labelledby={headingId}
      className={cn("grid min-w-0 grid-cols-1 gap-2", className)}
      {...props}
    >
      <div className="flex min-h-(--control-in) items-center justify-between gap-2">
        <h2 id={headingId} className="text-action text-foreground">
          {title}
        </h2>
        {action}
      </div>
      {children}
    </section>
  );
}

/** A group that starts closed: its name, one quiet line about what is in it while it is closed, and the rest
    on demand. */
export function ViewerPanelFold({
  title,
  summary,
  action,
  nameRef,
  open,
  onOpenChange,
  className,
  children,
  ...props
}: Omit<ComponentProps<"div">, "title"> & {
  title: string;
  summary?: ReactNode;
  /** At the end of the line with the name, open or closed. */
  action?: ReactNode;
  /** For an action that goes away when it is done: the name is where the focus goes then. */
  nameRef?: Ref<HTMLButtonElement>;
  /** For whoever opens it from outside, or remembers whether it was open. */
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
}) {
  const [ownOpen, setOwnOpen] = useState(false);
  const isOpen = open ?? ownOpen;
  const fold = useRef<HTMLDivElement>(null);
  const isPressed = useRef(false);
  useLayoutEffect(() => {
    // Below the edge of the panel nobody would see that something has opened.
    if (isPressed.current) fold.current?.scrollIntoView({ block: "nearest" });
    isPressed.current = false;
  }, [isOpen]);
  return (
    <Collapsible
      ref={fold}
      open={isOpen}
      onOpenChange={(next) => {
        isPressed.current = next;
        (onOpenChange ?? setOwnOpen)(next);
      }}
      className={cn("grid min-w-0 scroll-my-1", className)}
      {...props}
    >
      <div className="flex min-w-0 items-center justify-between gap-2">
        <CollapsibleTrigger asChild>
          <Button ref={nameRef} type="button" variant="ghost" className="-ml-2 pl-2">
            <ChevronRight
              aria-hidden="true"
              className={cn(
                "transition-transform duration-(--motion-geometry) motion-reduce:transition-none",
                isOpen && "rotate-90"
              )}
            />
            {title}
          </Button>
        </CollapsibleTrigger>
        {action}
      </div>
      {summary && !isOpen ? (
        <p className="pl-6 text-caption text-muted-foreground tabular-nums">{summary}</p>
      ) : null}
      <CollapsibleContent className="grid min-w-0 gap-4 pt-3">{children}</CollapsibleContent>
    </Collapsible>
  );
}

/** A name on the left, its control on the right. */
export function ViewerPanelRow({
  label,
  as: Row = "div",
  className,
  children,
  ...props
}: Omit<ComponentProps<"div">, "children"> & {
  label: ReactNode;
  /** `label` when the control inside takes its name from these words. */
  as?: "div" | "label";
  children: ReactNode;
}) {
  return (
    <Row
      className={cn("flex min-h-(--control) min-w-0 items-center justify-between gap-3 text-body", className)}
      {...(props as ComponentProps<"label"> & ComponentProps<"div">)}
    >
      <span className="min-w-0 text-foreground">{label}</span>
      {children}
    </Row>
  );
}

export function ViewerPanelSwitch({
  label,
  hint,
  checked,
  onCheckedChange,
  ...props
}: Omit<ComponentProps<"div">, "children"> & {
  label: string;
  /** One quiet line under it: what the picture means now, or for what it does nothing. */
  hint?: ReactNode;
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
}) {
  const hintId = useId();
  return (
    <div className="min-w-0">
      <ViewerPanelRow as="label" label={label} {...props}>
        <Switch
          aria-label={label}
          aria-describedby={hint ? hintId : undefined}
          checked={checked}
          onCheckedChange={onCheckedChange}
        />
      </ViewerPanelRow>
      {hint ? (
        <p id={hintId} className="text-caption text-muted-foreground">
          {hint}
        </p>
      ) : null}
    </div>
  );
}

export function ViewerPanelSelect({
  label,
  value,
  options,
  onValueChange,
  container,
  ...props
}: Omit<ComponentProps<"div">, "children"> & {
  label: string;
  value: string | undefined;
  options: ReadonlyArray<{ value: string; label: string }>;
  onValueChange: (value: string) => void;
  container?: HTMLElement | null;
}) {
  return (
    <ViewerPanelRow label={label} {...props}>
      <Select value={value} onValueChange={onValueChange}>
        <SelectTrigger aria-label={label} className="max-w-3/5 min-w-0">
          <SelectValue placeholder={label} />
        </SelectTrigger>
        <SelectContent container={container} position="popper" align="end">
          <SelectGroup>
            {options.map((option) => (
              <SelectItem key={option.value} value={option.value}>
                {option.label}
              </SelectItem>
            ))}
          </SelectGroup>
        </SelectContent>
      </Select>
    </ViewerPanelRow>
  );
}

/** Numbers to type that belong together. They share a line if each of them can be seen whole there, because
    nobody sees that the end of a number is missing. */
export function ViewerPanelNumbers({ className, ...props }: ComponentProps<"div">) {
  return <div className={cn("flex flex-wrap gap-x-3 gap-y-2", className)} {...props} />;
}

/** One of them, with its name beside it. */
export function ViewerPanelNumber({
  label,
  className,
  ...props
}: Omit<ComponentProps<typeof NumberField>, "id" | "digits"> & { label: string; digits: number }) {
  const id = useId();
  return (
    <div className={cn("flex flex-1 items-center justify-between gap-2 text-body", className)}>
      <label htmlFor={id} className="shrink-0">
        {label}
      </label>
      {/* As wide as the others where each has a line of its own, however long the names are. */}
      <NumberField id={id} className="basis-7/10" {...props} />
    </div>
  );
}

/** Label and value over a facts list, for what the picture is rather than what it can do. */
export function ViewerPanelFacts({
  rows,
  className,
  ...props
}: ComponentProps<"dl"> & { rows: ReadonlyArray<{ label: string; value: ReactNode }> }) {
  return (
    <dl className={cn("grid gap-2 text-body", className)} {...props}>
      {rows.map((row) => (
        <div key={row.label} className="flex min-w-0 items-baseline justify-between gap-4">
          <dt className="shrink-0 text-muted-foreground">{row.label}</dt>
          <dd className="min-w-0 text-right wrap-anywhere text-foreground tabular-nums">{row.value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** How the source values are spread, with the range they span and what was counted. */
export function ViewerHistogram({
  label,
  bins,
  range,
  sample,
  marker,
  className,
  ...props
}: ComponentProps<"div"> & {
  label: string;
  bins: readonly number[];
  range: string;
  sample: string;
  /** Where a threshold falls, in percent of the range. */
  marker?: number;
}) {
  const most = Math.max(1, ...bins);
  return (
    <div className={cn("grid min-w-0 gap-2", className)} {...props}>
      <div className="viewer-histogram" role="img" aria-label={label}>
        {bins.map((count, index) => (
          <span key={index} style={{ height: `${Math.max(4, (count / most) * 100)}%` }} />
        ))}
        {marker === undefined ? null : <i style={{ left: `${marker}%` }} />}
      </div>
      <div className="flex justify-between gap-3 text-caption text-muted-foreground tabular-nums">
        <span>{range}</span>
        <span>{sample}</span>
      </div>
    </div>
  );
}

/* A slider moves in whole ticks and the value is worked out from the tick. Source data has steps like 1e-7,
   where adding steps up drifts away from the value the reader asked for. */
const TICK_SLACK = 1e-9;

export const sliderTicks = (min: number, max: number, step: number): number =>
  step > 0 && max > min ? Math.max(1, Math.ceil((max - min) / step - TICK_SLACK)) : 0;

export const valueToTick = (value: number, min: number, max: number, step: number): number =>
  Number.isFinite(value) && step > 0
    ? Math.min(sliderTicks(min, max, step), Math.max(0, Math.round((value - min) / step)))
    : 0;

export const tickToValue = (tick: number, min: number, max: number, step: number): number =>
  Math.min(max, Number((min + tick * step).toPrecision(12)));

/** Where there is nothing to choose between, the handle stays at the start and cannot be moved. */
const tickRange = (min: number, max: number, step: number) => {
  const ticks = sliderTicks(min, max, step);
  return { min: 0, max: Math.max(1, ticks), step: 1, disabled: ticks === 0 };
};

type SliderEditing = {
  /** The hand is on the slider: work that can wait should wait. */
  onEditStart?: () => void;
  onEditEnd?: () => void;
};

const editingHandlers = ({ onEditStart, onEditEnd }: SliderEditing) => ({
  onPointerDown: onEditStart,
  onPointerUp: onEditEnd,
  onPointerCancel: onEditEnd,
  onKeyDown: onEditStart,
  onKeyUp: onEditEnd,
  onBlur: ({ currentTarget, relatedTarget }: FocusEvent<HTMLElement>) => {
    // On its way to another handle of the same slider the focus is still under the hand.
    if (!currentTarget.contains(relatedTarget)) onEditEnd?.();
  },
});

export function ViewerSlider({
  label,
  name = label,
  value,
  display,
  min,
  max,
  step = 1,
  onValueChange,
  onEditStart,
  onEditEnd,
  className,
  ...props
}: Omit<ComponentProps<"div">, "children"> &
  SliderEditing & {
    label: string;
    /** The name for a screen reader, when the visible label leans on what is around it. */
    name?: string;
    value: number;
    /** The value as the screen writes it, with its unit. */
    display: string;
    min: number;
    max: number;
    step?: number;
    onValueChange: (value: number) => void;
  }) {
  return (
    <div className={cn("grid min-w-0", className)} {...props}>
      <div className="flex min-w-0 items-baseline justify-between gap-3 text-body">
        <span className="min-w-0">{label}</span>
        <span className="viewer-slider-value">{display}</span>
      </div>
      <Slider
        aria-label={name}
        {...tickRange(min, max, step)}
        value={[valueToTick(value, min, max, step)]}
        valueText={() => display}
        onValueChange={([tick]) => onValueChange(tickToValue(tick, min, max, step))}
        {...editingHandlers({ onEditStart, onEditEnd })}
      />
    </div>
  );
}

/** A slider through what is counted, such as slices. The number is a field, and beside it one goes back and
    on by one. */
export function ViewerStepSlider({
  label,
  index,
  count,
  note,
  start,
  isPlaying = false,
  container,
  onHold,
  onIndexChange,
  onSilentChange,
  className,
  ...props
}: Omit<ComponentProps<"div">, "children"> & {
  label: string;
  /** Counts from 0, and on the screen from 1. */
  index: number;
  /** At least 2: one alone has no slider. */
  count: number;
  /** What else there is to say about this one: a time, a range. */
  note?: string | null;
  /** Stands before the line: a button that lets it go along by itself. */
  start?: ReactNode;
  /** Whether it goes along by itself. A screen reader hears that, and not every step. */
  isPlaying?: boolean;
  /** Where the tips open. */
  container?: HTMLElement | null;
  /** Somebody has a hand on the slider. That may change nothing: a key at its end, a handle that is held still. */
  onHold?: () => void;
  onIndexChange: (index: number) => void;
  /** Follows a change of which a screen reader says nothing by itself: by a button, or by a number that was
      typed. A slider says where it is. */
  onSilentChange?: (index: number) => void;
}) {
  const goTo = (wanted: number) => {
    const next = Math.min(Math.max(wanted, 0), count - 1);
    onIndexChange(next);
    onSilentChange?.(next);
  };
  const takeTyped = (typed: string) => {
    // The app writes 1,200 for twelve hundred.
    const number = Number.parseInt(typed.replace(/[,\s](?=\d{3})/g, ""), 10);
    if (Number.isFinite(number)) goTo(number - 1);
  };
  return (
    <div className={cn("grid min-w-0", className)} {...props}>
      <div className="flex h-(--control-in) min-w-0 items-center gap-2 text-body pointer-coarse:h-(--control)">
        <span className="min-w-0 flex-1 truncate">{label}</span>
        {note ? (
          <span className="min-w-0 truncate text-caption text-muted-foreground tabular-nums">{note}</span>
        ) : null}
        <NumberField
          aria-label={label}
          inputMode="numeric"
          value={String(index + 1)}
          digits={String(count).length}
          end={`/${count}`}
          onEnter={takeTyped}
        />
        <div className="flex pointer-coarse:gap-2">
          <Tip label="Previous" container={container}>
            <RepeatButton
              variant="ghost"
              size="icon-sm"
              aria-label={`${label}, previous`}
              disabled={index <= 0}
              onStep={() => goTo(index - 1)}
            >
              <ChevronLeft aria-hidden="true" />
            </RepeatButton>
          </Tip>
          <Tip label="Next" container={container}>
            <RepeatButton
              variant="ghost"
              size="icon-sm"
              aria-label={`${label}, next`}
              disabled={index >= count - 1}
              onStep={() => goTo(index + 1)}
            >
              <ChevronRight aria-hidden="true" />
            </RepeatButton>
          </Tip>
        </div>
      </div>
      <div className="flex h-5 min-w-0 items-center gap-1 pointer-coarse:h-(--control) pointer-coarse:gap-2">
        {start ? <div className="-ml-1.5">{start}</div> : null}
        <Slider
          aria-label={label}
          className="h-5 min-w-0 flex-1 pointer-coarse:h-(--control)"
          min={1}
          max={count}
          value={[index + 1]}
          valueText={() =>
            isPlaying ? "Playing" : [`${index + 1} of ${count}`, note].filter(Boolean).join(", ")
          }
          onValueChange={([number]) => onIndexChange(number - 1)}
          // Until it is lifted, a finger may only want to scroll.
          onPointerDown={({ pointerType }) => {
            if (pointerType === "mouse") onHold?.();
          }}
          onPointerUp={onHold}
          onKeyDown={({ key }) => {
            if (/^(Arrow|Page|Home|End)/.test(key)) onHold?.();
          }}
        />
      </div>
    </div>
  );
}

/** Two handles on one line, for a range that is cut from both ends. */
export function ViewerRangeSlider({
  label,
  startName,
  endName,
  start,
  end,
  display,
  min,
  max,
  step = 1,
  gap = 1,
  valueText,
  onStartChange,
  onEndChange,
  className,
  ...props
}: Omit<ComponentProps<"div">, "children"> & {
  label: string;
  startName: string;
  endName: string;
  start: number;
  end: number;
  display: string;
  min: number;
  max: number;
  step?: number;
  /** The least that has to stay between the handles, in steps. */
  gap?: number;
  valueText: (value: number) => string;
  onStartChange: (value: number) => void;
  onEndChange: (value: number) => void;
}) {
  const startTick = valueToTick(start, min, max, step);
  const endTick = valueToTick(end, min, max, step);
  return (
    <div className={cn("grid min-w-0", className)} {...props}>
      <div className="flex min-w-0 items-baseline justify-between gap-3 text-body">
        <span className="min-w-0">{label}</span>
        <span className="viewer-slider-value">{display}</span>
      </div>
      <Slider
        thumbLabels={[startName, endName]}
        {...tickRange(min, max, step)}
        minStepsBetweenThumbs={gap}
        value={[startTick, endTick]}
        valueText={(tick) => valueText(tickToValue(tick, min, max, step))}
        onValueChange={([nextStart, nextEnd]) => {
          if (nextStart !== startTick) onStartChange(tickToValue(nextStart, min, max, step));
          if (nextEnd !== endTick) onEndChange(tickToValue(nextEnd, min, max, step));
        }}
      />
    </div>
  );
}

/** How often values occur, in equal parts of the way from one value to another. */
export interface ViewerHistogramBins {
  counts: readonly number[];
  from: number;
  to: number;
}

/** All bars as one shape, each 1 wide and the longest 1 high. They are logarithms, or the few bright samples
    that matter could not be seen beside the many of the background. Nothing counted is no bar. */
export const histogramShape = (counts: readonly number[]): string => {
  const most = Math.log1p(Math.max(0, ...counts));
  const bars = counts.map((count, index) => `V${count > 0 ? 1 - Math.log1p(count) / most : 1}H${index + 1}`);
  return `M0 1${bars.join("")}V1Z`;
};

/** Where on a line a value lies, in percent. */
const percentOf = (value: number, min: number, max: number) =>
  Math.min(Math.max((value - min) / (max - min), 0), 1) * 100;

/** A histogram with a range on it: two handles on the line that the bars stand on. */
export function ViewerHistogramRange({
  label,
  startName,
  endName,
  bins,
  start,
  end,
  min,
  max,
  step,
  valueText,
  onRangeChange,
  onEditStart,
  onEditEnd,
  className,
  ...props
}: Omit<ComponentProps<"div">, "children"> &
  SliderEditing & {
    label: string;
    startName: string;
    endName: string;
    /** They may belong to another stretch of values than the line: they stand where they belong. */
    bins: ViewerHistogramBins | null;
    start: number;
    end: number;
    min: number;
    max: number;
    step: number;
    valueText: (value: number) => string;
    onRangeChange: (start: number, end: number) => void;
  }) {
  const startTick = valueToTick(start, min, max, step);
  const endTick = valueToTick(end, min, max, step);
  // An end that is not moved keeps its value, which may lie between two steps.
  const present = new Map([
    [endTick, end],
    [startTick, start],
  ]);
  const valueAt = (tick: number) => present.get(tick) ?? tickToValue(tick, min, max, step);
  return (
    <div className={cn("relative h-14 min-w-0", className)} {...props}>
      <HistogramWith label={label} bins={bins} min={min} max={max} start={start} end={end} />
      <Slider
        thumbLabels={[startName, endName]}
        className="h-full pt-9"
        {...tickRange(min, max, step)}
        value={[startTick, endTick]}
        valueText={(_, index) => valueText(index === 0 ? start : end)}
        onValueChange={([nextStart, nextEnd]) => onRangeChange(valueAt(nextStart), valueAt(nextEnd))}
        {...editingHandlers({ onEditStart, onEditEnd })}
      />
    </div>
  );
}

/** A histogram with one handle on it: what lies above it is what counts. */
export function ViewerHistogramThreshold({
  label,
  name,
  bins,
  value,
  start,
  min,
  max,
  step,
  valueText,
  onValueChange,
  onEditStart,
  onEditEnd,
  className,
  ...props
}: Omit<ComponentProps<"div">, "children"> &
  SliderEditing & {
    label: string;
    /** What the handle is called. */
    name: string;
    /** As for a range. */
    bins: ViewerHistogramBins | null;
    value: number;
    /** Where the bars above it begin. The samples that have this value itself are not above it. */
    start: number;
    min: number;
    max: number;
    step: number;
    valueText: (value: number) => string;
    onValueChange: (value: number) => void;
  }) {
  return (
    <div className={cn("relative h-14 min-w-0", className)} {...props}>
      <HistogramWith label={label} bins={bins} min={min} max={max} start={start} end={max} />
      <Slider
        aria-label={name}
        fillsAbove
        className="h-full pt-9"
        {...tickRange(min, max, step)}
        value={[valueToTick(value, min, max, step)]}
        valueText={() => valueText(value)}
        onValueChange={([tick]) => onValueChange(tickToValue(tick, min, max, step))}
        {...editingHandlers({ onEditStart, onEditEnd })}
      />
    </div>
  );
}

/** The bars, and those from one value to another more clearly. */
function HistogramWith({
  label,
  bins,
  min,
  max,
  start,
  end,
}: {
  label: string;
  bins: ViewerHistogramBins | null;
  min: number;
  max: number;
  start: number;
  end: number;
}) {
  if (!bins) return null;
  const [before, after] = [percentOf(start, min, max), 100 - percentOf(end, min, max)];
  return (
    // As wide as the way that the middle of a handle can go.
    <div role="img" aria-label={label} className="absolute inset-x-2.5 top-0 h-11">
      <HistogramBars bins={bins} min={min} max={max} className="text-(--mark-faint)" />
      <HistogramBars
        bins={bins}
        min={min}
        max={max}
        className="text-(--mark)"
        style={{ clipPath: `inset(0 ${after}% 0 ${before}%)` }}
      />
    </div>
  );
}

function HistogramBars({
  bins: { counts, from, to },
  min,
  max,
  className,
  style,
}: Pick<ComponentProps<"svg">, "className" | "style"> & {
  bins: ViewerHistogramBins;
  min: number;
  max: number;
}) {
  const barsPerValue = counts.length / (to - from);
  return (
    <svg
      aria-hidden="true"
      viewBox={`${(min - from) * barsPerValue} 0 ${(max - min) * barsPerValue} 1`}
      preserveAspectRatio="none"
      className={cn("absolute inset-0 size-full fill-current", className)}
      style={style}
    >
      <path d={histogramShape(counts)} />
    </svg>
  );
}
