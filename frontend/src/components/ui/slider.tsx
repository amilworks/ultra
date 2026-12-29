import * as React from "react"
import { Slider as SliderPrimitive } from "radix-ui"

import { cn } from "@/lib/utils"

/** Within so many pixels a browser decides whether a finger scrolls. */
const FINGER_SLOP = 10

/** How far along the line a value is, in percent. */
const percentAt = (value: number, min: number, max: number) =>
  Math.min(Math.max(((value - min) / (max - min)) * 100, 0), 100)

/* A line to drag along. It lies level: nothing in Ultra needs one that stands.

   Radix draws the handles nearer to the middle, by up to half their width, so that they stay within the line. But
   it reads the pointer as if it did not, and a handle would jump as soon as it is taken hold of. So the line that
   Radix knows ends half a handle before the one that is seen, and the handles are put where their values are. */
function Slider({
  className,
  defaultValue,
  value,
  min = 0,
  max = 100,
  thumbLabels,
  valueText,
  fillsAbove = false,
  onValueChange,
  onPointerDown,
  onPointerMove,
  onPointerUp,
  onPointerCancel,
  onKeyDown,
  minStepsBetweenThumbs = 0,
  "aria-label": label,
  "aria-labelledby": labelledBy,
  ...props
}: Omit<React.ComponentProps<typeof SliderPrimitive.Root>, "orientation"> & {
  /** One name for each handle. A slider with one handle takes the name of the slider. */
  thumbLabels?: string[]
  /** What is read out for a handle when its bare number is not what the screen shows. */
  valueText?: (value: number, index: number) => string
  /** Whether what lies above the only handle is what counts, and not what lies below it. */
  fillsAbove?: boolean
}) {
  const _values = React.useMemo(
    () =>
      Array.isArray(value)
        ? value
        : Array.isArray(defaultValue)
          ? defaultValue
          : [min, max],
    [value, defaultValue, min, max]
  )
  /** Where a finger came down, and what it would set. It may only want to scroll. So nothing changes until it
      has gone sideways or is lifted. */
  const finger = React.useRef<{ x: number; y: number; values?: number[] } | null>(null)

  /** Of several handles Radix moves the first one with Home and the last one with End, whichever has the focus.
      Here it is the one with the focus, and it goes as far as the next one. */
  const goToNeighbour = (event: React.KeyboardEvent<HTMLElement>) => {
    const index = [...event.currentTarget.querySelectorAll("[role=slider]")].indexOf(event.target as Element)
    const side = event.key === "Home" ? -1 : event.key === "End" ? 1 : 0
    const limit = _values[index + side]
    if (index < 0 || side === 0 || limit === undefined) return
    event.preventDefault()
    const to = limit - side * minStepsBetweenThumbs * (props.step ?? 1)
    onValueChange?.(_values.map((own, other) => (other === index ? to : own)))
  }

  return (
    <SliderPrimitive.Root
      data-slot="slider"
      defaultValue={defaultValue}
      value={value}
      min={min}
      max={max}
      className={cn(
        // A finger that moves up or down is scrolling the panel, not the slider.
        "relative mx-2.5 flex h-(--control-in) touch-pan-y items-center select-none data-[disabled]:opacity-(--disabled)",
        // The whole line can be pressed. `before`, so it lies under the handles, which a finger must still be able
        // to take hold of.
        "before:absolute before:-inset-x-2.5 before:inset-y-0 pointer-coarse:before:inset-y-(--touch-inset)",
        className
      )}
      onValueChange={(values) => {
        if (finger.current) finger.current.values = values
        else onValueChange?.(values)
      }}
      onPointerDown={(event) => {
        const canScroll = event.pointerType === "touch" || event.pointerType === "pen"
        finger.current = canScroll ? { x: event.clientX, y: event.clientY } : null
        onPointerDown?.(event)
      }}
      onPointerMove={(event) => {
        if (finger.current) {
          const { x, y } = finger.current
          const sideways = Math.abs(event.clientX - x)
          if (sideways >= FINGER_SLOP && sideways > Math.abs(event.clientY - y)) finger.current = null
        }
        onPointerMove?.(event)
      }}
      onPointerUp={(event) => {
        const values = finger.current?.values
        finger.current = null
        if (values) onValueChange?.(values)
        onPointerUp?.(event)
      }}
      onPointerCancel={(event) => {
        finger.current = null
        onPointerCancel?.(event)
      }}
      onKeyDown={(event) => {
        onKeyDown?.(event)
        goToNeighbour(event)
      }}
      minStepsBetweenThumbs={minStepsBetweenThumbs}
      {...props}
    >
      <SliderPrimitive.Track
        data-slot="slider-track"
        className="relative -mx-2.5 h-1 grow overflow-hidden rounded-pill bg-(--fill-3)"
      >
        {fillsAbove ? (
          <span
            data-slot="slider-range"
            className="absolute right-0 h-full bg-primary"
            style={{ left: `${percentAt(_values[0], min, max)}%` }}
          />
        ) : (
          <SliderPrimitive.Range
            data-slot="slider-range"
            className="absolute h-full bg-primary"
          />
        )}
      </SliderPrimitive.Track>
      {_values.map((ownValue, index) => (
        <SliderPrimitive.Thumb
          data-slot="slider-thumb"
          key={index}
          // The handle is the control, so it carries the name. The box around it has no role.
          aria-label={thumbLabels?.[index] ?? label}
          aria-labelledby={thumbLabels ? undefined : labelledBy}
          aria-valuetext={valueText?.(ownValue, index)}
          // In parts of its own width, which is what Radix goes by.
          style={{ transform: `translateX(${percentAt(ownValue, min, max) - 50}%)` }}
          // The edge is the ground it lies on, so the handle reads as cut out of the line.
          className="block size-5 shrink-0 rounded-pill border-2 border-(--slider-ground,var(--bg-main)) bg-primary focus-visible:outline-2 focus-visible:outline-solid focus-visible:outline-offset-1 disabled:pointer-events-none"
        />
      ))}
    </SliderPrimitive.Root>
  )
}

export { Slider }
