import * as React from "react"
import { Slider as SliderPrimitive } from "radix-ui"

import { cn } from "@/lib/utils"

/* A line to drag along. It lies level: nothing in Ultra needs one that stands. */
function Slider({
  className,
  defaultValue,
  value,
  min = 0,
  max = 100,
  thumbLabels,
  valueText,
  onValueChange,
  onPointerDown,
  onPointerCancel,
  "aria-label": label,
  "aria-labelledby": labelledBy,
  ...props
}: Omit<React.ComponentProps<typeof SliderPrimitive.Root>, "orientation"> & {
  /** One name for each handle. A slider with one handle takes the name of the slider. */
  thumbLabels?: string[]
  /** What is read out for a handle when its bare number is not what the screen shows. */
  valueText?: (value: number, index: number) => string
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
  const untouched = React.useRef(_values)

  return (
    <SliderPrimitive.Root
      data-slot="slider"
      defaultValue={defaultValue}
      value={value}
      min={min}
      max={max}
      className={cn(
        // A finger that moves up or down is scrolling the panel, not the slider.
        "relative flex h-(--control-in) w-full touch-pan-y items-center select-none data-[disabled]:opacity-(--disabled)",
        // `before`, so it lies under the handles, which a finger must still be able to take hold of.
        "pointer-coarse:before:absolute pointer-coarse:before:inset-x-0 pointer-coarse:before:inset-y-(--touch-inset)",
        className
      )}
      onValueChange={onValueChange}
      onPointerDown={(event) => {
        untouched.current = _values
        onPointerDown?.(event)
      }}
      onPointerCancel={(event) => {
        // The handle goes to a finger as soon as it comes down. When the browser then takes the finger for a
        // scroll, nobody meant to move the handle, and it goes back.
        if (String(untouched.current) !== String(_values)) onValueChange?.(untouched.current)
        onPointerCancel?.(event)
      }}
      {...props}
    >
      <SliderPrimitive.Track
        data-slot="slider-track"
        className="relative h-1 grow overflow-hidden rounded-pill bg-(--fill-3)"
      >
        <SliderPrimitive.Range
          data-slot="slider-range"
          className="absolute h-full bg-primary"
        />
      </SliderPrimitive.Track>
      {Array.from({ length: _values.length }, (_, index) => (
        <SliderPrimitive.Thumb
          data-slot="slider-thumb"
          key={index}
          // The handle is the control, so it carries the name. The box around it has no role.
          aria-label={thumbLabels?.[index] ?? label}
          aria-labelledby={thumbLabels ? undefined : labelledBy}
          aria-valuetext={valueText?.(_values[index], index)}
          // The edge is the ground it lies on, so the handle reads as cut out of the line.
          className="block size-5 shrink-0 rounded-pill border-2 border-(--slider-ground,var(--bg-main)) bg-primary focus-visible:outline-2 focus-visible:outline-solid focus-visible:outline-offset-1 disabled:pointer-events-none"
        />
      ))}
    </SliderPrimitive.Root>
  )
}

export { Slider }
