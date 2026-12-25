import * as React from "react"
import { Slider as SliderPrimitive } from "radix-ui"

import { cn } from "@/lib/utils"

function Slider({
  className,
  defaultValue,
  value,
  min = 0,
  max = 100,
  thumbLabels,
  valueText,
  "aria-label": label,
  "aria-labelledby": labelledBy,
  ...props
}: React.ComponentProps<typeof SliderPrimitive.Root> & {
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

  return (
    <SliderPrimitive.Root
      data-slot="slider"
      defaultValue={defaultValue}
      value={value}
      min={min}
      max={max}
      className={cn(
        "relative flex w-full touch-none items-center select-none data-[disabled]:opacity-(--disabled) data-[orientation=horizontal]:h-(--control-in) data-[orientation=vertical]:h-full data-[orientation=vertical]:min-h-44 data-[orientation=vertical]:w-auto data-[orientation=vertical]:flex-col",
        className
      )}
      {...props}
    >
      <SliderPrimitive.Track
        data-slot="slider-track"
        className={cn(
          "relative grow overflow-hidden rounded-pill bg-(--fill-3) data-[orientation=horizontal]:h-1 data-[orientation=horizontal]:w-full data-[orientation=vertical]:h-full data-[orientation=vertical]:w-1"
        )}
      >
        <SliderPrimitive.Range
          data-slot="slider-range"
          className={cn(
            "bg-primary absolute data-[orientation=horizontal]:h-full data-[orientation=vertical]:w-full"
          )}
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
