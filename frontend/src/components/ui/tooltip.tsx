import * as React from "react"
import { Tooltip as TooltipPrimitive } from "radix-ui"

import { focusCameFromKeyboard } from "@/lib/focusSource"
import { cn } from "@/lib/utils"

/** The pointer waits this long, so crossing a toolbar shows nothing. The keyboard waits for nothing. */
const TOOLTIP_DELAY_MS = 350

const HasTooltipProvider = React.createContext(false)

function TooltipProvider({
  delayDuration = TOOLTIP_DELAY_MS,
  ...props
}: React.ComponentProps<typeof TooltipPrimitive.Provider>) {
  return (
    <HasTooltipProvider.Provider value={true}>
      <TooltipPrimitive.Provider
        data-slot="tooltip-provider"
        delayDuration={delayDuration}
        {...props}
      />
    </HasTooltipProvider.Provider>
  )
}

function Tooltip({
  ...props
}: React.ComponentProps<typeof TooltipPrimitive.Root>) {
  return <TooltipPrimitive.Root data-slot="tooltip" {...props} />
}

function TooltipTrigger({
  onFocus,
  ...props
}: React.ComponentProps<typeof TooltipPrimitive.Trigger>) {
  return (
    <TooltipPrimitive.Trigger
      data-slot="tooltip-trigger"
      {...props}
      onFocus={(event) => {
        onFocus?.(event)
        // A menu or dialog that closes after a click gives its button focus, and nobody asked for the name.
        if (!focusCameFromKeyboard()) event.preventDefault()
      }}
    />
  )
}

function TooltipContent({
  className,
  sideOffset = 6,
  container,
  children,
  ...props
}: React.ComponentProps<typeof TooltipPrimitive.Content> & {
  /** Where it is put. A screen shown in full screen has to keep it inside itself. */
  container?: HTMLElement | null
}) {
  return (
    <TooltipPrimitive.Portal container={container ?? undefined}>
      <TooltipPrimitive.Content
        data-slot="tooltip-content"
        sideOffset={sideOffset}
        collisionPadding={8}
        className={cn(
          "pointer-events-none z-(--layer-menu) flex w-fit max-w-64 origin-(--radix-tooltip-content-transform-origin) items-center gap-2 rounded-row border border-raised-edge bg-popover bg-clip-padding px-2 py-1 text-caption text-balance text-popover-foreground shadow-(--shadow) [&_kbd]:font-mono [&_kbd]:text-muted-foreground",
          className
        )}
        {...props}
      >
        {children}
      </TooltipPrimitive.Content>
    </TooltipPrimitive.Portal>
  )
}

/* A name for a control that has no words, in place of the browser's own `title`. The child keeps its
   `aria-label`; the tip repeats it for the eye. Works with or without a provider above it, so a component
   can use it alone. Not for rows in a long list: write the words there. */
function Tip({
  label,
  shortcut,
  side = "top",
  align,
  container,
  children,
}: {
  label: React.ReactNode
  shortcut?: string
  children: React.ReactElement
} & Pick<React.ComponentProps<typeof TooltipContent>, "side" | "align" | "container">) {
  const hasProvider = React.useContext(HasTooltipProvider)
  const tip = (
    <Tooltip>
      {/* The control already carries these words as its name, so they are not its description too. */}
      <TooltipTrigger asChild aria-describedby={undefined}>
        {children}
      </TooltipTrigger>
      <TooltipContent side={side} align={align} container={container} aria-hidden="true">
        {label}
        {shortcut ? <kbd>{shortcut}</kbd> : null}
      </TooltipContent>
    </Tooltip>
  )
  return hasProvider ? tip : <TooltipProvider>{tip}</TooltipProvider>
}

export { Tip, Tooltip, TooltipTrigger, TooltipContent, TooltipProvider }
