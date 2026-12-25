import * as React from "react"

import { cn } from "@/lib/utils"
import { Button } from "@/components/ui/button"

/** So long it is held before it goes on by itself, and then it steps this often. */
const HOLD_MS = 400
const REPEAT_MS = 80

/* A button that takes one step when it is pressed, and goes on for as long as it is held. The step belongs to
   the click and not to the finger coming down, which may only want to scroll. After the last step it is off
   and still has the focus, which a `disabled` button loses. */
function RepeatButton({
  onStep,
  disabled = false,
  className,
  ...props
}: Omit<React.ComponentProps<typeof Button>, "onClick"> & { onStep: () => void }) {
  const [isHeld, setHeld] = React.useState(false)
  const hasRepeated = React.useRef(false)
  const step = React.useEffectEvent(onStep)
  // Off, it no longer hears that it is let go.
  if (isHeld && disabled) setHeld(false)

  React.useEffect(() => {
    if (!isHeld) return
    let timer = window.setTimeout(function repeat() {
      hasRepeated.current = true
      step()
      timer = window.setTimeout(repeat, REPEAT_MS)
    }, HOLD_MS)
    return () => window.clearTimeout(timer)
  }, [isHeld])

  const letGo = () => setHeld(false)
  return (
    <Button
      type="button"
      className={cn("touch-manipulation select-none", className)}
      {...props}
      aria-disabled={disabled}
      // A `Tip` around the button has handlers of its own for the same events. These do not replace them.
      onPointerDownCapture={(event) => {
        hasRepeated.current = false
        setHeld(event.button === 0)
      }}
      onPointerUpCapture={letGo}
      onPointerCancelCapture={letGo}
      onMouseLeave={letGo}
      onContextMenu={(event) => event.preventDefault()}
      onClickCapture={(event) => {
        // The click at the end of a long press is not one more step. A key clicks without a pointer.
        if (!disabled && (event.detail === 0 || !hasRepeated.current)) onStep()
      }}
    />
  )
}

export { RepeatButton }
