import * as React from "react"

import { cn } from "@/lib/utils"

/* A number that is read more often than it is typed. It follows what it is given until somebody types. Then
   what was typed stays, whatever changes around it: Enter takes it, and so does leaving the field, and Esc
   brings the number back. As in `SearchField`, the shell is the field. */
function NumberField({
  value,
  digits,
  end,
  onEnter,
  onKeyDown,
  className,
  ...props
}: Omit<React.ComponentProps<"input">, "value" | "type" | "size"> & {
  /** The number as the screen writes it. */
  value: string
  /** Room for so many digits. A field in a wider place fills it, and so does one without this. */
  digits?: number
  /** Stands behind the number, in the same field: a total, a unit. */
  end?: React.ReactNode
  /** Gets what was typed, which may be anything. */
  onEnter: (typed: string) => void
}) {
  const [typed, setTyped] = React.useState<string | null>(null)
  const shell = React.useRef<HTMLLabelElement>(null)
  const input = React.useRef<HTMLInputElement>(null)
  const isTyping = typed !== null

  const take = () => {
    if (typed === null) return
    setTyped(null)
    onEnter(typed)
  }

  // Whoever comes to the field wants another number, and not to add digits to this one.
  React.useLayoutEffect(() => {
    if (!isTyping && document.activeElement === input.current) input.current?.select()
  }, [isTyping, value])

  // Esc ends the typing and nothing else. A sheet around the field listens at the document, so this has to
  // hear it first.
  React.useEffect(() => {
    if (!isTyping) return
    const onEscape = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.target !== input.current) return
      event.preventDefault()
      event.stopPropagation()
      setTyped(null)
    }
    window.addEventListener("keydown", onEscape, true)
    return () => window.removeEventListener("keydown", onEscape, true)
  }, [isTyping])

  // A tab acts as soon as it is pressed, and may have taken the field away before it could be left.
  const onPress = React.useEffectEvent((event: MouseEvent) => {
    if (!shell.current?.contains(event.target as Node)) take()
  })
  React.useEffect(() => {
    if (!isTyping) return
    const onMouseDown = (event: MouseEvent) => onPress(event)
    window.addEventListener("mousedown", onMouseDown, true)
    return () => window.removeEventListener("mousedown", onMouseDown, true)
  }, [isTyping])

  return (
    <label
      ref={shell}
      data-slot="number-field"
      data-field-shell=""
      className={cn(
        "relative inline-flex h-(--control-in) min-w-0 cursor-text items-center rounded-(--corner-in) border border-(--field-edge) bg-sunk px-[calc(--spacing(2)-1px)] text-body text-(length:--entry-size) tabular-nums has-disabled:cursor-not-allowed has-disabled:opacity-(--disabled)",
        // `before`, so it lies under the number, which a finger must still be able to put the caret into.
        "pointer-coarse:before:absolute pointer-coarse:before:inset-(--touch-inset)",
        className
      )}
    >
      <input
        {...props}
        ref={input}
        type="text"
        autoComplete="off"
        data-slot="number-field-input"
        className="relative h-full w-full min-w-0 grow border-0 bg-transparent p-0 text-right text-foreground outline-none"
        style={digits === undefined ? undefined : { width: `${digits}ch` }}
        value={typed ?? value}
        onChange={(event) => setTyped(event.target.value)}
        onFocus={(event) => event.target.select()}
        onBlur={take}
        onKeyDown={(event) => {
          onKeyDown?.(event)
          if (event.key === "Enter") take()
        }}
      />
      {end ? (
        <span aria-hidden="true" className="shrink-0 text-muted-foreground">
          {end}
        </span>
      ) : null}
    </label>
  )
}

export { NumberField }
