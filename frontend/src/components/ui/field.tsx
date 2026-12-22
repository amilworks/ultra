import * as React from "react"
import { SearchIcon, XIcon } from "lucide-react"

import { cn } from "@/lib/utils"
import { Button } from "@/components/ui/button"
import { Label } from "@/components/ui/label"

/* The one search box. The shell is the field: it carries the ground, the corner and the focus ring
   (`data-field-shell`, drawn in styles.css), so the ring goes around the icon as well as the words. */
const SearchField = React.forwardRef<
  HTMLInputElement,
  Omit<React.ComponentProps<"input">, "type" | "size"> & {
    /** Shown as an × while there is something to clear. */
    onClear?: () => void
    inputClassName?: string
    /** Sits at the end of the field: a shortcut, a count. */
    end?: React.ReactNode
  }
>(({ className, inputClassName, onClear, end, value, ...props }, ref) => {
  const clearable = Boolean(onClear) && typeof value === "string" && value.length > 0
  return (
    <div
      data-slot="search-field"
      data-field-shell=""
      className={cn(
        "flex h-(--control) min-w-0 items-center gap-2 rounded-(--corner) border border-(--field-edge) bg-sunk pl-[calc(--spacing(3)-1px)] text-ink-secondary",
        clearable ? "pr-[calc(--spacing(1)-1px)]" : "pr-[calc(--spacing(3)-1px)]",
        className
      )}
    >
      <SearchIcon aria-hidden="true" className="size-4 shrink-0" />
      <input
        ref={ref}
        type="search"
        value={value}
        data-slot="search-field-input"
        className={cn(
          "h-full min-w-0 flex-1 appearance-none border-0 bg-transparent p-0 text-body text-(length:--entry-size) text-foreground outline-none [&::-webkit-search-cancel-button]:hidden",
          inputClassName
        )}
        {...props}
      />
      {clearable ? (
        <Button
          type="button"
          variant="ghost"
          size="icon-sm"
          aria-label="Clear search"
          onClick={onClear}
        >
          <XIcon aria-hidden="true" />
        </Button>
      ) : (
        end
      )}
    </div>
  )
})
SearchField.displayName = "SearchField"

/* A field with its name above it and one line under it: help, or what went wrong. */
function Field({
  label,
  help,
  error,
  htmlFor,
  className,
  children,
  ...props
}: Omit<React.ComponentProps<"div">, "children"> & {
  label: React.ReactNode
  help?: React.ReactNode
  error?: React.ReactNode
  /** Also names the line under the field: point `aria-describedby` at `${htmlFor}-note`. */
  htmlFor?: string
  children: React.ReactNode
}) {
  const note = error ?? help
  return (
    <div data-slot="field" className={cn("grid gap-1.5", className)} {...props}>
      <Label htmlFor={htmlFor}>{label}</Label>
      {children}
      {note ? (
        <p
          id={htmlFor ? `${htmlFor}-note` : undefined}
          role={error ? "alert" : undefined}
          className={cn("text-caption", error ? "text-destructive" : "text-muted-foreground")}
        >
          {note}
        </p>
      ) : null}
    </div>
  )
}

export { Field, SearchField }
