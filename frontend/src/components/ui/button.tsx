import * as React from "react"
import { cva, type VariantProps } from "class-variance-authority"
import { Slot } from "radix-ui"

import { cn } from "@/lib/utils"

/* A button is made of ink. Rest, hover and pressed are the next three steps of --fill-N (outline and
   secondary are one tonal look), and a button that opened something stays pressed while it is open.
   Heights and corners come from the form tokens, so a phone gets 44 without a class of its own. */
const buttonVariants = cva(
  [
    "relative inline-flex shrink-0 items-center justify-center gap-2 text-action whitespace-nowrap transition-[color,background-color,border-color,opacity]",
    "disabled:pointer-events-none disabled:opacity-(--disabled) aria-disabled:opacity-(--disabled)",
    "[&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-4",
    "focus-visible:outline-2 focus-visible:outline-solid focus-visible:outline-offset-2",
    "aria-invalid:border-destructive aria-invalid:focus-visible:outline-destructive",
    // A finger gets 4 more above and below, so 36 answers as 44.
    "pointer-coarse:after:absolute pointer-coarse:after:inset-x-0 pointer-coarse:after:-inset-y-1",
  ],
  {
    variants: {
      variant: {
        default: "bg-primary text-primary-foreground hover:bg-(--solid-over) active:bg-(--solid-down)",
        destructive:
          "bg-destructive text-primary-foreground hover:bg-(--danger-over) active:bg-(--danger-down) focus-visible:outline-destructive",
        outline:
          "bg-(--fill-1) text-foreground hover:bg-(--fill-2) active:bg-(--fill-3) aria-pressed:bg-(--fill-3) [&[aria-haspopup][aria-expanded=true]]:bg-(--fill-3)",
        secondary:
          "bg-(--fill-1) text-foreground hover:bg-(--fill-2) active:bg-(--fill-3) aria-pressed:bg-(--fill-3) [&[aria-haspopup][aria-expanded=true]]:bg-(--fill-3)",
        ghost:
          "hover:bg-(--fill-1) hover:text-foreground active:bg-(--fill-2) aria-pressed:bg-(--fill-2) [&[aria-haspopup][aria-expanded=true]]:bg-(--fill-2)",
        link: "text-primary underline-offset-4 hover:underline",
      },
      size: {
        default: "h-(--control) rounded-(--corner) px-3",
        xs: "h-(--control-in) gap-1 rounded-(--corner-in) px-2 text-small font-medium",
        sm: "h-(--control-in) gap-1.5 rounded-(--corner-in) px-2.5 text-small font-medium",
        lg: "h-(--control-lg) rounded-card px-4",
        icon: "size-(--control) rounded-(--corner)",
        "icon-xs": "size-(--control-in) rounded-(--corner-in)",
        "icon-sm": "size-(--control-in) rounded-(--corner-in)",
        "icon-lg": "size-(--control-lg) rounded-card",
      },
    },
    compoundVariants: [
      {
        // An icon alone is a second line until you point at it.
        variant: "ghost",
        size: ["icon", "icon-xs", "icon-sm", "icon-lg"],
        className:
          "text-ink-secondary active:text-foreground aria-pressed:text-foreground aria-expanded:text-foreground",
      },
    ],
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  }
)

function Button({
  className,
  variant = "default",
  size = "default",
  asChild = false,
  ...props
}: React.ComponentProps<"button"> &
  VariantProps<typeof buttonVariants> & {
    asChild?: boolean
  }) {
  const Comp = asChild ? Slot.Root : "button"

  return (
    <Comp
      data-slot="button"
      data-variant={variant}
      data-size={size}
      className={cn(buttonVariants({ variant, size, className }))}
      {...props}
    />
  )
}

export { Button, buttonVariants }
