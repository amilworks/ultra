import * as React from "react"
import { cva, type VariantProps } from "class-variance-authority"
import { Slot } from "radix-ui"

import { cn } from "@/lib/utils"

/* A count or a kind, in ink. For a state, use Status: a word, with a dot only when someone must look. */
const badgeVariants = cva(
  "inline-flex h-5 w-fit shrink-0 items-center justify-center gap-1 overflow-hidden rounded-pill px-2 text-caption font-medium whitespace-nowrap transition-[color,background-color,border-color] [&>svg]:pointer-events-none [&>svg]:size-3 focus-visible:outline-2 focus-visible:outline-solid focus-visible:outline-offset-2 aria-invalid:border-destructive aria-invalid:focus-visible:outline-destructive",
  {
    variants: {
      variant: {
        default: "bg-(--fill-1) text-ink-secondary [a&]:hover:bg-(--fill-2) [a&]:hover:text-foreground",
        secondary: "bg-(--fill-1) text-ink-secondary [a&]:hover:bg-(--fill-2) [a&]:hover:text-foreground",
        solid: "bg-primary text-primary-foreground [a&]:hover:bg-(--solid-over)",
        destructive: "bg-(--fill-1) text-destructive [a&]:hover:bg-(--fill-2)",
        outline: "border border-line-strong text-ink-secondary [a&]:hover:bg-(--fill-1)",
        ghost: "px-0 text-muted-foreground [a&]:hover:text-foreground",
        link: "text-primary underline-offset-4 [a&]:hover:underline",
      },
    },
    defaultVariants: {
      variant: "default",
    },
  }
)

function Badge({
  className,
  variant = "default",
  asChild = false,
  ...props
}: React.ComponentProps<"span"> &
  VariantProps<typeof badgeVariants> & { asChild?: boolean }) {
  const Comp = asChild ? Slot.Root : "span"

  return (
    <Comp
      data-slot="badge"
      data-variant={variant}
      className={cn(badgeVariants({ variant }), className)}
      {...props}
    />
  )
}

export { Badge, badgeVariants }
