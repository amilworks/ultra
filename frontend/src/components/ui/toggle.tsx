"use client"

import { cva } from "class-variance-authority"

const toggleVariants = cva(
  "inline-flex items-center justify-center gap-2 rounded-md text-sm font-medium hover:bg-(--hover-fill) hover:text-foreground active:bg-(--active-fill) disabled:pointer-events-none disabled:opacity-50 data-[state=on]:bg-(--active-fill) data-[state=on]:text-foreground [&_svg]:pointer-events-none [&_svg:not([class*='size-'])]:size-4 [&_svg]:shrink-0 transition-[color,background-color,border-color] aria-invalid:border-destructive whitespace-nowrap focus-visible:outline-2 focus-visible:outline-solid focus-visible:outline-offset-2 aria-invalid:focus-visible:outline-destructive",
  {
    variants: {
      variant: {
        default: "bg-transparent",
        outline:
          "border border-(--line-strong) bg-transparent hover:bg-(--hover-fill) hover:text-foreground",
      },
      size: {
        default: "h-9 px-2 min-w-9",
        sm: "h-8 px-1.5 min-w-8",
        lg: "h-10 px-2.5 min-w-10",
      },
    },
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  }
)

export { toggleVariants }
