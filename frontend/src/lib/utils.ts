import { clsx, type ClassValue } from "clsx"
import { extendTailwindMerge } from "tailwind-merge"

/* The type, corner and colour names in styles.css's @theme. Without them tailwind-merge reads
   `text-title` as a colour and drops it beside `text-muted-foreground`. */
const twMerge = extendTailwindMerge({
  extend: {
    theme: {
      text: ["display", "figure", "title", "heading", "reading", "body", "action", "small", "caption", "micro", "code"],
      radius: ["mark", "inset", "row", "control", "card", "panel", "dialog", "pill"],
    },
  },
})

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}
