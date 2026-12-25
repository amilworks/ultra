import { cn } from "@/lib/utils";

/* Something is running and there is no room for its shape: the brass point, breathing. */
export function Loader({ className, ...props }: React.ComponentProps<"span">) {
  return (
    <span
      role="status"
      aria-label="Loading"
      className={cn("inline-grid size-4 shrink-0 place-items-center", className)}
      {...props}
    >
      <span className="size-1.5 rounded-pill bg-live status-breathe" aria-hidden="true" />
    </span>
  );
}
