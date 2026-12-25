import { reviewClassName, type ReviewClass } from "@/features/training/review";
import { cn } from "@/lib/utils";

/** A class keeps its series colour everywhere: on its box in the picture and beside its name. */
export const classSeries = (name: ReviewClass) => (name === "burrow" ? "var(--chart-3)" : "var(--chart-1)");

export function ClassDot({ name, className }: { name: ReviewClass; className?: string }) {
  return (
    <span
      aria-hidden
      className={cn("size-1.5 shrink-0 rounded-pill", className)}
      style={{ background: classSeries(name) }}
    />
  );
}

export function ClassName({ name }: { name: ReviewClass }) {
  return (
    <span className="inline-flex items-center gap-2">
      <ClassDot name={name} />
      {reviewClassName(name)}
    </span>
  );
}
