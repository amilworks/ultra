import type { ReactNode } from "react";

import { Notice } from "@/components/ui/notice";
import { Problem } from "@/components/ui/problem";

export type SystemMessageProps = {
  /** `error` is a problem and is announced at once; anything else is one grey line. */
  variant?: "action" | "warning" | "error";
  /** Kept for callers written for the old filled box. It changes nothing. */
  fill?: boolean;
  children: ReactNode;
  className?: string;
};

/* A line from the app itself, in the flow of the page, when its weight is only known at run time. */
export function SystemMessage({ variant = "action", children, className }: SystemMessageProps) {
  return variant === "error" ? (
    <Problem title={children} className={className} />
  ) : (
    <Notice className={className}>{children}</Notice>
  );
}
