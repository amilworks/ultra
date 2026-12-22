const countFormatter = new Intl.NumberFormat();

export const formatCount = (value: number | null | undefined): string => {
  const numeric = Number(value ?? 0);
  return countFormatter.format(Number.isFinite(numeric) ? numeric : 0);
};

/** "Dec 18, 2:04 PM". The year only when it isn't this one. */
export const formatAdminDateTime = (iso: string | null | undefined): string => {
  if (!iso) {
    return "—";
  }
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.valueOf())) {
    return String(iso);
  }
  return parsed.toLocaleString([], {
    year: parsed.getFullYear() === new Date().getFullYear() ? undefined : "numeric",
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
};

/** A status as the server writes it (`waiting_for_input`), as a person reads it ("Waiting for input"). */
export const sentenceCase = (value: string): string => {
  const words = value.replace(/_/g, " ").trim();
  return words ? words.charAt(0).toUpperCase() + words.slice(1) : words;
};

/** Steps on an axis of whole things: five, and fewer when there aren't five to count, so two runs never rise halfway up a chart of four. */
export const countSteps = (values: number[]): number => Math.min(5, Math.max(1, ...values) + 1);
