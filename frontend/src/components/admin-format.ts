const countFormatter = new Intl.NumberFormat();

export const formatCount = (value: number | null | undefined): string => {
  const numeric = Number(value ?? 0);
  return countFormatter.format(Number.isFinite(numeric) ? numeric : 0);
};

/** A part of a whole, which the server sends as 0 to 1, in percent. At both ends the tenths count: 0.4% is not
    none, and 99.6% is not all, beside "5 failed". */
export const formatShare = (share: number | null | undefined): string => {
  const percent = Number(share ?? 0) * 100;
  if (!Number.isFinite(percent)) {
    return "0%";
  }
  if (percent > 99 && percent < 100) {
    return `${Math.min(99.9, percent).toFixed(1)}%`;
  }
  return `${percent.toFixed(percent === 0 || Math.abs(percent) >= 10 ? 0 : 1)}%`;
};

/** How long something took: "—" when it isn't known, and no wait under a second becomes "0 s". */
export const formatDuration = (seconds: number | null | undefined): string => {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) {
    return "—";
  }
  if (seconds > 0 && seconds < 1) {
    return `${Math.max(1, Math.round(seconds * 1000))} ms`;
  }
  if (seconds < 60) {
    return `${seconds.toFixed(0)} s`;
  }
  return seconds < 3600 ? `${(seconds / 60).toFixed(1)} min` : `${(seconds / 3600).toFixed(1)} h`;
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
