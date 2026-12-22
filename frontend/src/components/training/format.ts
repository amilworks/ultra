// Shared formatting for the Training screen. A missing value is a dash, or words the caller chooses.

/** A date says its year only when it isn't this one. */
const yearOf = (date: Date) =>
  date.getFullYear() === new Date().getFullYear() ? undefined : ("numeric" as const);

export const formatTimestamp = (value: string | null | undefined): string => {
  const token = String(value ?? "").trim();
  if (!token) {
    return "—";
  }
  const date = new Date(token);
  if (Number.isNaN(date.getTime())) {
    return token;
  }
  return date.toLocaleString(undefined, {
    year: yearOf(date),
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
};

export const formatDay = (value: string | null | undefined): string => {
  const token = String(value ?? "").trim();
  if (!token) {
    return "—";
  }
  const date = new Date(token);
  if (Number.isNaN(date.getTime())) {
    return token;
  }
  return date.toLocaleDateString(undefined, { year: yearOf(date), month: "short", day: "numeric" });
};

export const formatCount = (value: number): string =>
  new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 }).format(Number.isFinite(value) ? value : 0);

export const shortHash = (value: string | null | undefined): string => {
  const token = String(value ?? "").trim();
  return token ? `${token.slice(0, 6)}…` : "";
};

export const formatMetric = (value: number | null): string =>
  value == null ? "—" : String(Math.round(value * 1000) / 1000);

/** The service writes class keys and spaced hyphens. People read words and commas. */
export const plainText = (value: string): string =>
  value.replaceAll("prairie_dog", "prairie dog").replaceAll(" - ", ", ").replaceAll(" — ", ", ");

export const sentence = (value: string): string => {
  const text = plainText(value.trim());
  return text.charAt(0).toUpperCase() + text.slice(1);
};
