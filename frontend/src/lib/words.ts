const numbers = new Intl.NumberFormat();

/** What went wrong, in the words of whatever threw it. For Details, never for a title. */
export const errorText = (error: unknown): string =>
  error instanceof Error ? error.message : String(error);

/** "1 item", "1,284 items". A count the server left out is none. */
export const plural = (count: number | null | undefined, singular: string): string => {
  const safe = Math.max(0, Number(count ?? 0) || 0);
  return `${numbers.format(safe)} ${singular}${safe === 1 ? "" : "s"}`;
};

export const capitalize = (text: string): string => text.charAt(0).toUpperCase() + text.slice(1);

/** A key as the server writes it (`waiting_for_input`), as a person reads it ("Waiting for input"). */
export const sentenceCase = (value: string): string => capitalize(value.replace(/_/g, " ").trim());
