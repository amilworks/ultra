/** What went wrong, what to do about it, and the raw message for whoever wants it. */
export type Trouble = {
  title: string;
  help?: string;
  details?: string;
  /** Loading it again is the way out. */
  reload?: boolean;
};
