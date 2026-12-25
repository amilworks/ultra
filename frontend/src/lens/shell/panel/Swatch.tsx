/** A colour of the data. What it belongs to stands beside it in words. It stays what it is where
 * the system draws everything else in colours of its own. */
export function Swatch({ color }: { color: string }) {
  return (
    <span
      aria-hidden="true"
      className="size-3 shrink-0 rounded-mark border border-line-strong forced-color-adjust-none"
      style={{ background: color }}
    />
  );
}
