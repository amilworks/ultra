/** The key that does the same thing, said quietly. A phone has no keys, so it says nothing there. */
export function ShortcutKey({ children }: { children: string }) {
  return (
    <kbd aria-hidden className="ml-1 translate-y-px font-mono text-micro font-normal opacity-70 max-md:hidden pointer-coarse:hidden">
      {children}
    </kbd>
  );
}
