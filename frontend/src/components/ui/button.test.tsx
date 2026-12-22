import { describe, expect, it } from "vitest";

import { buttonVariants } from "./button";

const VARIANTS = ["default", "destructive", "outline", "secondary", "ghost", "link"] as const;

describe("buttonVariants", () => {
  it("keeps secondary outline actions quiet until hover or focus", () => {
    const classes = buttonVariants({ variant: "outline" });

    expect(classes).toContain("border-transparent");
    expect(classes).toContain("bg-muted/60");
    expect(classes).not.toContain("bg-background");
  });

  it("answers hover, press and open with a fill, never a shadow or a lift", () => {
    for (const variant of VARIANTS) {
      const classes = buttonVariants({ variant });
      expect(classes, variant).not.toMatch(/(^|\s)(\w+:)*shadow-/);
      expect(classes, variant).not.toMatch(/translate-|scale-/);
    }
    expect(buttonVariants({ variant: "ghost" })).toContain("hover:bg-(--hover-fill)");
    expect(buttonVariants({ variant: "ghost" })).toContain("active:bg-(--active-fill)");
    expect(buttonVariants({ variant: "ghost" })).toContain("data-[state=open]:bg-(--hover-fill)");
    for (const variant of ["outline", "secondary"] as const) {
      const classes = buttonVariants({ variant });
      expect(classes, variant).toContain("hover:bg-(--tonal-hover)");
      expect(classes, variant).toContain("active:bg-(--tonal-active)");
      expect(classes, variant).toContain("data-[state=open]:bg-(--tonal-hover)");
    }
    expect(buttonVariants({ variant: "default" })).toContain("active:bg-primary/80");
  });

  it("sets destructive labels in the theme's ground ink, which clears AA on danger in both themes", () => {
    const classes = buttonVariants({ variant: "destructive" });
    expect(classes).toContain("text-primary-foreground");
    expect(classes).not.toContain("text-white");
    expect(classes).toContain("focus-visible:outline-destructive");
  });

  it("draws keyboard focus as a real outline: Tailwind's outline-2 needs an explicit style", () => {
    // A bare `focus-visible:outline-2` reads --tw-outline-style, which a base
    // outline-hidden sets to none: the outline would never paint.
    const classes = buttonVariants();
    expect(classes).toContain("focus-visible:outline-2");
    expect(classes).toContain("focus-visible:outline-solid");
  });
});
