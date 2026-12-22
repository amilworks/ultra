import { describe, expect, it } from "vitest";

import { buttonVariants } from "./button";

const VARIANTS = ["default", "destructive", "outline", "ghost", "link"] as const;

describe("buttonVariants", () => {
  it("draws outline as a tonal look, a fill you can see in both themes", () => {
    const classes = buttonVariants({ variant: "outline" });

    expect(classes).toContain("bg-(--fill-1)");
    expect(classes).not.toMatch(/(^|\s)border(\s|$)/);
  });

  it("takes its height and corner from the form tokens, so a phone gets 44 by itself", () => {
    expect(buttonVariants()).toContain("h-(--control) rounded-(--corner)");
    expect(buttonVariants({ size: "sm" })).toContain("h-(--control-in)");
    expect(buttonVariants({ size: "icon" })).toContain("size-(--control)");
  });

  it("answers hover, press and open with a fill, never a shadow or a lift", () => {
    for (const variant of VARIANTS) {
      const classes = buttonVariants({ variant });
      expect(classes, variant).not.toMatch(/(^|\s)(\w+:)*shadow-/);
      expect(classes, variant).not.toMatch(/translate-|scale-/);
    }
    expect(buttonVariants({ variant: "ghost" })).toContain("hover:bg-(--fill-1)");
    expect(buttonVariants({ variant: "ghost" })).toContain("active:bg-(--fill-2)");
    // Open means it opened a menu or a dialog. A disclosure that is unfolded shows that by itself, and
    // a tooltip's own data-state on the button must not read as open.
    expect(buttonVariants({ variant: "ghost" })).toContain("[&[aria-haspopup][aria-expanded=true]]:bg-(--fill-2)");
    const outline = buttonVariants({ variant: "outline" });
    expect(outline).toContain("hover:bg-(--fill-2)");
    expect(outline).toContain("active:bg-(--fill-3)");
    expect(outline).toContain("[&[aria-haspopup][aria-expanded=true]]:bg-(--fill-3)");
    expect(buttonVariants({ variant: "default" })).toContain("active:bg-(--solid-down)");
  });

  it("answers nothing while it is off, whichever way it was turned off", () => {
    // `aria-disabled` keeps a button in the tab order, so `disabled:` alone would leave its hover fill on.
    const classes = buttonVariants();
    for (const off of ["disabled", "aria-disabled"]) {
      expect(classes, off).toContain(`${off}:pointer-events-none`);
      expect(classes, off).toContain(`${off}:opacity-(--disabled)`);
    }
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
