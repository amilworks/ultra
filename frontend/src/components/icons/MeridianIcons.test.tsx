import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { BisqueMarkIcon } from "./BisqueMarkIcon";
import { MeridianFileIcon, MeridianSourceFileIcon } from "./MeridianFileIcons";
import * as icons from "./MeridianIcons";

const { ReticleIcon, TransitIcon, ...sidebar } = icons;
const names = Object.keys(sidebar) as (keyof typeof sidebar)[];

const draw = (name: (typeof names)[number]) => {
  const Icon = sidebar[name];
  const { container } = render(<Icon className="size-4" />);
  return container.querySelector("svg")!;
};

describe("the sidebar's icons", () => {
  it.each(names)("%s is one hand's work, with a part that moves", (name) => {
    const svg = draw(name);
    expect(svg).toHaveAttribute("viewBox", "0 0 24 24");
    expect(svg).toHaveAttribute("stroke-width", "2");
    expect(svg).toHaveAttribute("stroke", "currentColor");
    expect(svg).toHaveAttribute("aria-hidden", "true");
    expect(svg).toHaveClass("meridian-icon", "size-4");

    const parts = [...svg.querySelectorAll<SVGElement>(".meridian-icon-part")];
    expect(parts.length).toBeGreaterThan(0);
    expect(parts.length).toBeLessThanOrEqual(2);
    // Something stays where it is, or nothing would be seen to move.
    expect(svg.querySelectorAll("path, rect, circle, ellipse").length).toBeGreaterThan(parts.length);
    for (const { style } of parts) {
      const goes = style.getPropertyValue("--icon-to");
      const comes = style.getPropertyValue("--icon-from");
      const written = style.getPropertyValue("--icon-unwritten");
      expect(goes || comes || written, name).not.toBe("");
      // Less than a quarter of the icon.
      for (const [, by] of `${goes} ${comes}`.matchAll(/(-?[\d.]+)px/g)) expect(Math.abs(Number(by))).toBeLessThan(6);
    }
  });

  it("measures a line that is written against its own length", () => {
    const lines = [...draw("MeridianNotesIcon").querySelectorAll<SVGElement>(".meridian-icon-part")];
    expect(lines).toHaveLength(2);
    for (const line of lines) {
      expect(line).toHaveAttribute("pathLength", "1");
      expect(line).toHaveAttribute("stroke-dasharray", "1 2");
      // Past the line's own length, so that its round end does not show at rest.
      expect(Number(line.style.getPropertyValue("--icon-unwritten"))).toBeGreaterThan(1);
    }
    expect(lines.map((line) => line.style.getPropertyValue("--icon-after"))).toEqual(["0ms", "80ms"]);
  });

  it("keeps the point of Training's curve on the end of its line", () => {
    const svg = draw("MeridianTrainingIcon");
    const [line, point] = [...svg.querySelectorAll<SVGElement>(".meridian-icon-part")];
    const [, start, length] = line.getAttribute("d")!.match(/^M([\d.]+) 14h([\d.]+)$/)!;
    expect(point).toHaveAttribute("cx", start);
    expect(point.style.getPropertyValue("--icon-to")).toBe(`translateX(${length}px)`);
  });

  it("hides the sheet behind its own folder when two folders are on the page", () => {
    const { container } = render(
      <>
        <icons.MeridianFolderIcon />
        <icons.MeridianFolderIcon />
      </>
    );
    const ids = [...container.querySelectorAll("clipPath")].map(({ id }) => id);
    expect(new Set(ids).size).toBe(2);
    expect([...container.querySelectorAll("g")].map((g) => g.getAttribute("clip-path"))).toEqual(
      ids.map((id) => `url("#${id}")`)
    );
  });

  it("leans the sidebar's edge the way it will go", () => {
    const lean = (closes: boolean) => {
      const { container } = render(<icons.MeridianSidebarIcon closes={closes} />);
      return container.querySelector<SVGElement>(".meridian-icon-part")!.style.getPropertyValue("--icon-to");
    };
    expect(lean(true)).toBe("translateX(-2px)");
    expect(lean(false)).toBe("translateX(2px)");
  });

  it("moves BisQue's wave in a row, and leaves the brand alone", () => {
    const brand = render(<BisqueMarkIcon className="size-4" />).container;
    expect(brand.querySelector(".meridian-icon-part")).toBeNull();
    expect(brand.querySelector("g")).toHaveAttribute("stroke-width", "8");
    const row = render(<BisqueMarkIcon moves />).container;
    expect(row.querySelectorAll(".meridian-icon .meridian-icon-part")).toHaveLength(1);
    // The same weight as the icons around it: 2 in 24.
    expect(Number(row.querySelector("g")!.getAttribute("stroke-width")) / 128).toBeCloseTo(2 / 24);
  });

  it("leaves the symbols and the file marks still", () => {
    for (const Still of [ReticleIcon, TransitIcon, MeridianFileIcon, MeridianSourceFileIcon]) {
      expect(render(<Still />).container.querySelector(".meridian-icon-part")).toBeNull();
    }
  });
});
