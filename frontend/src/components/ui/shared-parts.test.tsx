import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { Button } from "./button";
import { Checkbox } from "./checkbox";
import { EmptyState } from "./empty-state";
import { Field, SearchField } from "./field";
import { ListRow } from "./list-row";
import { Loading } from "./loading";
import { MiddleTruncate, splitName } from "./middle-truncate";
import { Notice } from "./notice";
import { Problem } from "./problem";
import { Progress } from "./progress";
import { Select, SelectTrigger } from "./select";
import { Stat, Stats } from "./stats";
import { Status } from "./status";
import { Switch } from "./switch";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "./table";
import { Tabs, TabsList, TabsTrigger } from "./tabs";
import { toggleVariants } from "./toggle";
import { ToggleGroup, ToggleGroupItem } from "./toggle-group";
import { Tip } from "./tooltip";

beforeEach(() => {
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    }
  );
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("Problem", () => {
  it("says what happened and what to do, and keeps the raw message folded until asked", () => {
    render(
      <Problem
        title="Ultra couldn’t finish this answer"
        details="502 upstream closed"
        actions={<Button variant="outline">Try again</Button>}
      >
        The model stopped responding.
      </Problem>
    );
    expect(screen.getByRole("alert").textContent).toContain("The model stopped responding.");
    expect(screen.queryByText("502 upstream closed")).toBeNull();
    const details = screen.getByRole("button", { name: "Details" });
    expect(details.getAttribute("aria-expanded")).toBe("false");
    fireEvent.click(details);
    expect(screen.getByText("502 upstream closed").id).toBe(details.getAttribute("aria-controls"));
  });

  it("offers no Details when there is nothing to show", () => {
    render(<Problem title="Couldn’t load your notes" details="  " />);
    expect(screen.queryByRole("button")).toBeNull();
  });
});

describe("Loading", () => {
  it("shows shapes at once, and words only once the wait is long", () => {
    vi.useFakeTimers();
    render(<Loading label="Opening Notes" />);
    const words = screen.getByRole("status");
    // A screen reader hears it immediately; the eye does not.
    expect(words.textContent).toBe("Opening Notes");
    expect(words.className).toContain("sr-only");
    act(() => vi.advanceTimersByTime(2_000));
    expect(words.className).not.toContain("sr-only");
  });
});

describe("MiddleTruncate", () => {
  it("keeps the end of a name, where files differ, and never loses a character", () => {
    const name = "review-import-demo-tile_0007.jpg";
    const [head, tail] = splitName(name, 12);
    expect(head + tail).toBe(name);
    expect(tail).toBe("ile_0007.jpg");
    render(<MiddleTruncate>{name}</MiddleTruncate>);
    expect(document.querySelector('[data-slot="middle-truncate"]')?.textContent).toBe(name);
  });

  it("hands each half to renderPart with where it starts, so a match can be marked across the cut", () => {
    const seen: Array<[string, number]> = [];
    render(
      <MiddleTruncate
        tail={8}
        renderPart={(text, from) => {
          seen.push([text, from]);
          return <mark>{text}</mark>;
        }}
      >
        review-tile_07.jpg
      </MiddleTruncate>
    );
    expect(seen).toEqual([
      ["review-til", 0],
      ["e_07.jpg", 10],
    ]);
    expect(
      Array.from(document.querySelectorAll("mark"), (mark) => mark.textContent).join("")
    ).toBe("review-tile_07.jpg");
  });

  it("lets a name read in its own direction, both halves in the same one", () => {
    render(<MiddleTruncate>תוצאות-ניסוי-מיקרוסקופ-0012.csv</MiddleTruncate>);
    const name = document.querySelector('[data-slot="middle-truncate"]');
    expect(name).toHaveAttribute("dir", "auto");
    expect(name?.querySelectorAll("[dir]")).toHaveLength(0);
  });

  it("stops at its own edge where there is no room for even its end", () => {
    render(<MiddleTruncate>review-tile_07.jpg</MiddleTruncate>);
    expect(document.querySelector('[data-slot="middle-truncate"]')).toHaveClass("overflow-x-clip");
  });

  it("does not split a short name, or a character outside the first plane", () => {
    expect(splitName("a.png", 12)).toEqual(["", "a.png"]);
    const [head, tail] = splitName("𝒳".repeat(20), 12);
    expect(Array.from(head)).toHaveLength(8);
    expect(Array.from(tail)).toHaveLength(12);
  });

  it("does not split what is read as one letter: an accent, a flag, a family", () => {
    for (const letter of ["e\u0301", "🇫🇷", "👩‍👩‍👧", "ที่"]) {
      const [head, tail] = splitName(`${letter.repeat(20)}.png`, 12);
      expect(head).toBe(letter.repeat(12));
      expect(tail).toBe(`${letter.repeat(8)}.png`);
    }
  });

  it("is one line of text until it has to be cut", () => {
    render(<MiddleTruncate>review-import-demo-tile_0007.jpg</MiddleTruncate>);
    const name = document.querySelector('[data-slot="middle-truncate"]');
    expect(name).toHaveClass("block");
    expect(name).not.toHaveClass("flex");
  });

  it("keeps the end of an Arabic name in order when the cut is within words that read to the right", () => {
    const endOf = (name: string): Element | null => {
      const { container } = render(<MiddleTruncate>{name}</MiddleTruncate>);
      return container.querySelector('[data-slot="middle-truncate"] > :last-child');
    };
    expect(endOf("صورة مجهرية scan_0099.ome.tiff")).toHaveClass("[direction:ltr]");
    expect(endOf("صورة مجهرية للخلايا 0099.tiff")).not.toHaveClass("[direction:ltr]");
    expect(endOf("review-import-demo-tile_0007.jpg")).not.toHaveClass("[direction:ltr]");
  });
});

describe("SearchField", () => {
  it("offers to clear only while there is something to clear", () => {
    const onClear = vi.fn();
    const { rerender } = render(
      <SearchField aria-label="Search notes" value="" onChange={() => {}} onClear={onClear} />
    );
    expect(screen.queryByRole("button", { name: "Clear search" })).toBeNull();
    rerender(<SearchField aria-label="Search notes" value="tile" onChange={() => {}} onClear={onClear} />);
    fireEvent.click(screen.getByRole("button", { name: "Clear search" }));
    expect(onClear).toHaveBeenCalledOnce();
  });

  it("is one control: the shell carries the ring, not the input inside it", () => {
    render(<SearchField aria-label="Search notes" value="" onChange={() => {}} />);
    expect(screen.getByRole("searchbox").closest("[data-field-shell]")).toBeTruthy();
  });
});

describe("Field", () => {
  it("names its line so the input can point at it, and announces an error", () => {
    render(
      <Field label="Name" htmlFor="org" error="A name is needed">
        <input id="org" aria-describedby="org-note" />
      </Field>
    );
    expect(screen.getByLabelText("Name").getAttribute("aria-describedby")).toBe("org-note");
    expect(screen.getByRole("alert").id).toBe("org-note");
  });
});

describe("ToggleGroup", () => {
  it("draws a segment lighter than its track, and a chip with a check", () => {
    render(
      <>
        <ToggleGroup type="single" value="a" aria-label="View">
          <ToggleGroupItem value="a">Cards</ToggleGroupItem>
        </ToggleGroup>
        <ToggleGroup type="multiple" variant="chip" value={["b"]} aria-label="Type">
          <ToggleGroupItem value="b">Image</ToggleGroupItem>
        </ToggleGroup>
      </>
    );
    expect(screen.getByRole("radio", { name: "Cards" }).className).toContain("data-[state=on]:bg-segment-on");
    const chip = screen.getByRole("button", { name: "Image" });
    expect(chip.getAttribute("aria-pressed")).toBe("true");
    expect(chip.querySelector("svg")).toBeTruthy();
  });

  it("is a radio group when one can be chosen: the arrows choose as they go, Tab and a click do not", async () => {
    const onValueChange = vi.fn();
    render(
      <ToggleGroup type="single" value="a" aria-label="View" onValueChange={onValueChange}>
        <ToggleGroupItem value="a">Cards</ToggleGroupItem>
        <ToggleGroupItem value="b">Table</ToggleGroupItem>
      </ToggleGroup>
    );
    expect(screen.getByRole("radiogroup", { name: "View" })).toBeTruthy();
    const [cards, table] = screen.getAllByRole("radio");
    act(() => table.focus());
    expect(onValueChange).not.toHaveBeenCalled();
    act(() => cards.focus());
    fireEvent.keyDown(cards, { key: "ArrowRight" });
    await waitFor(() => expect(table).toHaveFocus());
    expect(onValueChange.mock.calls).toEqual([["b"]]);
    fireEvent.keyUp(table, { key: "ArrowRight" });
    act(() => cards.focus());
    act(() => table.focus());
    expect(onValueChange).toHaveBeenCalledOnce();
  });

  it("chooses on a tap so quick that the key is up before the focus has moved", async () => {
    const onValueChange = vi.fn();
    render(
      <ToggleGroup type="single" value="a" aria-label="View" onValueChange={onValueChange}>
        <ToggleGroupItem value="a">Cards</ToggleGroupItem>
        <ToggleGroupItem value="b">Table</ToggleGroupItem>
      </ToggleGroup>
    );
    const [cards, table] = screen.getAllByRole("radio");
    act(() => cards.focus());
    fireEvent.keyDown(cards, { key: "ArrowRight" });
    fireEvent.keyUp(cards, { key: "ArrowRight" });
    await waitFor(() => expect(table).toHaveFocus());
    expect(onValueChange.mock.calls).toEqual([["b"]]);
  });

  it("stays a group of buttons when several can be on, and the arrows only move", async () => {
    const onValueChange = vi.fn();
    render(
      <ToggleGroup type="multiple" variant="chip" value={["a"]} aria-label="Type" onValueChange={onValueChange}>
        <ToggleGroupItem value="a">Image</ToggleGroupItem>
        <ToggleGroupItem value="b">Table</ToggleGroupItem>
      </ToggleGroup>
    );
    expect(screen.getByRole("group", { name: "Type" })).toBeTruthy();
    const [image, table] = screen.getAllByRole("button");
    act(() => image.focus());
    fireEvent.keyDown(image, { key: "ArrowRight" });
    await waitFor(() => expect(table).toHaveFocus());
    expect(onValueChange).not.toHaveBeenCalled();
  });

  it("answers nothing on an item that is off, also where that keeps the focus", () => {
    for (const off of ["disabled", "aria-disabled"]) {
      expect(toggleVariants(), off).toContain(`${off}:pointer-events-none`);
      expect(toggleVariants(), off).toContain(`${off}:opacity-(--disabled)`);
    }
  });

  it("keeps its name and stays on inside a Tip, whose own would replace them", () => {
    render(
      <ToggleGroup type="single" value="grid" aria-label="View">
        <Tip label="Cards">
          <ToggleGroupItem value="grid" aria-label="Cards" />
        </Tip>
        <Tip label="List">
          <ToggleGroupItem value="list" aria-label="List" />
        </Tip>
      </ToggleGroup>
    );
    expect(screen.getByRole("radio", { name: "Cards" }).dataset).toMatchObject({ slot: "toggle-group-item", state: "on" });
    expect(screen.getByRole("radio", { name: "List" }).dataset).toMatchObject({ slot: "toggle-group-item", state: "off" });
  });
});

describe("Status", () => {
  it("gives healthy no dot, and never speaks in colour alone", () => {
    const { container, rerender } = render(<Status>Connected</Status>);
    expect(container.querySelector("[aria-hidden]")).toBeNull();
    rerender(<Status tone="bad">Failed</Status>);
    expect(container.querySelector("[aria-hidden]")).toBeTruthy();
    expect(screen.getByText("Failed")).toBeTruthy();
  });
});

describe("Progress", () => {
  it("reports what it knows, and says nothing about an end it does not know", () => {
    const { rerender } = render(<Progress label="Uploading" value={3} max={12} detail="3 of 12" />);
    const bar = screen.getByRole("progressbar", { name: "Uploading" });
    expect(bar.getAttribute("aria-valuenow")).toBe("3");
    expect((bar.firstElementChild as HTMLElement).style.transform).toBe("scaleX(0.25)");
    rerender(<Progress label="Uploading" />);
    expect(screen.getByRole("progressbar").hasAttribute("aria-valuenow")).toBe(false);
  });

  it("can stand beside its words in a toolbar, and keeps its name when they are more than text", () => {
    render(
      <Progress
        inline
        yours
        value={1}
        max={6}
        label={
          <>
            <b>1 of 6</b> complete
          </>
        }
      />
    );
    const bar = screen.getByRole("progressbar", { name: "1 of 6 complete" });
    // The words say it all on a phone, where there is no room for the line.
    expect(bar.className).toContain("max-md:hidden");
  });
});

describe("touch", () => {
  it("lets a finger hit 44 by 44 on every part that is drawn smaller", () => {
    // The reach is worked out from the part's own size (design-system/build-tokens.mjs), not counted by hand:
    // an edge of 1px had taken 2 off each hand-counted one.
    render(
      <>
        <Checkbox aria-label="Pick" />
        <Switch aria-label="Memory" />
        <Button size="icon-sm" aria-label="Pin" />
        <Tabs defaultValue="a">
          <TabsList variant="segment">
            <TabsTrigger value="a">Day</TabsTrigger>
          </TabsList>
        </Tabs>
        <ToggleGroup type="single" value="a" aria-label="View">
          <ToggleGroupItem value="a">Cards</ToggleGroupItem>
        </ToggleGroup>
      </>
    );
    for (const part of [
      screen.getByRole("checkbox"),
      screen.getByRole("switch"),
      screen.getByRole("button", { name: "Pin" }),
      screen.getByRole("tab"),
      screen.getByRole("radio"),
    ]) {
      expect(part.className, part.outerHTML).toMatch(/(^|\s)relative(\s|$)/);
      expect(part.className).toContain("after:inset-(--touch-inset)");
      expect(part.className).not.toMatch(/after:-inset-/);
    }
    // Segments lie side by side, so a narrow one grows instead of reaching over its neighbour.
    for (const segment of [screen.getByRole("tab"), screen.getByRole("radio")]) {
      expect(segment.className).toContain("pointer-coarse:min-w-10.5");
    }
  });
});

describe("Tabs", () => {
  it("drawn as a segment give very large letters a second line, because they cannot scroll", () => {
    render(
      <Tabs defaultValue="a">
        <TabsList variant="segment">
          <TabsTrigger value="a">Day</TabsTrigger>
        </TabsList>
      </Tabs>
    );
    expect(screen.getByRole("tablist")).toHaveClass("flex-wrap", "min-h-(--control)");
    expect(screen.getByRole("tablist").className).not.toMatch(/(^|\s)h-/);
  });
});

describe("Switch", () => {
  it("is on the other side at once for someone who asked for less motion", () => {
    render(<Switch aria-label="Memory" />);
    expect(screen.getByRole("switch").firstElementChild).toHaveClass("motion-reduce:transition-none");
  });
});

describe("the smaller parts", () => {
  it("keeps their roles: a notice, an empty state, a row, stats and a table", () => {
    const onDismiss = vi.fn();
    render(
      <>
        <Notice title="Pro mode is on." onDismiss={onDismiss}>
          It thinks longer.
        </Notice>
        <EmptyState title="No notes yet" action={<Button>New note</Button>} />
        <ListRow title="Burrows" end="Nov 13" current>
          First line
        </ListRow>
        <Stats>
          <Stat label="Useful runs" value="12">
            of 18 runs
          </Stat>
        </Stats>
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead numeric>Runs</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            <TableRow>
              <TableCell numeric>12</TableCell>
            </TableRow>
          </TableBody>
        </Table>
      </>
    );
    expect(screen.getByRole("status").textContent).toBe("Pro mode is on. It thinks longer.");
    fireEvent.click(screen.getByRole("button", { name: "Dismiss" }));
    expect(onDismiss).toHaveBeenCalledOnce();
    expect(screen.getByRole("heading", { name: "No notes yet" })).toBeTruthy();
    expect(screen.getByRole("button", { name: /Burrows/ }).getAttribute("aria-current")).toBe("true");
    expect(screen.getByRole("columnheader", { name: "Runs" }).className).toContain("text-right");
    expect(screen.getByRole("cell", { name: "12" }).className).toContain("tabular-nums");
  });
});

describe("Tip", () => {
  it("works without a provider above it, and leaves the control's own state alone", async () => {
    render(
      <Tip label="Refresh" shortcut="R">
        <Button variant="ghost" size="icon" aria-label="Refresh resources" />
      </Tip>
    );
    const button = screen.getByRole("button", { name: "Refresh resources" });
    fireEvent.focus(button);
    expect(await screen.findAllByText("Refresh")).not.toHaveLength(0);
  });

  it("opens inside the part of the page that it is given", async () => {
    const container = document.body.appendChild(document.createElement("section"));
    render(
      <Tip label="Refresh" container={container}>
        <Button variant="ghost" size="icon" aria-label="Refresh resources" />
      </Tip>
    );
    fireEvent.focus(screen.getByRole("button", { name: "Refresh resources" }));
    expect(container).toContainElement(await screen.findByRole("tooltip", { hidden: true }));
    cleanup();
    container.remove();
  });
});

describe("SelectTrigger", () => {
  it("is as high as a control, or in the line of a heading as high as what stands in one", () => {
    render(
      <>
        <Select>
          <SelectTrigger aria-label="Projection" />
        </Select>
        <Select>
          <SelectTrigger size="sm" aria-label="Channel" className="max-w-3/5" />
        </Select>
      </>
    );
    expect(screen.getByRole("combobox", { name: "Projection" })).toHaveClass("h-(--control)");
    const small = screen.getByRole("combobox", { name: "Channel" });
    expect(small).toHaveClass("h-(--control-in)", "max-w-3/5");
    expect(small).not.toHaveClass("h-(--control)");
    // A finger still finds 44px.
    expect(small).toHaveClass("pointer-coarse:after:inset-(--touch-inset)");
  });
});
