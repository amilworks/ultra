import { useState } from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";

import { Button } from "@/components/ui/button";
import {
  ContextMenu,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuTrigger,
} from "@/components/ui/context-menu";
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Sheet, SheetContent, SheetTitle } from "@/components/ui/sheet";
import { Tip } from "@/components/ui/tooltip";

beforeAll(() => {
  Element.prototype.hasPointerCapture ??= () => false;
  Element.prototype.releasePointerCapture ??= () => undefined;
  Element.prototype.scrollIntoView ??= () => undefined;
});

afterEach(() => {
  delete document.documentElement.dataset.focusSource;
});

function Tile({ onCloseAutoFocus }: { onCloseAutoFocus?: (event: Event) => void }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <ContextMenu>
        <ContextMenuTrigger asChild>
          <div data-slot="resource-tile" role="group" tabIndex={0} aria-label="slide.tif" />
        </ContextMenuTrigger>
        <ContextMenuContent>
          <ContextMenuItem onSelect={() => setOpen(true)}>Rename</ContextMenuItem>
        </ContextMenuContent>
      </ContextMenu>
      <Button>Elsewhere</Button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent aria-describedby={undefined} onCloseAutoFocus={onCloseAutoFocus}>
          <DialogTitle>Rename slide.tif</DialogTitle>
        </DialogContent>
      </Dialog>
    </>
  );
}

async function chooseAndEscape(item: string) {
  const row = await screen.findByRole("menuitem", { name: item });
  row.focus();
  fireEvent.keyDown(row, { key: "Enter" });
  await screen.findByRole("dialog");
  fireEvent.keyDown(document.activeElement!, { key: "Escape" });
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
}

async function renameAndEscape() {
  screen.getByRole("group", { name: "slide.tif" }).focus();
  fireEvent.keyDown(document.activeElement!, { key: "F10", shiftKey: true });
  await chooseAndEscape("Rename");
}

describe("where focus goes when a dialog closes", () => {
  it("returns to what a right-click menu was opened on, not to the item that is gone", async () => {
    render(<Tile />);
    await renameAndEscape();
    await waitFor(() => expect(screen.getByRole("group", { name: "slide.tif" })).toHaveFocus());
  });

  it("goes where the screen says, when the screen knows better", async () => {
    render(
      <Tile
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          screen.getByRole("button", { name: "Elsewhere" }).focus();
        }}
      />
    );
    await renameAndEscape();
    await waitFor(() => expect(screen.getByRole("button", { name: "Elsewhere" })).toHaveFocus());
  });

  it("stays on the screen when what opened the dialog went with the answer", async () => {
    function Screen() {
      const [open, setOpen] = useState(false);
      const [kept, setKept] = useState(true);
      return (
        <section tabIndex={-1} aria-label="Resources">
          {kept ? <Button onClick={() => setOpen(true)}>Move to trash</Button> : null}
          <Dialog
            open={open}
            onOpenChange={(next) => {
              setKept(next);
              setOpen(next);
            }}
          >
            <DialogContent aria-describedby={undefined}>
              <DialogTitle>Move this file to trash?</DialogTitle>
            </DialogContent>
          </Dialog>
        </section>
      );
    }
    render(<Screen />);
    screen.getByRole("button", { name: "Move to trash" }).focus();
    fireEvent.click(document.activeElement!);
    await screen.findByRole("dialog");
    fireEvent.keyDown(document.activeElement!, { key: "Escape" });
    await waitFor(() => expect(screen.getByRole("region", { name: "Resources" })).toHaveFocus());
  });

  it("returns to the button of a menu whose item opened a sheet", async () => {
    function Screen() {
      const [open, setOpen] = useState(false);
      return (
        <>
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button>More</Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent>
              <DropdownMenuItem onSelect={() => setOpen(true)}>Share</DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
          <Sheet open={open} onOpenChange={setOpen}>
            <SheetContent aria-describedby={undefined}>
              <SheetTitle>Share</SheetTitle>
            </SheetContent>
          </Sheet>
        </>
      );
    }
    render(<Screen />);
    screen.getByRole("button", { name: "More" }).focus();
    fireEvent.keyDown(document.activeElement!, { key: "Enter" });
    await chooseAndEscape("Share");
    await waitFor(() => expect(screen.getByRole("button", { name: "More" })).toHaveFocus());
  });
});

describe("a tooltip and focus", () => {
  const tip = (
    <Tip label="More actions">
      <Button aria-label="More note actions" />
    </Tip>
  );

  it("does not open when a click, or a menu that closes after one, gives focus back", async () => {
    document.documentElement.dataset.focusSource = "pointer";
    render(tip);
    screen.getByRole("button").focus();
    await vi.waitFor(() => expect(screen.getByRole("button")).toHaveFocus());
    expect(screen.queryByText("More actions")).toBeNull();
  });

  it("opens for the keyboard, and does not repeat the name as a description", async () => {
    document.documentElement.dataset.focusSource = "keyboard";
    render(tip);
    screen.getByRole("button").focus();
    expect(await screen.findAllByText("More actions")).not.toHaveLength(0);
    expect(screen.getByRole("button")).not.toHaveAttribute("aria-describedby");
  });
});
