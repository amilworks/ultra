import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { toggleChannel } from "../../model/state";
import { CELLS, ORGANS, reportOn, SCAN, STAINS } from "../../testing";
import { click, groups, namesOf, openPanel } from "./testing";

const line = (name: string) => screen.getByRole("checkbox", { name });
const checked = () =>
  screen.getAllByRole("checkbox", { checked: true }).map(({ textContent }) => textContent);

describe("the lines", () => {
  it("have a name, or else a number, and a check while the channel is part of the picture", () => {
    const { state } = openPanel(CELLS);
    expect(namesOf("checkbox")).toEqual(["DAPI", "GFP", "Channel 3", "Cy5"]);
    expect(checked()).toEqual(["DAPI", "GFP", "Channel 3"]);
    click("checkbox", "Cy5");
    click("checkbox", "GFP");
    expect(state().shown).toEqual([0, 2, 3]);
    expect(checked()).toEqual(["DAPI", "Channel 3", "Cy5"]);
  });

  it("say which channel is missing in the picture, as long as it is part of it", () => {
    const { session, report } = openPanel(CELLS);
    const offline = reportOn(session, { problem: "offline" });
    for (const part of offline.viewports[0].channels) {
      part.range = part.channel === 1 ? null : [0, 9];
    }
    report(offline);
    expect(checked()).toEqual(["DAPI", "GFPNot loaded", "Channel 3"]);
    click("checkbox", /GFP/);
    expect(namesOf("checkbox")).toEqual(["DAPI", "GFP", "Channel 3", "Cy5"]);
  });

  it("are not there for one channel, nor for the three of a colour picture", () => {
    const { unmount } = openPanel(SCAN);
    expect(groups()).not.toContain("Channels");
    unmount();
    openPanel({ ...CELLS, semantics: "rgb", dataType: "uint8" });
    expect(groups()).not.toContain("Channels");
  });

  it("leave the last channel in the picture", () => {
    const { state } = openPanel(CELLS);
    click("checkbox", "DAPI");
    click("checkbox", "GFP");
    expect(line("Channel 3")).toHaveAttribute("aria-readonly", "true");
    click("checkbox", "Channel 3");
    expect(state().shown).toEqual([2]);
    click("checkbox", "DAPI");
    expect(line("Channel 3")).toHaveAttribute("aria-readonly", "false");
  });

  it("show one channel of labels at a time, and no colours", () => {
    openPanel({ ...ORGANS, channels: [{ name: "Organs" }, { name: "Vessels" }] });
    click("checkbox", "Vessels");
    expect(checked()).toEqual(["Vessels"]);
    expect(screen.queryByRole("button", { name: /^Color of/ })).toBeNull();
  });
});

describe("eight channels", () => {
  /** Nine lines, eight of them with a check. */
  const openFull = () => {
    const panel = openPanel(STAINS);
    for (let channel = 3; channel < 9; channel += 1) {
      if (channel === 8) panel.apply(toggleChannel(0));
      panel.apply(toggleChannel(channel));
    }
    return panel;
  };

  it("are the most: then the other lines are off, and one line says why", () => {
    const { state, apply } = openFull();
    expect(checked()).toHaveLength(8);
    expect(line("CD3")).toHaveAttribute("aria-disabled", "true");
    expect(line("CD3")).toHaveAccessibleDescription("8 at most");
    expect(line("CD4")).toHaveAttribute("aria-disabled", "false");
    apply(toggleChannel(1));
    expect(state().shown).toHaveLength(7);
    expect(screen.queryByText("8 at most")).toBeNull();
    expect(line("CD3")).toHaveAttribute("aria-disabled", "false");
  });

  it("need no reason while every line has its check", () => {
    const channels = STAINS.channels?.slice(0, 8);
    openPanel({ ...STAINS, channels }, { shown: [0, 1, 2, 3, 4, 5, 6, 7] });
    expect(checked()).toHaveLength(8);
    expect(screen.queryByText("8 at most")).toBeNull();
  });
});

describe("Choose channels", () => {
  const openList = () => click("button", /^Choose channels/);
  const options = () => screen.getAllByRole("option");
  const search = () => screen.getByRole("combobox", { name: "Find a channel" });
  const find = (words: string) => {
    fireEvent.change(search(), { target: { value: words } });
    return options().map(({ textContent }) => textContent);
  };

  it("is there above eight channels, and says how many are shown", () => {
    const { unmount } = openPanel(STAINS);
    expect(screen.getByRole("button", { name: "Choose channels 3 of 44" })).toBeVisible();
    // Those that are in the picture have a line, and the others do not.
    expect(namesOf("checkbox")).toEqual(["CD3", "CD4", "CD5"]);
    unmount();
    openPanel(CELLS);
    expect(screen.queryByRole("button", { name: /^Choose channels/ })).toBeNull();
  });

  it("finds a channel by any part of its name, and stays open", () => {
    const { state } = openPanel(STAINS);
    openList();
    expect(screen.getByRole("listbox", { name: "Channels" })).toBeVisible();
    expect(options()).toHaveLength(44);
    const names = ["CD4", "CD40", "CD41", "CD42", "CD43", "CD44", "CD45", "CD46"];
    expect(find("cd4")).toEqual(names);
    // CD6 is the fourth, which nobody can see.
    expect(find(" 4")).toEqual(["CD4", "CD14", "CD24", "CD34", ...names.slice(1)]);
    fireEvent.click(screen.getByRole("option", { name: "CD44" }));
    expect(state().shown).toEqual([0, 1, 2, 41]);
    expect(screen.getByRole("option", { name: "CD44" })).toHaveAttribute("aria-checked", "true");
    expect(screen.getByRole("option", { name: "CD45" })).toHaveAttribute("aria-checked", "false");
  });

  it("finds a channel without a name by its number, and keeps those of one name apart", () => {
    const channels = STAINS.channels?.map((_, at) => ({ name: at < 20 ? "Empty" : null }));
    openPanel({ ...STAINS, channels });
    openList();
    expect(find("el 31")).toEqual(["Channel 31"]);
    expect(find("empty")).toHaveLength(20);
    // The keys are on one of them.
    expect(screen.getAllByRole("option", { selected: true })).toHaveLength(1);
  });

  it("offers no ninth channel, and says why", () => {
    openPanel(STAINS, { shown: [0, 1, 2, 3, 4, 5, 6, 7] });
    openList();
    const list = screen.getByRole("dialog", { name: "Choose channels" });
    expect(within(list).getByText("8 at most")).toBeVisible();
    expect(search()).toHaveAccessibleDescription("8 at most");
    expect(screen.getByRole("option", { name: "CD11" })).toHaveAttribute("aria-disabled", "true");
    fireEvent.click(screen.getByRole("option", { name: "CD3" }));
    expect(screen.getByRole("option", { name: "CD11" })).toHaveAttribute("aria-disabled", "false");
    expect(within(list).queryByText("8 at most")).toBeNull();
  });

  it("opens a list that is not as wide as a button under the stage, over the picture", () => {
    openPanel(STAINS);
    openList();
    const list = screen.getByRole("dialog", { name: "Choose channels" });
    expect(list).toHaveClass("max-w-96");
    expect(list).toHaveAttribute("data-align", "start");
  });

  it("keeps the line of a channel that was switched off until it is opened", () => {
    openPanel(STAINS);
    click("checkbox", "CD4");
    expect(namesOf("checkbox")).toEqual(["CD3", "CD4", "CD5"]);
    openList();
    fireEvent.keyDown(screen.getByRole("dialog"), { key: "Escape" });
    expect(namesOf("checkbox")).toEqual(["CD3", "CD5"]);
  });
});

describe("the colour of a channel", () => {
  const menu = () => screen.getByRole("dialog", { name: /^Color of/ });

  it("is one of nine, or any other one", () => {
    const { state } = openPanel(CELLS);
    click("button", "Color of GFP");
    expect(within(menu()).getAllByRole("radio")).toHaveLength(9);
    click("radio", "Magenta");
    expect(state().channels[1].color).toEqual({ solid: "#ff00ff" });
    expect(screen.getByRole("radio", { name: "Magenta" })).toBeChecked();
    // The menu stays, so that one can look at one colour after the other.
    fireEvent.change(screen.getByLabelText("Other color"), { target: { value: "#123456" } });
    expect(state().channels[1].color).toEqual({ solid: "#123456" });
    expect(within(menu()).queryByRole("radio", { checked: true })).toBeNull();
    expect(state().channels[0].color).toEqual({ solid: "#0000ff" });
  });

  it("goes back to the one in the file by a button that is there from the start", async () => {
    const { state } = openPanel(CELLS);
    click("button", "Color of GFP");
    // One that came with the first choice would move the colours under the hand.
    expect(screen.getByRole("button", { name: "As in the file" })).toBeVisible();
    click("radio", "Red");
    click("button", "As in the file");
    expect(state().channels[1].color).toEqual({ solid: "#00ff00" });
    expect(screen.queryByRole("dialog")).toBeNull();
    const button = screen.getByRole("button", { name: "Color of GFP" });
    await waitFor(() => expect(button).toHaveFocus());
  });

  it("goes back to the one that the channel is named after, where the file has no other", () => {
    const { state } = openPanel({ ...STAINS, channels: [{ name: "Red" }, { name: "CD3" }] });
    click("button", "Color of Red");
    click("radio", "Blue");
    click("button", "As in the file");
    expect(state().channels[0].color).toEqual({ solid: "#ff0000" });
  });

  it("closes with the first Esc, also while the name of a colour is shown", async () => {
    openPanel(CELLS);
    click("button", "Color of GFP");
    const green = screen.getByRole("radio", { name: "Green" });
    act(() => green.focus());
    expect(screen.getByRole("tooltip", { hidden: true })).toHaveTextContent("Green");
    fireEvent.keyDown(green, { key: "Escape" });
    expect(screen.queryByRole("dialog")).toBeNull();
    const button = screen.getByRole("button", { name: "Color of GFP" });
    await waitFor(() => expect(button).toHaveFocus());
  });

  it("has no way back where the file does not say one", () => {
    openPanel(STAINS);
    click("button", "Color of CD3");
    expect(screen.queryByRole("button", { name: "As in the file" })).toBeNull();
  });

  it("stays while the channel is not in the picture", () => {
    const { state } = openPanel(CELLS);
    click("button", "Color of GFP");
    click("radio", "Cyan");
    fireEvent.keyDown(menu(), { key: "Escape" });
    click("checkbox", "GFP");
    click("checkbox", "GFP");
    expect(state().channels[1].color).toEqual({ solid: "#00e5ff" });
  });
});
