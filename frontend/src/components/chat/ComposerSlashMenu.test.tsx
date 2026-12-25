import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { ComposerSlashMenu, workflowSlugs } from "./ComposerSlashMenu";
import {
  COMPOSER_WORKFLOW_GROUP_ORDER,
  filterComposerWorkflows,
  getComposerWorkflowById,
  toComposerWorkflowPresetState,
  type ComposerWorkflowDefinition,
} from "./composer-workflows";
import type { ResourceRecord } from "@/types";

HTMLElement.prototype.scrollIntoView ??= vi.fn();

describe("ComposerSlashMenu", () => {
  const workflowGroupsForQuery = (query: string) => {
    const grouped = new Map<
      ComposerWorkflowDefinition["category"],
      ComposerWorkflowDefinition[]
    >();
    filterComposerWorkflows(query).forEach((workflow) => {
      const existing = grouped.get(workflow.category) ?? [];
      existing.push(workflow);
      grouped.set(workflow.category, existing);
    });
    return COMPOSER_WORKFLOW_GROUP_ORDER.map((category) => ({
      category,
      items: grouped.get(category) ?? [],
    })).filter((group) => group.items.length > 0);
  };

  it("renders a calm command list without panel chrome", () => {
    render(
      <ComposerSlashMenu
        mode="workflow"
        workflowGroups={workflowGroupsForQuery("")}
        activeWorkflowId="goal_driven_build"
        onSelectWorkflow={vi.fn()}
      />
    );

    expect(screen.queryByText("Slash workflows")).not.toBeInTheDocument();
    expect(
      screen.queryByText("Choose a structured workflow for this turn.")
    ).not.toBeInTheDocument();
    expect(screen.queryByText("type `/`")).not.toBeInTheDocument();
    expect(screen.getByText("Goal-driven build")).toBeInTheDocument();
    expect(screen.getByText(/Scoped iterate-until-verified loop/i)).toBeInTheDocument();
  });

  it("selects a workflow when a command row is clicked", () => {
    const onSelectWorkflow = vi.fn();
    render(
      <ComposerSlashMenu
        mode="workflow"
        workflowGroups={workflowGroupsForQuery("quant")}
        activeWorkflowId="quantitative_analysis"
        onSelectWorkflow={onSelectWorkflow}
      />
    );

    fireEvent.click(screen.getByTestId("composer-workflow-quantitative_analysis"));

    expect(onSelectWorkflow).toHaveBeenCalledTimes(1);
    expect(onSelectWorkflow.mock.calls[0]?.[0]).toMatchObject({
      id: "quantitative_analysis",
    });
  });

  it("keeps workflow help accessible as the highlighted row changes", () => {
    const onHighlightWorkflow = vi.fn();
    const workflowGroups = workflowGroupsForQuery("");
    const goal = getComposerWorkflowById("goal_driven_build")!;
    const analysis = getComposerWorkflowById("quantitative_analysis")!;
    const { rerender } = render(
      <ComposerSlashMenu
        mode="workflow"
        workflowGroups={workflowGroups}
        activeWorkflowId={goal.id}
        onHighlightWorkflow={onHighlightWorkflow}
      />
    );
    const analysisRow = screen.getByRole("option", { name: analysis.label });

    expect(analysisRow).toHaveAccessibleDescription(analysis.description);
    expect(screen.getByText(goal.description)).toBeInTheDocument();
    expect(screen.queryByText(analysis.description)).not.toBeInTheDocument();

    fireEvent.mouseMove(analysisRow);
    expect(onHighlightWorkflow).toHaveBeenCalledWith(analysis.id);

    rerender(
      <ComposerSlashMenu
        mode="workflow"
        workflowGroups={workflowGroups}
        activeWorkflowId={analysis.id}
        onHighlightWorkflow={onHighlightWorkflow}
      />
    );
    expect(screen.getByText(analysis.description)).toBeInTheDocument();
    expect(screen.queryByText(goal.description)).not.toBeInTheDocument();
    expect(screen.getByRole("option", { name: goal.label })).toHaveAccessibleDescription(
      goal.description
    );
  });

  it("arms a row only when the pointer moves onto it", () => {
    const onHighlightWorkflow = vi.fn();
    const goal = getComposerWorkflowById("goal_driven_build")!;
    const analysis = getComposerWorkflowById("quantitative_analysis")!;
    render(
      <ComposerSlashMenu
        mode="workflow"
        workflowGroups={workflowGroupsForQuery("")}
        activeWorkflowId={goal.id}
        onHighlightWorkflow={onHighlightWorkflow}
      />
    );
    const analysisRow = screen.getByRole("option", { name: analysis.label });

    // Browsers fire mouseenter and mouseover when the list opens or scrolls
    // under a pointer that has not moved. Neither is a choice.
    fireEvent.mouseEnter(analysisRow);
    fireEvent.mouseOver(analysisRow);
    expect(onHighlightWorkflow).not.toHaveBeenCalled();

    // Moving over the row that is already armed changes nothing.
    fireEvent.mouseMove(screen.getByRole("option", { name: goal.label }));
    expect(onHighlightWorkflow).not.toHaveBeenCalled();

    fireEvent.mouseMove(analysisRow);
    expect(onHighlightWorkflow).toHaveBeenCalledTimes(1);
    expect(onHighlightWorkflow).toHaveBeenCalledWith(analysis.id);
  });

  it("lights no row that cannot be chosen yet, whatever moves over it", () => {
    const onHighlightWorkflow = vi.fn();
    const megaseg = getComposerWorkflowById("megaseg")!;
    render(
      <ComposerSlashMenu
        mode="workflow"
        workflowGroups={workflowGroupsForQuery("")}
        activeWorkflowId={megaseg.id}
        onHighlightWorkflow={onHighlightWorkflow}
      />
    );
    const row = screen.getByRole("option", { name: megaseg.label });
    fireEvent.mouseMove(row);
    expect(row).not.toHaveAttribute("data-composer-active");

    fireEvent.mouseMove(screen.getByRole("option", { name: "Prairie dog detection" }));
    fireEvent.mouseMove(row);
    expect(onHighlightWorkflow).toHaveBeenCalledTimes(1);
    expect(onHighlightWorkflow).toHaveBeenCalledWith("detect_prairie_dog");
  });

  it("scrolls a row into view when a key arms it, never when the pointer does", () => {
    const workflowGroups = workflowGroupsForQuery("");
    const goal = getComposerWorkflowById("goal_driven_build")!;
    const analysis = getComposerWorkflowById("quantitative_analysis")!;
    const image = getComposerWorkflowById("image_analysis")!;
    const onHighlightWorkflow = vi.fn();
    const menu = (id: ComposerWorkflowDefinition["id"]) => (
      <ComposerSlashMenu
        mode="workflow"
        workflowGroups={workflowGroups}
        activeWorkflowId={id}
        onHighlightWorkflow={onHighlightWorkflow}
      />
    );
    const { rerender } = render(menu(goal.id));

    // A 100px list whose rows all sit in its bottom scroll band.
    const list = screen.getByRole("listbox", { name: "Workflows" });
    let scrollTop = 0;
    Object.defineProperty(list, "scrollTop", {
      configurable: true,
      get: () => scrollTop,
      set: (value: number) => {
        scrollTop = value;
      },
    });
    Object.defineProperty(list, "clientHeight", { configurable: true, value: 100 });
    list.getBoundingClientRect = () => ({ top: 0, bottom: 100, height: 100 }) as DOMRect;
    for (const row of screen.getAllByRole("option")) {
      row.getBoundingClientRect = () => ({ top: 80, bottom: 120, height: 40 }) as DOMRect;
    }

    // The pointer is already over the row it arms: the rows must not move.
    fireEvent.mouseMove(screen.getByRole("option", { name: analysis.label }));
    rerender(menu(analysis.id));
    expect(scrollTop).toBe(0);

    // An arrow key arms the next row, which scrolls clear of the fade at the end of the list.
    rerender(menu(image.id));
    expect(scrollTop).toBe(60);
  });

  it("names no default in the footer until a row is armed", () => {
    const workflowGroups = workflowGroupsForQuery("");
    const first = workflowGroups[0]!.items[0]!;
    const { rerender } = render(
      <ComposerSlashMenu mode="workflow" workflowGroups={workflowGroups} activeWorkflowId={null} />
    );
    expect(screen.queryByText(first.description)).not.toBeInTheDocument();
    expect(screen.getByText("Choose a workflow, or keep writing.")).toBeInTheDocument();

    rerender(
      <ComposerSlashMenu mode="workflow" workflowGroups={workflowGroups} activeWorkflowId={first.id} />
    );
    expect(screen.getByText(first.description)).toBeInTheDocument();
    expect(screen.queryByText("Choose a workflow, or keep writing.")).not.toBeInTheDocument();

    rerender(<ComposerSlashMenu mode="workflow" workflowGroups={[]} activeWorkflowId={null} />);
    expect(screen.getByText("Try a workflow name or category.")).toBeInTheDocument();
  });

  it("selects a workflow on mouse down before the composer focus changes", () => {
    const onSelectWorkflow = vi.fn();
    render(
      <ComposerSlashMenu
        mode="workflow"
        workflowGroups={workflowGroupsForQuery("quant")}
        activeWorkflowId="quantitative_analysis"
        onSelectWorkflow={onSelectWorkflow}
      />
    );

    fireEvent.mouseDown(screen.getByTestId("composer-workflow-quantitative_analysis"));

    expect(onSelectWorkflow).toHaveBeenCalledTimes(1);
    expect(onSelectWorkflow.mock.calls[0]?.[0]).toMatchObject({
      id: "quantitative_analysis",
    });
  });

  it("gives every row a slug no sibling shares, in the mono margin", () => {
    render(
      <ComposerSlashMenu
        mode="workflow"
        workflowGroups={workflowGroupsForQuery("")}
        activeWorkflowId={null}
        onSelectWorkflow={vi.fn()}
      />
    );
    const asides = [...document.querySelectorAll(".composer-slash-menu .composer-menu-aside")]
      .map((node) => node.textContent ?? "")
      .filter((text) => text.startsWith("/"));
    expect(asides.length).toBeGreaterThan(5);
    expect(new Set(asides).size).toBe(asides.length);
    expect(asides).toContain("/image");
    const slugs = workflowSlugs(filterComposerWorkflows(""));
    expect(slugs.get("bisque_download_resource")).not.toBe(slugs.get("find_bisque_assets"));
  });

  it("shows the same slug for a row however far the list is narrowed", () => {
    // Without the other BisQue rows beside it, “bisque” looked like this one's own.
    render(
      <ComposerSlashMenu
        mode="workflow"
        workflowGroups={workflowGroupsForQuery("upload")}
        activeWorkflowId={null}
        onSelectWorkflow={vi.fn()}
      />
    );
    expect(screen.getByTestId("composer-workflow-upload_to_bisque")).toHaveTextContent(/\/upload$/);
  });

  it("fades the end of the list only while there is more below it", () => {
    render(
      <ComposerSlashMenu
        mode="workflow"
        workflowGroups={workflowGroupsForQuery("")}
        activeWorkflowId={null}
      />
    );
    const list = screen.getByRole("listbox", { name: "Workflows" });
    expect(list).not.toHaveAttribute("data-more-below");
    Object.defineProperty(list, "clientHeight", { configurable: true, value: 100 });
    Object.defineProperty(list, "scrollHeight", { configurable: true, value: 300 });
    fireEvent.scroll(list);
    expect(list).toHaveAttribute("data-more-below");
    list.scrollTop = 200;
    fireEvent.scroll(list);
    expect(list).not.toHaveAttribute("data-more-below");
  });

  describe("the resource list", () => {
    const resource = (file_id: string, original_name: string) =>
      ({
        file_id,
        original_name,
        content_type: "application/octet-stream",
        size_bytes: 1_000,
        created_at: "2026-08-20T12:00:00Z",
        resource_kind: "file",
        source_type: "upload",
      }) as ResourceRecord;
    const resources = [resource("f1", "plate.csv"), resource("f2", "cells.tif")];

    it("keeps one row lit for the pointer and the keys, and checks what is chosen", () => {
      const onHighlightResource = vi.fn();
      const onToggleResource = vi.fn();
      render(
        <ComposerSlashMenu
          mode="resource_picker"
          resources={resources}
          activeResourceId="f1"
          selectedResourceIds={new Set(["f1"])}
          onHighlightResource={onHighlightResource}
          onToggleResource={onToggleResource}
        />
      );
      const [first, second] = screen.getAllByRole("option");
      expect(first).toHaveAttribute("aria-selected", "true");
      expect(second).toHaveAttribute("aria-selected", "false");
      expect(screen.getByText("1 selected")).toBeInTheDocument();

      fireEvent.mouseEnter(second);
      fireEvent.mouseMove(first);
      expect(onHighlightResource).not.toHaveBeenCalled();
      fireEvent.mouseMove(second);
      expect(onHighlightResource).toHaveBeenCalledTimes(1);
      expect(onHighlightResource).toHaveBeenCalledWith("f2");
      fireEvent.click(second);
      expect(onToggleResource).toHaveBeenCalledWith(resources[1]);
    });

    it("keeps the last results while the next ones load, and folds away what the server said", () => {
      const { rerender } = render(
        <ComposerSlashMenu mode="resource_picker" resources={resources} resourcesLoading />
      );
      expect(screen.getAllByRole("option")).toHaveLength(2);
      expect(screen.getByRole("listbox", { name: "Resources" })).toHaveAttribute("aria-busy", "true");

      rerender(<ComposerSlashMenu mode="resource_picker" resources={[]} resourcesError="HTTP 500" />);
      const alert = screen.getByRole("alert");
      expect(alert).toHaveTextContent("Your library could not be searched.");
      expect(alert).not.toHaveTextContent("HTTP 500");
      fireEvent.click(screen.getByRole("button", { name: "Details" }));
      expect(alert).toHaveTextContent("HTTP 500");
    });
  });

  it("labels the confirm without a count until something is chosen", () => {
    render(
      <ComposerSlashMenu
        mode="resource_picker"
        preset={toComposerWorkflowPresetState(getComposerWorkflowById("image_analysis")!)}
        resources={[]}
        selectedResourceIds={new Set()}
      />
    );
    expect(screen.getByText("Use resources")).toBeInTheDocument();
  });
});
