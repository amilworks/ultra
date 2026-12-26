import { describe, expect, it } from "vitest";

import {
  COMPOSER_WORKFLOWS,
  COMPOSER_WORKFLOW_GROUP_ORDER,
  bestComposerWorkflow,
  type ComposerWorkflowId,
  filterComposerWorkflows,
  getComposerWorkflowById,
} from "./composer-workflows";
import {
  composeComposerWorkflowPromptForModel,
  composerWorkflowPresetAfterSubmit,
  composerWorkflowTurnContract,
  slashWorkflowSearchQuery,
  visiblePromptAfterComposerWorkflowSelection,
} from "./composer-workflow-prompt";
import { workflowSlugs } from "./ComposerSlashMenu";
import {
  noteAccessForTurn,
  notesTurnHasUnsupportedAnalysisContext,
  withNoteAccess,
} from "@/lib/notesAccess";

// The only tool pack the BisQue backend actually gates on is the literal "bisque"
// (see needs_bisque in the runtime's agent/routing.py). Per-action names like
// "search_bisque_resources" were decorative and several pointed at tools that do
// not exist. These guards keep the curated menu honest: every command maps to a
// real backend capability.
const REAL_TOOL_PACKS = new Set(["bisque"]);

// Commands that were removed because they pointed at a non-existent backend tool
// or duplicated another command. They must not return.
const RETIRED_WORKFLOW_IDS: string[] = [
  "search_bisque_resources",
  "bisque_advanced_search",
  "load_bisque_resource",
  "bisque_download_dataset",
  "bisque_add_to_dataset",
  "bisque_add_gobjects",
  "add_tags_to_resource",
  "bisque_fetch_xml",
  "delete_bisque_resource",
  "detect_yolo",
  "estimate_depth_pro",
  "scientific_calculator",
  "chemistry_workbench",
];

describe("composer workflow catalog is focused and honest", () => {
  it("keeps a calm, focused command count", () => {
    // 11 active + 1 coming-soon. Guard against the list creeping back to 25.
    expect(COMPOSER_WORKFLOWS.length).toBeLessThanOrEqual(12);
    expect(COMPOSER_WORKFLOWS.filter((w) => !w.comingSoon).length).toBeGreaterThan(0);
  });

  it("never advertises an orphan tool pack", () => {
    for (const workflow of COMPOSER_WORKFLOWS) {
      for (const tool of workflow.selectedToolNames) {
        expect(REAL_TOOL_PACKS.has(tool)).toBe(true);
      }
    }
  });

  it("registers every BisQue command via the real 'bisque' tool pack", () => {
    const bisque = COMPOSER_WORKFLOWS.filter((w) => w.category === "BisQue");
    expect(bisque.length).toBeGreaterThan(0);
    for (const workflow of bisque) {
      expect(workflow.selectedToolNames).toEqual(["bisque"]);
    }
  });

  it("does not resurrect retired or dead-backend commands", () => {
    for (const id of RETIRED_WORKFLOW_IDS) {
      expect(getComposerWorkflowById(id as ComposerWorkflowId)).toBeNull();
    }
  });

  it("groups every workflow under a known, ordered category", () => {
    for (const workflow of COMPOSER_WORKFLOWS) {
      expect(COMPOSER_WORKFLOW_GROUP_ORDER).toContain(workflow.category);
    }
  });
});

describe("composer workflow prompt handling", () => {
  it("keeps the curated workflow scaffold out of the visible composer", () => {
    const workflow = getComposerWorkflowById("quantitative_analysis");
    expect(workflow).toBeTruthy();

    const visiblePrompt = visiblePromptAfterComposerWorkflowSelection(
      workflow!,
      "/quantitative"
    );

    expect(visiblePrompt).toBe("");
    expect(visiblePrompt).not.toContain("Run a focused quantitative analysis");
  });

  it("preserves user text after a slash command while removing the command token", () => {
    const workflow = getComposerWorkflowById("quantitative_analysis");
    expect(workflow).toBeTruthy();

    expect(
      visiblePromptAfterComposerWorkflowSelection(
        workflow!,
        "/quant analyze the cell count distribution"
      )
    ).toBe("analyze the cell count distribution");
  });

  it("filters slash workflows by the command token while leaving trailing prompt text alone", () => {
    const query = slashWorkflowSearchQuery("/quant analyze the cell count distribution");

    expect(query).toBe("quant");
    expect(filterComposerWorkflows(query).map((workflow) => workflow.id)).toContain(
      "quantitative_analysis"
    );
  });

  it("sends the workflow scaffold to the model without showing it in the composer", () => {
    const workflow = getComposerWorkflowById("quantitative_analysis");
    expect(workflow).toBeTruthy();

    const prompt = composeComposerWorkflowPromptForModel(
      workflow!,
      "analyze the cell count distribution"
    );

    expect(prompt).toContain("Run a focused quantitative analysis");
    expect(prompt).toContain("analyze the cell count distribution");
  });

  it("seals the complete Pro + Notes turn contract and retains Pro for the next turn", () => {
    const proMode = getComposerWorkflowById("pro_mode");
    expect(proMode).toBeTruthy();
    const defensivePreset = {
      ...proMode!,
      prompt: "Persisted workflow scaffold that must not reach a Notes run",
      selectedToolNames: ["unexpected_tool"],
    };
    const prompt = "What about my notes on NPH?";
    const noteAccess = noteAccessForTurn(prompt, []);
    const selectionContext = withNoteAccess(null, noteAccess);

    expect(selectionContext).toEqual({
      note_access: {
        mode: "search",
        notes: [],
        allow_append_proposal: false,
      },
    });
    expect(
      notesTurnHasUnsupportedAnalysisContext({
        workflowId: "pro_mode",
        selectedToolNames: [],
      })
    ).toBe(false);
    expect(
      notesTurnHasUnsupportedAnalysisContext({
        workflowId: "pro_mode",
        pendingFileCount: 1,
      })
    ).toBe(true);

    const contract = composerWorkflowTurnContract(
      defensivePreset,
      prompt,
      Boolean(selectionContext?.note_access),
      ["inferred_tool"]
    );

    expect(contract).toEqual({
      modelPrompt: prompt,
      selectedToolNames: [],
      workflowHint: null,
    });
    expect(composerWorkflowPresetAfterSubmit(proMode)).toBe(proMode);
  });
});

describe("the workflow a typed query lights", () => {
  const lit = (query: string) => {
    const choosable = filterComposerWorkflows(query).filter((workflow) => !workflow.comingSoon);
    return bestComposerWorkflow(query, choosable)?.id ?? null;
  };

  it("is the one with a word of its name that starts with the query", () => {
    // Goal-driven build is listed first, and its keyword “optimize” holds “im”.
    expect(filterComposerWorkflows("im")[0]?.id).toBe("goal_driven_build");
    expect(lit("im")).toBe("image_analysis");
    expect(lit("/im")).toBe("image_analysis");
    // Find resource searches too, but only says so in its description.
    expect(lit("search")).toBe("find_bisque_assets");
    // A hyphen starts a word as well.
    expect(lit("driven")).toBe("goal_driven_build");
  });

  it("falls back to a name that holds the query, then to the first that matches", () => {
    // “dataset” starts a word of one name. “taset” only stands inside it.
    expect(filterComposerWorkflows("taset")[0]?.id).toBe("find_bisque_assets");
    expect(lit("taset")).toBe("bisque_create_dataset");
    expect(lit("statistics")).toBe("quantitative_analysis");
    expect(lit("")).toBe(COMPOSER_WORKFLOWS[0].id);
  });

  it("is the row that shows the shortcut that was typed", () => {
    for (const [id, slug] of workflowSlugs(COMPOSER_WORKFLOWS)) {
      if (!getComposerWorkflowById(id)?.comingSoon) {
        expect(lit(slug)).toBe(id);
      }
    }
  });

  it("is none when nothing can be chosen", () => {
    expect(filterComposerWorkflows("megaseg").map((workflow) => workflow.id)).toEqual(["megaseg"]);
    expect(lit("megaseg")).toBeNull();
    expect(lit("zzz")).toBeNull();
  });
});
