import { useEffect, useMemo, useRef } from "react";
import { Check, Search } from "lucide-react";

import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { ResourceRecord } from "@/types";

import {
  ComposerFile,
  ComposerMenuList,
  ComposerMenuLoading,
  ComposerMenuProblem,
} from "./ComposerMenuParts";
import {
  COMPOSER_WORKFLOWS,
  type ComposerWorkflowDefinition,
  type ComposerWorkflowId,
  type ComposerWorkflowPresetState,
} from "./composer-workflows";

/* The / menu and the library picker, portaled above the composer, in the one
   popover language the @ picker also speaks (see the composer's menu rules in
   styles.css). Deliberately dumb: the app owns the query, the active row and
   every keystroke; this component draws them and reports pointer intent. */

export type ComposerWorkflowGroup = {
  category: ComposerWorkflowDefinition["category"];
  items: ComposerWorkflowDefinition[];
};

type ComposerSlashMenuProps = {
  mode: "workflow" | "resource_picker";
  workflowGroups?: ComposerWorkflowGroup[];
  activeWorkflowId?: ComposerWorkflowId | null;
  onHighlightWorkflow?: (id: ComposerWorkflowId) => void;
  onSelectWorkflow?: (workflow: ComposerWorkflowDefinition) => void;
  preset?: ComposerWorkflowPresetState | null;
  resourceQuery?: string;
  onResourceQueryChange?: (value: string) => void;
  resources?: ResourceRecord[];
  resourcesLoading?: boolean;
  resourcesError?: string | null;
  activeResourceId?: string | null;
  selectedResourceIds?: Set<string>;
  onHighlightResource?: (id: string) => void;
  onResourceInputKeyDown?: React.KeyboardEventHandler<HTMLInputElement>;
  onToggleResource?: (resource: ResourceRecord) => void;
  onConfirmResources?: () => void;
  onCancelResourcePicker?: () => void;
};

/** The typeable shortcut shown in each row's margin — "/image", "/pro". The
    filter matches keywords, so a keyword is a truthful slug; the first one
    that no sibling workflow also claims is the one that names this row
    unambiguously ("/download", not a third "/bisque"). */
export const workflowSlugs = (
  workflows: readonly ComposerWorkflowDefinition[]
): Map<ComposerWorkflowId, string> => {
  const slugs = new Map<ComposerWorkflowId, string>();
  const claimed = new Map<string, number>();
  for (const workflow of workflows) {
    for (const keyword of workflow.keywords ?? []) {
      claimed.set(keyword, (claimed.get(keyword) ?? 0) + 1);
    }
  }
  for (const workflow of workflows) {
    const keywords = workflow.keywords ?? [];
    const own = keywords.find((keyword) => claimed.get(keyword) === 1) ?? keywords[0] ?? workflow.id;
    slugs.set(workflow.id, `/${own.replace(/\s+/g, "-").toLowerCase()}`);
  }
  return slugs;
};

/* Of the whole list: among the rows a search leaves, a word that names two of them can look unshared. */
const SLUGS = workflowSlugs(COMPOSER_WORKFLOWS);

const countLabel = (verb: string, count: number): string =>
  count > 0 ? `${verb} ${count} resource${count === 1 ? "" : "s"}` : `${verb} resources`;

const ACTIVE_ROW_SELECTOR = '[data-composer-active="true"]';
/* A row that a key arms stays clear of the category above it and of the fade below it. */
const ROW_CLEARANCE_ABOVE = 32;
const ROW_CLEARANCE_BELOW = 40;

const scrollActiveRowIntoView = (container: HTMLDivElement | null): void => {
  if (!container) {
    return;
  }
  const activeItem = container.querySelector<HTMLElement>(ACTIVE_ROW_SELECTOR);
  if (!activeItem) {
    return;
  }
  const containerRect = container.getBoundingClientRect();
  const activeItemRect = activeItem.getBoundingClientRect();
  const containerTop = container.scrollTop;
  const containerBottom = containerTop + container.clientHeight;
  const itemTop = activeItemRect.top - containerRect.top + container.scrollTop;
  const itemBottom = itemTop + activeItemRect.height;
  if (itemTop < containerTop + ROW_CLEARANCE_ABOVE) {
    container.scrollTop = Math.max(itemTop - ROW_CLEARANCE_ABOVE, 0);
    return;
  }
  if (itemBottom > containerBottom - ROW_CLEARANCE_BELOW) {
    container.scrollTop = itemBottom - container.clientHeight + ROW_CLEARANCE_BELOW;
  }
};

export function ComposerSlashMenu({
  mode,
  workflowGroups = [],
  activeWorkflowId = null,
  onHighlightWorkflow,
  onSelectWorkflow,
  preset = null,
  resourceQuery = "",
  onResourceQueryChange,
  resources = [],
  resourcesLoading = false,
  resourcesError = null,
  activeResourceId = null,
  selectedResourceIds = new Set<string>(),
  onHighlightResource,
  onResourceInputKeyDown,
  onToggleResource,
  onConfirmResources,
  onCancelResourcePicker,
}: ComposerSlashMenuProps) {
  const workflowListRef = useRef<HTMLDivElement | null>(null);
  const resourceListRef = useRef<HTMLDivElement | null>(null);
  // The row the pointer armed. The pointer is already over it, so scrolling it
  // into view would move the rows under a pointer that has not moved; only
  // keyboard arming scrolls the list.
  const pointerArmedIdRef = useRef<string | null>(null);

  const orderedWorkflows = useMemo(
    () => workflowGroups.flatMap((group) => group.items),
    [workflowGroups]
  );

  useEffect(() => {
    if (mode !== "workflow" || !activeWorkflowId) {
      return;
    }
    const armedByPointer = pointerArmedIdRef.current === activeWorkflowId;
    pointerArmedIdRef.current = null;
    if (!armedByPointer) {
      scrollActiveRowIntoView(workflowListRef.current);
    }
  }, [mode, activeWorkflowId, orderedWorkflows]);

  useEffect(() => {
    if (mode !== "resource_picker" || !activeResourceId) {
      return;
    }
    const armedByPointer = pointerArmedIdRef.current === activeResourceId;
    pointerArmedIdRef.current = null;
    if (!armedByPointer) {
      scrollActiveRowIntoView(resourceListRef.current);
    }
  }, [mode, activeResourceId, resources]);

  if (mode === "workflow") {
    const count = orderedWorkflows.length;
    // The footer describes only the row Enter would apply. With none armed,
    // it names no default.
    const activeWorkflow = orderedWorkflows.find((workflow) => workflow.id === activeWorkflowId);
    const context =
      count === 0
        ? "Try a workflow name or category."
        : (activeWorkflow?.description ?? "Choose a workflow, or keep writing.");
    return (
      <div className="composer-menu composer-slash-menu" data-testid="composer-slash-menu">
        <ComposerMenuList ref={workflowListRef} aria-label="Workflows" count={count}>
          {count === 0 ? (
            <div className="composer-menu-empty" role="presentation">
              No workflow matches that.
            </div>
          ) : null}
          {workflowGroups.map((group) => (
            <div
              key={group.category}
              role="group"
              aria-label={group.category}
            >
              <div className="composer-menu-eyebrow" aria-hidden="true">
                {group.category}
              </div>
              {group.items.map((workflow) => {
                const Icon = workflow.icon;
                const comingSoon = workflow.comingSoon === true;
                const active = !comingSoon && workflow.id === activeWorkflowId;
                const selectWorkflow = () => {
                  if (!comingSoon) {
                    onSelectWorkflow?.(workflow);
                  }
                };
                return (
                  <div
                    key={workflow.id}
                    role="option"
                    aria-label={workflow.label}
                    aria-description={workflow.description}
                    aria-selected={active}
                    aria-disabled={comingSoon || undefined}
                    data-testid={`composer-workflow-${workflow.id}`}
                    data-composer-active={active ? "true" : undefined}
                    className={cn(
                      "composer-menu-row",
                      active && "composer-menu-row-active",
                      comingSoon && "composer-menu-row-disabled"
                    )}
                    // Only a moving pointer arms a row: mouseenter and
                    // mouseover also fire when the list opens or scrolls
                    // under a pointer that has not moved.
                    onMouseMove={() => {
                      if (onHighlightWorkflow && !comingSoon && workflow.id !== activeWorkflowId) {
                        pointerArmedIdRef.current = workflow.id;
                        onHighlightWorkflow(workflow.id);
                      }
                    }}
                    onMouseDown={(event) => {
                      // Select on mousedown, before the click can blur the editor.
                      event.preventDefault();
                      selectWorkflow();
                    }}
                    onClick={selectWorkflow}
                  >
                    <Icon className="composer-menu-icon" aria-hidden="true" />
                    <span className="composer-menu-title">{workflow.label}</span>
                    <span className="composer-menu-aside">
                      {comingSoon ? "soon" : SLUGS.get(workflow.id)}
                    </span>
                  </div>
                );
              })}
            </div>
          ))}
        </ComposerMenuList>
        <div className="composer-menu-footer composer-menu-workflow-footer">
          <span className="composer-menu-context" aria-hidden="true">
            {context}
          </span>
          <span className="composer-menu-hint" aria-hidden="true">
            ↵ choose · ↑↓ move · esc
          </span>
        </div>
      </div>
    );
  }

  const selectedCount = selectedResourceIds.size;
  const finding = preset?.id === "find_resource";
  const resourceTitle = finding
    ? "Find resources"
    : preset
      ? `Choose resources for ${preset.label}`
      : "Add resources";
  return (
    <div
      className="composer-menu composer-resource-picker"
      data-testid="composer-resource-picker"
    >
      <div className="composer-menu-header">
        <span className="min-w-0 flex-1 truncate text-action">{resourceTitle}</span>
        {selectedCount > 0 ? (
          <span className="shrink-0 text-caption text-muted-foreground tabular-nums">
            {`${selectedCount} selected`}
          </span>
        ) : null}
      </div>
      <div className="flex h-(--control-lg) shrink-0 items-center gap-2 border-y border-line px-4">
        <Search aria-hidden="true" className="size-4 shrink-0 text-ink-secondary" />
        <input
          autoFocus
          type="text"
          className="composer-menu-search"
          value={resourceQuery}
          onChange={(event) => onResourceQueryChange?.(event.target.value)}
          onKeyDown={onResourceInputKeyDown}
          placeholder="Search files, BisQue IDs, or URLs"
          aria-label="Find resources"
          autoComplete="off"
          spellCheck={false}
        />
      </div>
      <ComposerMenuList
        ref={resourceListRef}
        aria-label="Resources"
        aria-multiselectable="true"
        aria-busy={resourcesLoading || undefined}
        count={resources.length}
      >
        {resourcesError ? (
          <ComposerMenuProblem details={resourcesError}>
            Change the search to try again.
          </ComposerMenuProblem>
        ) : resources.length > 0 ? (
          // The last results stay while the next ones load, so the list does not blink with every key.
          resources.map((resource) => {
            const selected = selectedResourceIds.has(resource.file_id);
            const active = resource.file_id === activeResourceId;
            return (
              <div
                key={resource.file_id}
                role="option"
                aria-selected={selected}
                data-composer-active={active ? "true" : undefined}
                className={cn("composer-menu-row", active && "composer-menu-row-active")}
                onMouseMove={() => {
                  if (onHighlightResource && !active) {
                    pointerArmedIdRef.current = resource.file_id;
                    onHighlightResource(resource.file_id);
                  }
                }}
                onMouseDown={(event) => event.preventDefault()}
                onClick={() => onToggleResource?.(resource)}
              >
                <ComposerFile resource={resource} query={resourceQuery} />
                {/* Its place is always kept, so a choice does not move the words beside it. */}
                <Check className={cn("size-4 shrink-0", !selected && "invisible")} aria-hidden="true" />
              </div>
            );
          })
        ) : resourcesLoading ? (
          <ComposerMenuLoading label="Searching your library…" />
        ) : (
          <div className="composer-menu-empty" role="presentation">
            {resourceQuery.trim()
              ? `Nothing in your library matches “${resourceQuery.trim()}”.`
              : "Your library is empty."}
          </div>
        )}
      </ComposerMenuList>
      <div className="composer-menu-footer">
        {resources.length > 0 && !resourcesError ? (
          <span className="composer-menu-hint" aria-hidden="true">
            ↵ select · ↑↓ move · esc
          </span>
        ) : null}
        <span className="composer-menu-actions">
          <Button type="button" variant="ghost" size="sm" onClick={onCancelResourcePicker}>
            Close
          </Button>
          <Button
            type="button"
            size="sm"
            disabled={selectedCount === 0}
            onClick={onConfirmResources}
          >
            {countLabel(finding || !preset ? "Add" : "Use", selectedCount)}
          </Button>
        </span>
      </div>
    </div>
  );
}
