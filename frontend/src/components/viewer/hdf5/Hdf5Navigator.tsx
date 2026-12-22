import { useEffect, useId, useMemo, useRef, useState } from "react";
import { X } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  Command,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
} from "@/components/ui/command";
import { cn } from "@/lib/utils";
import type { Hdf5ViewerTreeNode } from "@/types";

import { formatSummaryToken } from "./formatters";

type Hdf5NavigatorProps = {
  tree: Hdf5ViewerTreeNode[];
  selectedPath: string | null;
  onSelect: (path: string) => void;
  truncated: boolean;
};

type FlatDatasetEntry = {
  contextPath: string;
  name: string;
  path: string;
  searchText: string;
  sectionLabel: string;
  summaryText: string;
};

const countDatasets = (nodes: Hdf5ViewerTreeNode[]): number =>
  nodes.reduce((total, node) => {
    if (node.node_type === "dataset") {
      return total + 1;
    }
    return total + countDatasets(node.children ?? []);
  }, 0);

const buildNodeSubtitleParts = (node: Hdf5ViewerTreeNode): string[] =>
  [
    node.node_type === "dataset" && node.shape?.length ? node.shape.join(" × ") : null,
    node.dtype ?? null,
    node.preview_kind ? formatSummaryToken(node.preview_kind) : null,
  ].filter(Boolean) as string[];

const buildDatasetSectionLabel = (segments: string[]): string => {
  if (segments.length === 0) {
    return "Root";
  }
  if (segments[0] === "DataContainers" && segments[1]) {
    return segments[1];
  }
  return segments[0];
};

const buildSearchRank = (entry: FlatDatasetEntry, normalizedQuery: string): number => {
  const name = entry.name.toLowerCase();
  const contextPath = entry.contextPath.toLowerCase();
  const path = entry.path.toLowerCase();
  if (name === normalizedQuery) {
    return 0;
  }
  if (name.startsWith(normalizedQuery)) {
    return 1;
  }
  if (name.includes(normalizedQuery)) {
    return 2;
  }
  if (contextPath.includes(normalizedQuery)) {
    return 3;
  }
  if (path.includes(normalizedQuery)) {
    return 4;
  }
  return 5;
};

const filterDatasetEntries = (
  datasetEntries: FlatDatasetEntry[],
  query: string,
  selectedPath: string | null
): FlatDatasetEntry[] => {
  const trimmedQuery = query.trim();
  if (!trimmedQuery) {
    return datasetEntries;
  }
  const normalizedQuery = trimmedQuery.toLowerCase();
  return datasetEntries
    .filter((entry) => entry.searchText.includes(normalizedQuery))
    .sort((left, right) => {
      const rankDiff = buildSearchRank(left, normalizedQuery) - buildSearchRank(right, normalizedQuery);
      if (rankDiff !== 0) {
        return rankDiff;
      }
      if (left.path === selectedPath && right.path !== selectedPath) {
        return -1;
      }
      if (right.path === selectedPath && left.path !== selectedPath) {
        return 1;
      }
      return left.path.localeCompare(right.path);
    });
};

const resolveActivePath = (
  entries: FlatDatasetEntry[],
  currentPath: string | null,
  selectedPath: string | null
): string | null => {
  if (currentPath && entries.some((entry) => entry.path === currentPath)) {
    return currentPath;
  }
  if (selectedPath && entries.some((entry) => entry.path === selectedPath)) {
    return selectedPath;
  }
  return entries[0]?.path ?? null;
};

const flattenDatasets = (
  nodes: Hdf5ViewerTreeNode[],
  ancestors: string[] = []
): FlatDatasetEntry[] =>
  nodes.flatMap((node) => {
    if (node.node_type === "dataset") {
      const contextPath = ancestors.join(" / ");
      const summaryText = buildNodeSubtitleParts(node).join(" · ");
      return [
        {
          contextPath: contextPath || "Root",
          name: node.name,
          path: node.path,
          searchText: [node.name, node.path, contextPath, summaryText].join(" ").toLowerCase(),
          sectionLabel: buildDatasetSectionLabel(ancestors),
          summaryText,
        },
      ];
    }
    return flattenDatasets(node.children ?? [], [...ancestors, node.name]);
  });

export function Hdf5Navigator({ tree, selectedPath, onSelect, truncated }: Hdf5NavigatorProps) {
  const headingId = useId();
  const [searchQuery, setSearchQuery] = useState("");
  const [activePath, setActivePath] = useState<string | null>(null);
  /* JS twin of the CSS stacked regime: the shell is the @container the
     regime blocks query, so this must observe the SHELL's width (never the
     viewport — an expanded app sidebar can stack the viewer inside a wide
     window). In the stacked regime the whole dashboard is one scrollport,
     and cmdk's own selection engine calls scrollIntoView on the selected
     row (on mount and on every filter keystroke) — which walks ancestor
     scrollports and yanks the page down to the dataset list. Holding
     cmdk's value empty there starves that scroller (it targets
     [aria-selected="true"], which never exists); keyboard flow is
     unaffected because this component handles the arrow and enter keys
     itself. The two-pane regime gives cmdk the same active row, so the
     pointer and the arrow keys move one cursor. It starts out stacked, so
     nothing scrolls before the shell has been measured. */
  const [stackedLayout, setStackedLayout] = useState(true);
  const shellProbeRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const shell = shellProbeRef.current?.closest(".viewer-hdf-shell");
    if (!(shell instanceof HTMLElement) || typeof ResizeObserver === "undefined") {
      return;
    }
    const update = () => setStackedLayout(shell.clientWidth < 720);
    update();
    const observer = new ResizeObserver(update);
    observer.observe(shell);
    return () => observer.disconnect();
  }, []);
  const itemRefs = useRef(new Map<string, HTMLDivElement | null>());
  const datasetEntries = useMemo(() => flattenDatasets(tree), [tree]);
  const datasetCount = useMemo(() => countDatasets(tree), [tree]);
  const trimmedQuery = searchQuery.trim();

  const setActivePathValue = (path: string | null) => {
    setActivePath(path);
  };

  const displayedEntries = useMemo(
    () => filterDatasetEntries(datasetEntries, searchQuery, selectedPath),
    [datasetEntries, searchQuery, selectedPath]
  );

  const groupedEntries = useMemo(() => {
    const grouped = new Map<string, FlatDatasetEntry[]>();
    for (const entry of displayedEntries) {
      const existing = grouped.get(entry.sectionLabel);
      if (existing) {
        existing.push(entry);
      } else {
        grouped.set(entry.sectionLabel, [entry]);
      }
    }
    return Array.from(grouped.entries());
  }, [displayedEntries]);

  const resolvedActivePath = useMemo(
    () => resolveActivePath(displayedEntries, activePath, selectedPath),
    [activePath, displayedEntries, selectedPath]
  );

  useEffect(() => {
    if (!resolvedActivePath) {
      return;
    }
    const activeElement = itemRefs.current.get(resolvedActivePath);
    if (!activeElement) {
      return;
    }
    /* Scroll the dataset list only — scrollIntoView walks EVERY scrollable
       ancestor, and in the stacked (mobile) layout that includes the whole
       dashboard scrollport, so opening the viewer yanked the page down past
       the inspector to wherever the active dataset row happened to sit. */
    const listElement = activeElement.closest('[data-hdf5-dataset-list="true"]');
    if (!(listElement instanceof HTMLElement)) {
      return;
    }
    const itemRect = activeElement.getBoundingClientRect();
    const listRect = listElement.getBoundingClientRect();
    if (itemRect.top < listRect.top) {
      listElement.scrollTop += itemRect.top - listRect.top;
    } else if (itemRect.bottom > listRect.bottom) {
      listElement.scrollTop += itemRect.bottom - listRect.bottom;
    }
  }, [resolvedActivePath]);

  const moveActivePath = (direction: 1 | -1, queryValue: string) => {
    const entries = filterDatasetEntries(datasetEntries, queryValue, selectedPath);
    if (entries.length === 0) {
      return;
    }
    const currentPath = resolveActivePath(entries, activePath, selectedPath);
    const currentIndex = entries.findIndex((entry) => entry.path === currentPath);
    const nextIndex =
      currentIndex === -1
        ? direction === -1
          ? entries.length - 1
          : 0
        : (currentIndex + direction + entries.length) % entries.length;
    setActivePathValue(entries[nextIndex]?.path ?? currentPath);
  };

  return (
    <aside className="viewer-hdf-side" aria-labelledby={headingId} data-hdf5-navigator="true">
      <header className="flex min-h-(--control) items-center gap-2 px-3">
        <h3 id={headingId} className="text-action">
          Dataset browser
        </h3>
        <p className="text-small text-muted-foreground tabular-nums">
          {trimmedQuery
            ? `${displayedEntries.length.toLocaleString()} matching dataset${displayedEntries.length === 1 ? "" : "s"}`
            : `${datasetCount.toLocaleString()} dataset${datasetCount === 1 ? "" : "s"}`}
        </p>
      </header>
      {truncated ? <p className="px-3 pb-2 text-caption text-muted-foreground">Fast-open summary</p> : null}
      <Command
        className="min-h-0 flex-1 rounded-none bg-transparent"
        label="Find datasets"
        shouldFilter={false}
        loop
        {...(stackedLayout
          ? { value: "", defaultValue: "" }
          : { value: resolvedActivePath ?? "", onValueChange: setActivePathValue })}
      >
        <div className="relative" data-hdf5-search="true" ref={shellProbeRef}>
          <CommandInput
            value={searchQuery}
            onValueChange={(nextValue) => {
              setSearchQuery(nextValue);
              const nextEntries = filterDatasetEntries(datasetEntries, nextValue, selectedPath);
              setActivePathValue(resolveActivePath(nextEntries, activePath, selectedPath));
            }}
            className="pr-(--control)"
            placeholder="Find by name, path or type"
            onKeyDown={(event) => {
              if (event.key === "ArrowDown") {
                event.preventDefault();
                moveActivePath(1, event.currentTarget.value);
                return;
              }
              if (event.key === "ArrowUp") {
                event.preventDefault();
                moveActivePath(-1, event.currentTarget.value);
                return;
              }
              if (event.key === "Enter") {
                const currentEntries = filterDatasetEntries(
                  datasetEntries,
                  event.currentTarget.value,
                  selectedPath
                );
                const targetPath = resolveActivePath(
                  currentEntries,
                  activePath,
                  selectedPath
                );
                if (!targetPath) {
                  return;
                }
                event.preventDefault();
                setActivePathValue(targetPath);
                onSelect(targetPath);
              }
            }}
          />
          {trimmedQuery ? (
            <Button
              type="button"
              variant="ghost"
              size="icon-sm"
              className="absolute inset-y-0 right-1 my-auto"
              aria-label="Clear search"
              onClick={() => {
                setSearchQuery("");
                setActivePathValue(resolveActivePath(datasetEntries, activePath, selectedPath));
              }}
            >
              <X aria-hidden="true" />
            </Button>
          ) : null}
        </div>

        <CommandList
          label="Datasets"
          className="viewer-hdf-dataset-list"
          data-hdf5-dataset-list="true"
        >
          <CommandEmpty>No dataset matches. Clear the search or try a broader word.</CommandEmpty>
          {groupedEntries.map(([sectionLabel, entries]) => (
            <CommandGroup key={sectionLabel} heading={sectionLabel} className="px-0">
              {entries.map((entry) => (
                <CommandItem
                  key={entry.path}
                  value={entry.path}
                  keywords={[entry.name, entry.contextPath, entry.summaryText]}
                  onSelect={() => {
                    setActivePathValue(entry.path);
                    onSelect(entry.path);
                  }}
                  data-hdf5-path={entry.path}
                  ref={(element) => {
                    itemRefs.current.set(entry.path, element);
                  }}
                  aria-current={selectedPath === entry.path ? "true" : undefined}
                  className={cn(
                    "grid gap-0 py-2",
                    selectedPath === entry.path
                      ? "bg-(--fill-2)"
                      : resolvedActivePath === entry.path
                        ? "bg-(--fill-1) data-[selected=true]:bg-(--fill-1)"
                        : "hover:bg-(--fill-1)"
                  )}
                >
                  <span className="truncate text-action">{entry.name}</span>
                  {entry.summaryText ? (
                    <span className="truncate text-caption text-ink-secondary">{entry.summaryText}</span>
                  ) : null}
                  <span className="truncate text-caption text-muted-foreground">{entry.contextPath}</span>
                </CommandItem>
              ))}
            </CommandGroup>
          ))}
        </CommandList>
      </Command>
    </aside>
  );
}
