import { act, createEvent, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import type { ComponentProps, ReactElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi, type Mock } from "vitest";

import { PhoneBarActionProvider } from "@/components/layout/ScreenHeader";
import { setPreferences } from "@/lens/preferences";
import { ApiError } from "@/lib/api";

import { ResourceBrowser } from "./ResourceBrowser";
import type {
  ResourceCollectionRecord,
  ResourceCollectionShareGrantRecord,
  ResourceRecord,
  ResourceShareGrantRecord,
} from "../types";

const imageResource: ResourceRecord = {
  file_id: "file_image",
  original_name: "prairie-cell-image.png",
  content_type: "image/png",
  size_bytes: 156_000,
  sha256: "sha-image",
  created_at: "2026-06-02T22:08:00Z",
  source_type: "bisque_import",
  resource_kind: "image",
  source_uri: "https://bisque.example.org/data_service/image/1",
  client_view_url: "https://bisque.example.org/client_service/view?resource=1",
  image_service_url: "https://bisque.example.org/image_service/1",
  has_thumbnail: true,
  sync_status: "bisque_sync_succeeded",
};

const TILE = '[data-slot="resource-tile"]';

const tiles = (): HTMLElement[] => Array.from(document.querySelectorAll<HTMLElement>(TILE));

/** A long name is drawn in two parts so that its end stays in sight. The whole of it is what it says. */
const queryResourceName = (name: string, scope: ParentNode = document): HTMLElement | null =>
  Array.from(scope.querySelectorAll<HTMLElement>('[data-slot="resource-name"]')).find(
    (element) => element.textContent === name
  ) ?? null;

const getResourceName = (name: string, scope: ParentNode = document): HTMLElement => {
  const element = queryResourceName(name, scope);
  if (!element) {
    throw new Error(`No resource is called ${name}.`);
  }
  return element;
};

const getResourceRow = (name: string, scope: ParentNode = document): HTMLElement => {
  const row = getResourceName(name, scope).closest<HTMLElement>('[data-slot="resource-row"]');
  if (!row) {
    throw new Error(`${name} is not in the table.`);
  }
  return row;
};

const setWindowWidth = (width: number): (() => void) => {
  const before = window.innerWidth;
  Object.defineProperty(window, "innerWidth", { value: width, writable: true, configurable: true });
  return () => {
    Object.defineProperty(window, "innerWidth", {
      value: before,
      writable: true,
      configurable: true,
    });
  };
};

describe("duplicate awareness", () => {
  beforeEach(() => {
    Element.prototype.scrollIntoView = vi.fn();
    vi.stubGlobal(
      "matchMedia",
      vi.fn(() => ({
        matches: false,
        media: "(max-width: 720px)",
        onchange: null,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        addListener: vi.fn(),
        removeListener: vi.fn(),
        dispatchEvent: vi.fn(),
      }))
    );
  });

  it("chips resources whose sha256+size appear more than once in view, and only those", () => {
    const twin = (id: string, name: string): ResourceRecord => ({
      ...imageResource,
      file_id: id,
      original_name: name,
      sha256: "sha-twin",
      size_bytes: 4242,
      source_type: "upload",
    });
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[twin("file_a", "copy-a.png"), twin("file_b", "copy-b.png"), fileResource]}
      />
    );
    const chips = screen.getAllByText(/^Duplicate/);
    expect(chips).toHaveLength(2);
    expect(chips[0]).toHaveTextContent(/^Duplicate ×2$/);
    expect(chips[0]).toHaveAccessibleName("copy-a.png has identical copies in view");
    expect(chips.map((chip) => chip.closest(TILE)?.getAttribute("aria-label"))).toEqual([
      "Resource copy-a.png",
      "Resource copy-b.png",
    ]);
  });

  it("keeps status chips out of the tile text stack", () => {
    // Under the picture there is a name and one line. A chip among them would make that tile taller than
    // its neighbours, so it rides the picture instead.
    const twin = (fileId: string, name: string): ResourceRecord => ({
      ...imageResource,
      file_id: fileId,
      original_name: name,
      sha256: "sha-overlay-twin",
      size_bytes: 5150,
      has_thumbnail: true,
    });
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[twin("file_o1", "twin-a.png"), twin("file_o2", "twin-b.png")]}
      />
    );
    const chip = screen.getAllByText(/^Duplicate/)[0];
    expect(chip.closest('[data-slot="resource-tile-status"]')).not.toBeNull();
    expect(chip.closest('[data-slot="resource-tile-preview"]')).not.toBeNull();
    expect(chip.closest('[data-slot="resource-tile-meta"]')).toBeNull();
  });

  it("gives the search field a name of its own", () => {
    // The magnifier is decoration and the placeholder goes away, so neither can be the name.
    render(<ResourceBrowser {...baseProps} />);
    const byLabel = screen.getByRole("searchbox", { name: "Search resources" });
    expect(byLabel).toHaveAttribute("aria-label", "Search resources");
    expect(byLabel).toBe(screen.getByPlaceholderText("Search resources"));
  });

  it("does not take the keyboard to search when the screen opens", () => {
    render(<ResourceBrowser {...baseProps} />);
    expect(screen.getByRole("searchbox")).not.toHaveFocus();
  });

  it("shows child folders inside an open folder and only roots at the top level", () => {
    const rootFolder: ResourceCollectionRecord = {
      collection_id: "collection_root",
      name: "experiments",
      collection_type: "folder",
      status: "active",
      resource_count: 0,
      created_at: "2026-07-01T00:00:00Z",
      updated_at: "2026-07-01T00:00:00Z",
    } as ResourceCollectionRecord;
    const childFolder: ResourceCollectionRecord = {
      ...rootFolder,
      collection_id: "collection_child",
      name: "run7",
      parent_collection_id: "collection_root",
    };
    const { rerender } = render(
      <ResourceBrowser
        {...baseProps}
        resourceCollections={[rootFolder, childFolder]}
        onOpenCollection={vi.fn()}
      />
    );
    expect(screen.getByRole("button", { name: "Open folder experiments" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Open folder run7" })).toBeNull();

    rerender(
      <ResourceBrowser
        {...baseProps}
        resourceCollections={[rootFolder, childFolder]}
        activeResourceCollection={rootFolder}
        onOpenCollection={vi.fn()}
        onClearActiveCollection={vi.fn()}
      />
    );
    expect(screen.getByRole("button", { name: "Open folder run7" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Open folder experiments" })).toBeNull();
  });

  it("never groups resources with empty checksums", () => {
    const blank = (id: string): ResourceRecord => ({
      ...imageResource,
      file_id: id,
      sha256: "",
    });
    render(<ResourceBrowser {...baseProps} resources={[blank("file_x"), blank("file_y")]} />);
    expect(tiles()).toHaveLength(2);
    expect(screen.queryByText(/^Duplicate/)).toBeNull();
  });
});

const fileResource: ResourceRecord = {
  file_id: "file_volume",
  original_name: "NPH_shunt_002_70yo.nii.gz",
  content_type: "application/gzip",
  size_bytes: 9_800_000,
  sha256: "sha-volume",
  created_at: "2026-06-02T22:10:00Z",
  source_type: "upload",
  resource_kind: "file",
  has_thumbnail: false,
  sync_status: "local_complete",
};

const pythonResource: ResourceRecord = {
  file_id: "file_python_preview",
  original_name: "compute_xrd.py",
  content_type: "application/octet-stream",
  size_bytes: 19_800,
  sha256: "sha-python-preview",
  created_at: "2026-07-09T22:30:00Z",
  source_type: "upload",
  resource_kind: "file",
  has_thumbnail: false,
  sync_status: "local_complete",
};

const taggedFileResource: ResourceRecord = {
  ...fileResource,
  tags: ["NPH", "Under 70"],
};

const deletedFileResource: ResourceRecord = {
  ...fileResource,
  status: "deleted",
  original_name: "deleted-NPH_shunt_002_70yo.nii.gz",
};

const captionedResource: ResourceRecord = {
  ...imageResource,
  metadata: {
    data_agent: {
      caption_resources: {
        status: "succeeded",
        job_id: "data_agent_job_caption",
        summary_kind: "caption_generation",
        caption: "Prairie microscopy image with deterministic metadata caption.",
        caption_source: "deterministic_metadata",
        completed_at: "2026-06-02T22:18:00Z",
      },
      extract_metadata: {
        status: "succeeded",
        job_id: "data_agent_job_metadata",
        summary_kind: "metadata_extraction",
        completed_at: "2026-06-02T22:19:00Z",
      },
    },
  },
};

const nphFolder: ResourceCollectionRecord = {
  collection_id: "collection_nph",
  owner_user_id: "user_qa",
  name: "NPH review folder",
  collection_type: "folder",
  status: "active",
  resource_count: 7,
  created_at: "2026-06-02T22:12:00Z",
  updated_at: "2026-06-02T22:12:00Z",
  metadata: {},
};

const deletedNphFolder: ResourceCollectionRecord = {
  ...nphFolder,
  collection_id: "collection_deleted_nph",
  status: "deleted",
  updated_at: "2026-06-02T22:30:00Z",
};

const activeShareGrant: ResourceShareGrantRecord = {
  grant_id: "resource_grant_bob",
  resource_id: "file_image",
  owner_user_id: "user_qa",
  grantee_user_id: "bob",
  grantee_org_id: "org-b",
  role: "read",
  status: "active",
  created_at: "2026-06-02T22:20:00Z",
  updated_at: "2026-06-02T22:20:00Z",
  metadata: {},
};

const charlieShareGrant: ResourceShareGrantRecord = {
  grant_id: "resource_grant_charlie",
  resource_id: "file_image",
  owner_user_id: "user_qa",
  grantee_user_id: "charlie",
  grantee_org_id: "org-c",
  role: "read",
  status: "active",
  created_at: "2026-06-02T22:21:00Z",
  updated_at: "2026-06-02T22:21:00Z",
  metadata: {},
};

const sharedByMeResource: ResourceRecord = {
  ...imageResource,
  share_summary: {
    share_status: "shared_by_me",
    active_grant_count: 2,
    shared_by_me: true,
    shared_with_me: false,
  },
};

const sharedWithMeResource: ResourceRecord = {
  ...fileResource,
  share_summary: {
    share_status: "shared_with_me",
    active_grant_count: 1,
    shared_by_me: false,
    shared_with_me: true,
  },
};

const publicResource: ResourceRecord = {
  ...fileResource,
  file_id: "file_public",
  original_name: "public-supplement.nii.gz",
  share_summary: {
    share_status: "public",
    active_grant_count: 1,
    shared_by_me: true,
    shared_with_me: true,
  },
};

const baseProps = {
  resources: [imageResource, fileResource],
  totalCount: 2,
  loading: false,
  loadingMore: false,
  hasMore: false,
  error: null,
  query: "",
  kindFilter: "all" as const,
  sourceFilter: "all" as const,
  deletingFileIds: {},
  onQueryChange: vi.fn(),
  onKindFilterChange: vi.fn(),
  onSourceFilterChange: vi.fn(),
  onRefresh: vi.fn(),
  onLoadMore: vi.fn(),
  onUploadFiles: vi.fn(),
  onOpenResource: vi.fn(),
  onUseInChat: vi.fn(),
  onDeleteResource: vi.fn(),
  thumbnailUrlFor: (resource: ResourceRecord) => `/thumb/${resource.file_id}`,
  downloadUrlFor: (resource: ResourceRecord) => `/download/${resource.file_id}`,
};

const createDragDataTransfer = () => {
  const dragData = new Map<string, string>();
  return {
    dropEffect: "",
    effectAllowed: "",
    setData: vi.fn((type: string, value: string) => {
      dragData.set(type, value);
    }),
    getData: vi.fn((type: string) => dragData.get(type) ?? ""),
  };
};

const createFileDropDataTransfer = (files: File[]) => ({
  dropEffect: "",
  effectAllowed: "",
  files,
  items: files.map((file) => ({ kind: "file", type: file.type })),
  types: ["Files"],
  setData: vi.fn(),
  getData: vi.fn(() => ""),
});

const clearStoredResourceViewMode = (): void => {
  try {
    globalThis.localStorage?.removeItem("bisque.resources.view_mode");
  } catch {
    // Some test runners disable localStorage; the component treats that as non-fatal too.
  }
};

/** What can be pressed or chosen, by what it is called, in order. Saying all of it fails for what was added as
 * well as for what was lost. */
const namesOf = (role: "button" | "menuitem" | "radio", scope: HTMLElement = document.body): string[] =>
  within(scope)
    .queryAllByRole(role)
    .map((control) => control.getAttribute("aria-label") ?? control.textContent ?? "");

const openResourceFilters = (): void => {
  fireEvent.click(screen.getByRole("button", { name: /^Filters/ }));
};

/** The whole sheet: five choices, and what ends it. */
const expectEveryFilter = (sheet: HTMLElement): void => {
  const groups = within(sheet).getAllByRole("radiogroup");
  expect(groups.map((group) => namesOf("radio", group))).toEqual([
    ["Cards", "Table"],
    ["All", "Images", "Videos", "Tables", "Files"],
    ["All sources", "Uploads", "BisQue"],
    ["All sharing", "Private", "Shared by me", "Shared with me", "Public"],
    ["Active", "Deleted"],
  ]);
  expect(namesOf("button", sheet)).toEqual(["Reset", "Done", "Close"]);
  expect(within(sheet).queryAllByRole("textbox")).toEqual([]);
};

const showResourcesAs = (view: "Cards" | "Table"): void => {
  openResourceFilters();
  fireEvent.click(screen.getByRole("radio", { name: view }));
  fireEvent.click(screen.getByRole("button", { name: "Done" }));
};

describe("ResourceBrowser", () => {
  beforeEach(() => {
    clearStoredResourceViewMode();
    Element.prototype.scrollIntoView = vi.fn();
    vi.stubGlobal(
      "matchMedia",
      vi.fn(() => ({
        matches: false,
        media: "(max-width: 720px)",
        onchange: null,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        addListener: vi.fn(),
        removeListener: vi.fn(),
        dispatchEvent: vi.fn(),
      }))
    );
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    clearStoredResourceViewMode();
  });

  it.each(["loading", "loadingMore"] as const)(
    "keeps Refresh focusable during %s and ignores repeat activation",
    (pendingProp) => {
      const onRefresh = vi.fn();
      const props = { ...baseProps, onRefresh };
      const { rerender } = render(<ResourceBrowser {...props} />);
      const refresh = screen.getByRole("button", { name: "Refresh resources" });
      refresh.focus();
      fireEvent.click(refresh);
      expect(onRefresh).toHaveBeenCalledTimes(1);

      rerender(<ResourceBrowser {...props} {...{ [pendingProp]: true }} />);
      expect(refresh).not.toBeDisabled();
      expect(refresh).toHaveAttribute("aria-disabled", "true");
      expect(refresh).toHaveFocus();
      fireEvent.click(refresh);
      expect(onRefresh).toHaveBeenCalledTimes(1);

      rerender(<ResourceBrowser {...props} />);
      expect(refresh).toHaveFocus();
      expect(refresh).toHaveAttribute("aria-disabled", "false");
      fireEvent.click(refresh);
      expect(onRefresh).toHaveBeenCalledTimes(2);

      rerender(<ResourceBrowser {...props} {...{ [pendingProp]: true }} />);
      const search = screen.getByRole("searchbox", { name: "Search resources" });
      search.focus();
      rerender(<ResourceBrowser {...props} />);
      expect(search).toHaveFocus();
    }
  );

  it("does not clear the resource selection when Refresh is busy", () => {
    const onRefresh = vi.fn();
    const props = { ...baseProps, onRefresh, onDeleteSelectedResources: vi.fn() };
    const { rerender } = render(<ResourceBrowser {...props} />);
    const selected = (): HTMLElement =>
      screen.getByRole("checkbox", { name: `Select ${imageResource.original_name}` });
    fireEvent.click(selected());
    // The selection's bar takes the toolbar's place, so Refresh only comes back with the picked file out
    // of the list.
    expect(screen.queryByRole("button", { name: "Refresh resources" })).not.toBeInTheDocument();
    const withoutSelected = { ...props, resources: [fileResource] };
    rerender(<ResourceBrowser {...withoutSelected} loadingMore />);

    fireEvent.click(screen.getByRole("button", { name: "Refresh resources" }));
    expect(onRefresh).not.toHaveBeenCalled();
    rerender(<ResourceBrowser {...props} />);
    expect(selected()).toBeChecked();

    rerender(<ResourceBrowser {...withoutSelected} />);
    fireEvent.click(screen.getByRole("button", { name: "Refresh resources" }));
    expect(onRefresh).toHaveBeenCalledTimes(1);
    rerender(<ResourceBrowser {...props} />);
    expect(selected()).not.toBeChecked();
  });

  it("hands folder navigation focus to the destination before resources load, only once", () => {
    const props = {
      ...baseProps,
      resourceCollections: [nphFolder],
      onOpenCollection: vi.fn(),
      onClearActiveCollection: vi.fn(),
    };
    const { rerender } = render(<ResourceBrowser {...props} />);
    const opener = screen.getByRole("button", { name: "Open folder NPH review folder" });
    opener.focus();
    fireEvent.click(opener);
    expect(props.onOpenCollection).toHaveBeenCalledWith(nphFolder);

    rerender(<ResourceBrowser {...props} activeResourceCollection={nphFolder} loading />);
    expect(screen.getByRole("button", { name: "Leave folder NPH review folder" })).toHaveFocus();
    const search = screen.getByRole("searchbox", { name: "Search resources" });
    search.focus();
    rerender(<ResourceBrowser {...props} activeResourceCollection={{ ...nphFolder }} />);
    expect(search).toHaveFocus();
  });

  it.each(["Leave folder NPH review folder", "All resources"])(
    "restores folder navigation focus to the departed tile through %s",
    (name) => {
      const props = {
        ...baseProps,
        resourceCollections: [nphFolder],
        onOpenCollection: vi.fn(),
        onClearActiveCollection: vi.fn(),
      };
      const { rerender } = render(<ResourceBrowser {...props} activeResourceCollection={nphFolder} />);
      const back = screen.getByRole("button", { name });
      back.focus();
      fireEvent.click(back);
      expect(props.onClearActiveCollection).toHaveBeenCalledTimes(1);
      rerender(<ResourceBrowser {...props} loading />);
      expect(screen.getByRole("button", { name: "Open folder NPH review folder" })).toHaveFocus();
    }
  );

  it.each(["Go up from folder Child", "Go up to folder NPH review folder"])(
    "restores folder navigation focus to the child when going up to its parent through %s",
    (name) => {
      const child = {
        ...nphFolder,
        collection_id: "child",
        parent_collection_id: nphFolder.collection_id,
        name: "Child",
      };
      const props = {
        ...baseProps,
        resourceCollections: [nphFolder, child],
        onOpenCollection: vi.fn(),
        onClearActiveCollection: vi.fn(),
      };
      const { rerender } = render(<ResourceBrowser {...props} activeResourceCollection={child} />);
      const back = screen.getByRole("button", { name });
      back.focus();
      fireEvent.click(back);
      expect(props.onOpenCollection).toHaveBeenCalledWith(nphFolder);
      rerender(<ResourceBrowser {...props} activeResourceCollection={nphFolder} />);
      expect(screen.getByRole("button", { name: "Open folder Child" })).toHaveFocus();
    }
  );

  it("uses search as the folder navigation fallback when the departed tile is unavailable", () => {
    const props = { ...baseProps, onOpenCollection: vi.fn(), onClearActiveCollection: vi.fn() };
    const { rerender } = render(<ResourceBrowser {...props} activeResourceCollection={nphFolder} />);
    const back = screen.getByRole("button", { name: "All resources" });
    back.focus();
    fireEvent.click(back);
    rerender(<ResourceBrowser {...props} />);
    expect(screen.getByRole("searchbox", { name: "Search resources" })).toHaveFocus();
  });

  it("does not steal folder navigation focus after the user moves elsewhere", () => {
    const props = {
      ...baseProps,
      resourceCollections: [nphFolder],
      onOpenCollection: vi.fn(),
      onClearActiveCollection: vi.fn(),
    };
    const { rerender } = render(<ResourceBrowser {...props} />);
    const opener = screen.getByRole("button", { name: "Open folder NPH review folder" });
    opener.focus();
    fireEvent.click(opener);
    const search = screen.getByRole("searchbox", { name: "Search resources" });
    search.focus();
    rerender(<ResourceBrowser {...props} activeResourceCollection={nphFolder} />);
    expect(search).toHaveFocus();
    rerender(<ResourceBrowser {...props} />);
    expect(search).toHaveFocus();
  });

  it("distinguishes a failed search from a successful empty result and allows refresh", () => {
    const onRefresh = vi.fn();
    const props = {
      ...baseProps,
      resources: [],
      totalCount: 0,
      query: "connectivity",
      onRefresh,
    };
    const emptyWords = "Nothing matches “connectivity”";
    const { rerender } = render(<ResourceBrowser {...props} error="Failed to fetch" loadFailed />);

    expect(screen.queryByText(/^0\b/)).not.toBeInTheDocument();
    expect(screen.queryByText(emptyWords)).not.toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("Your resources didn’t load.");
    fireEvent.click(screen.getByRole("button", { name: "Details" }));
    expect(screen.getByRole("alert")).toHaveTextContent("Failed to fetch");
    expect(screen.getByRole("searchbox", { name: "Search resources" })).toHaveValue("connectivity");
    fireEvent.click(screen.getByRole("button", { name: "Refresh resources" }));
    expect(onRefresh).toHaveBeenCalledTimes(1);

    rerender(<ResourceBrowser {...props} loading error={null} />);
    expect(screen.getByText("Loading resources")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.queryByText(emptyWords)).not.toBeInTheDocument();

    rerender(<ResourceBrowser {...props} />);
    expect(screen.getByText(emptyWords)).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("does not call the screen empty while something else that failed is still on it", () => {
    const props = { ...baseProps, resources: [], totalCount: 0 };
    const { rerender } = render(<ResourceBrowser {...props} error="Failed to fetch" />);
    expect(screen.getByRole("alert")).toHaveTextContent("That didn’t go through.");
    expect(screen.queryByText("No resources yet")).not.toBeInTheDocument();

    rerender(<ResourceBrowser {...props} />);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByText("No resources yet")).toBeInTheDocument();
  });

  it("keeps loaded results visible when a later resource request fails", () => {
    render(<ResourceBrowser {...baseProps} error="Unable to load more resources." />);

    expect(screen.getByRole("alert")).toHaveTextContent("Unable to load more resources.");
    expect(screen.getByText("2 items")).toBeInTheDocument();
    expect(screen.getByLabelText(`Resource ${imageResource.original_name}`)).toBeInTheDocument();
    expect(screen.getByLabelText(`Resource ${fileResource.original_name}`)).toBeInTheDocument();
  });

  it("previews Python source and identifies scientific fallback formats", async () => {
    const quickPeekFetch = vi.fn().mockResolvedValue({
      file_id: pythonResource.file_id,
      original_name: pythonResource.original_name,
      content_type: "text/x-python",
      format: "text",
      total_size_bytes: 64,
      offset: 0,
      returned_bytes: 64,
      next_offset: 64,
      truncated: false,
      encoding: "utf-8",
      eol: "lf",
      line_count: 2,
      approx_total_lines: 2,
      text: "def compute_xrd(sample):\n    return sample.peaks\n",
    });

    render(
      <ResourceBrowser
        {...baseProps}
        resources={[pythonResource, fileResource]}
        quickPeekFetch={quickPeekFetch}
      />
    );

    const pythonCard = screen.getByLabelText("Resource compute_xrd.py");
    const volumeCard = screen.getByLabelText("Resource NPH_shunt_002_70yo.nii.gz");
    expect(pythonCard).toHaveAttribute("data-preview", "true");
    expect(within(pythonCard).getByText(/^Python · 19\.3 KB · /)).toBeInTheDocument();
    expect(within(volumeCard).getByText(/^NIfTI · 9\.3 MB · /)).toBeInTheDocument();
    expect(volumeCard.querySelector('[data-meridian-icon="file"]')).toBeInTheDocument();

    await waitFor(() => {
      expect(
        pythonCard.querySelector('[data-slot="resource-text-preview"]')?.textContent
      ).toContain("compute_xrd");
    });
    // The first lines say what it is, so the type is said once, under the name.
    expect(within(pythonCard).queryByText("Python")).toBeNull();
    expect(pythonCard.querySelector('[data-meridian-icon="code"]')).toBeNull();
    expect(quickPeekFetch).toHaveBeenCalledWith(pythonResource.file_id, expect.any(Number));
  });

  it("renders calm same-surface cards without redundant badges or external links", () => {
    render(<ResourceBrowser {...baseProps} />);

    expect(getResourceName("prairie-cell-image.png")).toBeInTheDocument();
    expect(getResourceName("NPH_shunt_002_70yo.nii.gz")).toBeInTheDocument();
    expect(screen.getByAltText("prairie-cell-image.png")).toHaveAttribute("src", "/thumb/file_image");
    expect(screen.getByText("NIfTI")).toBeInTheDocument();
    expect(tiles()).toHaveLength(2);
    for (const tile of tiles()) {
      expect(tile.querySelector("a")).toBeNull();
      // Under the picture: a name and one line, nothing else.
      expect(tile.querySelector('[data-slot="resource-tile-meta"]')?.children).toHaveLength(2);
    }
  });

  it("uses compact cards for files without thumbnails", () => {
    render(<ResourceBrowser {...baseProps} />);

    expect(screen.getByLabelText("Resource prairie-cell-image.png")).toHaveAttribute(
      "data-preview",
      "true"
    );
    expect(screen.getByLabelText("Resource NPH_shunt_002_70yo.nii.gz")).toHaveAttribute(
      "data-preview",
      "false"
    );
  });

  it("requires has_thumbnail instead of treating advertised URLs or image kind as readiness", () => {
    const notReady: ResourceRecord = {
      ...imageResource,
      file_id: "file_not_ready",
      original_name: "not-ready.png",
      has_thumbnail: false,
      thumbnail_url: "/v2/resources/file_not_ready/thumbnail",
      preview_url: "/v2/uploads/file_not_ready/preview",
      resource_kind: "image",
    };
    render(<ResourceBrowser {...baseProps} resources={[notReady]} totalCount={1} />);

    expect(screen.getByLabelText("Resource not-ready.png")).toHaveAttribute("data-preview", "false");
    expect(screen.queryByAltText("not-ready.png")).not.toBeInTheDocument();
  });

  it("follows a backend static interaction for a generic-name CIFTI thumbnail", () => {
    const loadZCount = vi.fn(async () => 300);
    const sliceUrlFor = vi.fn((fileId: string, z: number) => `/slice/${fileId}/${z}`);
    const cifti: ResourceRecord = {
      ...fileResource,
      file_id: "file_cifti",
      original_name: "connectome-output",
      has_thumbnail: true,
      thumbnail_url: "/v2/resources/file_cifti/thumbnail",
      thumbnail_interaction: "static",
    };
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[cifti]}
        totalCount={1}
        zScrubThumbnail={{ loadZCount, sliceUrlFor }}
      />
    );

    const thumbnail = screen.getByAltText("connectome-output");
    expect(thumbnail).toHaveAttribute("src", "/thumb/file_cifti");
    fireEvent.mouseEnter(thumbnail);
    expect(loadZCount).not.toHaveBeenCalled();
    expect(sliceUrlFor).not.toHaveBeenCalled();
  });

  it("keeps NIfTI thumbnails static even when the source has multiple planes", () => {
    const loadZCount = vi.fn(async () => 64);
    const nifti: ResourceRecord = {
      ...fileResource,
      file_id: "file_nifti_static",
      original_name: "brain.nii.gz",
      content_type: "application/x-nifti",
      has_thumbnail: true,
      thumbnail_url: "/v2/resources/file_nifti_static/thumbnail",
      thumbnail_interaction: "static",
    };
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[nifti]}
        totalCount={1}
        zScrubThumbnail={{
          loadZCount,
          sliceUrlFor: (fileId, z) => `/slice/${fileId}/${z}`,
        }}
      />
    );

    fireEvent.mouseEnter(screen.getByAltText("brain.nii.gz"));
    expect(loadZCount).not.toHaveBeenCalled();
  });

  it("turns the small pictures of scans when the reader chooses another side", () => {
    const side = (name: string): string | null => screen.getByAltText(name).getAttribute("src");
    const scan: ResourceRecord = {
      ...fileResource,
      file_id: "file_scan",
      original_name: "brain.nii.gz",
      has_thumbnail: true,
      thumbnail_url: "/v2/resources/file_scan/thumbnail?v=1&side=neurological",
      thumbnail_interaction: "static",
    };
    const photo = { ...imageResource, thumbnail_url: "/v2/resources/file_image/thumbnail?v=1" };
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[scan, photo]}
        totalCount={2}
        thumbnailUrlFor={(resource) => resource.thumbnail_url ?? ""}
      />
    );
    expect(side(scan.original_name)).toBe("/v2/resources/file_scan/thumbnail?v=1&side=neurological");

    act(() => setPreferences({ convention: "radiological" }));
    expect(side(scan.original_name)).toBe("/v2/resources/file_scan/thumbnail?v=1&side=radiological");
    expect(side(photo.original_name)).toBe("/v2/resources/file_image/thumbnail?v=1");

    act(() => setPreferences({ convention: "neurological" }));
  });

  it("retains z-scrub loading for supported scientific image thumbnails", async () => {
    const loadZCount = vi.fn(async () => 12);
    const scientificResource: ResourceRecord = {
      ...imageResource,
      original_name: "stack.ome.tiff",
      thumbnail_interaction: "z_scrub",
    };
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[scientificResource]}
        totalCount={1}
        zScrubThumbnail={{
          loadZCount,
          sliceUrlFor: (fileId, z) => `/slice/${fileId}/${z}`,
        }}
      />
    );

    fireEvent.mouseEnter(screen.getByAltText("stack.ome.tiff"));
    await waitFor(() => expect(loadZCount).toHaveBeenCalledWith("file_image"));
  });

  it("moves through the frames that belong to the address of a thumbnail", async () => {
    const count = vi.fn(async () => 12);
    const loadZCount = vi.fn(async () => 30);
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[
          { ...imageResource, original_name: "cells.czi", thumbnail_interaction: "frames" },
        ]}
        totalCount={1}
        thumbnailFrames={{ urlFor: (url, frame) => `${url}?frame=${frame}`, count }}
        zScrubThumbnail={{ loadZCount, sliceUrlFor: (fileId, z) => `/slice/${fileId}/${z}` }}
      />
    );

    const picture = screen.getByAltText("cells.czi");
    const address = picture.getAttribute("src");
    expect(picture).toHaveAttribute("loading", "lazy");
    fireEvent.mouseEnter(picture);
    await waitFor(() => expect(picture).toHaveAttribute("data-zscrub", "true"));
    fireEvent.wheel(picture, { deltaY: 100, deltaMode: 0 });

    expect(picture).toHaveAttribute("src", `${address}?frame=2`);
    expect(picture).toHaveAttribute("loading", "eager");
    expect(count).toHaveBeenCalledWith(address);
    // The previous viewer has nothing to do with it.
    expect(loadZCount).not.toHaveBeenCalled();
  });

  it("never z-scrubs a future document thumbnail marked static by the backend", () => {
    const loadZCount = vi.fn(async () => 30);
    const documentResource: ResourceRecord = {
      ...fileResource,
      file_id: "file_future_document",
      original_name: "paper.future",
      resource_kind: "document",
      has_thumbnail: true,
      thumbnail_url: "/v2/resources/file_future_document/thumbnail",
      thumbnail_interaction: "static",
    };
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[documentResource]}
        totalCount={1}
        zScrubThumbnail={{ loadZCount, sliceUrlFor: (fileId, z) => `/slice/${fileId}/${z}` }}
      />
    );

    fireEvent.mouseEnter(screen.getByAltText("paper.future"));
    expect(loadZCount).not.toHaveBeenCalled();
  });

  it("retries immediately when thumbnail content identity or resolved URL changes", () => {
    vi.useFakeTimers();
    const first: ResourceRecord = {
      ...imageResource,
      sha256: "sha-v1",
      thumbnail_url: "/thumb/v1",
      thumbnail_interaction: "static",
    };
    const thumbnailUrlFor = (resource: ResourceRecord) => resource.thumbnail_url ?? "";
    const view = render(
      <ResourceBrowser
        {...baseProps}
        resources={[first]}
        totalCount={1}
        thumbnailUrlFor={thumbnailUrlFor}
      />
    );

    fireEvent.error(screen.getByAltText(first.original_name));
    expect(screen.queryByAltText(first.original_name)).not.toBeInTheDocument();

    const changedSha = { ...first, sha256: "sha-v2" };
    view.rerender(
      <ResourceBrowser
        {...baseProps}
        resources={[changedSha]}
        totalCount={1}
        thumbnailUrlFor={thumbnailUrlFor}
      />
    );
    expect(screen.getByAltText(first.original_name)).toHaveAttribute("src", "/thumb/v1");

    fireEvent.error(screen.getByAltText(first.original_name));
    const changedUrl = { ...changedSha, thumbnail_url: "/thumb/v2" };
    view.rerender(
      <ResourceBrowser
        {...baseProps}
        resources={[changedUrl]}
        totalCount={1}
        thumbnailUrlFor={thumbnailUrlFor}
      />
    );
    expect(screen.getByAltText(first.original_name)).toHaveAttribute("src", "/thumb/v2");
  });

  describe("a thumbnail that could not be loaded", () => {
    type Asked = { src: string; onload: (() => void) | null; onerror: (() => void) | null };
    const setUp = () => {
      vi.useFakeTimers();
      const asked: Asked[] = [];
      vi.stubGlobal(
        "Image",
        class {
          src = "";
          onload = null;
          onerror = null;
          constructor() {
            asked.push(this);
          }
        }
      );
      const resource: ResourceRecord = { ...imageResource, thumbnail_interaction: "static" };
      const view = render(<ResourceBrowser {...baseProps} resources={[resource]} totalCount={1} />);
      const picture = () => screen.queryByAltText(resource.original_name);
      const address = picture()!.getAttribute("src");
      fireEvent.error(picture()!);
      expect(picture()).not.toBeInTheDocument();
      const wait = () => act(() => void vi.advanceTimersByTime(1_000));
      return { asked, picture, address, wait, view };
    };

    it("is asked for again out of sight, and shown once it has come", () => {
      const { asked, picture, address, wait } = setUp();
      wait();
      expect(asked.map(({ src }) => src)).toEqual([address]);
      // Nothing may flicker meanwhile.
      expect(picture()).not.toBeInTheDocument();
      act(() => asked[0].onload!());
      expect(picture()).toHaveAttribute("src", address);
    });

    it("is given up after two retries", () => {
      const { asked, picture, wait } = setUp();
      for (const retries of [1, 2, 2]) {
        wait();
        expect(asked).toHaveLength(retries);
        act(() => asked[retries - 1].onerror?.());
      }
      expect(picture()).not.toBeInTheDocument();
    });

    it("is not asked for any more when the list has gone", () => {
      const { asked, wait, view } = setUp();
      wait();
      view.unmount();
      expect(asked[0].onerror).toBeNull();
      const other = setUp();
      other.view.unmount();
      other.wait();
      expect(other.asked).toEqual([]);
    });
  });

  it("opens resources from a plain card click while preserving explicit selection controls", () => {
    const onOpenResource = vi.fn();
    const onDeleteSelectedResources = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        onOpenResource={onOpenResource}
        onDeleteSelectedResources={onDeleteSelectedResources}
      />
    );

    fireEvent.click(screen.getByLabelText("Resource prairie-cell-image.png"));

    expect(onOpenResource).toHaveBeenCalledWith(imageResource);
    expect(screen.queryByText("1 selected")).not.toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" })).not.toBeChecked();

    fireEvent.click(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" }));

    expect(screen.getByText("1 selected")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" })).toBeChecked();

    fireEvent.click(screen.getByLabelText("Resource NPH_shunt_002_70yo.nii.gz"), {
      metaKey: true,
    });

    expect(screen.getByText("2 selected")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "Select NPH_shunt_002_70yo.nii.gz" })).toBeChecked();
    expect(onOpenResource).toHaveBeenCalledTimes(1);
  });

  it("selects a contiguous resource range with Shift-click from the card surface", () => {
    const onOpenResource = vi.fn();
    const onDeleteSelectedResources = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[imageResource, fileResource, publicResource]}
        totalCount={3}
        onOpenResource={onOpenResource}
        onDeleteSelectedResources={onDeleteSelectedResources}
      />
    );

    fireEvent.click(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" }));
    fireEvent.click(screen.getByLabelText("Resource public-supplement.nii.gz"), {
      shiftKey: true,
    });

    expect(screen.getByText("3 selected")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: "Select NPH_shunt_002_70yo.nii.gz" })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: "Select public-supplement.nii.gz" })).toBeChecked();
    expect(onOpenResource).not.toHaveBeenCalled();
  });

  it("keeps card actions in the context menu without a visible resource three-dot button", async () => {
    const onDeleteSelectedResources = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        onDeleteSelectedResources={onDeleteSelectedResources}
      />
    );

    const file = screen.getByLabelText("Resource prairie-cell-image.png");
    expect(namesOf("button", file)).toEqual([]);

    fireEvent.contextMenu(file);
    expect(namesOf("menuitem", await screen.findByRole("menu"))).toEqual([
      "View",
      "Download",
      "Use in chat",
      "Move to trash",
    ]);
    expect(screen.queryByText("1 selected")).not.toBeInTheDocument();
  });

  it.each(["cards", "table"])("opens %s resource actions with Shift+F10 without selecting or opening the resource", async (view) => {
    localStorage.setItem("bisque.resources.view_mode", view);
    const onOpenResource = vi.fn();
    render(<ResourceBrowser {...baseProps} onOpenResource={onOpenResource} onDeleteSelectedResources={vi.fn()} />);
    const resource = screen.getByLabelText("Resource prairie-cell-image.png");
    expect(resource.tagName).toBe(view === "table" ? "TR" : "ARTICLE");
    resource.focus();
    fireEvent.keyDown(resource, { key: "F10", shiftKey: true });
    const viewAction = await screen.findByRole("menuitem", { name: "View" });
    await waitFor(() => expect(viewAction).toHaveFocus());
    expect(onOpenResource).not.toHaveBeenCalled();
    expect(screen.queryByText("1 selected")).not.toBeInTheDocument();
    fireEvent.keyDown(viewAction, { key: "Escape" });
    await waitFor(() => expect(resource).toHaveFocus());
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
  });

  it("supports select-all, clear, and move-to-trash keyboard shortcuts from the grid", async () => {
    const onDeleteSelectedResources = vi.fn().mockResolvedValue(true);
    render(
      <ResourceBrowser
        {...baseProps}
        onDeleteSelectedResources={onDeleteSelectedResources}
      />
    );

    const resourceCard = screen.getByLabelText("Resource prairie-cell-image.png");

    fireEvent.keyDown(resourceCard, { key: "a", metaKey: true });

    expect(screen.getByText("2 selected")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: "Select NPH_shunt_002_70yo.nii.gz" })).toBeChecked();

    fireEvent.keyDown(resourceCard, { key: "Escape" });

    expect(screen.queryByText("2 selected")).not.toBeInTheDocument();

    fireEvent.keyDown(resourceCard, { key: "a", ctrlKey: true });
    expect(screen.getByText("2 selected")).toBeInTheDocument();

    fireEvent.keyDown(resourceCard, { key: "Delete" });

    await waitFor(() => {
      expect(onDeleteSelectedResources).toHaveBeenCalledWith([imageResource, fileResource]);
    });
    await waitFor(() => {
      expect(screen.queryByText("2 selected")).not.toBeInTheDocument();
    });
  });

  it.each(["Cards", "Table"] as const)(
    "returns focus to a deselected resource after Clear in %s",
    (view) => {
      const onOpenResource = vi.fn();
      render(
        <ResourceBrowser
          {...baseProps}
          onOpenResource={onOpenResource}
          onDeleteSelectedResources={vi.fn()}
        />
      );
      showResourcesAs(view);
      const selected = screen.getByRole("checkbox", { name: "Select NPH_shunt_002_70yo.nii.gz" });
      fireEvent.click(selected);
      const clear = screen.getByRole("button", { name: "Clear" });
      clear.focus();
      fireEvent.click(clear);

      expect(screen.queryByText("1 selected")).not.toBeInTheDocument();
      expect(selected).not.toBeChecked();
      expect(selected).toHaveFocus();
      expect(onOpenResource).not.toHaveBeenCalled();
    }
  );

  it.each([
    ["a click", 1, true],
    ["the keyboard", 0, false],
  ] as const)("scrolls to the resource Clear gives focus to, or not, after %s", (_how, detail, stays) => {
    render(<ResourceBrowser {...baseProps} onDeleteSelectedResources={vi.fn()} />);
    const selected = screen.getByRole("checkbox", { name: "Select NPH_shunt_002_70yo.nii.gz" });
    fireEvent.click(selected);
    const focus = vi.spyOn(selected, "focus");
    fireEvent.click(screen.getByRole("button", { name: "Clear" }), { detail });
    expect(focus).toHaveBeenCalledWith({ preventScroll: stays });
    expect(selected).toHaveFocus();
  });

  it("returns Clear focus to Search when selected rows are not rendered", () => {
    const props = { ...baseProps, onDeleteSelectedResources: vi.fn() };
    const { rerender } = render(<ResourceBrowser {...props} />);
    fireEvent.click(screen.getByRole("checkbox", { name: "Select NPH_shunt_002_70yo.nii.gz" }));
    rerender(<ResourceBrowser {...props} loading />);
    expect(screen.queryByRole("checkbox")).not.toBeInTheDocument();
    const clear = screen.getByRole("button", { name: "Clear" });
    clear.focus();
    fireEvent.click(clear);
    expect(screen.queryByText("1 selected")).not.toBeInTheDocument();
    expect(screen.getByRole("searchbox", { name: "Search resources" })).toHaveFocus();
  });

  it("keeps focus on the resource when Escape clears selection", () => {
    render(<ResourceBrowser {...baseProps} onDeleteSelectedResources={vi.fn()} />);
    const resource = screen.getByLabelText("Resource NPH_shunt_002_70yo.nii.gz");
    fireEvent.click(screen.getByRole("checkbox", { name: "Select NPH_shunt_002_70yo.nii.gz" }));
    resource.focus();
    fireEvent.keyDown(resource, { key: "Escape" });
    expect(screen.queryByText("1 selected")).not.toBeInTheDocument();
    expect(resource).toHaveFocus();
  });

  it("returns toolbar Clear focus to search when selected rows are virtualized away", () => {
    const resources = Array.from({ length: 250 }, (_, index): ResourceRecord => ({
      ...fileResource,
      file_id: `file_${index}`,
      original_name: `volume_${index}.nii.gz`,
      sha256: `sha-${index}`,
    }));
    localStorage.setItem("bisque.resources.view_mode", "table");
    render(<ResourceBrowser {...baseProps} resources={resources} totalCount={250} onDeleteSelectedResources={vi.fn()} />);
    fireEvent.click(screen.getByRole("checkbox", { name: "Select volume_0.nii.gz" }));
    const screenElement = document.querySelector(".resource-browser");
    if (!(screenElement instanceof HTMLElement)) throw new Error("The Resources screen was not rendered.");
    Object.defineProperty(screenElement, "clientHeight", { value: 420, configurable: true });
    Object.defineProperty(screenElement, "scrollTop", { value: 250 * 44, configurable: true });
    fireEvent.scroll(screenElement);
    expect(screen.queryByLabelText("Resource volume_0.nii.gz")).not.toBeInTheDocument();
    const clear = screen.getByRole("button", { name: "Clear" });
    clear.focus();
    fireEvent.click(clear);

    expect(screen.getByRole("searchbox", { name: "Search resources" })).toHaveFocus();
    expect(screen.queryByRole("button", { name: "Clear" })).not.toBeInTheDocument();
  });

  it("keeps focus in place when Escape or search clears resource selection", () => {
    const props = { ...baseProps, onDeleteSelectedResources: vi.fn() };
    const { rerender } = render(<ResourceBrowser {...props} />);
    const checkbox = screen.getByRole("checkbox", { name: `Select ${fileResource.original_name}` });
    const resource = screen.getByLabelText(`Resource ${imageResource.original_name}`);
    fireEvent.click(checkbox);
    resource.focus();
    fireEvent.keyDown(resource, { key: "Escape" });
    expect(resource).toHaveFocus();
    expect(checkbox).not.toBeChecked();

    fireEvent.click(checkbox);
    // Search is only on screen while no file in the list is picked.
    expect(screen.queryByRole("searchbox")).not.toBeInTheDocument();
    rerender(<ResourceBrowser {...props} resources={[imageResource]} />);
    const search = screen.getByRole("searchbox", { name: "Search resources" });
    search.focus();
    fireEvent.change(search, { target: { value: "subject" } });
    expect(search).toHaveFocus();
    rerender(<ResourceBrowser {...props} />);
    expect(search).toHaveFocus();
    expect(
      screen.getByRole("checkbox", { name: `Select ${fileResource.original_name}` })
    ).not.toBeChecked();
  });

  it("keeps resource keyboard shortcuts out of the search field", () => {
    const onDeleteSelectedResources = vi.fn().mockResolvedValue(undefined);
    const onQueryChange = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        onDeleteSelectedResources={onDeleteSelectedResources}
        onQueryChange={onQueryChange}
      />
    );

    const searchInput = screen.getByPlaceholderText("Search resources");

    fireEvent.keyDown(searchInput, { key: "a", metaKey: true });
    fireEvent.keyDown(searchInput, { key: "Delete" });

    expect(screen.queryByText("2 selected")).not.toBeInTheDocument();
    expect(onDeleteSelectedResources).not.toHaveBeenCalled();
  });

  it.each(["Escape", "Done", "Close"])(
    "returns focus to Filters after dismissing with %s",
    async (dismissal) => {
      render(<ResourceBrowser {...baseProps} />);
      const trigger = screen.getByRole("button", { name: "Filters" });
      trigger.focus();
      fireEvent.click(trigger);

      const dialog = screen.getByRole("dialog", { name: "Filters" });
      await waitFor(() => expect(dialog).toContainElement(document.activeElement as HTMLElement));
      if (dismissal === "Escape") {
        fireEvent.keyDown(document.activeElement as HTMLElement, { key: "Escape" });
      } else {
        fireEvent.click(within(dialog).getByRole("button", { name: dismissal }));
      }

      await waitFor(() => {
        expect(screen.queryByRole("dialog", { name: "Filters" })).not.toBeInTheDocument();
        expect(trigger).toHaveFocus();
      });
    }
  );

  it("keeps the default Resources controls and filter sheet focused", () => {
    render(
      <ResourceBrowser
        {...baseProps}
        onSharingFilterChange={vi.fn()}
        onStatusFilterChange={vi.fn()}
        onCreateCollectionFromSelection={vi.fn().mockResolvedValue(undefined)}
      />
    );

    expect(namesOf("button")).toEqual(["New", "Filters", "Refresh resources"]);
    expect(screen.getByTestId("resource-upload-files-input")).toHaveAttribute("hidden");
    expect(screen.getByTestId("resource-upload-folder-input")).toHaveAttribute("hidden");
    expect(screen.getByRole("searchbox", { name: "Search resources" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Filters" })).toHaveTextContent(/^Filters$/);

    fireEvent.pointerDown(screen.getByRole("button", { name: "New" }), {
      button: 0,
      ctrlKey: false,
      pointerType: "mouse",
    });
    expect(namesOf("menuitem")).toEqual(["New folder", "Upload files", "Upload folder"]);
    fireEvent.keyDown(screen.getByRole("menu", { name: "New" }), { key: "Escape" });
    expect(screen.queryByRole("menu", { name: "New" })).not.toBeInTheDocument();

    expect(screen.queryByRole("radio", { name: "Table" })).not.toBeInTheDocument();

    openResourceFilters();

    const sheet = screen.getByRole("dialog", { name: "Filters" });
    // The sheet says what it is; the captions say the rest.
    expect(sheet).not.toHaveAttribute("aria-describedby");
    expectEveryFilter(sheet);
  });

  it("switches between preview cards and a dense table with row context-menu actions", async () => {
    const onOpenResource = vi.fn();
    const onUseInChat = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[sharedByMeResource, fileResource]}
        onOpenResource={onOpenResource}
        onUseInChat={onUseInChat}
      />
    );

    expect(tiles()).toHaveLength(2);

    showResourcesAs("Table");

    const table = screen.getByRole("table", { name: "Resources table" });
    expect(table).toBeInTheDocument();
    expect(tiles()).toHaveLength(0);
    expect(getResourceName("prairie-cell-image.png", table)).toBeInTheDocument();
    expect(getResourceName("NPH_shunt_002_70yo.nii.gz", table)).toBeInTheDocument();
    expect(within(table).getByText("Shared with 2")).toBeInTheDocument();
    expect(within(table).getAllByRole("columnheader").map((head) => head.textContent)).toEqual([
      "Name",
      "Type",
      "Source",
      "Sharing",
      "Size",
      "Added",
    ]);
    expect(namesOf("button", table)).toEqual([]);

    const prairieRow = getResourceRow("prairie-cell-image.png", table);

    fireEvent.contextMenu(prairieRow);
    fireEvent.click(screen.getByRole("menuitem", { name: "View" }));

    fireEvent.contextMenu(prairieRow);
    fireEvent.click(await screen.findByRole("menuitem", { name: "Use in chat" }));

    expect(onOpenResource).toHaveBeenCalledWith(sharedByMeResource);
    expect(onUseInChat).toHaveBeenCalledWith(sharedByMeResource);

    showResourcesAs("Cards");
    expect(screen.queryByRole("table", { name: "Resources table" })).not.toBeInTheDocument();
    expect(tiles()).toHaveLength(2);
  });

  it("opens resources from plain dense table row clicks while preserving explicit selection controls", () => {
    const onOpenResource = vi.fn();
    const onDeleteSelectedResources = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        onOpenResource={onOpenResource}
        onDeleteSelectedResources={onDeleteSelectedResources}
      />
    );

    showResourcesAs("Table");

    const table = screen.getByRole("table", { name: "Resources table" });
    const prairieRow = getResourceRow("prairie-cell-image.png", table);
    const nphRow = getResourceRow("NPH_shunt_002_70yo.nii.gz", table);

    fireEvent.click(prairieRow);

    expect(onOpenResource).toHaveBeenCalledWith(imageResource);
    expect(screen.queryByText("1 selected")).not.toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" })).not.toBeChecked();

    fireEvent.click(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" }));

    expect(screen.getByText("1 selected")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" })).toBeChecked();

    fireEvent.click(nphRow, { ctrlKey: true });

    expect(screen.getByText("2 selected")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "Select NPH_shunt_002_70yo.nii.gz" })).toBeChecked();
    expect(onOpenResource).toHaveBeenCalledTimes(1);
  });

  it("selects a contiguous resource range with Shift-click from dense table rows", () => {
    const onOpenResource = vi.fn();
    const onDeleteSelectedResources = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[imageResource, fileResource, publicResource]}
        totalCount={3}
        onOpenResource={onOpenResource}
        onDeleteSelectedResources={onDeleteSelectedResources}
      />
    );

    showResourcesAs("Table");

    const table = screen.getByRole("table", { name: "Resources table" });
    const lastRow = getResourceRow("public-supplement.nii.gz", table);

    fireEvent.click(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" }));
    fireEvent.click(lastRow, { shiftKey: true });

    expect(screen.getByText("3 selected")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: "Select NPH_shunt_002_70yo.nii.gz" })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: "Select public-supplement.nii.gz" })).toBeChecked();
    expect(onOpenResource).not.toHaveBeenCalled();
  });

  it("remembers the preferred resource view mode locally", () => {
    const storedValues: Record<string, string> = {
      "bisque.resources.view_mode": "table",
    };
    const storage: Storage = {
      get length() {
        return Object.keys(storedValues).length;
      },
      clear: vi.fn(() => {
        for (const key of Object.keys(storedValues)) {
          delete storedValues[key];
        }
      }),
      getItem: vi.fn((key: string) => storedValues[key] ?? null),
      key: vi.fn((index: number) => Object.keys(storedValues)[index] ?? null),
      removeItem: vi.fn((key: string) => {
        delete storedValues[key];
      }),
      setItem: vi.fn((key: string, value: string) => {
        storedValues[key] = value;
      }),
    };
    vi.stubGlobal("localStorage", storage);

    render(<ResourceBrowser {...baseProps} />);

    expect(screen.getByRole("table", { name: "Resources table" })).toBeInTheDocument();
    expect(tiles()).toHaveLength(0);

    showResourcesAs("Cards");

    expect(tiles()).toHaveLength(2);
    expect(storedValues["bisque.resources.view_mode"]).toBe("cards");
  });

  it("keeps compact Resources in card view even when desktop table mode was stored", () => {
    const restoreWidth = setWindowWidth(430);
    const storedValues: Record<string, string> = {
      "bisque.resources.view_mode": "table",
    };
    const storage: Storage = {
      get length() {
        return Object.keys(storedValues).length;
      },
      clear: vi.fn(() => {
        for (const key of Object.keys(storedValues)) {
          delete storedValues[key];
        }
      }),
      getItem: vi.fn((key: string) => storedValues[key] ?? null),
      key: vi.fn((index: number) => Object.keys(storedValues)[index] ?? null),
      removeItem: vi.fn((key: string) => {
        delete storedValues[key];
      }),
      setItem: vi.fn((key: string, value: string) => {
        storedValues[key] = value;
      }),
    };
    vi.stubGlobal("localStorage", storage);

    try {
      render(<ResourceBrowser {...baseProps} />);

      expect(screen.queryByRole("table", { name: "Resources table" })).not.toBeInTheDocument();
      expect(tiles()).toHaveLength(2);
      expect(storedValues["bisque.resources.view_mode"]).toBe("table");

      openResourceFilters();
      // A phone has one view, so there is nothing to choose.
      expect(screen.getByRole("dialog", { name: "Filters" })).toBeInTheDocument();
      expect(screen.queryByRole("radio", { name: "Table" })).not.toBeInTheDocument();
      expect(screen.queryByRole("radiogroup", { name: "View" })).not.toBeInTheDocument();
    } finally {
      restoreWidth();
    }
  });

  it("virtualizes dense table rows for large resource catalogs", () => {
    const largeResources = Array.from({ length: 250 }, (_value, index): ResourceRecord => ({
      ...fileResource,
      file_id: `file_volume_${index}`,
      original_name: `NPH_shunt_${String(index).padStart(3, "0")}.nii.gz`,
      sha256: `sha-volume-${index}`,
      created_at: `2026-06-02T22:${String(index % 60).padStart(2, "0")}:00Z`,
    }));
    localStorage.setItem("bisque.resources.view_mode", "table");
    render(
      <ResourceBrowser
        {...baseProps}
        resources={largeResources}
        totalCount={largeResources.length}
      />
    );

    const table = screen.getByRole("table", { name: "Resources table" });
    // The page scrolls, not the table, so a list has one scroll bar.
    const screenElement = document.querySelector(".resource-browser");
    if (!(screenElement instanceof HTMLElement)) {
      throw new Error("The Resources screen was not rendered.");
    }
    expect(queryResourceName("NPH_shunt_000.nii.gz", table)).toBeInTheDocument();
    expect(queryResourceName("NPH_shunt_249.nii.gz", table)).not.toBeInTheDocument();
    expect(within(table).getAllByRole("row").length).toBeLessThan(80);
    // Drawn or not, every row is counted, and a row says which one it is.
    expect(table).toHaveAttribute("aria-rowcount", "251");
    expect(getResourceRow("NPH_shunt_000.nii.gz", table)).toHaveAttribute("aria-rowindex", "2");

    Object.defineProperty(screenElement, "clientHeight", {
      value: 420,
      configurable: true,
    });
    Object.defineProperty(screenElement, "scrollTop", {
      value: 250 * 44,
      configurable: true,
    });
    fireEvent.scroll(screenElement);

    expect(queryResourceName("NPH_shunt_249.nii.gz", table)).toBeInTheDocument();
    expect(queryResourceName("NPH_shunt_000.nii.gz", table)).not.toBeInTheDocument();
    expect(getResourceRow("NPH_shunt_249.nii.gz", table)).toHaveAttribute("aria-rowindex", "251");
  });

  it("keeps search input responsive through the parent callback", () => {
    const onQueryChange = vi.fn();
    render(<ResourceBrowser {...baseProps} onQueryChange={onQueryChange} />);

    fireEvent.change(screen.getByPlaceholderText("Search resources"), {
      target: { value: "nph" },
    });

    expect(onQueryChange).toHaveBeenCalledWith("nph");
  });

  it("keeps metadata-specific filters out of the default filter sheet", () => {
    render(<ResourceBrowser {...baseProps} />);

    openResourceFilters();

    expectEveryFilter(screen.getByRole("dialog", { name: "Filters" }));
  });

  it("surfaces an active tag filter as a clearable chip", () => {
    const onTagFilterChange = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        tagFilter="Under 70"
        onTagFilterChange={onTagFilterChange}
      />
    );

    expect(screen.getByRole("button", { name: "Filters, 1 on" })).toHaveTextContent("Filters1");
    const chip = screen.getByRole("button", { name: "Clear tag filter Under 70" });
    expect(chip).toHaveTextContent("Tag: Under 70");

    fireEvent.click(chip);

    expect(onTagFilterChange).toHaveBeenCalledWith("");
  });

  it.each([
    { prop: "kindFilter", callback: "onKindFilterChange", initial: "All", next: "Images", value: "image", reset: "all" },
    { prop: "sourceFilter", callback: "onSourceFilterChange", initial: "All sources", next: "Uploads", value: "upload", reset: "all" },
    { prop: "sharingFilter", callback: "onSharingFilterChange", initial: "All sharing", next: "Public", value: "public", reset: "all" },
    { prop: "statusFilter", callback: "onStatusFilterChange", initial: "Active", next: "Deleted", value: "deleted", reset: "active" },
  ] as const)("exposes the controlled $prop selection through changes and Reset", ({ prop, callback, initial, next, value, reset }) => {
    const onChange = vi.fn();
    const props = { ...baseProps, [callback]: onChange };
    const { rerender } = render(<ResourceBrowser {...props} />);
    openResourceFilters();

    expect(screen.getByRole("radio", { name: initial, checked: true })).toBeInTheDocument();
    const nextButton = screen.getByRole("radio", { name: next, checked: false });
    fireEvent.click(nextButton);
    expect(onChange).toHaveBeenCalledWith(value);
    // The parent owns the filter; the accessible state follows its accepted value.
    expect(nextButton).toHaveAttribute("aria-checked", "false");

    rerender(<ResourceBrowser {...props} {...{ [prop]: value }} />);
    expect(screen.getByRole("radio", { name: next, checked: true })).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: initial, checked: false })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Reset" }));
    expect(onChange).toHaveBeenLastCalledWith(reset);
    rerender(<ResourceBrowser {...props} />);
    expect(screen.getByRole("radio", { name: initial, checked: true })).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: next, checked: false })).toBeInTheDocument();
  });

  it("resets the simple filters from the filter sheet", () => {
    const onKindFilterChange = vi.fn();
    const onSourceFilterChange = vi.fn();
    const onSharingFilterChange = vi.fn();
    const onStatusFilterChange = vi.fn();
    const onTagFilterChange = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        kindFilter="all"
        sourceFilter="all"
        sharingFilter="all"
        statusFilter="active"
        tagFilter="Under 70"
        onKindFilterChange={onKindFilterChange}
        onSourceFilterChange={onSourceFilterChange}
        onSharingFilterChange={onSharingFilterChange}
        onStatusFilterChange={onStatusFilterChange}
        onTagFilterChange={onTagFilterChange}
      />
    );

    openResourceFilters();
    expectEveryFilter(screen.getByRole("dialog", { name: "Filters" }));
    fireEvent.click(screen.getByRole("button", { name: "Reset" }));

    expect(onKindFilterChange).toHaveBeenCalledWith("all");
    expect(onSourceFilterChange).toHaveBeenCalledWith("all");
    expect(onSharingFilterChange).toHaveBeenCalledWith("all");
    expect(onStatusFilterChange).toHaveBeenCalledWith("active");
    expect(onTagFilterChange).toHaveBeenCalledWith("");
  });

  it("passes selected files through the Resources upload control", () => {
    const onUploadFiles = vi.fn();
    render(<ResourceBrowser {...baseProps} onUploadFiles={onUploadFiles} />);

    const file = new File(["hello"], "cells.ome.tiff", { type: "image/tiff" });
    fireEvent.change(screen.getByTestId("resource-upload-files-input"), {
      target: { files: [file] },
    });

    expect(onUploadFiles).toHaveBeenCalledTimes(1);
    expect(onUploadFiles.mock.calls[0][0]).toEqual([file]);
  });

  it("passes folder-selected files through the Resources folder upload control", () => {
    const onUploadFiles = vi.fn();
    render(<ResourceBrowser {...baseProps} onUploadFiles={onUploadFiles} />);

    const file = new File(["tile"], "cells.ome.tiff", { type: "image/tiff" });
    Object.defineProperty(file, "webkitRelativePath", {
      value: "experiment-a/day-1/cells.ome.tiff",
      configurable: true,
    });
    const folderInput = screen.getByTestId("resource-upload-folder-input");
    expect(folderInput).toHaveAttribute("webkitdirectory");

    fireEvent.change(folderInput, {
      target: { files: [file] },
    });

    expect(onUploadFiles).toHaveBeenCalledTimes(1);
    expect(onUploadFiles.mock.calls[0][0]).toEqual([file]);
  });

  it("uploads dropped desktop files into the active folder", async () => {
    const onUploadFiles = vi.fn();
    const file = new File(["nifti"], "dropped-brain.nii.gz", {
      type: "application/gzip",
    });
    const dataTransfer = createFileDropDataTransfer([file]);
    const { container } = render(
      <ResourceBrowser
        {...baseProps}
        activeResourceCollection={nphFolder}
        onUploadFiles={onUploadFiles}
        onClearActiveCollection={vi.fn()}
      />
    );
    const content = container.querySelector('[data-slot="resource-content"]');
    expect(content).toBeInstanceOf(HTMLElement);

    fireEvent.dragOver(content as HTMLElement, { dataTransfer });
    expect(dataTransfer.dropEffect).toBe("copy");
    fireEvent.drop(content as HTMLElement, { dataTransfer });

    // Drop traversal is async (directory-entry walks); the callback fires
    // after the snapshot resolves.
    await waitFor(() => expect(onUploadFiles).toHaveBeenCalledTimes(1));
    expect(onUploadFiles.mock.calls[0][0]).toEqual([file]);
    expect(onUploadFiles.mock.calls[0][1]).toMatchObject({
      uploadTargetCollection: nphFolder,
    });
  });

  it("uploads dropped desktop files directly into a folder tile", async () => {
    const onUploadFiles = vi.fn();
    const file = new File(["table"], "dropped-table.csv", {
      type: "text/csv",
    });
    const dataTransfer = createFileDropDataTransfer([file]);
    render(
      <ResourceBrowser
        {...baseProps}
        resourceCollections={[nphFolder]}
        onUploadFiles={onUploadFiles}
        onOpenCollection={vi.fn()}
      />
    );

    const folderButton = screen.getByRole("button", { name: "Open folder NPH review folder" });
    fireEvent.dragOver(folderButton, { dataTransfer });
    expect(dataTransfer.dropEffect).toBe("copy");
    fireEvent.drop(folderButton, { dataTransfer });

    await waitFor(() => expect(onUploadFiles).toHaveBeenCalledTimes(1));
    expect(onUploadFiles.mock.calls[0][0]).toEqual([file]);
    expect(onUploadFiles.mock.calls[0][1]).toMatchObject({
      uploadTargetCollection: nphFolder,
    });
  });

  it("traverses a dropped directory and uploads its files with relative paths", async () => {
    const onUploadFiles = vi.fn();
    const fileEntry = (fullPath: string) => {
      const entryName = fullPath.split("/").filter(Boolean).pop() ?? "";
      return {
        isFile: true,
        isDirectory: false,
        name: entryName,
        fullPath,
        file: (onSuccess: (file: File) => void) =>
          onSuccess(new File(["x"], entryName, { type: "application/octet-stream" })),
      };
    };
    const directoryEntry = {
      isFile: false,
      isDirectory: true,
      name: "experiment_A",
      fullPath: "/experiment_A",
      createReader: () => {
        let drained = false;
        return {
          readEntries: (
            onSuccess: (entries: unknown[]) => void
          ) => {
            if (drained) {
              onSuccess([]);
              return;
            }
            drained = true;
            onSuccess([
              fileEntry("/experiment_A/a.tif"),
              fileEntry("/experiment_A/.DS_Store"),
            ]);
          },
        };
      },
    };
    const dataTransfer = {
      dropEffect: "none",
      effectAllowed: "all",
      files: [] as File[],
      items: [
        {
          kind: "file",
          type: "",
          webkitGetAsEntry: () => directoryEntry,
        },
      ],
      types: ["Files"],
      setData: vi.fn(),
      getData: vi.fn(() => ""),
    };
    const { container } = render(
      <ResourceBrowser {...baseProps} onUploadFiles={onUploadFiles} />
    );
    const content = container.querySelector('[data-slot="resource-content"]');
    fireEvent.drop(content as HTMLElement, { dataTransfer });

    await waitFor(() => expect(onUploadFiles).toHaveBeenCalledTimes(1));
    const uploadedFiles = onUploadFiles.mock.calls[0][0] as File[];
    expect(uploadedFiles.map((file) => file.name)).toEqual(["a.tif"]);
    expect(uploadedFiles[0].webkitRelativePath).toBe("experiment_A/a.tif");
  });

  it("shows verified-byte progress for resumable resource uploads", () => {
    render(
      <ResourceBrowser
        {...baseProps}
        uploadProgress={[
          {
            id: "upload-cells",
            fileName: "cells.ome.tiff",
            status: "uploading",
            totalBytes: 1_000,
            bytesVerified: 512,
          },
        ]}
      />
    );

    expect(screen.getByText("cells.ome.tiff")).toBeInTheDocument();
    expect(screen.getByText("Uploading")).toBeInTheDocument();
    const progress = screen.getByRole("progressbar", { name: "cells.ome.tiff" });
    expect(progress).toHaveAttribute("aria-valuenow", "51");
    // Only what the server has checked counts as uploaded.
    expect(screen.getByText("512 B of 1000 B")).toBeInTheDocument();
  });

  it("labels interrupted persisted uploads as ready to resume", () => {
    render(
      <ResourceBrowser
        {...baseProps}
        uploadProgress={[
          {
            id: "upload-brain",
            fileName: "brain.nii",
            status: "needs_file",
            totalBytes: 1_000,
            bytesVerified: 400,
            error: null,
          },
        ]}
      />
    );

    expect(screen.getByText("brain.nii")).toBeInTheDocument();
    expect(screen.getByText("Ready to resume")).toBeInTheDocument();
    expect(screen.getByText(/Choose the same file to continue\./)).toBeInTheDocument();
  });

  it("labels paused persisted uploads and offers resume", () => {
    render(
      <ResourceBrowser
        {...baseProps}
        uploadProgress={[
          {
            id: "upload-paused",
            fileName: "paused-brain.nii",
            status: "paused",
            totalBytes: 1_000,
            bytesVerified: 512,
          },
        ]}
      />
    );

    expect(screen.getByRole("progressbar", { name: "paused-brain.nii" })).toBeInTheDocument();
    expect(screen.getByText("Paused")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Resume paused-brain.nii upload" })).toBeInTheDocument();
  });

  it("offers pause for active upload-session rows", () => {
    const onPauseUploadProgress = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        uploadProgress={[
          {
            id: "upload-active",
            sessionId: "upload_session_active",
            fileName: "active-brain.nii",
            status: "uploading",
            totalBytes: 1_000,
            bytesVerified: 512,
          },
        ]}
        onPauseUploadProgress={onPauseUploadProgress}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: "Pause active-brain.nii upload" }));

    expect(onPauseUploadProgress).toHaveBeenCalledWith(
      expect.objectContaining({
        id: "upload-active",
        sessionId: "upload_session_active",
        fileName: "active-brain.nii",
      })
    );
    expect(screen.queryByRole("button", { name: "Resume active-brain.nii upload" })).not.toBeInTheDocument();
  });

  it("offers to cancel a store that waits for others, and not to pause it", () => {
    const item = {
      id: "plate.ome.zarr:2:3",
      fileName: "plate.ome.zarr",
      relativePath: "plate.ome.zarr",
      status: "queued",
      totalBytes: 3,
      bytesVerified: 0,
    };
    const onCancelUploadProgress = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        uploadProgress={[item]}
        onPauseUploadProgress={vi.fn()}
        onCancelUploadProgress={onCancelUploadProgress}
      />
    );

    expect(screen.getByText("Queued")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /^Pause/ })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Cancel plate.ome.zarr upload" }));
    expect(onCancelUploadProgress).toHaveBeenCalledWith(item);
  });

  it("says that files which share an upload are paused and canceled together", () => {
    const line = (fileName: string, sessionId: string, status = "uploading") => ({
      id: fileName,
      fileName,
      sessionId,
      status,
      totalBytes: 3,
      bytesVerified: 0,
    });
    const buttonsFor = (uploadProgress: ReturnType<typeof line>[]) => {
      const { unmount } = render(
        <ResourceBrowser
          {...baseProps}
          uploadProgress={uploadProgress}
          onPauseUploadProgress={vi.fn()}
          onCancelUploadProgress={vi.fn()}
        />
      );
      const buttons = screen.getAllByRole("button", { name: /^(Pause|Cancel) / });
      const words = buttons.map((button) => [button.textContent, button.getAttribute("aria-label")]);
      unmount();
      return words;
    };

    expect(
      buttonsFor([line("one.tif", "a"), line("two.tif", "a", "queued"), line("three.tif", "b")])
    ).toEqual([
      ["Pause all", "Pause all files chosen with one.tif"],
      ["Cancel all", "Cancel all files chosen with one.tif"],
      ["Pause all", "Pause all files chosen with two.tif"],
      ["Cancel all", "Cancel all files chosen with two.tif"],
      ["Pause", "Pause three.tif upload"],
      ["Cancel", "Cancel three.tif upload"],
    ]);
    // What has arrived stays, so only the last one ends.
    expect(buttonsFor([line("one.tif", "a"), line("two.tif", "a", "completed")])).toEqual([
      ["Pause", "Pause one.tif upload"],
      ["Cancel", "Cancel one.tif upload"],
    ]);
  });

  it("does not offer to pause an upload of which only the end is missing", () => {
    const item = {
      id: "upload-store",
      sessionId: "upload_session_store",
      fileName: "plate.ome.zarr",
      status: "verifying",
      totalBytes: 1_000,
      bytesVerified: 1_000,
    };
    render(
      <ResourceBrowser
        {...baseProps}
        uploadProgress={[item]}
        onPauseUploadProgress={vi.fn()}
        onCancelUploadProgress={vi.fn()}
      />
    );

    expect(screen.getByRole("button", { name: "Cancel plate.ome.zarr upload" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /^Pause/ })).not.toBeInTheDocument();
  });

  it("offers server cancel for recoverable upload-session rows", () => {
    const onCancelUploadProgress = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        uploadProgress={[
          {
            id: "upload-paused",
            sessionId: "upload_session_paused",
            fileName: "paused-brain.nii",
            status: "paused",
            totalBytes: 1_000,
            bytesVerified: 512,
          },
        ]}
        onCancelUploadProgress={onCancelUploadProgress}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: "Cancel paused-brain.nii upload" }));

    expect(onCancelUploadProgress).toHaveBeenCalledWith(
      expect.objectContaining({
        id: "upload-paused",
        sessionId: "upload_session_paused",
        fileName: "paused-brain.nii",
      })
    );
  });

  it("hides completed and canceled upload rows after refresh reconciliation", () => {
    render(
      <ResourceBrowser
        {...baseProps}
        uploadProgress={[
          {
            id: "upload-completed",
            fileName: "completed.nii",
            status: "completed",
            totalBytes: 1_000,
            bytesVerified: 1_000,
          },
          {
            id: "upload-canceled",
            fileName: "canceled.nii",
            status: "canceled",
            totalBytes: 1_000,
            bytesVerified: 256,
          },
          {
            id: "upload-failed",
            fileName: "failed.nii",
            status: "failed",
            totalBytes: 1_000,
            bytesVerified: 256,
            error: "Virus scan rejected upload.",
          },
        ]}
      />
    );

    expect(screen.queryByText("completed.nii")).not.toBeInTheDocument();
    expect(screen.queryByText("canceled.nii")).not.toBeInTheDocument();
    expect(screen.getByText("failed.nii")).toBeInTheDocument();
    expect(screen.getByText("Failed")).toBeInTheDocument();
  });

  it("renders expired upload sessions without raw HTTP errors", () => {
    render(
      <ResourceBrowser
        {...baseProps}
        uploadProgress={[
          {
            id: "upload-expired",
            fileName: "expired-brain.nii",
            status: "failed",
            totalBytes: 1_000,
            bytesVerified: 256,
            error: "Request failed with status 404",
          },
        ]}
      />
    );

    expect(screen.getByRole("progressbar", { name: "expired-brain.nii" })).toBeInTheDocument();
    expect(screen.getByText(/This upload expired\. Start it again\./)).toBeInTheDocument();
    expect(screen.queryByText(/Request failed with status 404/)).not.toBeInTheDocument();
  });

  it("collapses expired upload history into one quiet recovery summary", async () => {
    render(
      <ResourceBrowser
        {...baseProps}
        uploadProgress={[
          {
            id: "upload-expired-a",
            fileName: "expired-a.nii",
            status: "failed",
            totalBytes: 1_000,
            bytesVerified: 256,
            error: "Request failed with status 404",
          },
          {
            id: "upload-expired-b",
            fileName: "expired-b.nii",
            status: "failed",
            totalBytes: 2_000,
            bytesVerified: 0,
            error: "Request failed with status 410",
          },
        ]}
      />
    );

    expect(screen.getByText("2 uploads need attention")).toBeInTheDocument();
    expect(
      screen.getByText("They took too long. Start them again when you need them.")
    ).toBeInTheDocument();
    expect(screen.queryByText("expired-a.nii")).not.toBeInTheDocument();
    expect(screen.queryByText("expired-b.nii")).not.toBeInTheDocument();

    const details = screen.getByRole("button", { name: "Show details" });
    expect(details).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(details);
    expect(screen.getByRole("button", { name: "Hide details" })).toHaveAttribute(
      "aria-expanded",
      "true"
    );

    expect(await screen.findByText("expired-a.nii")).toBeInTheDocument();
    expect(screen.getByText("expired-b.nii")).toBeInTheDocument();
    expect(screen.queryByText(/Request failed with status/)).not.toBeInTheDocument();
  });

  it("offers clear retry and resume actions for unstable upload rows", () => {
    render(
      <ResourceBrowser
        {...baseProps}
        uploadProgress={[
          {
            id: "upload-cells",
            fileName: "cells.ome.tiff",
            status: "failed",
            totalBytes: 2_000,
            bytesVerified: 768,
            error: "Connection dropped while uploading.",
          },
          {
            id: "upload-brain-folder",
            fileName: "brain.nii",
            relativePath: "field-study/session-1/brain.nii",
            status: "needs_file",
            totalBytes: 1_000,
            bytesVerified: 400,
            error: null,
          },
        ]}
      />
    );

    const fileInput = screen.getByTestId("resource-upload-files-input") as HTMLInputElement;
    const folderInput = screen.getByTestId("resource-upload-folder-input") as HTMLInputElement;
    const fileClick = vi.spyOn(fileInput, "click").mockImplementation(() => undefined);
    const folderClick = vi.spyOn(folderInput, "click").mockImplementation(() => undefined);

    fireEvent.click(screen.getByRole("button", { name: "Try cells.ome.tiff upload again" }));
    fireEvent.click(screen.getByRole("button", { name: "Resume brain.nii upload" }));

    expect(fileClick).toHaveBeenCalledTimes(1);
    expect(folderClick).toHaveBeenCalledTimes(1);
  });

  it("blocks a resume reselection when the selected file does not match the interrupted upload", () => {
    const onUploadFiles = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        onUploadFiles={onUploadFiles}
        uploadProgress={[
          {
            id: "upload-brain",
            fileName: "brain.nii",
            status: "needs_file",
            totalBytes: 1_000,
            bytesVerified: 400,
            error: null,
          },
        ]}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: "Resume brain.nii upload" }));
    fireEvent.change(screen.getByTestId("resource-upload-files-input"), {
      target: {
        files: [
          new File(["wrong"], "different.nii", {
            type: "application/x-nifti",
            lastModified: 1_780_915_200_000,
          }),
        ],
      },
    });

    expect(onUploadFiles).not.toHaveBeenCalled();
    expect(
      screen.getByText("That isn’t the same file. Choose “brain.nii” to continue this upload.")
    ).toBeInTheDocument();
  });

  it("blocks a resume reselection when the selected file identity differs from the interrupted upload", () => {
    const onUploadFiles = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        onUploadFiles={onUploadFiles}
        uploadProgress={[
          {
            id: "upload-brain",
            fingerprint: `${"brain.nii"}:4:1780915200000:application/x-nifti:${"a".repeat(64)}`,
            fileName: "brain.nii",
            status: "needs_file",
            totalBytes: 4,
            bytesVerified: 2,
            error: null,
          },
        ]}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: "Resume brain.nii upload" }));
    fireEvent.change(screen.getByTestId("resource-upload-files-input"), {
      target: {
        files: [
          new File(["data"], "brain.nii", {
            type: "application/x-nifti",
            lastModified: 1_780_915_201_000,
          }),
        ],
      },
    });

    expect(onUploadFiles).not.toHaveBeenCalled();
    expect(
      screen.getByText("That isn’t the same file. Choose “brain.nii” to continue this upload.")
    ).toBeInTheDocument();
  });

  it("passes matching resume reselections with the original upload session context", () => {
    const onUploadFiles = vi.fn();
    const file = new File(["data"], "brain.nii", {
      type: "application/x-nifti",
      lastModified: 1_780_915_200_000,
    });
    render(
      <ResourceBrowser
        {...baseProps}
        onUploadFiles={onUploadFiles}
        uploadProgress={[
          {
            id: "upload-brain",
            fingerprint: `${"brain.nii"}:4:1780915200000:application/x-nifti:${"a".repeat(64)}`,
            sessionId: "upload_session_reselect",
            fileToken: "file-original-token",
            fileName: "brain.nii",
            status: "needs_file",
            totalBytes: 4,
            bytesVerified: 2,
            error: null,
          },
        ]}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: "Resume brain.nii upload" }));
    fireEvent.change(screen.getByTestId("resource-upload-files-input"), {
      target: {
        files: [file],
      },
    });

    expect(onUploadFiles).toHaveBeenCalledTimes(1);
    expect(onUploadFiles.mock.calls[0][0]).toEqual([file]);
    expect(onUploadFiles.mock.calls[0][1]).toMatchObject({
      resumeFrom: {
        id: "upload-brain",
        sessionId: "upload_session_reselect",
        fileToken: "file-original-token",
      },
    });
  });

  it("goes on with a store when its folder is chosen again, and not with another folder", () => {
    const onUploadFiles = vi.fn();
    const item = {
      id: "plate.ome.zarr:2:3",
      fingerprint: "plate.ome.zarr:2:3",
      sessionId: "upload_session_plate",
      fileToken: "plate.ome.zarr",
      fileName: "plate.ome.zarr",
      relativePath: "plate.ome.zarr",
      status: "paused",
      totalBytes: 3,
      bytesVerified: 1,
    };
    render(<ResourceBrowser {...baseProps} onUploadFiles={onUploadFiles} uploadProgress={[item]} />);
    const folderInput = screen.getByTestId("resource-upload-folder-input");
    const inFolder = (path: string) => {
      const file = new File(["x"], path.split("/").pop() ?? "");
      Object.defineProperty(file, "webkitRelativePath", { value: path, configurable: true });
      return file;
    };
    const choose = (...paths: string[]) => {
      fireEvent.click(screen.getByRole("button", { name: "Resume plate.ome.zarr upload" }));
      fireEvent.change(folderInput, { target: { files: paths.map(inFolder) } });
    };

    choose("other.ome.zarr/zarr.json");
    expect(onUploadFiles).not.toHaveBeenCalled();
    expect(
      screen.getByText("That isn’t the same folder. Choose “plate.ome.zarr” to continue this upload.")
    ).toBeInTheDocument();

    // The Finder has left a file there that was not sent the first time.
    choose("plate.ome.zarr/.DS_Store", "plate.ome.zarr/zarr.json", "plate.ome.zarr/A/zarr.json");
    const [files, context] = onUploadFiles.mock.calls[0];
    expect(files.map((file: File) => file.webkitRelativePath)).toEqual([
      "plate.ome.zarr/zarr.json",
      "plate.ome.zarr/A/zarr.json",
    ]);
    expect(context).toEqual({ resumeFrom: item });

    // What does not go up with it is said here as well.
    choose("study/plate.ome.zarr/zarr.json", "study/old/plate.ome.zarr/zarr.json");
    expect(screen.getByText(/"study\/old\/plate.ome.zarr" was skipped/)).toBeInTheDocument();
  });

  it("dismisses stale failed upload rows from the progress list", () => {
    const onDismissUploadProgress = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        uploadProgress={[
          {
            id: "upload-cells",
            fileName: "cells.ome.tiff",
            status: "failed",
            totalBytes: 2_000,
            bytesVerified: 768,
            error: "Connection dropped while uploading.",
          },
        ]}
        onDismissUploadProgress={onDismissUploadProgress}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: "Dismiss cells.ome.tiff upload" }));

    expect(onDismissUploadProgress).toHaveBeenCalledWith(
      expect.objectContaining({ id: "upload-cells", fileName: "cells.ome.tiff" })
    );
  });

  it("keeps Data Agent job controls out of the core resource browser", () => {
    render(<ResourceBrowser {...baseProps} />);

    expect(namesOf("button")).toEqual(["New", "Filters", "Refresh resources"]);
    expect(screen.queryAllByRole("region")).toEqual([]);
    expect(screen.getByLabelText("Resource prairie-cell-image.png")).toBeInTheDocument();
    expect(screen.getByLabelText("Resource NPH_shunt_002_70yo.nii.gz")).toBeInTheDocument();
  });

  it("keeps metadata processing details out of the default resource browser", () => {
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[captionedResource, fileResource]}
      />
    );

    expect(tiles().map((tile) => tile.textContent)).toEqual([
      "prairie-cell-image.pngImage · 152 KB · Jun 2",
      "NIfTINPH_shunt_002_70yo.nii.gzNIfTI · 9.3 MB · Jun 2",
    ]);
    expect(document.querySelectorAll('[class*="agent"]')).toHaveLength(0);
  });

  it("routes browse, use-in-chat, and move-to-trash actions through the resource context menu", async () => {
    const onOpenResource = vi.fn();
    const onUseInChat = vi.fn();
    const onDeleteResource = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        onOpenResource={onOpenResource}
        onUseInChat={onUseInChat}
        onDeleteResource={onDeleteResource}
      />
    );

    const resourceCard = document.querySelector(TILE);
    expect(resourceCard).toBeInstanceOf(HTMLElement);

    fireEvent.contextMenu(resourceCard as HTMLElement);
    fireEvent.click(await screen.findByRole("menuitem", { name: "View" }));

    fireEvent.contextMenu(resourceCard as HTMLElement);
    fireEvent.click(await screen.findByRole("menuitem", { name: "Use in chat" }));

    fireEvent.contextMenu(resourceCard as HTMLElement);
    expect(await screen.findByRole("menuitem", { name: "Move to trash" })).toBeInTheDocument();
    expect(namesOf("menuitem").slice(-1)).toEqual(["Move to trash"]);
    fireEvent.click(screen.getByRole("menuitem", { name: "Move to trash" }));

    expect(onOpenResource).toHaveBeenCalledWith(imageResource);
    expect(onUseInChat).toHaveBeenCalledWith(imageResource);
    expect(onDeleteResource).toHaveBeenCalledWith(imageResource);
  });

  it("keeps core resource actions in the context menu without visible resource action buttons", async () => {
    const onOpenResource = vi.fn();
    const onUseInChat = vi.fn();
    const onDeleteResource = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        onOpenResource={onOpenResource}
        onUseInChat={onUseInChat}
        onDeleteResource={onDeleteResource}
      />
    );

    expect(namesOf("button", screen.getByLabelText("Resource prairie-cell-image.png"))).toEqual([]);

    fireEvent.contextMenu(screen.getByLabelText("Resource prairie-cell-image.png"));
    fireEvent.click(await screen.findByRole("menuitem", { name: "View" }));

    fireEvent.contextMenu(screen.getByLabelText("Resource prairie-cell-image.png"));
    fireEvent.click(await screen.findByRole("menuitem", { name: "Use in chat" }));

    fireEvent.contextMenu(screen.getByLabelText("Resource prairie-cell-image.png"));
    expect(namesOf("menuitem", await screen.findByRole("menu"))).toEqual([
      "View",
      "Download",
      "Use in chat",
      "Move to trash",
    ]);
    fireEvent.click(screen.getByRole("menuitem", { name: "Move to trash" }));

    expect(onOpenResource).toHaveBeenCalledWith(imageResource);
    expect(onUseInChat).toHaveBeenCalledWith(imageResource);
    expect(onDeleteResource).toHaveBeenCalledWith(imageResource);
  });

  it("opens the resource context menu from a touch long press", async () => {
    const onOpenResource = vi.fn();
    render(<ResourceBrowser {...baseProps} onOpenResource={onOpenResource} />);

    const resourceCard = document.querySelector(TILE);
    expect(resourceCard).toBeInstanceOf(HTMLElement);
    expect(screen.queryByRole("menuitem", { name: "View" })).not.toBeInTheDocument();

    fireEvent.pointerDown(resourceCard as HTMLElement, {
      button: 0,
      ctrlKey: false,
      pointerType: "touch",
    });
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 850));
    });
    fireEvent.pointerUp(resourceCard as HTMLElement, {
      button: 0,
      ctrlKey: false,
      pointerType: "touch",
    });

    fireEvent.click(await screen.findByRole("menuitem", { name: "View" }));

    expect(onOpenResource).toHaveBeenCalledWith(imageResource);
  });

  it("offers download from the resource context menu without adding toolbar clutter", async () => {
    render(<ResourceBrowser {...baseProps} />);

    expect(screen.queryByRole("button", { name: "Download" })).not.toBeInTheDocument();

    const resourceCard = document.querySelector(TILE);
    expect(resourceCard).toBeInstanceOf(HTMLElement);

    fireEvent.contextMenu(resourceCard as HTMLElement);
    const downloadItem = await screen.findByRole("menuitem", { name: "Download" });

    expect(downloadItem).toHaveAttribute("href", "/download/file_image");
    expect(downloadItem).toHaveAttribute("download", "prairie-cell-image.png");
  });

  it("offers a store, which is a folder, as a zip", async () => {
    const store = { ...imageResource, original_name: "scan.ome.zarr" };
    render(<ResourceBrowser {...baseProps} resources={[store]} />);

    fireEvent.contextMenu(document.querySelector(TILE) as HTMLElement);
    const downloadItem = await screen.findByRole("menuitem", { name: "Download as zip" });

    expect(downloadItem).toHaveAttribute("href", "/download/file_image");
    expect(screen.queryByRole("menuitem", { name: "Download" })).not.toBeInTheDocument();
  });

  it("renames a resource through the resource context menu", async () => {
    const onRenameResource = vi.fn().mockResolvedValue(undefined);
    render(<ResourceBrowser {...baseProps} onRenameResource={onRenameResource} />);

    const resourceCard = document.querySelector(TILE);
    expect(resourceCard).toBeInstanceOf(HTMLElement);

    fireEvent.contextMenu(resourceCard as HTMLElement);
    fireEvent.click(await screen.findByRole("menuitem", { name: "Rename" }));

    const dialog = await screen.findByRole("dialog", { name: "Rename resource" });
    const input = within(dialog).getByLabelText("Name");
    expect(input).toHaveValue("prairie-cell-image.png");

    fireEvent.change(input, { target: { value: "prairie-cell-reviewed.png" } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Rename" }));

    await waitFor(() => {
      expect(onRenameResource).toHaveBeenCalledWith(imageResource, "prairie-cell-reviewed.png");
    });
  });

  it("renames a focused resource with the F2 file-manager shortcut", async () => {
    const onOpenResource = vi.fn();
    const onRenameResource = vi.fn().mockResolvedValue(undefined);
    render(
      <ResourceBrowser
        {...baseProps}
        onOpenResource={onOpenResource}
        onRenameResource={onRenameResource}
      />
    );

    fireEvent.keyDown(screen.getByLabelText("Resource prairie-cell-image.png"), {
      key: "F2",
    });

    const dialog = await screen.findByRole("dialog", { name: "Rename resource" });
    const input = within(dialog).getByLabelText("Name");
    expect(input).toHaveValue("prairie-cell-image.png");
    expect(onOpenResource).not.toHaveBeenCalled();

    fireEvent.change(input, { target: { value: "prairie-cell-reviewed.png" } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Rename" }));

    await waitFor(() => {
      expect(onRenameResource).toHaveBeenCalledWith(imageResource, "prairie-cell-reviewed.png");
    });
  });

  it("removes a resource from the active folder through the resource context menu", async () => {
    const onRemoveResourceFromCollection = vi.fn().mockResolvedValue(undefined);
    render(
      <ResourceBrowser
        {...baseProps}
        activeResourceCollection={nphFolder}
        onClearActiveCollection={vi.fn()}
        onRemoveResourceFromCollection={onRemoveResourceFromCollection}
      />
    );

    const resourceCard = document.querySelector(TILE);
    expect(resourceCard).toBeInstanceOf(HTMLElement);

    fireEvent.contextMenu(resourceCard as HTMLElement);
    fireEvent.click(await screen.findByRole("menuitem", { name: "Remove from folder" }));

    await waitFor(() => {
      expect(onRemoveResourceFromCollection).toHaveBeenCalledWith(imageResource);
    });
  });

  it.each(["Escape", "Cancel", "Close"])(
    "returns focus to New after dismissing New folder with %s",
    async (dismissal) => {
      const onCreateCollectionFromSelection = vi.fn();
      render(
        <ResourceBrowser
          {...baseProps}
          onCreateCollectionFromSelection={onCreateCollectionFromSelection}
        />
      );

      const opener = screen.getByRole("button", { name: "New" });
      act(() => opener.focus());
      fireEvent.keyDown(opener, { key: "Enter" });
      fireEvent.click(await screen.findByRole("menuitem", { name: "New folder" }));
      const dialog = await screen.findByRole("dialog", { name: "New folder" });
      const input = within(dialog).getByLabelText("Folder name");
      await waitFor(() => expect(input).toHaveFocus());

      if (dismissal === "Escape") {
        fireEvent.keyDown(input, { key: "Escape" });
      } else {
        fireEvent.click(within(dialog).getByRole("button", { name: dismissal }));
      }

      await waitFor(() => expect(dialog).not.toBeInTheDocument());
      await waitFor(() => expect(opener).toHaveFocus());
      expect(screen.queryByRole("menu")).not.toBeInTheDocument();
      expect(onCreateCollectionFromSelection).not.toHaveBeenCalled();
    }
  );

  it("creates an empty folder from the Resources header", async () => {
    const onCreateCollectionFromSelection = vi.fn().mockResolvedValue(undefined);
    render(
      <ResourceBrowser
        {...baseProps}
        onCreateCollectionFromSelection={onCreateCollectionFromSelection}
      />
    );

    expect(screen.queryByText(/selected$/i)).not.toBeInTheDocument();
    fireEvent.pointerDown(screen.getByRole("button", { name: "New" }), {
      button: 0,
      ctrlKey: false,
      pointerType: "mouse",
    });
    fireEvent.click(await screen.findByRole("menuitem", { name: "New folder" }));

    const dialog = await screen.findByRole("dialog", { name: "New folder" });
    fireEvent.change(within(dialog).getByLabelText("Folder name"), {
      target: { value: "NPH review cohort" },
    });
    fireEvent.click(within(dialog).getByRole("button", { name: "Create" }));

    await waitFor(() => {
      expect(onCreateCollectionFromSelection).toHaveBeenCalledWith({
        collectionType: "folder",
        name: "NPH review cohort",
        resourceIds: [],
      });
    });
    await waitFor(() => {
      expect(screen.queryByRole("dialog", { name: "New folder" })).not.toBeInTheDocument();
    });
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "New" })).toHaveFocus();
    });
  });

  it("keeps selected-resource toolbar focused on core file-manager actions", async () => {
    const onCreateCollectionFromSelection = vi.fn().mockResolvedValue(undefined);
    const onAddSelectionToCollection = vi.fn().mockResolvedValue(undefined);
    const onDeleteSelectedResources = vi.fn().mockResolvedValue(undefined);
    const onCreateBulkResourceShareGrants = vi.fn().mockResolvedValue([]);
    render(
      <ResourceBrowser
        {...baseProps}
        resourceCollections={[nphFolder]}
        onCreateCollectionFromSelection={onCreateCollectionFromSelection}
        onAddSelectionToCollection={onAddSelectionToCollection}
        onDeleteSelectedResources={onDeleteSelectedResources}
        onCreateBulkResourceShareGrants={onCreateBulkResourceShareGrants}
      />
    );

    fireEvent.click(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select NPH_shunt_002_70yo.nii.gz" }));

    expect(screen.getByText("2 selected")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Share" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Move to" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Move to trash" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Clear" })).toBeInTheDocument();
    expect(
      within(screen.getByLabelText("Bulk resource actions"))
        .getAllByRole("button")
        .map((button) => button.getAttribute("aria-label") || button.textContent?.trim())
    ).toEqual(["Share", "Move to", "Move to trash", "Clear"]);
    expect(
      within(screen.getByLabelText("Bulk resource actions"))
        .getAllByRole("button")
        .every((button) => Boolean(button.getAttribute("aria-label")))
    ).toBe(true);
    // At this width every action is its icon, and its name is still said.
    expect(
      within(screen.getByLabelText("Bulk resource actions"))
        .getAllByRole("button")
        .every((button) => button.textContent === "" && button.querySelector("svg") !== null)
    ).toBe(true);
    expect(onCreateCollectionFromSelection).not.toHaveBeenCalled();
  });

  it("adds selected resources to an existing folder", async () => {
    const onAddSelectionToCollection = vi.fn().mockResolvedValue(undefined);
    render(
      <ResourceBrowser
        {...baseProps}
        resourceCollections={[nphFolder]}
        onAddSelectionToCollection={onAddSelectionToCollection}
      />
    );

    fireEvent.click(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select NPH_shunt_002_70yo.nii.gz" }));

    expect(screen.getByText("2 selected")).toBeInTheDocument();
    fireEvent.pointerDown(screen.getByRole("button", { name: "Move to" }), {
      button: 0,
      ctrlKey: false,
      pointerType: "mouse",
    });
    fireEvent.click(await screen.findByRole("menuitem", { name: /NPH review folder/ }));

    await waitFor(() => {
      expect(onAddSelectionToCollection).toHaveBeenCalledWith({
        collectionId: "collection_nph",
        resourceIds: ["file_image", "file_volume"],
      });
    });
    await waitFor(() => {
      expect(screen.queryByText("2 selected")).not.toBeInTheDocument();
    });
  });

  it("adds a dragged resource to a folder", async () => {
    const onAddSelectionToCollection = vi.fn().mockResolvedValue(undefined);
    const dataTransfer = createDragDataTransfer();
    render(
      <ResourceBrowser
        {...baseProps}
        resourceCollections={[nphFolder]}
        onAddSelectionToCollection={onAddSelectionToCollection}
        onOpenCollection={vi.fn()}
      />
    );

    fireEvent.dragStart(screen.getByLabelText("Resource prairie-cell-image.png"), {
      dataTransfer,
    });
    fireEvent.dragOver(screen.getByRole("button", { name: "Open folder NPH review folder" }), {
      dataTransfer,
    });
    fireEvent.drop(screen.getByRole("button", { name: "Open folder NPH review folder" }), {
      dataTransfer,
    });

    await waitFor(() => {
      expect(onAddSelectionToCollection).toHaveBeenCalledWith({
        collectionId: "collection_nph",
        resourceIds: ["file_image"],
      });
    });
  });

  it("adds selected dragged resources to a folder", async () => {
    const onAddSelectionToCollection = vi.fn().mockResolvedValue(undefined);
    const dataTransfer = createDragDataTransfer();
    render(
      <ResourceBrowser
        {...baseProps}
        resourceCollections={[nphFolder]}
        onAddSelectionToCollection={onAddSelectionToCollection}
        onOpenCollection={vi.fn()}
      />
    );

    fireEvent.click(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select NPH_shunt_002_70yo.nii.gz" }));

    fireEvent.dragStart(screen.getByLabelText("Resource prairie-cell-image.png"), {
      dataTransfer,
    });
    fireEvent.dragOver(screen.getByRole("button", { name: "Open folder NPH review folder" }), {
      dataTransfer,
    });
    fireEvent.drop(screen.getByRole("button", { name: "Open folder NPH review folder" }), {
      dataTransfer,
    });

    await waitFor(() => {
      expect(onAddSelectionToCollection).toHaveBeenCalledWith({
        collectionId: "collection_nph",
        resourceIds: ["file_image", "file_volume"],
      });
    });
    await waitFor(() => {
      expect(screen.queryByText("2 selected")).not.toBeInTheDocument();
    });
  });

  it("moves a dragged resource out of the active folder through All resources", async () => {
    const onRemoveResourceFromCollection = vi.fn().mockResolvedValue(undefined);
    const dataTransfer = createDragDataTransfer();
    render(
      <ResourceBrowser
        {...baseProps}
        activeResourceCollection={nphFolder}
        onClearActiveCollection={vi.fn()}
        onRemoveResourceFromCollection={onRemoveResourceFromCollection}
      />
    );

    fireEvent.dragStart(screen.getByLabelText("Resource prairie-cell-image.png"), {
      dataTransfer,
    });
    fireEvent.dragOver(screen.getByRole("button", { name: "All resources" }), {
      dataTransfer,
    });
    fireEvent.drop(screen.getByRole("button", { name: "All resources" }), {
      dataTransfer,
    });

    await waitFor(() => {
      expect(onRemoveResourceFromCollection).toHaveBeenCalledWith(imageResource);
    });
  });

  it("moves selected dragged resources out of the active folder through All resources", async () => {
    const onAddSelectionToCollection = vi.fn().mockResolvedValue(undefined);
    const onRemoveResourceFromCollection = vi.fn().mockResolvedValue(undefined);
    const dataTransfer = createDragDataTransfer();
    render(
      <ResourceBrowser
        {...baseProps}
        activeResourceCollection={nphFolder}
        onAddSelectionToCollection={onAddSelectionToCollection}
        onClearActiveCollection={vi.fn()}
        onRemoveResourceFromCollection={onRemoveResourceFromCollection}
      />
    );

    fireEvent.click(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select NPH_shunt_002_70yo.nii.gz" }));

    fireEvent.dragStart(screen.getByLabelText("Resource prairie-cell-image.png"), {
      dataTransfer,
    });
    fireEvent.dragOver(screen.getByRole("button", { name: "All resources" }), {
      dataTransfer,
    });
    fireEvent.drop(screen.getByRole("button", { name: "All resources" }), {
      dataTransfer,
    });

    await waitFor(() => {
      expect(onRemoveResourceFromCollection).toHaveBeenNthCalledWith(1, imageResource);
      expect(onRemoveResourceFromCollection).toHaveBeenNthCalledWith(2, fileResource);
    });
  });

  it("requests deletion for selected resources from the bulk toolbar", async () => {
    const onDeleteSelectedResources = vi.fn().mockResolvedValue(true);
    render(
      <ResourceBrowser
        {...baseProps}
        onDeleteSelectedResources={onDeleteSelectedResources}
      />
    );

    fireEvent.click(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select NPH_shunt_002_70yo.nii.gz" }));

    fireEvent.click(screen.getByRole("button", { name: "Move to trash" }));

    await waitFor(() => {
      expect(onDeleteSelectedResources).toHaveBeenCalledWith([imageResource, fileResource]);
    });
    await waitFor(() => {
      expect(screen.queryByText("2 selected")).not.toBeInTheDocument();
    });
  });

  it("keeps chat handoff out of the selected-resource toolbar", async () => {
    const onDeleteSelectedResources = vi.fn().mockResolvedValue(undefined);
    render(
      <ResourceBrowser
        {...baseProps}
        onDeleteSelectedResources={onDeleteSelectedResources}
      />
    );

    fireEvent.click(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select NPH_shunt_002_70yo.nii.gz" }));

    expect(screen.getByText("2 selected")).toBeInTheDocument();
    expect(
      namesOf("button", screen.getByRole("toolbar", { name: "Bulk resource actions" }))
    ).toEqual(["Move to trash", "Clear"]);
  });

  it("shows deleted resources with lifecycle restore controls", async () => {
    const onStatusFilterChange = vi.fn();
    const onRestoreResource = vi.fn();
    const onDeleteResource = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[deletedFileResource]}
        totalCount={1}
        statusFilter="deleted"
        onStatusFilterChange={onStatusFilterChange}
        onRestoreResource={onRestoreResource}
        onDeleteResource={onDeleteResource}
      />
    );

    expect(getResourceName("deleted-NPH_shunt_002_70yo.nii.gz")).toBeInTheDocument();
    expect(
      screen.getByLabelText("Lifecycle status for deleted-NPH_shunt_002_70yo.nii.gz")
    ).toHaveTextContent("Deleted");
    openResourceFilters();
    fireEvent.click(screen.getByRole("radio", { name: "Active" }));
    expect(onStatusFilterChange).toHaveBeenCalledWith("active");
    fireEvent.click(screen.getByRole("button", { name: "Done" }));

    const deletedCard = screen.getByLabelText("Resource deleted-NPH_shunt_002_70yo.nii.gz");
    fireEvent.contextMenu(deletedCard);
    fireEvent.click(await screen.findByRole("menuitem", { name: "Restore" }));

    expect(onRestoreResource).toHaveBeenCalledWith(deletedFileResource);
    expect(onDeleteResource).not.toHaveBeenCalled();
  });

  it("restores selected deleted resources from the bulk toolbar", async () => {
    const secondDeletedResource: ResourceRecord = {
      ...deletedFileResource,
      file_id: "file_deleted_b",
      original_name: "deleted-followup-NPH.nii.gz",
    };
    const onRestoreSelectedResources = vi.fn().mockResolvedValue(true);
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[deletedFileResource, secondDeletedResource]}
        totalCount={2}
        statusFilter="deleted"
        onRestoreSelectedResources={onRestoreSelectedResources}
      />
    );

    fireEvent.click(
      screen.getByRole("checkbox", { name: "Select deleted-NPH_shunt_002_70yo.nii.gz" })
    );
    fireEvent.click(
      screen.getByRole("checkbox", { name: "Select deleted-followup-NPH.nii.gz" })
    );

    expect(screen.getByText("2 selected")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Delete" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Restore" }));

    await waitFor(() => {
      expect(onRestoreSelectedResources).toHaveBeenCalledWith([
        deletedFileResource,
        secondDeletedResource,
      ]);
    });
    await waitFor(() => {
      expect(screen.queryByText("2 selected")).not.toBeInTheDocument();
    });
  });

  it("keeps deleted-resource selection focused on restore and clear", () => {
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[deletedFileResource]}
        totalCount={1}
        statusFilter="deleted"
        resourceCollections={[nphFolder]}
        onAddSelectionToCollection={vi.fn().mockResolvedValue(undefined)}
        onCreateBulkResourceShareGrants={vi.fn().mockResolvedValue([])}
        onDeleteSelectedResources={vi.fn().mockResolvedValue(undefined)}
        onRestoreSelectedResources={vi.fn().mockResolvedValue(true)}
      />
    );

    fireEvent.click(
      screen.getByRole("checkbox", { name: "Select deleted-NPH_shunt_002_70yo.nii.gz" })
    );

    expect(screen.getByText("1 selected")).toBeInTheDocument();
    expect(
      namesOf("button", screen.getByRole("toolbar", { name: "Bulk resource actions" }))
    ).toEqual(["Restore", "Clear"]);
  });

  it("keeps dataset snapshot controls out of the core resource browser", () => {
    const onCreateCollectionFromSelection = vi.fn().mockResolvedValue(undefined);
    const onDeleteSelectedResources = vi.fn().mockResolvedValue(undefined);
    render(
      <ResourceBrowser
        {...baseProps}
        onCreateCollectionFromSelection={onCreateCollectionFromSelection}
        onDeleteSelectedResources={onDeleteSelectedResources}
      />
    );

    fireEvent.click(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select NPH_shunt_002_70yo.nii.gz" }));

    expect(screen.getByText("2 selected")).toBeInTheDocument();
    expect(namesOf("button")).toEqual(["New", "Move to trash", "Clear"]);
  });

  it("keeps Data Agent launchers out of selected and filtered resource views", () => {
    const onDeleteSelectedResources = vi.fn().mockResolvedValue(undefined);
    render(
      <ResourceBrowser
        {...baseProps}
        query="NPH"
        kindFilter="file"
        sourceFilter="upload"
        sharingFilter="private"
        tagFilter="Under 70"
        onDeleteSelectedResources={onDeleteSelectedResources}
      />
    );

    fireEvent.click(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select NPH_shunt_002_70yo.nii.gz" }));

    expect(screen.getByText("2 selected")).toBeInTheDocument();
    expect(namesOf("button")).toEqual(["New", "Move to trash", "Clear"]);
    expect(screen.queryAllByRole("combobox")).toEqual([]);
  });

  it("manages resource sharing from the resource context menu", async () => {
    const onLoadResourceShareGrants = vi.fn().mockResolvedValue([activeShareGrant]);
    const onCreateResourceShareGrant = vi.fn().mockResolvedValue(charlieShareGrant);
    const onRevokeResourceShareGrant = vi.fn().mockResolvedValue({
      ...activeShareGrant,
      status: "revoked",
      revoked_at: "2026-06-02T22:22:00Z",
      updated_at: "2026-06-02T22:22:00Z",
    });
    render(
      <ResourceBrowser
        {...baseProps}
        onLoadResourceShareGrants={onLoadResourceShareGrants}
        onCreateResourceShareGrant={onCreateResourceShareGrant}
        onRevokeResourceShareGrant={onRevokeResourceShareGrant}
      />
    );

    fireEvent.contextMenu(screen.getByLabelText("Resource prairie-cell-image.png"));
    fireEvent.click(await screen.findByRole("menuitem", { name: "Share" }));

    const dialog = await screen.findByRole("dialog", { name: "Share prairie-cell-image.png" });
    expect(onLoadResourceShareGrants).toHaveBeenCalledWith(imageResource);
    expect(dialog).toHaveTextContent("bob");
    expect(dialog).toHaveTextContent("org-b");
    expect(dialog).toHaveTextContent("Active");
    expect(dialog).toHaveTextContent("People with access");
    expect(dialog).toHaveTextContent("Add a person or team that can read this resource.");
    expect(within(dialog).getAllByRole("heading").map((heading) => heading.textContent)).toEqual([
      "Shareprairie-cell-image.png",
      "People with access",
    ]);

    fireEvent.change(screen.getByLabelText("Person or user ID"), {
      target: { value: " charlie " },
    });
    fireEvent.change(screen.getByLabelText("Team or organization ID"), {
      target: { value: " org-c " },
    });
    fireEvent.click(screen.getByRole("button", { name: "Share" }));

    await waitFor(() => {
      expect(onCreateResourceShareGrant).toHaveBeenCalledWith(imageResource, {
        granteeUserId: "charlie",
        granteeOrgId: "org-c",
        role: "read",
      });
    });
    expect(await screen.findByText("charlie")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Revoke read access for bob" }));

    await waitFor(() => {
      expect(onRevokeResourceShareGrant).toHaveBeenCalledWith(imageResource, activeShareGrant);
    });
    expect(await screen.findByText("Revoked")).toBeInTheDocument();
  });

  it("grants read access to selected resources from the bulk toolbar", async () => {
    const volumeShareGrant: ResourceShareGrantRecord = {
      ...charlieShareGrant,
      grant_id: "resource_grant_charlie_volume",
      resource_id: "file_volume",
    };
    const onCreateBulkResourceShareGrants = vi
      .fn()
      .mockResolvedValue([charlieShareGrant, volumeShareGrant]);
    render(
      <ResourceBrowser
        {...baseProps}
        onCreateBulkResourceShareGrants={onCreateBulkResourceShareGrants}
      />
    );

    fireEvent.click(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select NPH_shunt_002_70yo.nii.gz" }));

    fireEvent.click(screen.getByRole("button", { name: "Share" }));
    const dialog = await screen.findByRole("dialog", { name: "Share 2 items" });
    expect(dialog).toHaveTextContent("Add a person or team that can read these resources.");
    expect(within(dialog).getAllByRole("heading").map((heading) => heading.textContent)).toEqual([
      "Share2 items",
    ]);

    fireEvent.change(screen.getByLabelText("Person or user ID"), {
      target: { value: " charlie " },
    });
    fireEvent.change(screen.getByLabelText("Team or organization ID"), {
      target: { value: " org-c " },
    });
    fireEvent.click(screen.getByRole("button", { name: "Share selected" }));

    await waitFor(() => {
      expect(onCreateBulkResourceShareGrants).toHaveBeenCalledTimes(1);
    });
    expect(onCreateBulkResourceShareGrants).toHaveBeenCalledWith([imageResource, fileResource], {
      granteeUserId: "charlie",
      granteeOrgId: "org-c",
      role: "read",
    });
    await waitFor(() => {
      expect(screen.queryByText("2 selected")).not.toBeInTheDocument();
    });
    expect(screen.queryByRole("dialog", { name: "Share 2 items" })).not.toBeInTheDocument();
  });

  it("shows sharing status chips and exposes sharing filters", () => {
    const onSharingFilterChange = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[sharedByMeResource, sharedWithMeResource, publicResource]}
        sharingFilter="all"
        onSharingFilterChange={onSharingFilterChange}
      />
    );

    expect(
      within(screen.getByLabelText("Sharing status for prairie-cell-image.png")).getByText(
        "Shared with 2"
      )
    ).toBeInTheDocument();
    expect(
      within(screen.getByLabelText("Sharing status for NPH_shunt_002_70yo.nii.gz")).getByText(
        "Shared with me"
      )
    ).toBeInTheDocument();
    expect(
      within(screen.getByLabelText("Sharing status for public-supplement.nii.gz")).getByText(
        "Public"
      )
    ).toBeInTheDocument();

    openResourceFilters();
    fireEvent.click(screen.getByRole("radio", { name: "Shared with me" }));
    expect(onSharingFilterChange).toHaveBeenCalledWith("shared_with_me");

    fireEvent.click(screen.getByRole("radio", { name: "Public" }));
    expect(onSharingFilterChange).toHaveBeenCalledWith("public");
  });

  it("shows resource tags and exposes tag filters", () => {
    const onTagFilterChange = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[taggedFileResource]}
        totalCount={1}
        tagFilter=""
        onTagFilterChange={onTagFilterChange}
      />
    );

    const tagRegion = screen.getByLabelText("Tags for NPH_shunt_002_70yo.nii.gz");
    expect(within(tagRegion).getByRole("button", { name: "Filter by tag NPH" })).toBeInTheDocument();
    expect(within(tagRegion).getByRole("button", { name: "Filter by tag Under 70" })).toBeInTheDocument();

    fireEvent.click(within(tagRegion).getByRole("button", { name: "Filter by tag NPH" }));
    expect(onTagFilterChange).toHaveBeenCalledWith("NPH");
  });

  it("keeps bulk tagging out of the selected-resource toolbar", async () => {
    const onDeleteSelectedResources = vi.fn().mockResolvedValue(undefined);
    render(
      <ResourceBrowser
        {...baseProps}
        onDeleteSelectedResources={onDeleteSelectedResources}
      />
    );

    fireEvent.click(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select NPH_shunt_002_70yo.nii.gz" }));

    expect(screen.getByText("2 selected")).toBeInTheDocument();
    expect(
      namesOf("button", screen.getByRole("toolbar", { name: "Bulk resource actions" }))
    ).toEqual(["Move to trash", "Clear"]);
  });

  it("opens an existing folder from the Resources folder strip", () => {
    const onOpenCollection = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        resourceCollections={[nphFolder]}
        onOpenCollection={onOpenCollection}
      />
    );

    expect(screen.getByLabelText("Resource folders")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Open folder NPH review folder" }));

    expect(onOpenCollection).toHaveBeenCalledWith(nphFolder);
  });

  it("renames and moves a folder to trash through the folder context menu", async () => {
    const onRenameCollection = vi.fn().mockResolvedValue(undefined);
    const onDeleteCollection = vi.fn().mockResolvedValue(undefined);
    render(
      <ResourceBrowser
        {...baseProps}
        resourceCollections={[nphFolder]}
        onOpenCollection={vi.fn()}
        onRenameCollection={onRenameCollection}
        onDeleteCollection={onDeleteCollection}
      />
    );

    const folderButton = screen.getByRole("button", { name: "Open folder NPH review folder" });
    fireEvent.contextMenu(folderButton);
    fireEvent.click(await screen.findByRole("menuitem", { name: "Rename" }));

    const dialog = await screen.findByRole("dialog", { name: "Rename folder" });
    const input = within(dialog).getByLabelText("Name");
    expect(input).toHaveValue("NPH review folder");
    fireEvent.change(input, { target: { value: "NPH reviewed" } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Rename" }));

    await waitFor(() => {
      expect(onRenameCollection).toHaveBeenCalledWith(nphFolder, "NPH reviewed");
    });

    fireEvent.contextMenu(folderButton);
    expect(namesOf("menuitem", await screen.findByRole("menu"))).toEqual([
      "Open",
      "Rename",
      "Move folder to trash",
    ]);
    fireEvent.click(screen.getByRole("menuitem", { name: "Move folder to trash" }));

    await waitFor(() => {
      expect(onDeleteCollection).toHaveBeenCalledWith(nphFolder);
    });
  });

  it("renames a focused folder with the F2 file-manager shortcut", async () => {
    const onOpenCollection = vi.fn();
    const onRenameCollection = vi.fn().mockResolvedValue(undefined);
    render(
      <ResourceBrowser
        {...baseProps}
        resourceCollections={[nphFolder]}
        onOpenCollection={onOpenCollection}
        onRenameCollection={onRenameCollection}
      />
    );

    const folderButton = screen.getByRole("button", { name: "Open folder NPH review folder" });
    fireEvent.keyDown(folderButton, { key: "F2" });

    const dialog = await screen.findByRole("dialog", { name: "Rename folder" });
    const input = within(dialog).getByLabelText("Name");
    expect(input).toHaveValue("NPH review folder");
    expect(onOpenCollection).not.toHaveBeenCalled();

    fireEvent.change(input, { target: { value: "NPH reviewed" } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Rename" }));

    await waitFor(() => {
      expect(onRenameCollection).toHaveBeenCalledWith(nphFolder, "NPH reviewed");
    });
  });

  it("keeps folder actions in the context menu without a visible folder three-dot button", async () => {
    const onOpenCollection = vi.fn();
    const onRenameCollection = vi.fn().mockResolvedValue(undefined);
    const onDeleteCollection = vi.fn().mockResolvedValue(undefined);
    render(
      <ResourceBrowser
        {...baseProps}
        resourceCollections={[nphFolder]}
        onOpenCollection={onOpenCollection}
        onRenameCollection={onRenameCollection}
        onDeleteCollection={onDeleteCollection}
      />
    );

    expect(namesOf("button", screen.getByRole("group", { name: "Resource folders" }))).toEqual([
      "Open folder NPH review folder",
    ]);

    fireEvent.contextMenu(screen.getByRole("button", { name: "Open folder NPH review folder" }));
    expect(namesOf("menuitem", await screen.findByRole("menu"))).toEqual([
      "Open",
      "Rename",
      "Move folder to trash",
    ]);
    fireEvent.click(screen.getByRole("menuitem", { name: "Move folder to trash" }));

    await waitFor(() => {
      expect(onDeleteCollection).toHaveBeenCalledWith(nphFolder);
    });
    expect(onOpenCollection).not.toHaveBeenCalled();
  });

  it("opens folder actions from a touch long press without opening the folder", async () => {
    const onOpenCollection = vi.fn();
    const onRenameCollection = vi.fn().mockResolvedValue(undefined);
    render(
      <ResourceBrowser
        {...baseProps}
        resourceCollections={[nphFolder]}
        onOpenCollection={onOpenCollection}
        onRenameCollection={onRenameCollection}
      />
    );

    const folderButton = screen.getByRole("button", { name: "Open folder NPH review folder" });
    expect(screen.queryByRole("menuitem", { name: "Open" })).not.toBeInTheDocument();

    fireEvent.pointerDown(folderButton, {
      button: 0,
      ctrlKey: false,
      pointerType: "touch",
    });
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 850));
    });
    fireEvent.pointerUp(folderButton, {
      button: 0,
      ctrlKey: false,
      pointerType: "touch",
    });

    expect(await screen.findByRole("menuitem", { name: "Open" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("menuitem", { name: "Rename" }));

    expect(await screen.findByRole("dialog", { name: "Rename folder" })).toBeInTheDocument();
    expect(onOpenCollection).not.toHaveBeenCalled();
  });

  it("keeps focused folder rename on F2 as the keyboard action path", async () => {
    const onOpenCollection = vi.fn();
    const onRenameCollection = vi.fn().mockResolvedValue(undefined);
    render(
      <ResourceBrowser
        {...baseProps}
        resourceCollections={[nphFolder]}
        onOpenCollection={onOpenCollection}
        onRenameCollection={onRenameCollection}
      />
    );

    expect(namesOf("button", screen.getByRole("group", { name: "Resource folders" }))).toEqual([
      "Open folder NPH review folder",
    ]);

    fireEvent.keyDown(screen.getByRole("button", { name: "Open folder NPH review folder" }), {
      key: "F2",
    });

    expect(await screen.findByRole("dialog", { name: "Rename folder" })).toBeInTheDocument();
    expect(onOpenCollection).not.toHaveBeenCalled();
    expect(onRenameCollection).not.toHaveBeenCalled();
  });

  it("moves a focused folder to trash with the Delete file-manager shortcut", async () => {
    const onOpenCollection = vi.fn();
    const onDeleteCollection = vi.fn().mockResolvedValue(undefined);
    render(
      <ResourceBrowser
        {...baseProps}
        resourceCollections={[nphFolder]}
        onOpenCollection={onOpenCollection}
        onDeleteCollection={onDeleteCollection}
      />
    );

    fireEvent.keyDown(screen.getByRole("button", { name: "Open folder NPH review folder" }), {
      key: "Delete",
    });

    await waitFor(() => {
      expect(onDeleteCollection).toHaveBeenCalledWith(nphFolder);
    });
    expect(onOpenCollection).not.toHaveBeenCalled();
  });

  it("surfaces deleted folders with restore lifecycle controls", () => {
    const onOpenCollection = vi.fn();
    const onRestoreCollection = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[deletedFileResource]}
        totalCount={1}
        statusFilter="deleted"
        resourceCollections={[deletedNphFolder]}
        onOpenCollection={onOpenCollection}
        onRestoreCollection={onRestoreCollection}
      />
    );

    const deletedFolders = screen.getByLabelText("Deleted resource folders");
    expect(deletedFolders).toHaveTextContent("NPH review folder");
    expect(deletedFolders).toHaveTextContent("7 items");
    expect(
      screen.queryByRole("button", { name: "Open folder NPH review folder" })
    ).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Restore folder NPH review folder" }));

    expect(onRestoreCollection).toHaveBeenCalledWith(deletedNphFolder);
    expect(onOpenCollection).not.toHaveBeenCalled();
  });

  it("shows active folder context and returns to all resources", () => {
    const onClearActiveCollection = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        activeResourceCollection={nphFolder}
        onClearActiveCollection={onClearActiveCollection}
      />
    );

    expect(screen.getByLabelText("Active folder")).toHaveTextContent("NPH review folder");
    const path = screen.getByRole("navigation", { name: "Folder path" });
    expect(path).toHaveTextContent(/^All resourcesNPH review folder$/);
    expect(within(path).getByText("NPH review folder").closest("[aria-current=page]")).not.toBeNull();
    // The path already says where you are, so the count is only a count.
    expect(screen.getByText("2 items")).toBeInTheDocument();
    expect(namesOf("button", screen.getByRole("group", { name: "Active folder" }))).toEqual(["All resources", "Leave folder NPH review folder"]);

    const activeFolderButton = screen.getByRole("button", {
      name: "Leave folder NPH review folder",
    });
    expect(activeFolderButton).toHaveTextContent("NPH review folder");

    fireEvent.click(activeFolderButton);

    expect(onClearActiveCollection).toHaveBeenCalledTimes(1);
    onClearActiveCollection.mockClear();

    fireEvent.click(screen.getByRole("button", { name: "All resources" }));

    expect(onClearActiveCollection).toHaveBeenCalledTimes(1);
  });

  it("moves up to the parent folder from the active folder crumb when nested", () => {
    const parentFolder: ResourceCollectionRecord = {
      ...nphFolder,
      collection_id: "collection_parent",
      name: "Parent folder",
      resource_count: 3,
    };
    const nestedFolder: ResourceCollectionRecord = {
      ...nphFolder,
      collection_id: "collection_nested",
      name: "Nested folder",
      parent_collection_id: parentFolder.collection_id,
      resource_count: 2,
    };
    const onClearActiveCollection = vi.fn();
    const onOpenCollection = vi.fn();

    render(
      <ResourceBrowser
        {...baseProps}
        activeResourceCollection={nestedFolder}
        resourceCollections={[parentFolder, nestedFolder]}
        onClearActiveCollection={onClearActiveCollection}
        onOpenCollection={onOpenCollection}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: "Go up from folder Nested folder" }));

    expect(onOpenCollection).toHaveBeenCalledWith(parentFolder);
    expect(onClearActiveCollection).not.toHaveBeenCalled();
  });

  it("keeps active-folder actions in the context menu without a visible folder three-dot button", async () => {
    const onRenameCollection = vi.fn().mockResolvedValue(undefined);
    const onDeleteCollection = vi.fn().mockResolvedValue(undefined);
    render(
      <ResourceBrowser
        {...baseProps}
        activeResourceCollection={nphFolder}
        onClearActiveCollection={vi.fn()}
        onRenameCollection={onRenameCollection}
        onDeleteCollection={onDeleteCollection}
      />
    );

    expect(namesOf("button", screen.getByRole("group", { name: "Active folder" }))).toEqual(["All resources", "Leave folder NPH review folder"]);

    fireEvent.contextMenu(screen.getByLabelText("Active folder"));
    expect(namesOf("menuitem", await screen.findByRole("menu"))).toEqual([
      "Rename",
      "Move folder to trash",
    ]);
    fireEvent.click(screen.getByRole("menuitem", { name: "Move folder to trash" }));

    await waitFor(() => {
      expect(onDeleteCollection).toHaveBeenCalledWith(nphFolder);
    });
  });

  it("moves the active folder to trash with the Backspace file-manager shortcut", async () => {
    const onDeleteCollection = vi.fn().mockResolvedValue(undefined);
    render(
      <ResourceBrowser
        {...baseProps}
        activeResourceCollection={nphFolder}
        onClearActiveCollection={vi.fn()}
        onDeleteCollection={onDeleteCollection}
      />
    );

    const activeFolder = screen.getByLabelText("Active folder");
    expect(activeFolder).toHaveAttribute("tabindex", "0");

    fireEvent.keyDown(activeFolder, { key: "Backspace" });

    await waitFor(() => {
      expect(onDeleteCollection).toHaveBeenCalledWith(nphFolder);
    });
  });

  it("opens active-folder actions from a touch long press", async () => {
    const onRenameCollection = vi.fn().mockResolvedValue(undefined);
    render(
      <ResourceBrowser
        {...baseProps}
        activeResourceCollection={nphFolder}
        onClearActiveCollection={vi.fn()}
        onRenameCollection={onRenameCollection}
      />
    );

    const activeFolder = screen.getByLabelText("Active folder");
    expect(screen.queryByRole("menuitem", { name: "Rename" })).not.toBeInTheDocument();

    fireEvent.pointerDown(activeFolder, {
      button: 0,
      ctrlKey: false,
      pointerType: "touch",
    });
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 850));
    });
    fireEvent.pointerUp(activeFolder, {
      button: 0,
      ctrlKey: false,
      pointerType: "touch",
    });

    expect(await screen.findByRole("menuitem", { name: "Rename" })).toBeInTheDocument();
    expect(screen.queryByRole("menuitem", { name: "Open" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("menuitem", { name: "Rename" }));

    expect(await screen.findByRole("dialog", { name: "Rename folder" })).toBeInTheDocument();
  });

  it("keeps active folder advanced workflows out of the default folder view", () => {
    const onCreateResourceCollectionShareGrants = vi.fn().mockResolvedValue([
      { ...charlieShareGrant, resource_id: "file_image" },
      { ...charlieShareGrant, grant_id: "grant_folder_volume", resource_id: "file_volume" },
    ]);
    render(
      <ResourceBrowser
        {...baseProps}
        activeResourceCollection={nphFolder}
        onCreateResourceCollectionShareGrants={onCreateResourceCollectionShareGrants}
      />
    );

    expect(screen.getByLabelText("Active folder")).toHaveTextContent("NPH review folder");
    expect(namesOf("button", screen.getByRole("group", { name: "Active folder" }))).toEqual([]);
    expect(namesOf("button")).toEqual(["New", "Filters", "Refresh resources"]);
    expect(screen.queryAllByRole("dialog")).toEqual([]);
    expect(onCreateResourceCollectionShareGrants).not.toHaveBeenCalled();
  });

  it("shares a folder from the folder context menu without adding a visible folder toolbar", async () => {
    const onCreateResourceCollectionShareGrants = vi.fn().mockResolvedValue([
      { ...charlieShareGrant, resource_id: "file_image" },
      { ...charlieShareGrant, grant_id: "grant_folder_volume", resource_id: "file_volume" },
    ]);
    render(
      <ResourceBrowser
        {...baseProps}
        resourceCollections={[nphFolder]}
        onOpenCollection={vi.fn()}
        onCreateResourceCollectionShareGrants={onCreateResourceCollectionShareGrants}
      />
    );

    expect(screen.queryByRole("button", { name: "Share folder" })).not.toBeInTheDocument();

    fireEvent.contextMenu(screen.getByRole("button", { name: "Open folder NPH review folder" }));
    fireEvent.click(await screen.findByRole("menuitem", { name: "Share" }));

    const dialog = await screen.findByRole("dialog", { name: "Share NPH review folder" });
    expect(dialog).toHaveTextContent("Add a person or team that can read every resource in this folder.");

    fireEvent.change(within(dialog).getByLabelText("Person or user ID"), {
      target: { value: " charlie " },
    });
    fireEvent.change(within(dialog).getByLabelText("Team or organization ID"), {
      target: { value: " org-c " },
    });
    fireEvent.click(within(dialog).getByRole("button", { name: "Share folder" }));

    await waitFor(() => {
      expect(onCreateResourceCollectionShareGrants).toHaveBeenCalledWith(nphFolder, {
        granteeUserId: "charlie",
        granteeOrgId: "org-c",
        role: "read",
      });
    });
    await waitFor(() => {
      expect(screen.queryByRole("dialog", { name: "Share NPH review folder" })).not.toBeInTheDocument();
    });
  });

  it.each(["private", "shared"])("retries failed folder access reads before reporting %s access", async (access) => {
    let resolveRetry!: (grants: ResourceCollectionShareGrantRecord[]) => void;
    const onLoadCollectionShareGrants = vi.fn()
      .mockRejectedValueOnce(new Error("Service unavailable"))
      .mockImplementationOnce(() => new Promise<ResourceCollectionShareGrantRecord[]>((resolve) => {
        resolveRetry = resolve;
      }));
    render(
      <ResourceBrowser
        {...baseProps}
        resourceCollections={[nphFolder]}
        onOpenCollection={vi.fn()}
        onLoadCollectionShareGrants={onLoadCollectionShareGrants}
        onCreateResourceCollectionShareGrants={vi.fn()}
      />
    );
    fireEvent.contextMenu(screen.getByRole("button", { name: "Open folder NPH review folder" }));
    fireEvent.click(await screen.findByRole("menuitem", { name: "Share" }));
    const dialog = await screen.findByRole("dialog", { name: "Share NPH review folder" });

    expect(await within(dialog).findByRole("alert")).toHaveTextContent("The list of who has access didn’t load.");
    expect(within(dialog).queryByText("Only you")).not.toBeInTheDocument();
    fireEvent.click(within(dialog).getByRole("button", { name: "Try again" }));
    expect(await within(dialog).findByText("Loading who has access")).toBeInTheDocument();
    expect(within(dialog).queryByText("Only you")).not.toBeInTheDocument();

    const grant: ResourceCollectionShareGrantRecord = {
      ...activeShareGrant,
      collection_id: nphFolder.collection_id,
    };
    await act(async () => resolveRetry(access === "shared" ? [grant] : []));
    expect(await within(dialog).findByText(access === "shared" ? "bob" : "Only you")).toBeInTheDocument();
    expect(within(dialog).queryByRole("alert")).not.toBeInTheDocument();
    expect(onLoadCollectionShareGrants).toHaveBeenCalledTimes(2);
    expect(onLoadCollectionShareGrants).toHaveBeenLastCalledWith(nphFolder);
  });

  it("does not let a dismissed folder access failure replace a reopened result", async () => {
    let rejectDismissed!: (error: Error) => void;
    const onLoadCollectionShareGrants = vi.fn()
      .mockImplementationOnce(() => new Promise<ResourceCollectionShareGrantRecord[]>((_resolve, reject) => {
        rejectDismissed = reject;
      }))
      .mockResolvedValueOnce([{ ...activeShareGrant, collection_id: nphFolder.collection_id }]);
    render(
      <ResourceBrowser
        {...baseProps}
        resourceCollections={[nphFolder]}
        onOpenCollection={vi.fn()}
        onLoadCollectionShareGrants={onLoadCollectionShareGrants}
        onCreateResourceCollectionShareGrants={vi.fn()}
      />
    );
    const openShare = async () => {
      fireEvent.contextMenu(screen.getByRole("button", { name: "Open folder NPH review folder" }));
      fireEvent.click(await screen.findByRole("menuitem", { name: "Share" }));
      return screen.findByRole("dialog", { name: "Share NPH review folder" });
    };
    const dismissed = await openShare();
    expect(await within(dismissed).findByText("Loading who has access")).toBeInTheDocument();
    fireEvent.click(within(dismissed).getByRole("button", { name: "Close" }));
    await waitFor(() => expect(dismissed).not.toBeInTheDocument());
    const reopened = await openShare();
    expect(await within(reopened).findByText("bob")).toBeInTheDocument();
    await act(async () => rejectDismissed(new Error("Late failure")));
    expect(within(reopened).getByText("bob")).toBeInTheDocument();
    expect(within(reopened).queryByRole("alert")).not.toBeInTheDocument();
    expect(within(reopened).queryByText("Only you")).not.toBeInTheDocument();
  });

  it("shows fixed-card skeletons while loading", () => {
    render(<ResourceBrowser {...baseProps} resources={[]} totalCount={0} loading />);

    expect(document.querySelector('[data-slot="resource-loading"]')).toHaveAttribute(
      "aria-busy",
      "true"
    );
    expect(document.querySelectorAll('[data-slot="resource-skeleton"]')).toHaveLength(8);
    // Nothing is known yet, so nothing is counted and nothing is called empty.
    expect(screen.queryByText(/items?$/)).toBeNull();
    expect(screen.queryByText("No resources yet")).toBeNull();
  });

  it("requests the next page when the load sentinel scrolls into view", () => {
    let observerCallback: IntersectionObserverCallback | null = null;
    class MockIntersectionObserver implements IntersectionObserver {
      readonly root = null;
      readonly rootMargin = "";
      readonly scrollMargin = "";
      readonly thresholds = [];
      disconnect = vi.fn();
      observe = vi.fn();
      takeRecords = vi.fn(() => []);
      unobserve = vi.fn();

      constructor(callback: IntersectionObserverCallback) {
        observerCallback = callback;
      }
    }
    vi.stubGlobal("IntersectionObserver", MockIntersectionObserver);
    const onLoadMore = vi.fn();

    render(
      <ResourceBrowser
        {...baseProps}
        totalCount={10}
        hasMore
        onLoadMore={onLoadMore}
      />
    );

    act(() => {
      observerCallback?.([{ isIntersecting: true } as IntersectionObserverEntry], {} as IntersectionObserver);
    });

    expect(onLoadMore).toHaveBeenCalledTimes(1);
  });
});

describe("share target picker", () => {
  beforeEach(() => {
    Element.prototype.scrollIntoView = vi.fn();
    vi.stubGlobal(
      "matchMedia",
      vi.fn(() => ({
        matches: false,
        media: "(max-width: 720px)",
        onchange: null,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        addListener: vi.fn(),
        removeListener: vi.fn(),
        dispatchEvent: vi.fn(),
      }))
    );
  });

  it("replaces free-text grantee ids with picked targets, org row included", async () => {
    const onSearchShareTargets = vi.fn(async () => [
      {
        kind: "org",
        grantee_org_id: "org-lab",
        label: "Everyone in your organization",
        detail: "org-lab",
      },
      { kind: "user", grantee_user_id: "workos:bob", label: "Bob", detail: "bob@lab.edu" },
    ]);
    const onCreateResourceShareGrant = vi.fn(async () => ({
      grant_id: "grant_1",
      resource_id: "file_image",
      owner_user_id: "me",
      role: "read",
      status: "active",
      created_at: "2026-07-15T00:00:00Z",
      updated_at: "2026-07-15T00:00:00Z",
    }));
    render(
      <ResourceBrowser
        {...baseProps}
        onSearchShareTargets={onSearchShareTargets}
        onLoadResourceShareGrants={vi.fn(async () => [])}
        onCreateResourceShareGrant={onCreateResourceShareGrant}
        onRevokeResourceShareGrant={vi.fn()}
      />
    );
    const card = getResourceName("prairie-cell-image.png").closest("article");
    fireEvent.contextMenu(card as HTMLElement);
    fireEvent.click(await screen.findByText("Share"));

    // Free-text id inputs are gone; the picker search is present.
    expect(screen.queryByLabelText("Person or user ID")).toBeNull();
    const search = await screen.findByPlaceholderText("Search people in your organization");
    expect(search).toBeInTheDocument();

    const orgRow = await screen.findByText("Everyone in your organization");
    fireEvent.click(orgRow);
    await waitFor(() =>
      expect(screen.getByTestId("resource-share-picked")).toHaveTextContent(
        "Everyone in your organization"
      )
    );
  });
});

describe("date section eyebrows", () => {
  const todayResource: ResourceRecord = {
    ...imageResource,
    file_id: "file_section_today",
    original_name: "today-scan.tif",
    created_at: new Date().toISOString(),
  };
  const olderResource: ResourceRecord = {
    ...fileResource,
    file_id: "file_section_older",
    original_name: "older-scan.nii",
    created_at: "2025-12-20T10:00:00Z",
  };

  it("labels the card grid with calendar sections when browsing", () => {
    render(
      <ResourceBrowser {...baseProps} resources={[todayResource, olderResource]} />
    );
    expect(screen.getByText("Today")).toBeInTheDocument();
    expect(screen.getByText("December 2025")).toBeInTheDocument();
  });

  it("suppresses section labels while a search query is active", () => {
    render(
      <ResourceBrowser
        {...baseProps}
        query="scan"
        resources={[todayResource, olderResource]}
      />
    );
    expect(screen.queryByText("Today")).toBeNull();
  });

  it("suppresses a lone section — one bucket labels nothing", () => {
    render(<ResourceBrowser {...baseProps} resources={[todayResource]} />);
    expect(screen.queryByText("Today")).toBeNull();
  });
});

describe("pasted-file humanized titles", () => {
  it("swaps the machine filename for a content-derived title once the head arrives", async () => {
    const pastedResource: ResourceRecord = {
      ...fileResource,
      file_id: "file_pasted_title",
      original_name: "pasted-2026-08-29-004747-474.txt",
      content_type: "text/plain",
      created_at: new Date().toISOString(),
    };
    const quickPeekFetch = vi.fn().mockResolvedValue({
      file_id: "file_pasted_title",
      original_name: "pasted-2026-08-29-004747-474.txt",
      content_type: "text/plain",
      format: "text",
      total_size_bytes: 96,
      offset: 0,
      returned_bytes: 96,
      next_offset: 96,
      truncated: false,
      encoding: "utf-8",
      eol: "lf",
      line_count: 2,
      approx_total_lines: 2,
      text: "The **main result is correct**, but see item 3.\nsecond line",
    });
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[pastedResource]}
        quickPeekFetch={quickPeekFetch}
      />
    );
    await waitFor(() =>
      expect(
        screen.getAllByText(/The main result is correct, but see item 3\./).length
      ).toBeGreaterThan(0)
    );
    // The real filename stays reachable on hover (the name element's title).
    expect(screen.getByTitle("pasted-2026-08-29-004747-474.txt")).toHaveAttribute(
      "data-slot",
      "resource-name"
    );
  });

  it("keeps the filename for ordinary uploads", () => {
    render(<ResourceBrowser {...baseProps} />);
    expect(getResourceName(imageResource.original_name)).toHaveAttribute(
      "title",
      imageResource.original_name
    );
  });
});

describe("search match emphasis", () => {
  it("marks the matched substring in resource names", () => {
    render(
      <ResourceBrowser {...baseProps} query="supplement" resources={[publicResource]} />
    );
    const marks = document.querySelectorAll('mark[data-slot="name-match"]');
    expect(marks).toHaveLength(1);
    expect(marks[0].textContent).toBe("supplement");
  });

  it("renders plain names when the query does not match", () => {
    render(<ResourceBrowser {...baseProps} query="zzz-no-match" />);
    expect(document.querySelector("mark")).toBeNull();
  });
});

describe("the Resources screen", () => {
  beforeEach(() => {
    clearStoredResourceViewMode();
    Element.prototype.scrollIntoView = vi.fn();
    vi.stubGlobal(
      "IntersectionObserver",
      class {
        observe = vi.fn();
        unobserve = vi.fn();
        disconnect = vi.fn();
        takeRecords = vi.fn(() => []);
      }
    );
    vi.stubGlobal(
      "matchMedia",
      vi.fn(() => ({
        matches: false,
        media: "",
        onchange: null,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        addListener: vi.fn(),
        removeListener: vi.fn(),
        dispatchEvent: vi.fn(),
      }))
    );
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    clearStoredResourceViewMode();
  });

  const select = (name: string): void => {
    fireEvent.click(screen.getByRole("checkbox", { name: `Select ${name}` }));
  };

  it("counts what the list holds, not what has been fetched, and counts it once", () => {
    const { rerender } = render(<ResourceBrowser {...baseProps} totalCount={1_240} hasMore />);
    expect(screen.getByText("1,240 items")).toBeInTheDocument();
    expect(screen.queryByText(/\bof\b/)).toBeNull();

    rerender(<ResourceBrowser {...baseProps} resources={[imageResource]} totalCount={1} />);
    expect(screen.getByText("1 item")).toBeInTheDocument();
    expect(screen.queryByText(/end of results/i)).toBeNull();
  });

  it("says a file in two lines: its name, then its type, size and day", () => {
    const addedThisYear = new Date(new Date().getFullYear(), 5, 2, 12).toISOString();
    render(
      <ResourceBrowser {...baseProps} resources={[{ ...imageResource, created_at: addedThisYear }]} />
    );
    const meta = tiles()[0].querySelector('[data-slot="resource-tile-meta"]');
    expect(meta?.children).toHaveLength(2);
    expect(meta?.children[0].textContent).toBe("prairie-cell-image.png");
    expect(meta?.children[1].textContent).toBe("Image · 152 KB · Jun 2");
  });

  it("cuts a long name in the middle and keeps the end, where files differ", () => {
    const name = "review-import-demo-with-a-long-name-tile_0007.jpg";
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[{ ...imageResource, original_name: name }]}
        onDeleteSelectedResources={vi.fn()}
      />
    );
    const parts = getResourceName(name).querySelectorAll('[data-slot="middle-truncate"] > span');
    expect(Array.from(parts, (part) => part.textContent)).toEqual([
      "review-import-demo-with-a-long-name-",
      "tile_0007.jpg",
    ]);
    // Drawn in two, said as one.
    expect(screen.getByRole("checkbox", { name: `Select ${name}` })).toBeInTheDocument();
    expect(getResourceName(name)).toHaveAttribute("title", name);
  });

  it("marks what a search found across the cut", () => {
    render(
      <ResourceBrowser
        {...baseProps}
        query="0001_tile"
        resources={[{ ...imageResource, original_name: "a-long-review-name-0001_tile_07.jpg" }]}
      />
    );
    const found = Array.from(
      document.querySelectorAll('mark[data-slot="name-match"]'),
      (mark) => mark.textContent
    ).join("");
    expect(found).toBe("0001_tile");
  });

  it("names the type in the picture's place only when there is no picture", () => {
    render(<ResourceBrowser {...baseProps} />);
    const preview = (name: string): HTMLElement | null =>
      screen
        .getByLabelText(`Resource ${name}`)
        .querySelector<HTMLElement>('[data-slot="resource-tile-preview"]');
    expect(preview("prairie-cell-image.png")).toHaveTextContent(/^$/);
    expect(preview("NPH_shunt_002_70yo.nii.gz")).toHaveTextContent(/^NIfTI$/);
  });

  it("shows two tags and keeps the rest one press away", async () => {
    const onTagFilterChange = vi.fn();
    const onOpenResource = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[{ ...fileResource, tags: ["Dapi", "Plate 7", "Fixed", "Week 3"] }]}
        onTagFilterChange={onTagFilterChange}
        onOpenResource={onOpenResource}
      />
    );
    const tags = screen.getByRole("group", { name: "Tags for NPH_shunt_002_70yo.nii.gz" });
    expect(within(tags).getAllByRole("button").map((button) => button.textContent)).toEqual([
      "Dapi",
      "Plate 7",
      "+2",
    ]);
    fireEvent.pointerDown(
      within(tags).getByRole("button", { name: "2 more tags for NPH_shunt_002_70yo.nii.gz" }),
      { button: 0, ctrlKey: false, pointerType: "mouse" }
    );
    fireEvent.click(await screen.findByRole("menuitem", { name: "Week 3" }));
    expect(onTagFilterChange).toHaveBeenCalledWith("Week 3");
    // The menu is drawn elsewhere on the page, and a click in it is not a click on the tile.
    expect(onOpenResource).not.toHaveBeenCalled();
  });

  it("puts the selection's count and actions where the search was, and Escape brings it back", () => {
    render(<ResourceBrowser {...baseProps} onDeleteSelectedResources={vi.fn()} />);
    expect(document.querySelectorAll('[data-slot="screen-toolbar"]')).toHaveLength(1);

    select("prairie-cell-image.png");
    expect(screen.queryByRole("searchbox")).toBeNull();
    expect(screen.queryByRole("button", { name: /^Filters/ })).toBeNull();
    const bar = screen.getByRole("toolbar", { name: "Bulk resource actions" });
    expect(within(bar).getByRole("status")).toHaveTextContent(/^1 selected$/);
    expect(document.querySelectorAll('[data-slot="screen-toolbar"]')).toHaveLength(1);
    expect(tiles()[0]).toHaveAttribute("data-selected", "true");
    // Every checkbox shows while something is selected.
    expect(tiles()[1].closest('[data-slot="resource-tiles"]')).toHaveAttribute(
      "data-selecting",
      "true"
    );

    fireEvent.keyDown(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" }), {
      key: "Escape",
    });
    expect(screen.queryByRole("toolbar", { name: "Bulk resource actions" })).toBeNull();
    expect(screen.getByRole("searchbox", { name: "Search resources" })).toBeInTheDocument();
    expect(tiles()[0]).not.toHaveAttribute("data-selected");
  });

  it("clears a selection from anywhere, and hands the keyboard on when the bar goes", () => {
    render(<ResourceBrowser {...baseProps} onDeleteSelectedResources={vi.fn()} />);
    select("prairie-cell-image.png");
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect(screen.queryByText("1 selected")).toBeNull();

    select("prairie-cell-image.png");
    const clear = screen.getByRole("button", { name: "Clear" });
    clear.focus();
    fireEvent.keyDown(clear, { key: "Escape" });
    expect(screen.queryByText("1 selected")).toBeNull();
    // Where Clear puts it too.
    expect(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" })).toHaveFocus();
  });

  /** What the app does to the list for a new question: it empties, and comes back as other elements. */
  const reload = (
    rerender: (ui: ReactElement) => void,
    props: ComponentProps<typeof ResourceBrowser>
  ): void => {
    rerender(<ResourceBrowser {...props} resources={[]} loading />);
    rerender(<ResourceBrowser {...props} />);
  };

  const refused = (message: string): Mock => vi.fn().mockRejectedValue(new Error(message));

  it("keeps the keyboard on a file while the list comes in again", () => {
    const props = {
      ...baseProps,
      resources: [imageResource, { ...fileResource, tags: ["Dapi"] }],
      onTagFilterChange: vi.fn(),
    };
    const { rerender } = render(<ResourceBrowser {...props} />);
    screen.getByRole("button", { name: "Filter by tag Dapi" }).focus();
    rerender(<ResourceBrowser {...props} resources={[]} loading tagFilter="Dapi" />);
    expect(document.querySelector(".resource-browser")).toHaveFocus();
    rerender(<ResourceBrowser {...props} tagFilter="Dapi" />);
    expect(screen.getByLabelText("Resource NPH_shunt_002_70yo.nii.gz")).toHaveFocus();

    // The filter's own button goes, and no file has a claim to the keyboard.
    screen.getByRole("button", { name: "Clear tag filter Dapi" }).focus();
    reload(rerender, props);
    expect(document.querySelector(".resource-browser")).toHaveFocus();
  });

  it("does not take the keyboard back from where it went while the list was away", () => {
    const { rerender } = render(<ResourceBrowser {...baseProps} />);
    screen.getByLabelText("Resource prairie-cell-image.png").focus();
    rerender(<ResourceBrowser {...baseProps} resources={[]} loading />);
    const search = screen.getByRole("searchbox", { name: "Search resources" });
    search.focus();
    rerender(<ResourceBrowser {...baseProps} />);
    expect(search).toHaveFocus();
  });

  it("goes back to the file a menu's tag was picked on", async () => {
    const props = {
      ...baseProps,
      resources: [{ ...fileResource, tags: ["Dapi", "Plate 7", "Fixed"] }],
      onTagFilterChange: vi.fn(),
    };
    const { rerender } = render(<ResourceBrowser {...props} />);
    fireEvent.pointerDown(screen.getByRole("button", { name: /^1 more tag for/ }), {
      button: 0,
      ctrlKey: false,
      pointerType: "mouse",
    });
    fireEvent.click(await screen.findByRole("menuitem", { name: "Fixed" }));
    reload(rerender, props);
    await waitFor(() =>
      expect(screen.getByLabelText("Resource NPH_shunt_002_70yo.nii.gz")).toHaveFocus()
    );
  });

  it("gives the keyboard back to a file after its name was changed, or was not", async () => {
    const props = { ...baseProps, onRenameResource: vi.fn().mockResolvedValue(undefined) };
    const { rerender } = render(<ResourceBrowser {...props} />);
    const rename = async (): Promise<HTMLElement> => {
      const file = screen.getByLabelText("Resource prairie-cell-image.png");
      file.focus();
      fireEvent.keyDown(file, { key: "F2" });
      const dialog = await screen.findByRole("dialog", { name: "Rename resource" });
      expect(within(dialog).getByRole("textbox", { name: "Name" })).toHaveFocus();
      return dialog;
    };
    fireEvent.keyDown(await rename(), { key: "Escape" });
    await waitFor(() =>
      expect(screen.getByLabelText("Resource prairie-cell-image.png")).toHaveFocus()
    );

    const dialog = await rename();
    fireEvent.change(within(dialog).getByRole("textbox"), { target: { value: "cells.png" } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Rename" }));
    await waitFor(() => expect(props.onRenameResource).toHaveBeenCalled());
    reload(rerender, { ...props, resources: [{ ...imageResource, original_name: "cells.png" }] });
    await waitFor(() => expect(screen.getByLabelText("Resource cells.png")).toHaveFocus());
  });

  it("puts the keyboard back in the field when a name is refused", async () => {
    render(
      <ResourceBrowser
        {...baseProps}
        onRenameResource={refused("a file with this name already exists")}
      />
    );
    const file = screen.getByLabelText("Resource prairie-cell-image.png");
    fireEvent.keyDown(file, { key: "F2" });
    const dialog = await screen.findByRole("dialog", { name: "Rename resource" });
    const field = within(dialog).getByRole("textbox", { name: "Name" });
    fireEvent.change(field, { target: { value: "taken.png" } });
    const save = within(dialog).getByRole("button", { name: "Rename" });
    save.focus();
    fireEvent.click(save);
    expect(await within(dialog).findByText("A file with this name already exists.")).toBeInTheDocument();
    expect(field).toHaveFocus();
  });

  it("puts the keyboard on the folder that was opened from its menu", async () => {
    const props = {
      ...baseProps,
      resourceCollections: [nphFolder],
      onOpenCollection: vi.fn(),
      onClearActiveCollection: vi.fn(),
    };
    const { rerender } = render(<ResourceBrowser {...props} />);
    fireEvent.contextMenu(screen.getByRole("button", { name: "Open folder NPH review folder" }));
    fireEvent.click(await screen.findByRole("menuitem", { name: "Open" }));
    expect(props.onOpenCollection).toHaveBeenCalledWith(nphFolder);
    rerender(<ResourceBrowser {...props} activeResourceCollection={nphFolder} loading />);
    await waitFor(() =>
      expect(screen.getByRole("button", { name: "Leave folder NPH review folder" })).toHaveFocus()
    );
  });

  it("keeps the keyboard on the screen when Try again and Dismiss go away", () => {
    const failed = { ...baseProps, resources: [], totalCount: 0, error: "Failed to fetch", loadFailed: true };
    const { rerender } = render(<ResourceBrowser {...failed} />);
    screen.getByRole("button", { name: "Try again" }).focus();
    rerender(<ResourceBrowser {...baseProps} resources={[]} loading />);
    expect(document.querySelector(".resource-browser")).toHaveFocus();

    rerender(<ResourceBrowser {...baseProps} error="that file is in use" onDismissError={vi.fn()} />);
    screen.getByRole("button", { name: "Dismiss" }).focus();
    rerender(<ResourceBrowser {...baseProps} />);
    expect(document.querySelector(".resource-browser")).toHaveFocus();
  });

  it("goes to the search after Clear search, but does not open a phone's keyboard for a tap", () => {
    const props = { ...baseProps, resources: [], totalCount: 0, query: "hippocampus" };
    const clearSearch = (): void => {
      const step = document.querySelector<HTMLElement>('[data-slot="empty-state"] button')!;
      step.focus();
      fireEvent.click(step);
    };
    render(<ResourceBrowser {...props} />);
    const search = screen.getByRole("searchbox", { name: "Search resources" });
    clearSearch();
    expect(search).toHaveFocus();

    document.documentElement.dataset.focusSource = "pointer";
    try {
      clearSearch();
      expect(search).not.toHaveFocus();
    } finally {
      delete document.documentElement.dataset.focusSource;
    }
  });

  it("selects up to a checkbox pressed with Shift", () => {
    const resources = [1, 2, 3, 4].map((index) => ({
      ...imageResource,
      file_id: `file_${index}`,
      original_name: `scan-${index}.png`,
    }));
    render(<ResourceBrowser {...baseProps} resources={resources} onDeleteSelectedResources={vi.fn()} />);
    select("scan-1.png");
    fireEvent.click(screen.getByRole("checkbox", { name: "Select scan-3.png" }), { shiftKey: true });
    expect(screen.getByText("3 selected")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "Select scan-4.png" })).not.toBeChecked();
    select("scan-2.png");
    expect(screen.getByText("2 selected")).toBeInTheDocument();
  });

  it("keeps what was picked when moving it to trash is called off", async () => {
    let answer: (moved: boolean) => void = () => {};
    const onDeleteSelectedResources = vi.fn(
      () => new Promise<boolean>((resolve) => (answer = resolve))
    );
    render(
      <ResourceBrowser {...baseProps} onDeleteSelectedResources={onDeleteSelectedResources} />
    );
    select("prairie-cell-image.png");
    const trash = screen.getByRole("button", { name: "Move to trash" });
    fireEvent.click(trash);
    // While it is asked the button is still there to come back to.
    expect(trash).toBeEnabled();
    await act(async () => answer(false));
    expect(screen.getByText("1 selected")).toBeInTheDocument();

    fireEvent.click(trash);
    await act(async () => answer(true));
    expect(screen.queryByText("1 selected")).toBeNull();
    expect(onDeleteSelectedResources).toHaveBeenCalledTimes(2);
  });

  it("keeps what was picked while the files before it were on their way to trash", async () => {
    let answer: (moved: boolean) => void = () => {};
    render(
      <ResourceBrowser
        {...baseProps}
        onDeleteSelectedResources={() => new Promise<boolean>((resolve) => (answer = resolve))}
      />
    );
    select("prairie-cell-image.png");
    fireEvent.click(screen.getByRole("button", { name: "Move to trash" }));
    select(fileResource.original_name);
    await act(async () => answer(true));
    expect(screen.getByRole("checkbox", { name: "Select prairie-cell-image.png" })).not.toBeChecked();
    expect(screen.getByRole("checkbox", { name: `Select ${fileResource.original_name}` })).toBeChecked();
  });

  it("keeps the pick and the keyboard when files are not restored", async () => {
    let answer: (restored: boolean) => void = () => {};
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[deletedFileResource]}
        statusFilter="deleted"
        onRestoreSelectedResources={() => new Promise<boolean>((resolve) => (answer = resolve))}
      />
    );
    select(deletedFileResource.original_name);
    // Nothing has the keyboard while it runs: a browser drops it from the button, which is off.
    fireEvent.click(screen.getByRole("button", { name: "Restore" }));
    expect(document.body).toHaveFocus();
    await act(async () => answer(false));
    expect(screen.getByText("1 selected")).toBeInTheDocument();
    expect(document.querySelector(".resource-browser")).toHaveFocus();
  });

  it("does not scroll back to a row that was scrolled out of a long table", () => {
    const resources = Array.from({ length: 250 }, (_, index) => ({
      ...fileResource,
      file_id: `file_${index}`,
      original_name: `volume_${index}.nii.gz`,
    }));
    localStorage.setItem("bisque.resources.view_mode", "table");
    render(<ResourceBrowser {...baseProps} resources={resources} totalCount={250} />);
    const root = document.querySelector<HTMLElement>(".resource-browser")!;
    Object.defineProperty(root, "clientHeight", { value: 420, configurable: true });
    const scrollTo = (top: number): void => {
      Object.defineProperty(root, "scrollTop", { value: top, configurable: true });
      fireEvent.scroll(root);
    };
    screen.getByLabelText("Resource volume_0.nii.gz").focus();
    scrollTo(100 * 44);
    expect(screen.queryByLabelText("Resource volume_0.nii.gz")).toBeNull();
    expect(root).toHaveFocus();
    scrollTo(0);
    expect(screen.getByLabelText("Resource volume_0.nii.gz")).not.toHaveFocus();
  });

  it("says once that the rest of the list did not load, and waits to be asked", () => {
    const observed: Array<(entries: Array<{ isIntersecting: boolean }>) => void> = [];
    vi.stubGlobal(
      "IntersectionObserver",
      class {
        constructor(seen: (typeof observed)[number]) {
          observed.push(seen);
        }
        observe = vi.fn();
        disconnect = vi.fn();
      }
    );
    const props = { ...baseProps, totalCount: 10, hasMore: true, onLoadMore: vi.fn() };
    const { rerender } = render(<ResourceBrowser {...props} />);
    observed[observed.length - 1]([{ isIntersecting: true }]);
    expect(props.onLoadMore).toHaveBeenCalledTimes(1);
    const watchers = observed.length;

    rerender(<ResourceBrowser {...props} loadMoreFailed />);
    expect(observed).toHaveLength(watchers);
    expect(screen.getByRole("alert")).toHaveTextContent(/^The rest of the list didn’t load\.$/);
    expect(tiles()).toHaveLength(2);
    const again = screen.getByRole("button", { name: "Try again" });
    again.focus();
    fireEvent.click(again);
    expect(props.onLoadMore).toHaveBeenCalledTimes(2);

    // The keyboard stays on the button while the files come in, and goes to the last file with the last of them.
    rerender(<ResourceBrowser {...props} loadingMore />);
    expect(screen.getByRole("button", { name: "Loading…" })).toHaveFocus();
    fireEvent.click(screen.getByRole("button", { name: "Loading…" }));
    expect(props.onLoadMore).toHaveBeenCalledTimes(2);
    rerender(<ResourceBrowser {...baseProps} />);
    expect(screen.getByLabelText("Resource NPH_shunt_002_70yo.nii.gz")).toHaveFocus();
  });

  it("lets go of the drop highlight when files are dragged out, and only then", () => {
    render(
      <ResourceBrowser {...baseProps} resourceCollections={[nphFolder]} onOpenCollection={vi.fn()} />
    );
    const dataTransfer = createFileDropDataTransfer([new File(["x"], "a.png", { type: "image/png" })]);
    const leave = (from: Element, to: Element | null): void => {
      // jsdom has no drag events, so no `relatedTarget` on one either.
      const event = createEvent.dragLeave(from, { dataTransfer });
      Object.defineProperty(event, "relatedTarget", { value: to });
      fireEvent(from, event);
    };
    const area = document.querySelector<HTMLElement>('[data-slot="resource-content"]')!;
    const [first, second] = tiles();
    fireEvent.dragOver(first, { dataTransfer });
    expect(area).toHaveAttribute("data-file-drop-active", "true");
    leave(first, second);
    expect(area).toHaveAttribute("data-file-drop-active", "true");
    leave(second, null);
    expect(area).not.toHaveAttribute("data-file-drop-active");

    const folder = screen.getByRole("button", { name: "Open folder NPH review folder" });
    fireEvent.dragOver(folder, { dataTransfer });
    leave(folder, folder.firstElementChild);
    expect(folder).toHaveAttribute("data-drop-active", "true");
    leave(folder, null);
    expect(folder).not.toHaveAttribute("data-drop-active");
  });

  it("shows the end of a name in the upload list, where files differ", () => {
    render(
      <ResourceBrowser
        {...baseProps}
        uploadProgress={[
          {
            id: "upload-1",
            fileName: "flight-over-the-field-station-0007.csv",
            status: "uploading",
            totalBytes: 10,
            bytesVerified: 1,
          },
        ]}
      />
    );
    const uploads = screen.getByRole("region", { name: "Resource upload progress" });
    expect(
      Array.from(uploads.querySelectorAll('[data-slot="middle-truncate"] > span'), (part) => part.textContent)
    ).toEqual(["flight-over-the-field-station-", "0007.csv"]);
  });

  const openShareSheet = async (name: string): Promise<HTMLElement> => {
    fireEvent.contextMenu(screen.getByLabelText(`Resource ${name}`));
    fireEvent.click(await screen.findByRole("menuitem", { name: "Share" }));
    return screen.findByRole("dialog", { name: `Share ${name}` });
  };
  const sharing = {
    onLoadResourceShareGrants: vi.fn(),
    onCreateResourceShareGrant: vi.fn(),
    onRevokeResourceShareGrant: vi.fn(),
  };
  const publicGrant: ResourceShareGrantRecord = {
    grant_id: "grant_public",
    resource_id: "file_image",
    owner_user_id: "me",
    grantee_user_id: "__public__",
    role: "read",
    status: "active",
    created_at: "2026-07-15T12:00:00Z",
    updated_at: "2026-07-15T12:00:00Z",
  };

  it("keeps the share sheet, and what is in it, while the list behind it comes in again", async () => {
    const props = {
      ...baseProps,
      ...sharing,
      onLoadResourceShareGrants: vi.fn().mockResolvedValue([publicGrant]),
    };
    const { rerender } = render(<ResourceBrowser {...props} />);
    const sheet = await openShareSheet("prairie-cell-image.png");
    await within(sheet).findByText("Anyone on the platform");
    rerender(<ResourceBrowser {...props} resources={[]} loading />);
    expect(sheet).toBeInTheDocument();
    // Not in the first part of the new list, and still what the sheet is about.
    rerender(<ResourceBrowser {...props} resources={[fileResource]} />);
    expect(sheet).toBeInTheDocument();
    expect(within(sheet).getByText("Anyone on the platform")).toBeInTheDocument();
    expect(props.onLoadResourceShareGrants).toHaveBeenCalledTimes(1);

    rerender(<ResourceBrowser {...props} />);
    fireEvent.keyDown(sheet, { key: "Escape" });
    await waitFor(() =>
      expect(screen.getByLabelText("Resource prairie-cell-image.png")).toHaveFocus()
    );
  });

  it("says in words that a file is open to everyone", async () => {
    render(
      <ResourceBrowser
        {...baseProps}
        {...sharing}
        onLoadResourceShareGrants={vi.fn().mockResolvedValue([
          publicGrant,
          { ...publicGrant, grant_id: "grant_org", grantee_user_id: "", grantee_org_id: "Vision Lab" },
        ])}
      />
    );
    const sheet = await openShareSheet("prairie-cell-image.png");
    await within(sheet).findByText("Anyone on the platform");
    expect(within(sheet).getAllByRole("listitem").map((item) => item.textContent)).toEqual([
      "Anyone on the platformRead · Jul 15ActiveRevoke",
      "Everyone in Vision LabRead · Jul 15ActiveRevoke",
    ]);
    expect(
      within(sheet).getByRole("button", { name: "Revoke read access for Anyone on the platform" })
    ).toBeInTheDocument();
  });

  it("leaves out who has access when the server does not tell, and does not call it a failure", async () => {
    render(
      <ResourceBrowser
        {...baseProps}
        {...sharing}
        resources={[sharedWithMeResource]}
        onLoadResourceShareGrants={vi
          .fn()
          .mockRejectedValue(new ApiError("Request failed with status 404", 404, "not found"))}
      />
    );
    const sheet = await openShareSheet(sharedWithMeResource.original_name);
    await waitFor(() => expect(within(sheet).queryByText("People with access")).toBeNull());
    expect(within(sheet).queryByRole("alert")).toBeNull();
    expect(within(sheet).queryByText("Only you")).toBeNull();
  });

  it("says nothing about a file from the late answer for the one before it", async () => {
    const answers: Record<string, { ok: (grants: ResourceShareGrantRecord[]) => void; fail: (error: Error) => void }> = {};
    render(
      <ResourceBrowser
        {...baseProps}
        {...sharing}
        onLoadResourceShareGrants={(resource: ResourceRecord) =>
          new Promise<ResourceShareGrantRecord[]>((ok, fail) => {
            answers[resource.file_id] = { ok, fail };
          })
        }
      />
    );
    fireEvent.keyDown(await openShareSheet("prairie-cell-image.png"), { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    const sheet = await openShareSheet(fileResource.original_name);
    await act(async () => answers[imageResource.file_id].fail(new Error("Request failed with status 500")));
    expect(within(sheet).queryByRole("alert")).toBeNull();
    expect(within(sheet).getByText("Loading who has access")).toBeInTheDocument();
    await act(async () => answers[fileResource.file_id].ok([{ ...publicGrant, resource_id: fileResource.file_id }]));
    expect(within(sheet).getByText("Anyone on the platform")).toBeInTheDocument();
  });

  it("stays open while access is being taken away, so that a failure is seen", async () => {
    let fail: (error: Error) => void = () => {};
    render(
      <ResourceBrowser
        {...baseProps}
        {...sharing}
        onLoadResourceShareGrants={vi.fn().mockResolvedValue([publicGrant])}
        onRevokeResourceShareGrant={() => new Promise((_, reject) => (fail = reject))}
      />
    );
    const sheet = await openShareSheet("prairie-cell-image.png");
    fireEvent.click(
      await within(sheet).findByRole("button", { name: "Revoke read access for Anyone on the platform" })
    );
    fireEvent.keyDown(sheet, { key: "Escape" });
    expect(sheet).toBeInTheDocument();
    await act(async () => fail(new Error("The access was not taken away.")));
    expect(within(sheet).getByText("The access was not taken away.")).toBeInTheDocument();
    fireEvent.keyDown(sheet, { key: "Escape" });
    await waitFor(() => expect(sheet).not.toBeInTheDocument());
  });

  it("does not say that nobody is there when the list of people did not load", async () => {
    const onSearchShareTargets = vi
      .fn()
      .mockRejectedValueOnce(new Error("Request failed with status 500"))
      .mockResolvedValue([]);
    render(
      <ResourceBrowser
        {...baseProps}
        {...sharing}
        onLoadResourceShareGrants={vi.fn().mockResolvedValue([])}
        onSearchShareTargets={onSearchShareTargets}
      />
    );
    const sheet = await openShareSheet("prairie-cell-image.png");
    expect(await within(sheet).findByText("The list of people didn’t load.")).toBeInTheDocument();
    expect(within(sheet).queryByText("No one else is in your organization yet.")).toBeNull();
    fireEvent.click(within(sheet).getByRole("button", { name: "Try again" }));
    expect(
      await within(sheet).findByText("No one else is in your organization yet.")
    ).toBeInTheDocument();
    expect(onSearchShareTargets).toHaveBeenCalledTimes(2);
  });

  it("goes to a file that was shared when the bar it was shared from is gone", async () => {
    const onCreateBulkResourceShareGrants = vi.fn().mockResolvedValue([]);
    render(
      <ResourceBrowser
        {...baseProps}
        onSearchShareTargets={vi
          .fn()
          .mockResolvedValue([{ kind: "user", grantee_user_id: "u1", label: "Bo", detail: "" }])}
        onCreateBulkResourceShareGrants={onCreateBulkResourceShareGrants}
      />
    );
    select("prairie-cell-image.png");
    const share = screen.getByRole("button", { name: "Share" });
    share.focus();
    fireEvent.click(share);
    const sheet = await screen.findByRole("dialog", { name: "Share 1 item" });
    fireEvent.keyDown(sheet, { key: "Escape" });
    await waitFor(() => expect(share).toHaveFocus());

    fireEvent.click(share);
    fireEvent.click(await screen.findByRole("option", { name: /Bo/ }));
    fireEvent.click(screen.getByRole("button", { name: "Share selected" }));
    await waitFor(() =>
      expect(screen.getByLabelText("Resource prairie-cell-image.png")).toHaveFocus()
    );
    expect(screen.queryByRole("toolbar", { name: "Bulk resource actions" })).toBeNull();
  });

  it("gives way in the folder path only where a name is too long", () => {
    render(
      <ResourceBrowser
        {...baseProps}
        activeResourceCollection={nphFolder}
        onClearActiveCollection={vi.fn()}
      />
    );
    // A row of flex items takes from every name alike; tracks as wide as their names do not.
    const path = screen.getByRole("navigation", { name: "Folder path" });
    expect(path).toHaveClass("grid-flow-col", "auto-cols-[minmax(0,max-content)]");
  });

  it("leaves room for the bar and the heads above what the keyboard brings into view", () => {
    render(<ResourceBrowser {...baseProps} />);
    expect(document.querySelector(".resource-browser")).toHaveClass("scroll-pt-24", "scroll-pb-2");
  });

  it("keeps a tile's second line readable on the fill it gets under the pointer", () => {
    render(
      <ResourceBrowser {...baseProps} resourceCollections={[nphFolder]} onOpenCollection={vi.fn()} />
    );
    for (const [line, group] of [
      [tiles()[0].querySelector('[data-slot="resource-tile-meta"] p'), "tile"],
      [screen.getByText(/^\d+ items?$/, { selector: '[data-slot="resource-folder"] span' }), "folder"],
    ] as const) {
      expect(line).toHaveClass(
        `group-hover/${group}:text-ink-secondary`,
        `group-active/${group}:text-ink-secondary`
      );
      expect(line?.closest(`[class~="group/${group}"]`)).not.toBeNull();
    }
  });

  it("keeps the selection when Escape was for something in front of it", async () => {
    render(
      <ResourceBrowser
        {...baseProps}
        resourceCollections={[nphFolder]}
        onAddSelectionToCollection={vi.fn()}
      />
    );
    select("prairie-cell-image.png");
    fireEvent.pointerDown(screen.getByRole("button", { name: "Move to" }), {
      button: 0,
      ctrlKey: false,
      pointerType: "mouse",
    });
    const menu = await screen.findByRole("menu");
    fireEvent.keyDown(menu, { key: "Escape" });
    expect(screen.queryByRole("menu")).toBeNull();
    expect(screen.getByText("1 selected")).toBeInTheDocument();
  });

  it("writes the selection's actions out where there is room", () => {
    const restoreWidth = setWindowWidth(1440);
    try {
      render(<ResourceBrowser {...baseProps} onDeleteSelectedResources={vi.fn()} />);
      select("prairie-cell-image.png");
      const bar = screen.getByRole("toolbar", { name: "Bulk resource actions" });
      expect(within(bar).getAllByRole("button").map((button) => button.textContent)).toEqual([
        "Move to trash",
        "Clear",
      ]);
    } finally {
      restoreWidth();
    }
  });

  it("says what was searched and offers to clear it", () => {
    const onQueryChange = vi.fn();
    const onKindFilterChange = vi.fn();
    const { rerender } = render(
      <ResourceBrowser
        {...baseProps}
        resources={[]}
        totalCount={0}
        query="hippocampus"
        onQueryChange={onQueryChange}
        onKindFilterChange={onKindFilterChange}
      />
    );
    expect(screen.getByText("Nothing matches “hippocampus”")).toBeInTheDocument();
    expect(screen.queryByText(/0 items/)).toBeNull();
    fireEvent.click(
      screen.getAllByRole("button", { name: "Clear search" }).find((button) => button.textContent)!
    );
    expect(onQueryChange).toHaveBeenLastCalledWith("");
    expect(onKindFilterChange).not.toHaveBeenCalled();

    // With filters on as well, clearing the words alone could still show nothing.
    rerender(
      <ResourceBrowser
        {...baseProps}
        resources={[]}
        totalCount={0}
        query="hippocampus"
        kindFilter="image"
        onQueryChange={onQueryChange}
        onKindFilterChange={onKindFilterChange}
      />
    );
    expect(screen.getByText("1 filter on as well.")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Clear search and filters" }));
    expect(onKindFilterChange).toHaveBeenCalledWith("all");
  });

  it("offers an upload when there is nothing yet", () => {
    render(<ResourceBrowser {...baseProps} resources={[]} totalCount={0} />);
    expect(screen.getByText("No resources yet")).toBeInTheDocument();
    const choose = vi
      .spyOn(screen.getByTestId("resource-upload-files-input"), "click")
      .mockImplementation(() => undefined);
    fireEvent.click(screen.getByRole("button", { name: "Upload files" }));
    expect(choose).toHaveBeenCalledOnce();
  });

  it("says plainly that the list did not load, and folds the raw reason away", () => {
    const onRefresh = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        resources={[]}
        totalCount={0}
        error="Request failed with status 502"
        loadFailed
        onRefresh={onRefresh}
      />
    );
    const problem = screen.getByRole("alert");
    expect(problem).toHaveTextContent("Your resources didn’t load.");
    expect(problem).toHaveTextContent("Check your connection, then try again.");
    expect(screen.queryByText(/status 502/)).toBeNull();
    // A list that did not come is not an empty one.
    expect(screen.queryByText("No resources yet")).toBeNull();
    expect(screen.queryByText(/items?$/)).toBeNull();

    fireEvent.click(within(problem).getByRole("button", { name: "Details" }));
    expect(screen.getByText("Request failed with status 502")).toBeInTheDocument();
    fireEvent.click(within(problem).getByRole("button", { name: "Try again" }));
    expect(onRefresh).toHaveBeenCalledOnce();
  });

  it("keeps the list when only something you did went wrong", () => {
    const onDismissError = vi.fn();
    render(
      <ResourceBrowser
        {...baseProps}
        error="that file is being used by a running job"
        onDismissError={onDismissError}
      />
    );
    expect(screen.getByRole("alert")).toHaveTextContent("That didn’t go through.");
    expect(screen.getByRole("alert")).toHaveTextContent("That file is being used by a running job.");
    expect(tiles()).toHaveLength(2);
    fireEvent.click(screen.getByRole("button", { name: "Dismiss" }));
    expect(onDismissError).toHaveBeenCalledOnce();
  });

  it("keeps the last page quiet and offers the next one by name", () => {
    const { rerender } = render(<ResourceBrowser {...baseProps} totalCount={10} hasMore />);
    expect(screen.getByRole("button", { name: "Load more" })).toBeEnabled();
    rerender(<ResourceBrowser {...baseProps} totalCount={10} hasMore loadingMore />);
    expect(screen.getByRole("button", { name: "Loading…" })).toHaveAttribute("aria-disabled", "true");
    rerender(<ResourceBrowser {...baseProps} />);
    expect(screen.queryByRole("button", { name: /load/i })).toBeNull();
  });

  it("offers a failed list of who has access again instead of calling it private", async () => {
    const onLoadResourceShareGrants = vi
      .fn()
      .mockRejectedValueOnce(new Error("Request failed with status 500"))
      .mockResolvedValue([]);
    render(
      <ResourceBrowser
        {...baseProps}
        onLoadResourceShareGrants={onLoadResourceShareGrants}
        onCreateResourceShareGrant={vi.fn()}
        onRevokeResourceShareGrant={vi.fn()}
      />
    );
    fireEvent.contextMenu(screen.getByLabelText("Resource prairie-cell-image.png"));
    fireEvent.click(await screen.findByRole("menuitem", { name: "Share" }));
    const sheet = await screen.findByRole("dialog", { name: "Share prairie-cell-image.png" });
    expect(await within(sheet).findByText("The list of who has access didn’t load.")).toBeInTheDocument();
    expect(within(sheet).queryByText("Only you")).toBeNull();
    fireEvent.click(within(sheet).getByRole("button", { name: "Try again" }));
    expect(await within(sheet).findByText("Only you")).toBeInTheDocument();
    expect(onLoadResourceShareGrants).toHaveBeenCalledTimes(2);
  });

  describe("on a phone", () => {
    let restoreWidth = (): void => {};

    beforeEach(() => {
      restoreWidth = setWindowWidth(390);
    });

    afterEach(() => {
      restoreWidth();
    });

    it("gives New to the app's top bar and draws no header of its own", () => {
      const slot = document.createElement("div");
      document.body.append(slot);
      try {
        const { container } = render(
          <PhoneBarActionProvider value={slot}>
            <ResourceBrowser {...baseProps} />
          </PhoneBarActionProvider>
        );
        expect(container.querySelector('[data-slot="screen-header"]')).toBeNull();
        expect(within(slot).getAllByRole("button")).toHaveLength(1);
        expect(within(slot).getByRole("button", { name: "New" })).toHaveTextContent(/^$/);
        expect(within(container).queryByRole("button", { name: "New" })).toBeNull();
        // The bar has the name and the picture has no count, so the count is only said.
        expect(within(container).getByText("2 items")).toHaveClass("sr-only");
      } finally {
        slot.remove();
      }
    });

    it("draws Filters as an icon, with its number while any are on", () => {
      const { rerender } = render(<ResourceBrowser {...baseProps} />);
      expect(screen.getByRole("button", { name: "Filters" })).toHaveTextContent(/^$/);
      rerender(<ResourceBrowser {...baseProps} kindFilter="image" sourceFilter="upload" />);
      expect(screen.getByRole("button", { name: "Filters, 2 on" })).toHaveTextContent(/^2$/);
    });

    it("shows one tag, so there is room to read it", () => {
      render(
        <ResourceBrowser
          {...baseProps}
          resources={[{ ...fileResource, tags: ["RareSpot detection", "2026", "Fixed"] }]}
          onTagFilterChange={vi.fn()}
        />
      );
      const tags = screen.getByRole("group", { name: "Tags for NPH_shunt_002_70yo.nii.gz" });
      expect(within(tags).getAllByRole("button").map((button) => button.textContent)).toEqual([
        "RareSpot detection",
        "+2",
      ]);
    });

    it("brings the sheet up from the bottom", () => {
      render(<ResourceBrowser {...baseProps} />);
      openResourceFilters();
      expect(screen.getByRole("dialog", { name: "Filters" })).toHaveAttribute("data-side", "bottom");
    });
  });
});
