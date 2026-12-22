import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { createRef, useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ComposerSlashMenu } from "@/components/chat/ComposerSlashMenu";
import { getComposerWorkflowById } from "@/components/chat/composer-workflows";
import { FileUpload } from "@/components/prompt-kit/file-upload";
import type { ResourceRecord } from "@/types";

import { ComposerAttachment, ComposerAttachmentGroup } from "./ComposerAttachment";
import { Composer, type ComposerProps } from "./Composer";
import type { ComposerHandle, ComposerMention } from "./composerHandle";

const workflow = getComposerWorkflowById("image_analysis")!;

const setup = async (initialValue = "Analyze this", withWorkflow = false) => {
  const editorRef = createRef<ComposerHandle>();
  const onValueChange = vi.fn();
  const onDismissMenus = vi.fn();
  const onRemoveWorkflow = vi.fn();
  const onSubmit = vi.fn();
  const baseProps: ComposerProps = {
    value: initialValue,
    onValueChange,
    tokens: [],
    goneFileIds: [],
    onTokensChange: vi.fn(),
    tokenDetails: () => null,
    hydrated: true,
    running: false,
    readMode: false,
    // jsdom cannot measure a desktop caret. The real phone picker uses the
    // same portal and editor, without depending on layout measurements.
    phone: true,
    welcomeStage: false,
    menuOpen: false,
    hasFiles: false,
    workflow: withWorkflow ? { id: workflow.id, label: workflow.label, requiresFiles: true } : null,
    onChangeWorkflow: vi.fn(),
    onRemoveWorkflow: vi.fn(),
    mode: "high",
    onChangeMode: vi.fn(),
    mention: null,
    onMentionChange: vi.fn(),
    onMentionActivate: vi.fn(),
    onMentionPick: vi.fn(),
    submitDisabled: false,
    canSteer: false,
    onSubmit,
    onSteer: vi.fn(),
    onQueue: vi.fn(),
    onStop: vi.fn(),
    onOpenResources: vi.fn(),
    onStartWorkflow: vi.fn(),
  };

  type Shown = { readMode?: boolean; workflowGone?: boolean };

  function ControlledComposer({ readMode = false, workflowGone = false }: Shown) {
    const [value, setValue] = useState(initialValue);
    const [picker, setPicker] = useState<"workflow" | "resources" | null>(null);
    const [query, setQuery] = useState("");
    const [mention, setMention] = useState<ComposerMention | null>(null);
    const [activeWorkflow, setActiveWorkflow] = useState(baseProps.workflow);

    return (
      <>
        <button type="button">Outside the composer</button>
        <FileUpload onFilesAdded={vi.fn()}>
          <Composer
            {...baseProps}
            ref={editorRef}
            value={value}
            onValueChange={(nextValue) => {
              onValueChange(nextValue);
              setValue(nextValue);
            }}
            readMode={readMode}
            workflow={workflowGone ? null : activeWorkflow}
            onRemoveWorkflow={() => {
              onRemoveWorkflow();
              setActiveWorkflow(null);
            }}
            menuOpen={picker !== null}
            onStartWorkflow={() => setPicker("workflow")}
            onChangeWorkflow={() => setPicker("workflow")}
            onOpenResources={() => setPicker("resources")}
            onDismissMenus={() => {
              onDismissMenus();
              setPicker(null);
            }}
            mention={mention ? { ...mention, results: [], loading: false, activeFileId: null } : null}
            onMentionChange={setMention}
            menus={
              <ComposerSlashMenu
                mode={picker === "resources" ? "resource_picker" : "workflow"}
                workflowGroups={[{ category: workflow.category, items: [workflow] }]}
                activeWorkflowId={workflow.id}
                resourceQuery={query}
                onResourceQueryChange={setQuery}
              />
            }
          />
        </FileUpload>
      </>
    );
  }

  const view = render(<ControlledComposer />);
  let shown: Shown = {};
  const show = (next: Shown) => {
    shown = { ...shown, ...next };
    view.rerender(<ControlledComposer {...shown} />);
  };
  await waitFor(() => expect(editorRef.current?.element).toHaveAttribute("contenteditable", "true"));
  act(() => editorRef.current?.focus({ caret: "end" }));
  const editor = editorRef.current!.element!;

  const openFromAttach = async (name: RegExp) => {
    fireEvent.pointerDown(screen.getByRole("button", { name: "Attach files or a folder" }), {
      button: 0,
      ctrlKey: false,
    });
    fireEvent.click(await screen.findByRole("menuitem", { name }));
  };

  return {
    editorRef,
    editor,
    form: view.container.querySelector("form.composer")!,
    onValueChange,
    onDismissMenus,
    onRemoveWorkflow,
    onSubmit,
    openFromAttach,
    setReadMode: (readMode: boolean) => show({ readMode }),
    // The app moved to a conversation without a workflow (a new chat, Back).
    dropWorkflow: () => show({ workflowGone: true }),
  };
};

describe("Composer picker interactions", () => {
  it("hands a workflow change to its picker without closing it or replacing the draft", async () => {
    const { editorRef, editor, onDismissMenus, onSubmit } = await setup("Keep this draft", true);
    fireEvent.pointerDown(screen.getByRole("button", { name: `Workflow: ${workflow.label}` }), {
      button: 0, ctrlKey: false,
    });
    fireEvent.click(await screen.findByRole("menuitem", { name: "Change workflow…" }));

    expect(await screen.findByRole("listbox", { name: "Workflows" })).toBeInTheDocument();
    expect(screen.queryByRole("menuitem", { name: "Change workflow…" })).not.toBeInTheDocument();
    expect(editorRef.current?.element).toBe(editor);
    expect(editorRef.current?.value).toBe("Keep this draft");
    expect(onDismissMenus).not.toHaveBeenCalled();
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("releases the menu state once a workflow is removed from its tag", async () => {
    const { editorRef, editor, form, onRemoveWorkflow, setReadMode } = await setup("Keep this draft", true);
    fireEvent.pointerDown(screen.getByRole("button", { name: `Workflow: ${workflow.label}` }), {
      button: 0, ctrlKey: false,
    });
    expect(form).toHaveAttribute("data-menu-open", "true");
    fireEvent.click(await screen.findByRole("menuitem", { name: "Remove workflow" }));

    await waitFor(() => expect(onRemoveWorkflow).toHaveBeenCalledTimes(1));
    expect(screen.queryByRole("button", { name: `Workflow: ${workflow.label}` })).not.toBeInTheDocument();
    // Removing the tag inside the item's select dispatch used to unmount the
    // still-open menu, so it never reported closing and read mode stayed off.
    expect(form).not.toHaveAttribute("data-menu-open");
    expect(editorRef.current?.element).toBe(editor);
    expect(editorRef.current?.value).toBe("Keep this draft");

    act(() => editor.blur());
    setReadMode(true);
    expect(form).toHaveAttribute("data-read-mode", "true");
  });

  it("releases the menu state when the tag disappears while its menu is open", async () => {
    const { editorRef, editor, form, onRemoveWorkflow, dropWorkflow, setReadMode } = await setup(
      "Keep this draft",
      true
    );
    fireEvent.pointerDown(screen.getByRole("button", { name: `Workflow: ${workflow.label}` }), {
      button: 0, ctrlKey: false,
    });
    await screen.findByRole("menuitem", { name: "Remove workflow" });
    expect(form).toHaveAttribute("data-menu-open", "true");

    // The open menu unmounts with its tag, and Radix never reports the close.
    dropWorkflow();
    expect(screen.queryByRole("button", { name: `Workflow: ${workflow.label}` })).not.toBeInTheDocument();
    expect(screen.queryByRole("menuitem", { name: "Remove workflow" })).not.toBeInTheDocument();
    await waitFor(() => expect(form).not.toHaveAttribute("data-menu-open"));
    expect(onRemoveWorkflow).not.toHaveBeenCalled();
    expect(editorRef.current?.element).toBe(editor);
    expect(editorRef.current?.value).toBe("Keep this draft");

    act(() => editor.blur());
    setReadMode(true);
    expect(form).toHaveAttribute("data-read-mode", "true");
  });

  it("keeps the same editor and draft while opening and editing beside the workflow picker", async () => {
    const { editorRef, editor, onValueChange, onDismissMenus, openFromAttach } = await setup();

    await openFromAttach(/Start from a workflow/);
    expect(await screen.findByRole("listbox", { name: "Workflows" })).toBeInTheDocument();
    expect(editorRef.current?.element).toBe(editor);
    expect(editorRef.current?.value).toBe("Analyze this");

    fireEvent.pointerDown(editor, { button: 0 });
    act(() => {
      editorRef.current?.focus({ caret: "end" });
      editorRef.current?.insertText(" carefully");
    });

    expect(onDismissMenus).not.toHaveBeenCalled();
    expect(screen.getByRole("listbox", { name: "Workflows" })).toBeInTheDocument();
    expect(editorRef.current?.element).toBe(editor);
    expect(onValueChange).toHaveBeenLastCalledWith("Analyze this carefully");
  });

  it("keeps drafting through an @ picker and lets Escape dismiss suggestions without sending", async () => {
    const { editorRef, editor, onValueChange, onSubmit } = await setup();

    act(() => editorRef.current?.insertText(" @sc"));
    expect(await screen.findByRole("listbox", { name: "Files in your library" })).toBeInTheDocument();
    expect(editorRef.current?.element).toBe(editor);
    expect(editor).toHaveFocus();

    fireEvent.pointerDown(editor, { button: 0 });
    act(() => editorRef.current?.insertText("an"));
    expect(onValueChange).toHaveBeenLastCalledWith("Analyze this @scan");
    expect(screen.getByRole("listbox", { name: "Files in your library" })).toBeInTheDocument();

    fireEvent.keyDown(editor, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("listbox", { name: "Files in your library" })).not.toBeInTheDocument());
    expect(editorRef.current?.element).toBe(editor);
    expect(editorRef.current?.value).toBe("Analyze this @scan");
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it.each(["Escape", "outside pointer"])("reports a workflow picker dismissal from %s", async (dismissal) => {
    const { editorRef, editor, onDismissMenus, onSubmit, openFromAttach } = await setup();
    await openFromAttach(/Start from a workflow/);
    await screen.findByRole("listbox", { name: "Workflows" });

    if (dismissal === "Escape") {
      fireEvent.keyDown(editor, { key: "Escape" });
    } else {
      // Radix arms outside-pointer dismissal on the next task so that the
      // opening pointer event cannot immediately close its destination.
      await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });
      fireEvent.pointerDown(screen.getByRole("button", { name: "Outside the composer" }), {
        button: 0,
        pointerType: "mouse",
      });
    }

    await waitFor(() => expect(screen.queryByRole("listbox", { name: "Workflows" })).not.toBeInTheDocument());
    expect(onDismissMenus).toHaveBeenCalledTimes(1);
    expect(editorRef.current?.element).toBe(editor);
    expect(editorRef.current?.value).toBe("Analyze this");
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("keeps the Intelligence trigger available when its menu takes focus during read mode", async () => {
    const { editorRef, editor, setReadMode } = await setup();
    setReadMode(true);
    const trigger = screen.getByRole("button", { name: "Intelligence: High" });

    fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false });
    const choice = await screen.findByRole("menuitemradio", { name: "High" });
    act(() => choice.focus());

    expect(editor).not.toHaveFocus();
    expect(trigger).toBeVisible();
    expect(trigger).toHaveAttribute("aria-expanded", "true");
    expect(screen.queryAllByText("Just start typing")).toHaveLength(0);
    expect(editorRef.current?.element).toBe(editor);
  });

  it("hands attachment focus to the Resources search and keeps the picker open", async () => {
    const { editorRef, editor, onDismissMenus, openFromAttach } = await setup();

    await openFromAttach(/From your Resources/);
    const search = await screen.findByRole("textbox", { name: "Find resources" });
    await waitFor(() => expect(search).toHaveFocus());
    fireEvent.change(search, { target: { value: "scan" } });

    expect(search).toHaveValue("scan");
    expect(search).toHaveFocus();
    expect(screen.getByRole("listbox", { name: "Resources" })).toBeInTheDocument();
    expect(onDismissMenus).not.toHaveBeenCalled();
    expect(editorRef.current?.element).toBe(editor);
    expect(editorRef.current?.value).toBe("Analyze this");
  });
});

describe("Composer keyboard ownership", () => {
  it("leaves the keys to an open workflow menu, not to a hidden @ picker", async () => {
    const editorRef = createRef<ComposerHandle>();
    const onMentionPick = vi.fn();
    const onMentionActivate = vi.fn();
    const onKeyDown = vi.fn<(event: KeyboardEvent) => boolean>(() => true);
    const scan = {
      file_id: "f1",
      original_name: "scan.tif",
      content_type: "image/tiff",
      size_bytes: 10,
      created_at: "2026-01-01T00:00:00Z",
      resource_kind: "image",
      source_type: "upload",
    } as ResourceRecord;
    const props: ComposerProps = {
      value: "compare with @sc",
      onValueChange: vi.fn(),
      tokens: [],
      goneFileIds: [],
      onTokensChange: vi.fn(),
      tokenDetails: () => null,
      hydrated: true,
      running: false,
      readMode: false,
      phone: true,
      welcomeStage: false,
      menuOpen: true,
      hasFiles: false,
      workflow: null,
      onChangeWorkflow: vi.fn(),
      onRemoveWorkflow: vi.fn(),
      mode: "high",
      onChangeMode: vi.fn(),
      mention: { query: "sc", results: [scan], loading: false, activeFileId: "f1" },
      onMentionChange: vi.fn(),
      onMentionActivate,
      onMentionPick,
      menus: <div data-testid="workflow-menus">Workflows</div>,
      submitDisabled: true,
      canSteer: false,
      onSubmit: vi.fn(),
      onSteer: vi.fn(),
      onQueue: vi.fn(),
      onStop: vi.fn(),
      onOpenResources: vi.fn(),
      onStartWorkflow: vi.fn(),
      onKeyDown,
    };
    render(
      <FileUpload onFilesAdded={vi.fn()}>
        <Composer {...props} ref={editorRef} />
      </FileUpload>
    );
    await waitFor(() => expect(editorRef.current?.element).toHaveAttribute("contenteditable", "true"));
    act(() => editorRef.current?.focus({ caret: "end" }));
    const editor = editorRef.current!.element!;

    // The shared popover shows the workflow menu in place of the @ picker.
    expect(screen.getByTestId("workflow-menus")).toBeInTheDocument();
    expect(screen.queryByRole("listbox", { name: "Files in your library" })).not.toBeInTheDocument();
    expect(editor).toHaveAttribute("aria-expanded", "false");

    for (const key of ["ArrowDown", "ArrowUp", "Enter", "Tab"]) {
      fireEvent.keyDown(editor, { key });
    }

    expect(onMentionActivate).not.toHaveBeenCalled();
    expect(onMentionPick).not.toHaveBeenCalled();
    expect(onKeyDown.mock.calls.map(([event]) => event.key)).toEqual([
      "ArrowDown",
      "ArrowUp",
      "Enter",
      "Tab",
    ]);
  });
});

describe("Composer focus after a control that goes away", () => {
  afterEach(() => {
    delete document.documentElement.dataset.focusSource;
    vi.unstubAllGlobals();
  });

  const mount = async () => {
    const editorRef = createRef<ComposerHandle>();
    function Chat() {
      const [running, setRunning] = useState(true);
      const [text, setText] = useState("Count them per tile");
      const [files, setFiles] = useState(["scan.tif", "mask.tif"]);
      return (
        <FileUpload onFilesAdded={vi.fn()}>
          <Composer
            ref={editorRef}
            value={text}
            onValueChange={setText}
            tokens={[]}
            goneFileIds={[]}
            onTokensChange={vi.fn()}
            tokenDetails={() => null}
            hydrated
            running={running}
            readMode={false}
            phone={false}
            welcomeStage={false}
            menuOpen={false}
            hasFiles={files.length > 0}
            workflow={null}
            onChangeWorkflow={vi.fn()}
            onRemoveWorkflow={vi.fn()}
            mode="high"
            onChangeMode={vi.fn()}
            mention={null}
            onMentionChange={vi.fn()}
            onMentionActivate={vi.fn()}
            onMentionPick={vi.fn()}
            extras={
              files.length > 0 ? (
                <ComposerAttachmentGroup
                  label="Ready to upload"
                  action={{ label: "Clear", onClick: () => setFiles([]) }}
                >
                  {files.map((name) => (
                    <ComposerAttachment
                      key={name}
                      name={name}
                      onRemove={() => setFiles((current) => current.filter((item) => item !== name))}
                    />
                  ))}
                </ComposerAttachmentGroup>
              ) : null
            }
            submitDisabled={false}
            canSteer={text !== ""}
            onSubmit={() => setRunning(true)}
            onSteer={() => setText("")}
            onQueue={() => setText("")}
            onStop={() => setRunning(false)}
            onOpenResources={vi.fn()}
            onStartWorkflow={vi.fn()}
          />
        </FileUpload>
      );
    }
    render(<Chat />);
    await waitFor(() => expect(editorRef.current?.element).toHaveAttribute("contenteditable", "true"));
    const press = (name: string) => {
      const button = screen.getByRole("button", { name });
      act(() => button.focus());
      expect(button).toHaveFocus();
      fireEvent.click(button);
      expect(button).not.toBeInTheDocument();
    };
    return { editor: editorRef.current!.element!, press };
  };

  it.each([
    [["Remove scan.tif"]],
    [["Clear"]],
    [["Steer this run"]],
    [["Queue follow-up"]],
    [["Stop response"]],
    [["Stop response", "Send prompt"]],
  ])("goes to the text after %s", async (names) => {
    const { editor, press } = await mount();
    for (const name of names) {
      press(name);
      expect(editor).toHaveFocus();
    }
  });

  it("does not raise a touch screen's keyboard after a tap, and serves one with a keyboard", async () => {
    vi.stubGlobal("matchMedia", (query: string) => ({ matches: query === "(pointer: coarse)" }));
    const { editor, press } = await mount();
    document.documentElement.dataset.focusSource = "pointer";
    press("Remove scan.tif");
    expect(editor).not.toHaveFocus();
    document.documentElement.dataset.focusSource = "keyboard";
    press("Stop response");
    expect(editor).toHaveFocus();
  });

  it("takes nothing from someone who has moved on", async () => {
    const { editor } = await mount();
    const stop = screen.getByRole("button", { name: "Stop response" });
    act(() => stop.focus());
    act(() => stop.blur());
    fireEvent.click(stop);
    expect(stop).not.toBeInTheDocument();
    expect(editor).not.toHaveFocus();
  });
});
