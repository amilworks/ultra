import {
  forwardRef,
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useId,
  useImperativeHandle,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { ArrowUp, Check, ChevronDown, Square, Zap } from "lucide-react";
import { Popover as PopoverPrimitive } from "radix-ui";

import { ResourceMentionPicker } from "@/components/chat/ResourceMentionPicker";
import { useFileUploadContext } from "@/components/prompt-kit/file-upload";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuItem,
  DropdownMenuItemIndicator,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { OneTimeNotice } from "@/components/ui/one-time-notice";
import { TooltipProvider } from "@/components/ui/tooltip";
import { resourceMentionOptionId } from "@/features/chat/resource-mention";
import { cn } from "@/lib/utils";
import type { ResourceRecord } from "@/types";

import { ComposerAttachMenu } from "./ComposerAttachMenu";
import { ComposerFallbackEditor } from "./ComposerFallbackEditor";
import { ComposerMenuContent } from "./ComposerMenuContent";
import { ComposerTooltip } from "./ComposerTooltip";
import type {
  ComposerEditorProps,
  ComposerFileToken,
  ComposerHandle,
  ComposerMention,
  ComposerTokenDetails,
} from "./composerHandle";
import {
  clampMentionAnchor,
  composerPlaceholder,
  deriveComposerStage,
} from "./composerModel";

/* Soft well: one recessed surface, one mounted editor, one control row.
   Focus never raises the surface or changes its geometry. References stay in the prose;
   the selected workflow sits beside Attach, and Intelligence sits beside Send.
   Notices and live status have their own line so repair actions cannot be
   squeezed out by the controls. Only reading back collapses the editor. */

export const loadComposerEditorModule = () => import("./ComposerEditor");

const LazyComposerEditor = lazy(() =>
  loadComposerEditorModule().then((module) => ({ default: module.ComposerEditor }))
);

export type ComposerMode = "high" | "pro";

export type ComposerWorkflowChip = {
  id: string;
  label: string;
  requiresFiles: boolean;
};

export type ComposerMentionState = {
  query: string;
  results: ResourceRecord[];
  loading: boolean;
  error?: string | null;
  activeFileId: string | null;
};

export type ComposerNotice = {
  text: string;
  action?: { label: string; onClick: () => void };
};

export type ComposerProIntro = {
  noticeId: string;
  audienceId: string;
  enabled: boolean;
  title: string;
  description: string;
};

export type ComposerProps = {
  value: string;
  onValueChange: (text: string) => void;
  tokens: readonly ComposerFileToken[];
  goneFileIds: readonly string[];
  onTokensChange: (tokens: ComposerFileToken[]) => void;
  tokenDetails: (fileId: string) => ComposerTokenDetails | null;
  onTokenRemoved?: (fileId: string) => void;

  hydrated: boolean;
  running: boolean;
  /** Scrolled away from the bottom of a long answer: the bar alone, with a hint. */
  readMode: boolean;
  phone: boolean;
  welcomeStage: boolean;
  /** A slash menu or the library picker is open above the bar. */
  menuOpen: boolean;
  onDismissMenus?: () => void;
  /** Files attached by paths that do not write tokens (pending uploads, notes). */
  hasFiles: boolean;

  workflow: ComposerWorkflowChip | null;
  onChangeWorkflow: () => void;
  onRemoveWorkflow: () => void;
  mode: ComposerMode;
  onChangeMode: (mode: ComposerMode) => void;
  proIntro?: ComposerProIntro;

  notice?: ComposerNotice | null;

  mention: ComposerMentionState | null;
  onMentionChange: (mention: ComposerMention | null) => void;
  onMentionActivate: (fileId: string) => void;
  onMentionPick: (resource: ResourceRecord) => void;

  /** Slash workflows and the library picker, positioned above the writing surface. */
  menus?: ReactNode;
  /** Notes chips and pending-upload previews, rendered between the text and the bar. */
  extras?: ReactNode;

  runningLabel?: ReactNode;
  runningTitle?: string;
  submitDisabled: boolean;
  /** Steer and Queue show only when there is text to send and no menu is open. */
  canSteer: boolean;
  onSubmit: () => void;
  onSteer: () => void;
  onQueue: () => void;
  onStop: () => void;

  /** The app's first look at a key: slash-menu navigation, ArrowUp recall. */
  onKeyDown?: (event: KeyboardEvent) => boolean;
  /** Files and data-shaped text attach instead of pasting. */
  onPaste?: (event: ClipboardEvent) => boolean;

  onOpenResources: () => void;
  onStartWorkflow: () => void;
  onOpenNotes?: () => void;
};

const isControlTarget = (target: EventTarget | null): boolean =>
  target instanceof Element &&
  target.closest(
    "button, a, [role='menu'], [role='listbox'], .composer-mention-picker, .composer-menus"
  ) !== null;

export const Composer = forwardRef<ComposerHandle, ComposerProps>(function Composer(props, ref) {
  const {
    value,
    tokens,
    goneFileIds,
    hydrated,
    running,
    readMode,
    phone,
    welcomeStage,
    menuOpen,
    hasFiles,
    workflow,
    mode,
    notice,
    mention,
    menus,
    extras,
    runningLabel,
    runningTitle,
    submitDisabled,
    canSteer,
  } = props;

  const editorRef = useRef<ComposerHandle | null>(null);
  const fallbackRef = useRef<ComposerHandle | null>(null);
  const cardRef = useRef<HTMLDivElement | null>(null);
  /* Workflow tag actions run once its menu has closed. Removing the workflow
     inside Radix's item-select dispatch unmounts the still-open menu, so its
     onOpenChange(false) never fires and the control-menu flag stays set. */
  const workflowActionAfterClose = useRef<"change" | "remove" | null>(null);
  /* The tag can also vanish while its menu is open (a new chat, a switch to a
     conversation without a workflow). Radix never reports that close either,
     so the composer tracks the menu itself and releases the flag. */
  const workflowMenuOpenRef = useRef(false);
  const propsRef = useRef(props);
  propsRef.current = props;

  const [focused, setFocused] = useState(false);
  const focusedRef = useRef(false);
  const [editorReady, setEditorReady] = useState(false);
  const [dismissedQuery, setDismissedQuery] = useState<string | null>(null);
  const [mentionAnchor, setMentionAnchor] = useState<number | null>(null);
  const [controlMenuOpen, setControlMenuOpen] = useState(false);
  const listboxId = useId();
  const { openFilePicker } = useFileUploadContext();

  const current = useCallback(
    (): ComposerHandle | null => editorRef.current ?? fallbackRef.current,
    []
  );

  useImperativeHandle(
    ref,
    (): ComposerHandle => ({
      get element() {
        return current()?.element ?? null;
      },
      get disabled() {
        return current()?.disabled ?? true;
      },
      get value() {
        return current()?.value ?? propsRef.current.value;
      },
      focus: (options) => current()?.focus(options),
      isFocused: () => current()?.isFocused() ?? false,
      setValue: (text) => current()?.setValue(text),
      insertText: (text) => current()?.insertText(text),
      acceptMention: (token) => current()?.acceptMention(token),
      appendToken: (token) => current()?.appendToken(token),
      removeToken: (fileId) => current()?.removeToken(fileId),
      reopenMentionFor: (fileId) => current()?.reopenMentionFor(fileId),
      mentionRect: () => current()?.mentionRect() ?? null,
    }),
    [current]
  );

  const hasText = value.trim().length > 0;
  /* The shared popover shows the workflow and library menus in place of the @
     picker, so a hidden picker must not claim the keyboard while they are open. */
  const mentionOpen = !menuOpen && mention !== null && dismissedQuery !== mention.query;
  const stage = deriveComposerStage({
    running,
    focused,
    hasText,
    hasTokens: tokens.length > 0,
    hasFiles,
    hasWorkflow: workflow !== null,
    menuOpen: menuOpen || mentionOpen,
    welcomeStage,
  });
  const collapsed = readMode && !running && !focused && !notice && !menuOpen && !mentionOpen && !controlMenuOpen;
  const placeholder = composerPlaceholder({
    hydrated,
    welcomeStage,
    readMode: collapsed,
    running,
    hasTokens: tokens.length > 0,
    hasFiles,
    phone,
  });

  useEffect(() => {
    if (mention === null) {
      setDismissedQuery(null);
    }
  }, [mention]);

  useEffect(() => {
    if (!workflow && workflowMenuOpenRef.current) {
      workflowMenuOpenRef.current = false;
      setControlMenuOpen(false);
    }
  }, [workflow]);

  /* Anchor the picker at the "@": measured after paint from the live editor,
     relative to the card, clamped so the popover stays inside it. */
  useLayoutEffect(() => {
    if (!mentionOpen || phone) {
      setMentionAnchor(null);
      return;
    }
    const rect = current()?.mentionRect();
    const card = cardRef.current?.getBoundingClientRect();
    if (!rect || !card) {
      setMentionAnchor(null);
      return;
    }
    setMentionAnchor(clampMentionAnchor(rect.left - card.left, card.width));
  }, [mentionOpen, phone, mention?.query, current]);

  const handleFocusChange = useCallback((next: boolean) => {
    focusedRef.current = next;
    setFocused(next);
  }, []);

  const handleEditorReady = useCallback(() => {
    setEditorReady(true);
    // The fallback had the caret when the real editor arrived: keep typing.
    if (focusedRef.current) {
      editorRef.current?.focus({ caret: "end", preventScroll: true });
    }
  }, []);

  const handleKeyDown = useCallback(
    (event: KeyboardEvent): boolean => {
      const state = propsRef.current;
      const activeMention = state.mention;
      const open =
        !state.menuOpen && activeMention !== null && dismissedQuery !== activeMention.query;
      if (open && activeMention && !event.isComposing) {
        if (event.key === "Escape") {
          event.preventDefault();
          setDismissedQuery(activeMention.query);
          return true;
        }
        if (
          (event.key === "ArrowDown" || event.key === "ArrowUp") &&
          activeMention.results.length > 0
        ) {
          event.preventDefault();
          const ids = activeMention.results.map((resource) => resource.file_id);
          const index = ids.indexOf(activeMention.activeFileId ?? "");
          const step = event.key === "ArrowDown" ? 1 : -1;
          const next =
            index < 0 ? (step > 0 ? 0 : ids.length - 1) : (index + step + ids.length) % ids.length;
          state.onMentionActivate(ids[next]);
          return true;
        }
        if (event.key === "Enter" || event.key === "Tab") {
          // The library is still answering: Enter must not fall through and
          // SEND a brief the picker was about to complete. It waits.
          if (activeMention.loading) {
            event.preventDefault();
            return true;
          }
          if (activeMention.results.length > 0) {
            event.preventDefault();
            const pick =
              activeMention.results.find(
                (resource) => resource.file_id === activeMention.activeFileId
              ) ?? activeMention.results[0];
            state.onMentionPick(pick);
            return true;
          }
        }
      }
      return state.onKeyDown?.(event) ?? false;
    },
    [dismissedQuery]
  );

  const handleEnter = useCallback((event: KeyboardEvent): boolean => {
    const state = propsRef.current;
    event.preventDefault();
    if (!state.hydrated) {
      return true;
    }
    if (event.metaKey || event.ctrlKey) {
      if (state.running) {
        state.onSteer();
      } else if (!state.submitDisabled) {
        state.onSubmit();
      }
      return true;
    }
    if (state.running) {
      state.onQueue();
      return true;
    }
    if (!state.submitDisabled) {
      state.onSubmit();
    }
    return true;
  }, []);

  const handlePaste = useCallback((event: ClipboardEvent): boolean => {
    return propsRef.current.onPaste?.(event) ?? false;
  }, []);

  const handleTokenRemoveClick = useCallback((fileId: string) => {
    propsRef.current.onTokenRemoved?.(fileId);
  }, []);

  /* The whole card is the field: a click anywhere that is not a control
     lands the caret at the end. Clicks inside the editor place it themselves. */
  const handleCardMouseDown = useCallback(
    (event: React.MouseEvent<HTMLDivElement>) => {
      const handle = current();
      const element = handle?.element;
      if (!handle || !element || isControlTarget(event.target)) {
        return;
      }
      if (element.contains(event.target as Node)) {
        return;
      }
      event.preventDefault();
      handle.focus({ caret: "end" });
    },
    [current]
  );

  const activeOptionId =
    mentionOpen && mention?.activeFileId
      ? resourceMentionOptionId(listboxId, mention.activeFileId)
      : undefined;

  const editorProps: ComposerEditorProps = {
    value,
    tokens,
    goneFileIds,
    disabled: !hydrated,
    placeholder,
    ariaLabel: "Ask Ultra",
    mentionOpen,
    listboxId,
    activeOptionId,
    tokenDetails: props.tokenDetails,
    onValueChange: props.onValueChange,
    onTokensChange: props.onTokensChange,
    onMentionChange: props.onMentionChange,
    onFocusChange: handleFocusChange,
    onKeyDown: handleKeyDown,
    onEnter: handleEnter,
    onPaste: handlePaste,
    onTokenRemoveClick: handleTokenRemoveClick,
    onReady: handleEditorReady,
  };

  /* Only useful state earns another line. Workflow, mode and files are already
     visible; the composer does not repeat them in a passive summary. */
  let status: ReactNode = null;
  let statusClass = "composer-status";
  if (hydrated && notice) {
    statusClass += " composer-status-notice";
    status = (
      <>
        {notice.text}
        {notice.action ? (
          <>
            {" "}
            <button type="button" className="composer-text-action" onClick={notice.action.onClick}>
              {notice.action.label}
            </button>
          </>
        ) : null}
      </>
    );
  } else if (running) {
    statusClass += " composer-eyebrow";
    status = (
      <>
        <span className="composer-status-text">{runningLabel}</span>
      </>
    );
  }

  const modeLabel = mode === "pro" ? "Pro" : "High";
  const modeTag = (
    <DropdownMenu onOpenChange={setControlMenuOpen}>
      <DropdownMenuTrigger asChild>
        <button
          type="button"
          className={cn("composer-tag composer-tag-mode", mode === "pro" && "composer-tag-strong")}
          aria-label={`Intelligence: ${modeLabel}`}
          data-testid="composer-mode-tag"
          disabled={!hydrated}
          onMouseDown={(event) => event.preventDefault()}
        >
          <span>{modeLabel}</span>
          <ChevronDown className="composer-tag-chevron" aria-hidden="true" />
        </button>
      </DropdownMenuTrigger>
      <ComposerMenuContent
        align="end"
        className="app-composer-intelligence-menu"
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          current()?.focus();
        }}
      >
        <DropdownMenuLabel>Intelligence</DropdownMenuLabel>
        <DropdownMenuRadioGroup
          aria-label="Intelligence"
          value={mode}
          onValueChange={(nextMode) => {
            if (nextMode === "high" || nextMode === "pro") {
              props.onChangeMode(nextMode);
            }
          }}
        >
          <DropdownMenuRadioItem
            value="high"
            data-active={mode === "high" ? "true" : undefined}
          >
            <span>High</span>
            <DropdownMenuItemIndicator asChild>
              <Check data-icon="inline-end" aria-hidden="true" />
            </DropdownMenuItemIndicator>
          </DropdownMenuRadioItem>
          <DropdownMenuRadioItem
            value="pro"
            data-intelligence-mode="pro"
            data-active={mode === "pro" ? "true" : undefined}
          >
            <span>Pro</span>
            <DropdownMenuItemIndicator asChild>
              <Check data-icon="inline-end" aria-hidden="true" />
            </DropdownMenuItemIndicator>
          </DropdownMenuRadioItem>
        </DropdownMenuRadioGroup>
      </ComposerMenuContent>
    </DropdownMenu>
  );

  const picker =
    mentionOpen && mention ? (
      <ResourceMentionPicker
        variant={phone ? "sheet" : "popover"}
        anchor={mentionAnchor === null ? undefined : { left: mentionAnchor }}
        listboxId={listboxId}
        query={mention.query}
        results={mention.results}
        loading={mention.loading}
        error={mention.error ?? null}
        activeFileId={mention.activeFileId}
        onActivate={props.onMentionActivate}
        onPick={props.onMentionPick}
        onUploadInstead={() => {
          setDismissedQuery(mention.query);
          openFilePicker();
        }}
      />
    ) : null;

  return (
    <PopoverPrimitive.Root
      open={menuOpen || mentionOpen}
      onOpenChange={(open) => {
        if (!open) {
          if (mentionOpen && mention) setDismissedQuery(mention.query);
          if (menuOpen) props.onDismissMenus?.();
        }
      }}
    >
      <TooltipProvider>
        <form
          className="composer"
          data-stage={stage}
          data-layout={phone ? "phone" : "desktop"}
          data-read-mode={collapsed ? "true" : undefined}
          data-menu-open={menuOpen || mentionOpen || controlMenuOpen ? "true" : undefined}
          data-editor={editorReady ? "prosemirror" : "fallback"}
          data-welcome-stage={welcomeStage ? "true" : undefined}
          onSubmit={(event) => {
            event.preventDefault();
            if (!hydrated || running || submitDisabled) {
              return;
            }
            props.onSubmit();
          }}
        >
          <PopoverPrimitive.Anchor asChild>
            <div ref={cardRef} className="composer-card" onMouseDown={handleCardMouseDown}>
              {!collapsed && status ? (
                <div className={statusClass} title={running ? runningTitle : undefined}>
                  {status}
                </div>
              ) : null}
              <div className="composer-text">
                {value.length === 0 ? (
                  <span className="composer-placeholder" aria-hidden="true">
                    {placeholder}
                  </span>
                ) : null}
                <Suspense fallback={<ComposerFallbackEditor ref={fallbackRef} {...editorProps} />}>
                  <LazyComposerEditor ref={editorRef} {...editorProps} />
                </Suspense>
              </div>
              <div className="composer-extras">{extras}</div>
              <div className="composer-bar">
                <ComposerAttachMenu
                  disabled={!hydrated}
                  onOpenChange={setControlMenuOpen}
                  onOpenResources={props.onOpenResources}
                  onStartWorkflow={props.onStartWorkflow}
                  onOpenNotes={props.onOpenNotes}
                  onCloseAutoFocus={(event) => {
                    event.preventDefault();
                    current()?.focus();
                  }}
                />
                {workflow ? (
                  <DropdownMenu
                    onOpenChange={(open) => {
                      workflowMenuOpenRef.current = open;
                      setControlMenuOpen(open);
                    }}
                  >
                    <DropdownMenuTrigger asChild>
                      <button
                        type="button"
                        className="composer-tag composer-tag-workflow"
                        aria-label={`Workflow: ${workflow.label}`}
                        data-testid="composer-workflow-tag"
                        onMouseDown={(event) => event.preventDefault()}
                      >
                        <span>{workflow.label}</span>
                        <ChevronDown className="composer-tag-chevron" aria-hidden="true" />
                      </button>
                    </DropdownMenuTrigger>
                    <ComposerMenuContent
                      align="start"
                      onCloseAutoFocus={(event) => {
                        event.preventDefault();
                        const action = workflowActionAfterClose.current;
                        workflowActionAfterClose.current = null;
                        if (action === "change") {
                          window.requestAnimationFrame(() => props.onChangeWorkflow());
                          return;
                        }
                        if (action === "remove") {
                          props.onRemoveWorkflow();
                        }
                        current()?.focus();
                      }}
                    >
                      <DropdownMenuItem onSelect={() => { workflowActionAfterClose.current = "change"; }}>
                        Change workflow…
                      </DropdownMenuItem>
                      <DropdownMenuItem onSelect={() => { workflowActionAfterClose.current = "remove"; }}>
                        Remove workflow
                      </DropdownMenuItem>
                    </ComposerMenuContent>
                  </DropdownMenu>
                ) : null}
                {collapsed ? <div className="composer-status">{placeholder}</div> : null}
                <div className="composer-end">
                  {props.proIntro ? (
                    <OneTimeNotice
                      noticeId={props.proIntro.noticeId}
                      audienceId={props.proIntro.audienceId}
                      enabled={props.proIntro.enabled}
                      title={props.proIntro.title}
                      description={props.proIntro.description}
                      side="top"
                      align="end"
                      sideOffset={10}
                    >
                      {modeTag}
                    </OneTimeNotice>
                  ) : (
                    modeTag
                  )}
                  {running ? (
                    <>
                      {/* Steer, then Queue, then Stop; Stop never moves. Steer reaches
                          the RUNNING agent at its next step; Queue waits the run out. */}
                      {canSteer ? (
                        <>
                          <ComposerTooltip label="Steer this run now — ⌘↵">
                            <Button
                              size="icon"
                              type="button"
                              variant="ghost"
                              onClick={props.onSteer}
                              aria-label="Steer this run"
                              className="composer-control composer-steer"
                            >
                              <Zap size={18} />
                            </Button>
                          </ComposerTooltip>
                          <ComposerTooltip label="Queue for after this run">
                            <Button
                              size="icon"
                              type="button"
                              variant="ghost"
                              onClick={props.onQueue}
                              aria-label="Queue follow-up"
                              className="composer-control composer-queue"
                            >
                              <ArrowUp size={18} />
                            </Button>
                          </ComposerTooltip>
                        </>
                      ) : null}
                      <Button
                        size="icon"
                        type="button"
                        variant="ghost"
                        onClick={props.onStop}
                        aria-label="Stop response"
                        title="Stop response"
                        className="composer-control composer-stop"
                      >
                        <Square className="size-3.5 fill-current" />
                        <span>Stop</span>
                      </Button>
                    </>
                  ) : (
                    <ComposerTooltip
                      disabled={submitDisabled}
                      className="app-composer-submit-tooltip"
                      label={
                        <span className="app-composer-submit-tooltip-row">
                          <span>Send prompt</span>
                          <span className="app-composer-submit-tooltip-key" aria-hidden="true">
                            ↵
                          </span>
                          <span className="sr-only">
                            Press Enter to send. Shift+Enter starts a new line.
                          </span>
                        </span>
                      }
                    >
                      <Button
                        size="icon"
                        type="submit"
                        disabled={submitDisabled}
                        aria-label="Send prompt"
                        className="composer-control composer-send"
                      >
                        <ArrowUp size={18} />
                      </Button>
                    </ComposerTooltip>
                  )}
                </div>
              </div>
            </div>
          </PopoverPrimitive.Anchor>
        </form>
        <PopoverPrimitive.Portal>
          <PopoverPrimitive.Content
            className="composer-popover composer-menus"
            data-kind={menuOpen ? "workflow" : "mention"}
            role="presentation"
            side="top"
            align="start"
            alignOffset={menuOpen ? 0 : mentionAnchor ?? 0}
            sideOffset={8}
            collisionPadding={12}
            sticky="always"
            onOpenAutoFocus={(event) => event.preventDefault()}
            onCloseAutoFocus={(event) => event.preventDefault()}
            onEscapeKeyDown={(event) => {
              if (event.isComposing) event.preventDefault();
            }}
            onInteractOutside={(event) => {
              // Editing the slash/@ query must not dismiss its own suggestions.
              if (cardRef.current?.contains(event.target as Node) && !isControlTarget(event.target)) {
                event.preventDefault();
              }
            }}
          >
            {menuOpen ? menus : picker}
          </PopoverPrimitive.Content>
        </PopoverPrimitive.Portal>
      </TooltipProvider>
    </PopoverPrimitive.Root>
  );
});

export default Composer;
