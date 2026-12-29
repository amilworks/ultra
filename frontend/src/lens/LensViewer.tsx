/** Shows a file with the Lens engine. The workspace mounts it and gives it one file after the
 * other. */
import {
  useEffect,
  useEffectEvent,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { Tabs, TabsContent } from "@/components/ui/tabs";
import { focusCameFromKeyboard } from "@/lib/focusSource";
import type { ApiClient } from "@/lib/api";
import { cn } from "@/lib/utils";
import { normalizeViewerCalibrations } from "@/lib/viewerManifest";
import type { UploadViewerInfo } from "@/types";
import { pictureBeside, type Step } from "./model/pictures";
import { placeName } from "./model/plate";
import type { MaskMessage } from "./model/savedMasks";
import { axesOf, hasPanel } from "./model/source";
import type { Course } from "./model/course";
import { chooseView, type Cover, type LensState, type LensView } from "./model/state";
import { courseNow } from "./session/commands";
import { LensController, type Status } from "./session/controller";
import type { Memory } from "./session/memory";
import type { LensSession } from "./session/session";
import { LensProvider } from "./shell/context";
import { focusStage, isFocusFree, isFocusNowhere, openList, presentOf } from "./shell/focus";
import { useFading, useFullscreen, useIsPhone } from "./shell/fullscreen";
import { useKeys } from "./shell/keys";
import { KeysDialog } from "./shell/KeysDialog";
import { Menu } from "./shell/Menu";
import { MenuButton } from "./shell/MenuButton";
import { Metadata } from "./shell/Metadata";
import type { Offered } from "./shell/Offers";
import { Panel } from "./shell/panel/Panel";
import { createSpeech, Spoken } from "./shell/Spoken";
import { Stage } from "./shell/stage/Stage";
import { StageProblem } from "./shell/StageProblem";
import { Toolbar } from "./shell/Toolbar";
import { canEncode } from "./shell/video/encoder";
import { VideoDialog } from "./shell/video/VideoDialog";
import { createStore, useStore, useWhole, type Store } from "./store";
import "./lens.css";

export interface LensViewerProps {
  /** `null` for as long as nothing is known about the next file. */
  fileId: string | null;
  /** The files that are open together and may be pictures, this one included. */
  row: string[];
  name: string;
  /** A store is a folder and not one file, whatever its name. */
  isFolder: boolean;
  /** What kind of file it is, and how large. */
  context: string | null;
  apiClient: ApiClient;
  /** What was set for each file. It outlives the viewer. */
  memory: Memory;
  /** Shows what else is in the file than pictures, such as its tables. `null` if there is nothing. */
  data?: ReactNode;
  /** A file is open. `samples` says how many it has along each of its axes. */
  onOpened: (fileId: string, samples: number[], place: string | null) => void;
  /** This viewer cannot show the file, perhaps because its content is broken. */
  onRefused: (fileId: string, isDamaged: boolean) => void;
  /** It cannot show any file in this browser. */
  onNoGpu: () => void;
  /** `null` if there is no other viewer for the file. */
  onUsePrevious: (() => void) | null;
  /** What that is called. It is `the previous viewer` if nobody says so. */
  previousName?: string;
  /** A threshold was saved with the file, or taken away from it. This is what the file has now. */
  onMasksSaved: (fileId: string, saved: UploadViewerInfo["viewer_calibrations"]) => void;
}

const NOTHING: Store<LensState | null> = createStore<LensState | null>(null);

/** What a tab of the toolbar stands for. */
const tabOf = (state: LensState | null): LensView | Cover | "" =>
  state ? (state.cover ?? state.view) : "";

/** Of what somebody wants a video. */
interface Filmed {
  stage: Element;
  session: LensSession;
  /** What goes on in it at first. */
  course: Course | null;
}

export function LensViewer(props: LensViewerProps) {
  const { fileId, row, name, isFolder, context, apiClient, memory, data = null } = props;
  const { onOpened, onRefused, onNoGpu, onUsePrevious, previousName, onMasksSaved } = props;
  const hasMore = data !== null;
  const [controller] = useState(() => new LensController(memory));
  const [speech] = useState(createSpeech);
  const [shell, setShell] = useState<HTMLElement | null>(null);
  const [panes, setPanes] = useState<HTMLElement | null>(null);
  const host = useRef<HTMLDivElement>(null);
  const status = useWhole(controller.status);
  const isStepping = status.kind === "opening" && status.isSameFile === true;
  const fullscreen = useFullscreen(shell);
  useFading(shell, panes, fullscreen.isOn);
  const isPhone = useIsPhone();
  const [isPanelHidden, setPanelHidden] = useState(false);
  const [showsKeys, setShowsKeys] = useState(false);
  const [canFilm, setCanFilm] = useState(false);
  useEffect(() => {
    void canEncode().then(setCanFilm);
  }, []);
  const [filmed, setFilmed] = useState<Filmed | null>(null);

  // The next file often is there at once. Until then the controls of the one before stay in
  // their places, so that nothing flickers.
  const [last, setLast] = useState<Extract<Status, { kind: "open" }> | null>(null);
  if (status.kind === "open" && status !== last) setLast(status);
  if ((status.kind === "problem" || status.kind === "refused") && last) {
    setLast(null);
    // It would open again by itself with the next file.
    setShowsKeys(false);
  }
  const session = last?.session ?? null;
  const isWaiting = status.kind === "opening";
  // On a phone the picture is alone in full screen.
  const isAlone = fullscreen.isOn && (isPhone || isPanelHidden);
  const tab = useStore(session?.state ?? NOTHING, tabOf);

  /** What had the focus before the controls were switched off, which takes it away. */
  const focused = useRef<HTMLElement | null>(null);
  const onStatus = useEffectEvent(() => {
    const present = controller.status.get();
    const { activeElement } = document;
    if (present.kind === "opening" && activeElement instanceof HTMLElement) {
      if (shell?.contains(activeElement) && !isFocusFree(shell)) {
        focused.current = openList(shell) ?? activeElement;
      }
    }
    if (fileId === null) return;
    if (present.kind === "refused") {
      if (controller.hasNoGpu) onNoGpu();
      else onRefused(fileId, present.isDamaged);
    }
    if (present.kind === "open") {
      const { picture, session } = present;
      const { file } = session;
      // React does the same in a moment. But the engine is told now how large the stage is.
      if (hasPanel(file) && !isAlone) panes?.setAttribute("data-viewer-panel", "true");
      else panes?.removeAttribute("data-viewer-panel");
      const samples = axesOf(file).map((axis) => file.size[axis]);
      onOpened(fileId, samples, file.plate && placeName(file.plate, picture));
    }
  });
  // All of this happens before the browser paints: the picture of the file before must not be
  // seen under the name of the next.
  useLayoutEffect(() => controller.status.subscribe(() => onStatus()), [controller]);
  useLayoutEffect(() => {
    if (!host.current) return;
    controller.attach(host.current);
    return () => controller.detach();
  }, [controller]);
  const onSaved = useEffectEvent(onMasksSaved);
  const openFile = useEffectEvent(() => {
    if (fileId === null) {
      controller.close();
      return;
    }
    const saveMasks = async (message: MaskMessage) => {
      const patch = { ultra_viewer_calibration_v1: message };
      const { resource } = await apiClient.patchResourceMetadata(fileId, patch);
      const saved = resource.metadata?.ultra_viewer_calibration_v1;
      onSaved(fileId, normalizeViewerCalibrations(saved, message.source_sha256));
    };
    const { url, headers } = apiClient.lensDocument(fileId);
    controller.open({ key: fileId, name, row, hasMore, url, headers, saveMasks });
  });
  // Another row alone opens nothing.
  useLayoutEffect(() => openFile(), [controller, apiClient, fileId, hasMore]);

  useEffect(() => {
    if (!shell || !session) return;
    const before = focused.current;
    focused.current = null;
    if (!isFocusFree(shell)) return;
    presentOf(shell, before)?.focus({ preventScroll: true });
    if (isFocusFree(shell)) focusStage(shell, session);
  }, [shell, session]);

  // Full screen hides everything else, and takes buttons away when it ends.
  const keepFocus = useEffectEvent(() => {
    if (shell && session && !shell.contains(document.activeElement)) focusStage(shell, session);
  });
  useEffect(() => {
    if (!fullscreen.isOn) return;
    keepFocus();
    return () => keepFocus();
  }, [fullscreen.isOn]);

  const showKeys = () => setShowsKeys(true);
  // Not the one before either, when the next one has just been chosen.
  const open = last?.key === fileId && !isWaiting ? session : null;
  const showsData = open !== null && tab === "data";
  /** The file whose data somebody has looked at. While its pictures are seen, that stays as it
   * was left. */
  const [dataOf, setDataOf] = useState<string | null>(null);
  if (showsData && dataOf !== fileId) setDataOf(fileId);
  const { say } = speech;
  const onStep = (step: Step, isHeld: boolean): string | null => {
    if (!last || (isWaiting && !isStepping) || last.session.state.get().cover) return null;
    // Held, a key waits for each picture, so that all of them are seen.
    if (isHeld && !controller.isThere) return null;
    const { picture, session } = last;
    const asked = controller.asked.get() ?? picture;
    const next = pictureBeside(session.file, { open: picture, asked, lost: controller.lost }, step);
    if (next === null) return null;
    controller.openPicture(next.path);
    return next.spoken;
  };
  const onKeyDown = useKeys({
    viewer: shell,
    session: open,
    isWaiting,
    fullscreen,
    onHelp: showKeys,
    onStep,
    say,
  });

  /** A click beside the controls gives the focus to nothing. The keys go on from the picture. */
  const onClick = () => {
    if (shell && session && isFocusNowhere(shell)) focusStage(shell, session);
  };

  const onTab = (value: string) => session?.apply(chooseView(value as LensView | Cover));
  /** After a view was chosen with the pointer, the keys belong to the picture. */
  const onTabPressed = () => {
    if (shell && session && !focusCameFromKeyboard()) focusStage(shell, session);
  };

  const showsPanel = session !== null && hasPanel(session.file) && !isAlone;
  // Nearly every file has one. Its place is kept, so that the words do not move when it comes.
  const keepsPlace = session === null && isWaiting && !isAlone;
  const downloadUrl = fileId === null ? null : apiClient.resourceDownloadUrl(fileId);
  const openVideo = () => {
    const stage = shell?.querySelector(".lens-stage");
    if (!stage || !session) return;
    setFilmed({ stage, session, course: courseNow(session) });
    session.player.pause();
  };
  const video = filmed && filmed.session === session && !isWaiting ? filmed : null;
  const offered: Offered = {
    name,
    downloadUrl,
    isFolder,
    fullscreen,
    onVideo: canFilm ? openVideo : null,
    onKeys: showKeys,
    onUsePrevious,
    previousName,
  };
  const onMenuClosed = () => {
    if (shell && session) focusStage(shell, session);
  };
  return (
    <LensProvider
      value={last && { ...last, name, controller, hasOthers: row.length > 1, portal: shell, say }}
    >
      <section
        ref={setShell}
        aria-label="Image viewer"
        className={cn("viewer-shell lens-shell", fullscreen.isOn && "viewer-shell-css-fullscreen")}
        data-viewer-fullscreen={fullscreen.isOn ? "true" : undefined}
        onKeyDown={onKeyDown}
        onClick={onClick}
      >
        <Tabs value={tab} onValueChange={onTab} className="viewer-surface-tabs">
          <Toolbar
            file={session?.file ?? null}
            isWaiting={isWaiting}
            name={name}
            context={context}
            fullscreen={fullscreen}
            isPhone={isPhone}
            isCovered={tab === "data" || tab === "metadata"}
            isPanelHidden={isPanelHidden}
            onPanelHidden={setPanelHidden}
            onTabPressed={onTabPressed}
            menu={session ? <MenuButton {...offered} onClosed={onMenuClosed} /> : null}
          />
          <TabsContent
            ref={setPanes}
            value={tab}
            forceMount
            tabIndex={-1}
            className="viewer-panes lens-panes"
            data-viewer-panel={showsPanel || keepsPlace ? "true" : undefined}
            data-view={tab || undefined}
            aria-busy={isWaiting}
          >
            <Menu {...offered} session={open} onClosed={onMenuClosed}>
              <Stage
                host={host}
                status={status}
                session={session}
                // A video has no panel beside it.
                showsPanel={showsPanel && !video}
              />
            </Menu>
            {showsPanel ? <Panel isWaiting={isWaiting} isStepping={isStepping} /> : null}
            {hasMore && fileId !== null && dataOf === fileId ? (
              <div
                className="lens-cover lens-data"
                role="group"
                aria-label="Data"
                tabIndex={-1}
                inert={!showsData}
              >
                {data}
              </div>
            ) : null}
            {tab === "metadata" && open ? <Metadata name={name} /> : null}
            {status.kind === "problem" ? (
              <StageProblem
                problem={status.problem}
                onRetry={() => controller.reopen()}
                onUsePrevious={onUsePrevious}
                previousName={previousName}
              />
            ) : null}
          </TabsContent>
        </Tabs>
        {last ? <KeysDialog open={showsKeys} onOpenChange={setShowsKeys} /> : null}
        {video ? (
          <VideoDialog
            name={name}
            stage={video.stage}
            course={video.course}
            onClose={() => setFilmed(null)}
          />
        ) : null}
        <Spoken words={speech.words} />
      </section>
    </LensProvider>
  );
}
