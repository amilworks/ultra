/**
 * Dev-only page that runs the Lens engine without the application. It uses the same
 * modules as the application; `scripts/verify-lens.mjs` drives it through `window.lens`.
 *
 * Not part of the app bundle: reached only through lens-harness.html.
 *
 *   ?graphics=webgl   do not use WebGPU, even if there is one
 *   ?workers=2        number of data workers
 */
import { LensEngine, type StopReason } from "@/lens/engine/client";
import { loadDocument } from "@/lens/engine/document";
import { browserPlatform } from "@/lens/engine/platform";
import type { Camera, GpuDescription, Opened, Report, Stage, View } from "@/lens/engine/protocol";
import { Encoder } from "@/lens/shell/video/encoder";

/** What is shown, and how. The example `export` of `lens-testkit` writes them. */
interface Scene {
  view: View;
  stage: Stage;
  /** Without one the camera shows everything. */
  camera?: Camera | null;
}

const parameters = new URLSearchParams(window.location.search);

const platformOfPage = () => {
  const platform = browserPlatform();
  if (parameters.get("graphics") === "webgl") platform.hasWebGpu = false;
  const workers = Number(parameters.get("workers"));
  if (workers > 0) platform.machine.workers = workers;
  return platform;
};

/** Whether everything has arrived and the exact picture is on screen. */
const isAtRest = ({ loading, viewports }: Report): boolean =>
  loading === 0 && viewports.every(({ state, exact }) => state === "complete" && exact);

/** An engine somewhere on the page, and everything it has said. */
class Place {
  readonly container = document.createElement("div");
  readonly engine: LensEngine;
  readonly ready: GpuDescription[] = [];
  /** Of the open file. */
  reports: (Report & { at: number })[] = [];
  readonly faults: string[] = [];
  readonly stopped: { reason: StopReason; message: string }[] = [];
  private readonly watchers = new Set<() => void>();

  constructor(left = 0) {
    this.container.style.cssText = `position: absolute; top: 0; left: ${left}px`;
    document.body.append(this.container);
    const tell = () => this.watchers.forEach((look) => look());
    this.engine = new LensEngine(
      this.container,
      {
        onReady: (gpu) => {
          this.ready.push(gpu);
          tell();
        },
        onReport: (report) => {
          this.reports.push({ ...report, at: performance.now() });
          tell();
        },
        onFault: (message) => this.faults.push(message),
        onStopped: (reason, message) => {
          this.stopped.push({ reason, message });
          tell();
        },
      },
      platformOfPage(),
    );
  }

  async open(url: string): Promise<Opened> {
    const document = await loadDocument(url);
    this.reports = [];
    return this.engine.open(document);
  }

  /** One pixel of the picture is one pixel of the screen. */
  setStage(stage: Stage): void {
    const [width, height] = stage.size.map((edge) => edge / window.devicePixelRatio);
    this.container.style.width = `${width}px`;
    this.container.style.height = `${height}px`;
    this.engine.setStage(stage);
  }

  show({ stage, view, camera }: Scene): void {
    this.setStage(stage);
    this.engine.setView(view);
    if (camera) this.engine.gesture(1, { kind: "place", camera, fitted: false });
  }

  /** What `find` finds, now or later. Fails as soon as the engine gives up. */
  private wait<T>(find: () => T | undefined, ms: number): Promise<T> {
    return new Promise((resolve, reject) => {
      const end = (action: () => void) => {
        this.watchers.delete(look);
        clearTimeout(timer);
        action();
      };
      const look = () => {
        const [stop] = this.stopped;
        const found = find();
        if (stop) end(() => reject(new Error(`it gave up (${stop.reason}): ${stop.message}`)));
        else if (found) end(() => resolve(found));
      };
      const timer = window.setTimeout(() => {
        const last = JSON.stringify([this.reports.slice(-1)[0], ...this.faults]);
        end(() => reject(new Error(`nothing after ${ms} ms. The last report and faults: ${last}`)));
      }, ms);
      this.watchers.add(look);
      look();
    });
  }

  /** The GPU that it draws with. */
  start(ms: number): Promise<GpuDescription> {
    return this.wait(() => this.ready[0], ms);
  }

  /** The first report from now on, or the last one so far, that `is` right. */
  until(is: (report: Report) => boolean, ms: number): Promise<Report> {
    return this.wait(() => this.reports.slice(-1).find(is), ms);
  }

  /** Resolves once the exact picture is on screen. */
  rest(ms = 30_000): Promise<Report> {
    return this.until(isAtRest, ms);
  }

  /** The container stays, so that what the engine leaves behind can be seen. */
  dispose(): void {
    this.engine.dispose();
  }
}

const harness = { Place, loadDocument, Encoder };

declare global {
  interface Window {
    lens: typeof harness;
  }
}
window.lens = harness;
