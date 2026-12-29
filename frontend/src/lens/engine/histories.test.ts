/** What no single test thinks of: files that open, are refused and closed, workers that stop or
 * grow, modules that come late, questions and pictures, in any order. */
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  build,
  camera,
  type DataThread,
  document_,
  fileOf,
  lateModules,
  opened,
  reportOf,
  settle,
  shownBy,
  type Single,
  stageOf,
  viewOf,
} from "./standIns";

vi.mock("./wasm/data_bg.wasm?url", () => ({ default: "data.wasm" }));
vi.mock("./wasm/render_webgl_bg.wasm?url", () => ({ default: "webgl.wasm" }));
vi.mock("./wasm/render_webgpu_bg.wasm?url", () => ({ default: "webgpu.wasm" }));

const HISTORIES = 300;
const STEPS = 40;

/** Numbers from 0 to 1 that look random and are the same in every run (Mulberry32). */
const numbers = (seed: number) => () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

/** Plays one history. Returns what is wrong, whether the engine gave up, and how many data workers
 * were replaced because they had grown. */
const play = async (seed: number) => {
  const next = numbers(seed);
  const pick = <T>(list: readonly T[]) => list[Math.floor(next() * list.length)];
  let now = 0;
  vi.spyOn(performance, "now").mockImplementation(() => now);
  const late = lateModules();
  const world = build(next() < 0.5 ? { module: late.module } : {});
  const { engine, events, container } = world;
  const problems = new Set<string>();
  const check = (isRight: boolean, problem: string) => {
    if (!isRight) problems.add(problem);
  };

  let waiting = 0;
  const follow = (promise: Promise<unknown>) => {
    waiting += 1;
    const end = () => void (waiting -= 1);
    promise.then(end, end);
  };
  /** What the interface has set. A view and a camera belong to a file. */
  let wanted: { stage: unknown; view: unknown; scale: number } = {
    stage: null,
    view: null,
    scale: camera.scale,
  };
  const refused = new Set<number>();
  const isAlive = (thread: { isTerminated: boolean }) => !thread.isTerminated;
  /** Without a module it does not hear anything. */
  const isReader = (thread: DataThread) => isAlive(thread) && thread.all("init").length > 0;
  const heard = new Map<DataThread, number>();
  /** Answers what it was told about files since the last time. All of them find the same in a file,
   * and some have grown with it. */
  const readOn = (thread: DataThread) => {
    const commands = thread.commands.slice(heard.get(thread));
    heard.set(thread, thread.commands.length);
    for (const command of commands) {
      if (command.kind === "close") {
        thread.say({ kind: "closed", memory: pick([1, 100]) * 2 ** 20 });
      } else if (command.kind === "open") {
        const { file } = command;
        if (refused.has(file)) thread.say({ kind: "refused", file, message: "no picture" });
        else thread.say({ kind: "opened", file, opened, isShared: true });
      }
    }
  };
  const answerAll = () => {
    for (const thread of world.datas.filter(isAlive)) {
      for (const { id } of thread.all("contrast")) {
        thread.say({ kind: "contrast", id, contrast: null });
      }
    }
    for (const { id } of world.latest().all("capture")) {
      world.latest().say({ kind: "captured", id, captured: null });
    }
  };
  /** Another picture is asked for. An old one must not stand for it. */
  const another = (change: Partial<typeof wanted>) => {
    wanted = { ...wanted, ...change };
    check(container.children.length <= 1, "an old picture covers another one");
  };

  const actions: Record<string, () => unknown> = {
    open: () => {
      follow(engine.open(document_));
      if (next() < 0.1) refused.add(Math.max(...world.datas.filter(isAlive).map(fileOf)));
      another({ view: null, scale: camera.scale });
    },
    close: () => {
      engine.close();
      another({ view: null, scale: camera.scale });
    },
    stage: () => {
      const stage = stageOf(Math.ceil(next() * 1000));
      engine.setStage(stage);
      another({ stage });
    },
    view: () => {
      const view = viewOf(now);
      engine.setView(view);
      another({ view });
    },
    camera: () => {
      const scale = next();
      engine.gesture(7, { kind: "place", camera: { ...camera, scale }, fitted: false });
      another({ scale });
    },
    read: () => {
      const readers = world.datas.filter(isReader);
      if (readers.length) readOn(pick(readers));
    },
    ask: () => {
      const controller = new AbortController();
      const isGlance = next() < 0.5;
      follow(engine.contrast(Math.floor(next() * 4), { isGlance }, controller.signal));
      if (next() < 0.3) controller.abort();
    },
    capture: () => follow(engine.capture()),
    answer: answerAll,
    report: () => {
      const { file, view, cameras } = shownBy(world.latest());
      if (!file || !view) return;
      const [viewport] = reportOf(pick(["loading", "preview", "complete"])).viewports;
      const report = { viewports: [{ ...viewport, camera: cameras.plane ?? camera }] } as never;
      world.latest().say({ kind: "report", file, report });
    },
    "stop the renderer": () => {
      const reason = pick(["lost", "crash", "memory", "fault"] as const);
      world.latest().say({ kind: "stopped", reason, message: "x" });
    },
    "stop a data worker": () => pick(world.datas.filter(isAlive))?.stop("crash", "x"),
    arrive: late.arrive,
    wait: settle,
  };
  // What is done most is what a person does.
  const names = [...Object.keys(actions), "open", "read", "read", "view", "stage", "wait"];
  for (let step = 0; step < STEPS; step++) {
    now += next() * 45_000;
    await actions[pick(names)]();
    check(container.children.length <= 2, "more than two canvases");
  }

  // Everything that is on its way arrives, and everybody answers.
  await late.arrive();
  const isOver = events.onStopped.mock.calls.length > 0;
  if (!isOver) {
    // First those that have grown, and then the new ones in their place.
    for (let i = 0; i < 2; i++) {
      world.datas.filter(isReader).forEach(readOn);
      await late.arrive();
    }
    const readers = world.datas.filter(isAlive);
    check(readers.length === 2, "not two data workers");
    check(world.renders.filter(isAlive).length === 1, "not one renderer");
    const [{ ports }] = world.latest().all("init");
    for (const { index, port } of world.latest().all("reader")) ports[index] = port;
    const ends = (ports as unknown as Single[]).map(({ other }) => other);
    const connected = readers.map((thread) => thread.all("connect").pop()?.port as unknown);
    const isRight = ends.every((end) => connected.includes(end));
    check(isRight, "the renderer asks a worker that has ended");
    readers.forEach(readOn);
    answerAll();
    await settle();
    check(waiting === 0, "somebody waits for an answer that nobody will give");
    const { stage, file, view, cameras } = shownBy(world.latest());
    check(stage === wanted.stage, "not the stage that was set");
    if (file) {
      check(file === fileOf(readers[0]), "not the file that was opened last");
      check(view === wanted.view, "not the view that was set");
      // Without a word the renderer takes this one.
      check((cameras.plane ?? camera).scale === wanted.scale, "not the camera that was placed");
    }
    const last = readers[0].commands
      .filter(({ kind }) => kind === "open" || kind === "close")
      .pop();
    // The renderer hears of a file with the first view.
    const isOpen = last?.kind === "open" && !refused.has(last.file) && wanted.view !== null;
    check(Boolean(file) === isOpen, "a file is open that should not be, or the other way round");
  }
  engine.dispose();
  await settle();
  check(waiting === 0, "somebody waits for an engine that has ended");
  const all = [...world.renders, ...world.datas];
  check(!all.some(isAlive), "a worker is left");
  check(!all.some((thread) => thread.late), "a worker was told something after its end");
  check(container.children.length === 0, "a canvas is left");
  check(events.onStopped.mock.calls.length <= 1, "it stopped twice");
  const replaced = world.renders.flatMap((thread) => thread.all("reader")).length;
  return { problems: [...problems], isOver, replaced };
};

describe("any order of events", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("ends with the picture that was asked for last, and every promise ends", async () => {
    let [over, allReplaced] = [0, 0];
    for (let seed = 1; seed <= HISTORIES; seed++) {
      const { problems, isOver, replaced } = await play(seed);
      expect({ seed, problems }).toEqual({ seed, problems: [] });
      if (isOver) over += 1;
      allReplaced += replaced;
    }
    // Some engines give up, most do not.
    expect(over).toBeGreaterThan(HISTORIES / 20);
    expect(over).toBeLessThan(HISTORIES / 2);
    expect(allReplaced).toBeGreaterThan(HISTORIES / 5);
    // It takes a second, but not on a machine that is busy with other tests.
  }, 60_000);
});
