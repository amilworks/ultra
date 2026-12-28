import { afterEach, describe, expect, it, vi } from "vitest";

import { LensRefusedError } from "./client";
import type { CapturedPixels, InSight, Opened, Report } from "./protocol";
import {
  build,
  camera,
  document_,
  fileOf,
  lateModules,
  opened,
  report,
  reportOf,
  settle,
  show,
  shownBy,
  stage,
  stageOf,
  view,
  viewOf,
  volume,
} from "./standIns";

vi.mock("./wasm/data_bg.wasm?url", () => ({ default: "data.wasm" }));
vi.mock("./wasm/render_webgl_bg.wasm?url", () => ({ default: "webgl.wasm" }));
vi.mock("./wasm/render_webgpu_bg.wasm?url", () => ({ default: "webgpu.wasm" }));

const superseded = { name: "AbortError" };
const lost = { kind: "stopped", reason: "lost", message: "gone" } as const;

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("the workers of a LensEngine", () => {
  it("are connected, every data worker with the renderer", async () => {
    const { datas, latest, container } = build();
    await settle();
    expect(datas).toHaveLength(2);
    for (const data of datas) expect(data.kinds).toEqual(["connect", "init"]);
    const [init] = latest().all("init");
    expect(init.ports).toHaveLength(2);
    expect(init.graphics).toBe("webgpu");
    // Its picture is described elsewhere.
    expect(container.firstElementChild).toHaveAttribute("aria-hidden", "true");
  });

  it.each([
    [false, 2, { cacheMib: 128, fetches: 24 }],
    [false, 6, { cacheMib: 42, fetches: 24 }],
    [true, 2, { cacheMib: 24, fetches: 24 }],
  ])("share memory (handheld: %s, %i workers)", async (handheld, workers, share) => {
    const { engine, datas } = build({ machine: { memoryGb: null, handheld, workers } });
    await settle();
    engine.open(document_).catch(() => undefined);
    const file = { kind: "open", file: expect.any(Number), document: document_, ...share };
    // The first one has all of it for a file that only one can read.
    const alone = { cacheMib: handheld ? 48 : 256, fetches: 64 };
    const [first, ...others] = datas.map((data) => data.all("open"));
    expect(first).toEqual([{ ...file, alone }]);
    for (const other of others) expect(other).toEqual([{ ...file, alone: null }]);
  });

  it("are told nothing after their end, however late the modules come", async () => {
    const { module, arrive } = lateModules();
    const world = build({ module });
    world.datas[0].stop("crash", "trap");
    world.latest().say(lost);
    await arrive();
    expect(world.datas.map(({ kinds }) => kinds)).toEqual([
      ["connect"],
      ["connect"],
      ["connect", "connect", "init"],
      ["connect", "connect", "init"],
    ]);
    expect(world.renders.map(({ kinds }) => kinds)).toEqual([
      ["prepare"],
      ["prepare"],
      ["prepare", "init"],
    ]);
  });

  it("are not heard after their end", async () => {
    const world = build();
    await settle();
    const file = await show(world);
    const answer = world.engine.contrast(0);
    const [{ id }] = world.datas[0].all("contrast");
    const [renderer, data] = [world.latest(), world.datas[0]];
    data.stop("crash", "trap");
    await settle();
    const counts = () => [world.renders.length, world.datas.length];
    const before = counts();
    world.events.onReport.mockClear();
    renderer.say({ kind: "report", file, report });
    renderer.say(lost);
    renderer.stop("crash", "again");
    data.say({ kind: "contrast", id, contrast: null });
    data.say({ kind: "stopped", message: "again" });
    data.stop("crash", "again");
    await settle();
    expect(counts()).toEqual(before);
    expect(world.events.onReport).not.toHaveBeenCalled();
    // The new worker has the question.
    const contrast = {
      window: { low: 2, high: 90 },
      range: { low: 0, high: 255 },
      isFinal: true,
      middle: null,
      outside: null,
      looksLikeLabels: false,
    };
    world.datas[2].say({ kind: "contrast", id, contrast });
    await expect(answer).resolves.toEqual(contrast);
  });

  it("say what happens to them", async () => {
    const world = build();
    await settle();
    await show(world);
    const gpu = { name: "a GPU" } as never;
    world.latest().say({ kind: "ready", gpu });
    world.latest().say({ kind: "fault", message: "not understood" });
    world.latest().say(lost);
    expect(world.events.onReady.mock.calls).toEqual([[gpu]]);
    expect(world.events.onFault.mock.calls).toEqual([
      ["not understood"],
      ["render worker stopped (lost): gone"],
    ]);
  });

  it("try everything again when the network is back", async () => {
    const world = build();
    await settle();
    await show(world);
    world.network.listeners.forEach((listener) => listener());
    expect(world.latest().kinds).toEqual(["prepare", "init", "stage", "open", "view", "retry"]);
  });

  it("leave nothing behind", async () => {
    const world = build();
    await settle();
    const file = await show(world);
    const capture = world.engine.capture();
    world.engine.dispose();
    await expect(capture).rejects.toMatchObject(superseded);
    expect(world.container.children).toHaveLength(0);
    expect(world.network.listeners.size).toBe(0);
    expect([...world.renders, ...world.datas].every((thread) => thread.isTerminated)).toBe(true);
    world.renders[0].say({ kind: "report", file, report });
    expect(world.events.onReport).toHaveBeenCalledTimes(1);
    for (const late of [world.engine.open(document_), world.engine.capture()]) {
      await expect(late).rejects.toMatchObject(superseded);
    }
  });
});

describe("a file", () => {
  it("that only one worker reads is asked about there, also by the renderer", async () => {
    const world = build();
    await settle();
    const [reader, other] = world.datas;
    const promise = world.engine.open(document_);
    reader.say({ kind: "opened", file: fileOf(reader), opened, isShared: false });
    await promise;
    world.engine.setStage(stage);
    world.engine.setView(view);
    expect(world.latest().all("open")).toMatchObject([{ readers: 1 }]);
    world.engine.contrast(1).catch(() => undefined);
    expect([reader, other].map((data) => data.all("contrast").length)).toEqual([1, 0]);
    // The next file may be another one.
    world.engine.open(document_).catch(() => undefined);
    other.say({ kind: "opened", file: fileOf(other), opened, isShared: true });
    world.engine.contrast(1).catch(() => undefined);
    expect([reader, other].map((data) => data.all("contrast").length)).toEqual([1, 1]);
    world.engine.setView(view);
    expect(world.latest().all("open")[1]).toMatchObject({ readers: 2 });
  });

  it("opens with the first answer", async () => {
    const world = build();
    await settle();
    await show(world);
    world.datas[1].say({ kind: "opened", file: fileOf(world.datas[1]), opened, isShared: true });
    expect(world.latest().kinds).toEqual(["prepare", "init", "stage", "open", "view"]);
    expect(world.events.onReport).toHaveBeenCalledWith(report);
  });

  it("can be there before the modules are", async () => {
    const { module, arrive } = lateModules();
    const world = build({ module });
    const promise = world.engine.open(document_);
    world.engine.setStage(stage);
    await settle();
    expect(world.datas[0].kinds).toEqual(["connect"]);
    // Its own part of the program need not wait for the module.
    expect(world.latest().commands).toEqual([{ kind: "prepare", graphics: "webgpu" }]);
    await arrive();
    // Each of them hears it once.
    for (const data of world.datas) expect(data.kinds).toEqual(["connect", "init", "open"]);
    expect(world.latest().kinds).toEqual(["prepare", "init", "stage"]);
    world.datas[0].say({ kind: "opened", file: fileOf(world.datas[0]), opened, isShared: true });
    await expect(promise).resolves.toBe(opened);
    world.engine.setView(view);
    expect(world.latest().kinds).toEqual(["prepare", "init", "stage", "open", "view"]);
  });

  it("is drawn from its first view on, not in one of the renderer's own", async () => {
    const world = build();
    await settle();
    const promise = world.engine.open(document_);
    world.engine.setStage(stage);
    const file = fileOf(world.datas[0]);
    world.datas[0].say({ kind: "opened", file, opened, isShared: true });
    await promise;
    // Somebody may want to look at the samples first.
    world.engine.contrast(0, { isGlance: true }).catch(() => undefined);
    expect(world.datas[0].kinds).toContain("contrast");
    expect(world.latest().kinds).toEqual(["prepare", "init", "stage"]);
    // The next renderer knows no more.
    world.latest().say(lost);
    await settle();
    expect(world.latest().kinds).toEqual(["prepare", "init", "stage"]);
    world.engine.setView(view);
    world.engine.setView(viewOf(1));
    expect(world.latest().commands.slice(-3)).toEqual([
      { kind: "open", file, info: opened.info, readers: world.datas.length },
      { kind: "view", view },
      { kind: "view", view: viewOf(1) },
    ]);
  });

  it("is shown with what was set while it opened", async () => {
    const world = build();
    await settle();
    const promise = world.engine.open(document_);
    world.engine.setStage(stage);
    world.engine.setView(view);
    world.engine.gesture(7, { kind: "place", camera, fitted: false });
    const file = fileOf(world.datas[0]);
    world.datas[0].say({ kind: "opened", file, opened, isShared: true });
    await promise;
    const wanted = { stage, file, view, cameras: { plane: camera } };
    expect(shownBy(world.latest())).toEqual(wanted);
    // Also by the next renderer.
    world.latest().say(lost);
    await settle();
    expect(shownBy(world.latest())).toEqual(wanted);
  });

  it("is shown where its camera was put before there was a renderer", async () => {
    const { module, arrive } = lateModules();
    const world = build({
      module: (name) => (name === "data" ? Promise.resolve({} as WebAssembly.Module) : module()),
    });
    await settle();
    const promise = world.engine.open(document_);
    world.datas[0].say({ kind: "opened", file: fileOf(world.datas[0]), opened, isShared: true });
    await promise;
    world.engine.setView(view);
    world.engine.gesture(7, { kind: "place", camera, fitted: true });
    // There is nothing yet that could be moved.
    world.engine.gesture(7, { kind: "pan", dx: 4, dy: 0 });
    await arrive();
    expect(world.latest().commands.slice(-2)).toEqual([
      { kind: "view", view },
      { kind: "gesture", viewport: 0, gesture: { kind: "place", camera, fitted: true } },
    ]);
  });

  it("takes nothing over from the one before", async () => {
    const world = build();
    await settle();
    await show(world);
    const promise = world.engine.open(document_);
    const file = fileOf(world.datas[0]);
    world.datas[0].say({ kind: "opened", file, opened, isShared: true });
    await promise;
    const expectOnly = async (wanted: Partial<ReturnType<typeof shownBy>>) => {
      const shown = { stage, file: 0, view: null, cameras: {}, ...wanted };
      expect(shownBy(world.latest())).toEqual(shown);
      world.latest().say(lost);
      await settle();
      expect(shownBy(world.latest())).toEqual(shown);
    };
    await expectOnly({});
    world.engine.setView(viewOf(1));
    await expectOnly({ file, view: viewOf(1) });
  });

  it("empties the canvas before the next one opens, and is not mentioned again", async () => {
    const world = build();
    await settle();
    const file = await show(world);
    const question = world.engine.probe(0, [1, 2, 3], 2, [0]);
    const picture = world.engine.capture();
    world.engine.close();
    for (const promise of [question, picture]) {
      await expect(promise).rejects.toMatchObject(superseded);
    }
    expect(world.latest().kinds.slice(-2)).toEqual(["capture", "close"]);
    for (const data of world.datas) expect(data.kinds[data.kinds.length - 1]).toBe("close");
    const sayMore = () => {
      world.latest().say({ kind: "report", file, report });
      world.datas[0].say({ kind: "refused", file, message: "no picture" });
    };
    sayMore();

    const next = world.engine.open(document_);
    expect(world.latest().kinds.filter((kind) => kind === "close")).toHaveLength(1);
    expect(fileOf(world.datas[0])).not.toBe(file);
    sayMore();
    expect(world.events.onReport).toHaveBeenCalledTimes(1);
    world.datas[0].say({ kind: "opened", file: fileOf(world.datas[0]), opened, isShared: true });
    await expect(next).resolves.toBe(opened);
  });

  it("can leave its picture on the canvas until the next one is there", async () => {
    const world = build();
    await settle();
    await show(world);
    const closings = () => world.latest().all("close").map(({ keepsPicture }) => keepsPicture);
    world.engine.close({ keepsPicture: true });
    expect(closings()).toEqual([true]);
    // Somebody goes on before it is open. The renderer knows how long it has kept the picture.
    world.engine.open(document_).catch(() => undefined);
    world.engine.close({ keepsPicture: true });
    expect(closings()).toEqual([true, true]);
    // There is no other file, but the picture has to go.
    world.engine.close();
    world.engine.close();
    expect(closings()).toEqual([true, true, false]);
  });

  it("may be one that cannot be shown", async () => {
    const world = build();
    await settle();
    const promise = world.engine.open(document_);
    world.datas[0].say({ kind: "refused", file: fileOf(world.datas[0]), message: "no picture" });
    await expect(promise).rejects.toBeInstanceOf(LensRefusedError);
  });

  it("does not come back if it was replaced before it opened", async () => {
    const world = build();
    await settle();
    const first = world.engine.open(document_);
    const early = fileOf(world.datas[0]);
    const second = world.engine.open({ ...document_, text: "{ }" });
    await expect(first).rejects.toMatchObject(superseded);
    world.datas[0].say({ kind: "opened", file: early, opened, isShared: true });
    expect(world.latest().kinds).toEqual(["prepare", "init", "close"]);
    world.engine.dispose();
    await expect(second).rejects.toMatchObject(superseded);
  });
});

describe("a question", () => {
  it("is answered, or forgotten when nobody waits any more", async () => {
    const world = build();
    await settle();
    await show(world);
    const [data] = world.datas;
    const answer = world.engine.probe(0, [1, 2, 3], 2, [0]);
    const [asked] = data.all("probe");
    expect(asked).toMatchObject({ time: 0, index: [1, 2, 3], across: 2, channels: [0] });
    const values = [{ code: "42", physical: 42 }];
    data.say({ kind: "values", id: asked.id, values });
    await expect(answer).resolves.toEqual(values);

    const controller = new AbortController();
    const given = world.engine.probe(0, [1, 2, 3], 2, [0], controller.signal);
    controller.abort();
    await expect(given).rejects.toMatchObject(superseded);
    expect(data.kinds[data.kinds.length - 1]).toBe("cancel");
  });

  it("is not asked if nobody waits, or if there is no file", async () => {
    const world = build();
    await settle();
    await expect(world.engine.contrast(0)).rejects.toMatchObject(superseded);
    await show(world);
    const given = world.engine.contrast(0, {}, AbortSignal.abort());
    await expect(given).rejects.toMatchObject(superseded);
    expect(world.datas.flatMap((data) => data.all("contrast"))).toEqual([]);
  });

  it("is about samples, bins and channels that can be counted", async () => {
    const world = build();
    await settle();
    await show(world);
    const { engine } = world;
    for (const wrong of [12.7, -1, NaN, Infinity, 2 ** 32]) {
      for (const question of [
        engine.probe(wrong, [0, 0, 0], 2, [0]),
        engine.probe(0, [wrong, 0, 0], 2, [0]),
        engine.probe(0, [0, 0, wrong], 2, [0]),
        engine.probe(0, [0, 0, 0], wrong, [0]),
        engine.probe(0, [0, 0, 0], 2, [0, wrong]),
        engine.measure(wrong, { bins: 64 }),
        engine.measure(0, { bins: wrong }),
        engine.contrast(wrong),
        engine.otsu(wrong, 0),
        engine.otsu(0, wrong),
      ]) {
        await expect(question).rejects.toBeInstanceOf(RangeError);
      }
    }
    for (const data of world.datas) expect(data.kinds).toEqual(["connect", "init", "open"]);
  });

  it("may be for a histogram, between two values or of all", async () => {
    const world = build();
    await settle();
    await show(world);
    const range = { low: -5, high: 7 };
    const answers = [
      world.engine.measure(0, { bins: 64, range }),
      world.engine.measure(0, { bins: 64 }),
    ];
    const asked = world.datas[0].all("measure");
    expect(asked).toMatchObject([
      { channel: 0, bins: 64, range },
      { channel: 0, bins: 64, range: null },
    ]);
    const histogram = { ...range, counts: [1, 2] };
    world.datas[0].say({ kind: "histogram", id: asked[0].id, histogram });
    world.datas[0].say({ kind: "histogram", id: asked[1].id, histogram: null });
    await expect(Promise.all(answers)).resolves.toEqual([histogram, null]);
  });

  it("does not listen any more to a signal once there is an answer", async () => {
    const world = build();
    await settle();
    await show(world);
    const { signal } = new AbortController();
    const add = vi.spyOn(signal, "addEventListener");
    const remove = vi.spyOn(signal, "removeEventListener");
    const answer = world.engine.contrast(0, {}, signal);
    const [data] = world.datas;
    data.say({ kind: "contrast", id: data.all("contrast")[0].id, contrast: null });
    await expect(answer).resolves.toBeNull();
    expect(remove.mock.calls.map(([, listener]) => listener)).toEqual(
      add.mock.calls.map(([, listener]) => listener),
    );
  });

  it("about another chunk can be answered at the same time", async () => {
    const world = build();
    await settle();
    // Three channels are stored in one chunk.
    const levels = [{ chunk: { c: 1 } }, { chunk: { c: 3 } }];
    await show(world, { ...opened, info: { ...opened.info, levels } } as unknown as Opened);
    const controller = new AbortController();
    const answers = [0, 1, 3, 5].map((channel) =>
      world.engine.contrast(
        channel,
        { isGlance: channel === 1 },
        channel === 5 ? controller.signal : undefined,
      ),
    );
    const asked = world.datas.map((data) => data.all("contrast"));
    const questions = asked.map((commands) =>
      commands.map(({ channel, isGlance }) => [channel, isGlance]),
    );
    expect(questions).toEqual([
      [
        [0, false],
        [1, true],
      ],
      [
        [3, false],
        [5, false],
      ],
    ]);
    const contrast = {
      window: { low: 2, high: 90 },
      range: { low: 0, high: 255 },
      isFinal: true,
      middle: null,
      outside: null,
      looksLikeLabels: false,
    };
    const [first, second] = world.datas;
    first.say({ kind: "contrast", id: asked[0][1].id, contrast: null });
    first.say({ kind: "contrast", id: asked[0][0].id, contrast });
    const message = "0/c/1 could not be loaded";
    second.say({ kind: "failed", id: asked[1][0].id, failure: "offline", message });
    controller.abort();
    await expect(answers[0]).resolves.toEqual(contrast);
    await expect(answers[1]).resolves.toBeNull();
    await expect(answers[2]).rejects.toMatchObject({ failure: "offline", message });
    await expect(answers[3]).rejects.toMatchObject(superseded);
    expect(second.commands[second.commands.length - 1]).toEqual({
      kind: "cancel",
      id: asked[1][1].id,
    });
  });

  it("about what is on screen of a channel goes where the others about it go", async () => {
    const world = build();
    await settle();
    await show(world);
    const sight = { time: 0, level: 1, from: [0, 0, 3], to: [40, 30, 4] } satisfies InSight;
    const answer = world.engine.contrastInSight(1, sight);
    void world.engine.contrastInSight(1, sight, { isGlance: true });
    const [{ id, ...asked }, { isGlance }] = world.datas[1].all("contrastInSight");
    expect(asked).toEqual({ kind: "contrastInSight", channel: 1, sight, isGlance: false });
    expect(isGlance).toBe(true);
    world.datas[1].say({ kind: "contrast", id, contrast: null });
    await expect(answer).resolves.toBeNull();
    const broken = world.engine.contrastInSight(1, { ...sight, from: [0, 0, -1] });
    await expect(broken).rejects.toThrow("not whole numbers");
  });

  it("about the threshold of a channel goes where the others about it go", async () => {
    const world = build();
    await settle();
    await show(world);
    const answers = [2, 3].map((time) => world.engine.otsu(time, 1));
    const asked = world.datas[1].all("otsu");
    expect(asked.map(({ time, channel }) => [time, channel])).toEqual([
      [2, 1],
      [3, 1],
    ]);
    const otsu = { code: 1310, samples: 9, planes: [0, 4], isExact: true, isUsual: true };
    world.datas[1].say({ kind: "otsu", id: asked[1].id, otsu: null });
    world.datas[1].say({ kind: "otsu", id: asked[0].id, otsu });
    expect(await Promise.all(answers)).toEqual([otsu, null]);
  });

  it("is asked again when a data worker stops, but not for ever", async () => {
    const world = build();
    await settle();
    await show(world);
    const answer = world.engine.probe(0, [1, 2, 3], 2, [0]);
    const [first] = world.datas;
    const [asked] = first.all("probe");
    // It has nothing to do with the renderer.
    world.latest().say(lost);
    await settle();
    expect(first.kinds[first.kinds.length - 1]).toBe("connect");
    first.say({ kind: "stopped", message: "trap" });
    // One more, before the new worker has its module.
    const other = world.engine.contrast(0);
    await settle();
    const second = world.datas[2];
    expect(second.kinds).toEqual(["connect", "init", "open", "probe", "contrast"]);
    expect(second.all("probe")).toEqual([asked]);
    second.stop("crash", "trap");
    await expect(answer).rejects.toMatchObject({ name: "LensDataError", failure: "damaged" });
    await settle();
    expect(world.datas[4].kinds).toEqual(["connect", "init", "open", "contrast"]);
    world.datas[4].say({ kind: "contrast", id: second.all("contrast")[0].id, contrast: null });
    await expect(other).resolves.toBeNull();
  });
});

describe("a picture to save", () => {
  it("is handed over", async () => {
    const world = build();
    await settle();
    await show(world);
    const captured: CapturedPixels = {
      width: 1,
      height: 1,
      pixels: new Uint8Array(4),
      isUnfinished: false,
    };
    const [soon, now] = [world.engine.capture(), world.engine.capture({ withinMs: 0 })];
    const [first, second] = world.latest().all("capture");
    expect([first.withinMs, second.withinMs]).toEqual([5000, 0]);
    world.latest().say({ kind: "captured", id: first.id, captured: null });
    world.latest().say({ kind: "captured", id: second.id, captured });
    await expect(soon).rejects.toThrow("could not be read back");
    await expect(now).resolves.toBe(captured);
  });

  it("does not come from a renderer that has stopped or not begun", async () => {
    const { module, arrive } = lateModules();
    const world = build({ module });
    await expect(world.engine.capture()).rejects.toMatchObject(superseded);
    await arrive();
    const picture = world.engine.capture();
    world.latest().say(lost);
    await expect(picture).rejects.toMatchObject(superseded);
  });
});

describe("after a renderer has stopped", () => {
  it("the next one shows the same", async () => {
    const world = build();
    await settle();
    const file = await show(world);
    // The volume left the stage. Its camera is remembered.
    const slices = { viewports: report.viewports.slice(0, 1) } as Report;
    world.latest().say({ kind: "report", file, report: slices });
    const [before] = world.renders;
    before.say({ kind: "stopped", reason: "crash", message: "unreachable" });
    await settle();
    expect(before.isTerminated).toBe(true);
    const place = (of: typeof camera, fitted: boolean) => ({
      kind: "gesture",
      viewport: 0,
      gesture: { kind: "place", camera: of, fitted },
    });
    const [first, second, ...others] = world.latest().commands;
    expect([first.kind, second.kind]).toEqual(["prepare", "init"]);
    expect(others).toEqual([
      { kind: "stage", stage },
      { kind: "open", file, info: opened.info, readers: 2 },
      { kind: "view", view },
      place(camera, false),
      place(volume, true),
    ]);
    expect(world.events.onStopped).not.toHaveBeenCalled();
  });

  it("its finished picture stays until the next one has it on screen", async () => {
    const world = build();
    await settle();
    const file = await show(world);
    const [old] = world.container.children;
    world.latest().say(lost);
    await settle();
    vi.useFakeTimers();
    for (const unfinished of [
      reportOf("loading"),
      reportOf("preview", false),
      reportOf("complete", false),
    ]) {
      world.latest().say({ kind: "report", file, report: unfinished });
      vi.advanceTimersByTime(60_000);
      expect(world.container.lastElementChild).toBe(old);
    }
    world.latest().say({ kind: "report", file, report });
    vi.advanceTimersByTime(499);
    expect(world.container.lastElementChild).toBe(old);
    vi.advanceTimersByTime(1);
    expect(world.container.contains(old)).toBe(false);
    expect(world.container.children).toHaveLength(1);
  });

  it.each([
    ["a view", (world) => world.engine.setView(viewOf(1))],
    ["a stage", (world) => world.engine.setStage(stageOf(400))],
    ["a gesture", (world) => world.engine.gesture(7, { kind: "zoom", factor: 2, x: 0, y: 0 })],
    ["the end of the file", (world) => world.engine.close()],
  ] as [string, (world: ReturnType<typeof build>) => void][])(
    "its picture goes with %s",
    async (_, act) => {
      for (const isBefore of [false, true]) {
        const world = build();
        await settle();
        await show(world);
        const [old] = world.container.children;
        if (isBefore) act(world);
        world.latest().say(lost);
        expect(world.container.contains(old)).toBe(!isBefore);
        if (!isBefore) act(world);
        expect(world.container.contains(old)).toBe(false);
        expect(world.container.children).toHaveLength(1);
      }
    },
  );

  it("an unfinished picture does not take the place of a finished one", async () => {
    const world = build();
    await settle();
    const file = await show(world);
    const [finished] = world.container.children;
    world.latest().say(lost);
    await settle();
    world.latest().say({ kind: "report", file, report: reportOf("loading") });
    world.latest().say(lost);
    expect(world.container.lastElementChild).toBe(finished);
    expect(world.container.children).toHaveLength(2);
    // The third has it, and stops too. Now its picture is the one that stays.
    await settle();
    vi.useFakeTimers();
    world.latest().say({ kind: "report", file, report });
    const [third] = world.container.children;
    vi.advanceTimersByTime(300);
    world.latest().say({ kind: "stopped", reason: "crash", message: "unreachable" });
    vi.advanceTimersByTime(60_000);
    expect(world.container.lastElementChild).toBe(third);
    expect(world.container.children).toHaveLength(2);
  });

  it.each(["memory", "fault"] as const)(
    "for lack of memory (%s) its picture is not trusted, and the next one uses less",
    async (reason) => {
      const world = build();
      await settle();
      await show(world);
      const [old] = world.container.children;
      world.latest().say({ kind: "stopped", reason, message: "no buffer" });
      await settle();
      expect(world.container.contains(old)).toBe(false);
      expect(world.latest().all("init")[0].retreat).toBe(1);
    },
  );

  it("the next ones use less memory after the second time, and there is no fifth", async () => {
    const world = build();
    await settle();
    const clock = vi.spyOn(performance, "now");
    const retreats: number[] = [];
    for (let i = 0; i < 4; i++) {
      // One that hangs is noticed after 35 seconds.
      clock.mockReturnValue(i * 40_000);
      retreats.push(world.latest().all("init")[0].retreat);
      world.latest().say({ kind: "stopped", reason: "crash", message: "unreachable" });
      await settle();
    }
    expect(retreats).toEqual([0, 0, 1, 2]);
    expect(world.events.onStopped.mock.calls).toEqual([["unstable", "unreachable"]]);
    expect(world.container.children).toHaveLength(0);
  });

  it("a GPU that is lost in the middle of a picture is asked only once more, with WebGL2", async () => {
    const world = build();
    await settle();
    await show(world);
    const clock = vi.spyOn(performance, "now").mockReturnValue(0);
    const next = () => {
      const { graphics, retreat } = world.latest().all("init")[0];
      return [graphics, retreat];
    };
    // A picture that was finished is not to blame.
    world.latest().say(lost);
    await settle();
    expect(next()).toEqual(["webgpu", 0]);
    world.latest().say(lost);
    await settle();
    expect(next()).toEqual(["webgl", 1]);
    expect(world.events.onStopped).not.toHaveBeenCalled();
    clock.mockReturnValue(299_999);
    world.latest().say(lost);
    expect(world.events.onStopped.mock.calls).toEqual([["unstable", "gone"]]);
  });

  it.each(["drawn", "finished", "closed"])(
    "because the GPU is lost, it matters whether a picture is being drawn: %s",
    async (state) => {
      const world = build();
      await settle();
      const file = await show(world);
      world.engine.setView(viewOf(1));
      if (state === "finished") world.latest().say({ kind: "report", file, report });
      if (state === "closed") world.engine.close();
      world.latest().say(lost);
      await settle();
      const { graphics, retreat } = world.latest().all("init")[0];
      expect([graphics, retreat]).toEqual(state === "drawn" ? ["webgl", 1] : ["webgpu", 0]);
    },
  );

  it("it is forgotten after five minutes", async () => {
    const world = build();
    await settle();
    const clock = vi.spyOn(performance, "now");
    for (let i = 0; i < 9; i++) {
      clock.mockReturnValue(i * 100_001);
      world.latest().say({ kind: "stopped", reason: "crash", message: "unreachable" });
      await settle();
    }
    for (let i = 4; i < 9; i++) {
      clock.mockReturnValue(i * 300_000);
      world.latest().say(lost);
      await settle();
    }
    expect(world.events.onStopped).not.toHaveBeenCalled();
  });

  it("because WebGPU does not open, WebGL2 is tried, and then no more", async () => {
    const world = build();
    await settle();
    world.latest().say({ kind: "stopped", reason: "no-gpu", message: "blocked" });
    await settle();
    expect(world.latest().all("init")[0].graphics).toBe("webgl");
    world.latest().say({ kind: "stopped", reason: "no-gpu", message: "none" });
    expect(world.events.onStopped.mock.calls).toEqual([["no-gpu", "none"]]);
    expect(world.renders).toHaveLength(2);
  });

  it("or a data worker, all of them start again", async () => {
    const world = build();
    await settle();
    await show(world);
    world.datas[1].stop("crash", "trap");
    await settle();
    expect(world.datas).toHaveLength(4);
    expect(world.datas.slice(0, 2).every((data) => data.isTerminated)).toBe(true);
    expect(world.datas[2].kinds).toEqual(["connect", "init", "open"]);
    expect(world.renders).toHaveLength(2);
  });
});

describe("the end of a LensEngine", () => {
  it("comes at once where a worker cannot draw", async () => {
    const world = build({ hasWorkerCanvas: false });
    expect(world.events.onStopped).not.toHaveBeenCalled();
    await settle();
    expect(world.events.onStopped.mock.calls).toEqual([["no-gpu", expect.any(String)]]);
    expect([...world.renders, ...world.datas]).toHaveLength(0);
    // Whoever asks now hears why, and not that somebody has lost interest.
    for (const late of [world.engine.open(document_), world.engine.capture()]) {
      await expect(late).rejects.toMatchObject({ name: "Error" });
      await expect(late).rejects.toThrow("no-gpu");
    }
  });

  it("comes at once if one of its own files does not arrive", async () => {
    const world = build({ module: () => Promise.reject(new Error("503")) });
    const file = world.engine.open(document_);
    await expect(file).rejects.toMatchObject(superseded);
    expect(world.events.onStopped.mock.calls).toEqual([["download", "503"]]);
    await expect(world.engine.contrast(0)).rejects.toThrow("503");

    for (const stop of [
      (world: ReturnType<typeof build>) => world.latest().stop("download", "no script"),
      (world: ReturnType<typeof build>) => world.datas[1].stop("download", "no script"),
      (world: ReturnType<typeof build>) =>
        world.latest().say({ kind: "stopped", reason: "download", message: "no script" }),
    ]) {
      const other = build();
      stop(other);
      await settle();
      expect(other.events.onStopped.mock.calls).toEqual([["download", "no script"]]);
      expect([other.renders.length, other.datas.length]).toEqual([1, 2]);
      expect(other.container.children).toHaveLength(0);
    }
  });

  it("is not told to somebody who has ended it", async () => {
    for (const options of [
      { hasWorkerCanvas: false },
      { module: () => Promise.reject(new Error("503")) },
    ]) {
      const world = build(options);
      world.engine.dispose();
      await settle();
      expect(world.events.onStopped).not.toHaveBeenCalled();
    }
  });

  it("may come while it says that a worker has stopped", async () => {
    for (const where of ["render", "data"] as const) {
      const world = build();
      await settle();
      world.events.onFault.mockImplementation(() => world.engine.dispose());
      if (where === "render") world.latest().say(lost);
      else world.datas[0].stop("crash", "trap");
      await settle();
      expect([world.renders.length, world.datas.length]).toEqual([1, 2]);
      expect([...world.renders, ...world.datas].every((thread) => thread.isTerminated)).toBe(true);
      expect(world.container.children).toHaveLength(0);
      expect(world.events.onStopped).not.toHaveBeenCalled();
    }
  });
});

describe("a data worker that has grown with a file", () => {
  const MIB = 1024 * 1024;

  /** An engine with a file. `leave` closes it, and its data workers then have so many MiB. */
  const start = async (module = async () => ({}) as WebAssembly.Module) => {
    const world = build({ module });
    await settle();
    await show(world);
    const leave = async (...memory: number[]) => {
      world.engine.close();
      for (const [i, mib] of memory.entries()) {
        world.datas[i].say({ kind: "closed", memory: mib * MIB });
      }
      await settle();
    };
    return { ...world, leave };
  };

  it("is replaced when that is closed, before there is another file", async () => {
    const { engine, datas, latest, leave } = await start();
    await leave(90, 33);
    expect(datas).toHaveLength(4);
    for (const index of [0, 1]) {
      const [old, next] = [datas[index], datas[2 + index]];
      // It asks for nothing but a word, which comes as soon as it has its module.
      expect(next.kinds).toEqual(["init", "close"]);
      expect(old.isTerminated).toBe(false);
      next.say({ kind: "closed", memory: MIB });
      expect(old.isTerminated).toBe(true);
      expect(next.kinds).toEqual(["init", "close", "connect"]);
      expect(latest().all("reader")[index].index).toBe(index);
    }
    engine.open(document_).catch(() => undefined);
    expect(datas.map((data) => data.all("open").length)).toEqual([1, 1, 1, 1]);
    expect(datas.map((data) => data.late)).toEqual([0, 0, 0, 0]);
  });

  it("stays if that is little", async () => {
    const { datas, leave } = await start();
    await leave(32, 5);
    expect(datas).toHaveLength(2);
  });

  it("answers about the next file until the new one can, which gets the rest", async () => {
    const { engine, datas, leave } = await start();
    await leave(90, 5);
    const [old, , next] = datas;
    const promise = engine.open(document_);
    old.say({ kind: "opened", file: fileOf(old), opened, isShared: true });
    await promise;
    const answers = [engine.probe(0, [1, 2, 3], 2, [0]), engine.probe(0, [4, 5, 6], 2, [0])];
    // This one goes to the other worker.
    engine.contrast(1).catch(() => undefined);
    const [first, second] = old.all("probe");
    const values = [{ code: "42", physical: 42 }];
    old.say({ kind: "values", id: first.id, values });
    next.say({ kind: "closed", memory: MIB });
    expect(next.kinds).toEqual(["init", "close", "connect", "open", "probe"]);
    expect(next.all("open")).toEqual(old.all("open").slice(-1));
    expect(next.all("probe")).toEqual([second]);
    // It has ended, and is not heard any more.
    old.say({ kind: "values", id: second.id, values: [] });
    next.say({ kind: "values", id: second.id, values });
    await expect(Promise.all(answers)).resolves.toEqual([values, values]);
  });

  it("gets one successor, however many files are closed meanwhile", async () => {
    const { engine, datas, leave } = await start();
    await leave(90, 5);
    engine.open(document_).catch(() => undefined);
    await leave(90, 5);
    expect(datas).toHaveLength(3);
  });

  it.each(["gets no module", "stops", "says that it has stopped"])(
    "stays if the new one %s, until the next file is closed",
    async (what) => {
      const module = vi.fn(async () => ({}) as WebAssembly.Module);
      const { engine, events, datas, leave } = await start(module);
      if (what === "gets no module") module.mockRejectedValueOnce(new Error("503"));
      await leave(90, 5);
      const next = datas[2];
      if (what === "stops") next.stop("crash", "trap");
      if (what === "says that it has stopped") next.say({ kind: "stopped", message: "trap" });
      expect(datas.map((data) => data.isTerminated)).toEqual([false, false, true]);
      expect([events.onFault.mock.calls, events.onStopped.mock.calls]).toEqual([[], []]);
      engine.open(document_).catch(() => undefined);
      await leave(90, 5);
      expect(datas).toHaveLength(4);
    },
  );

  it.each(["another data worker stops", "the engine ends"])(
    "takes the new one with it if %s",
    async (what) => {
      const { engine, renders, datas, leave } = await start();
      await leave(90, 5);
      const next = datas[2];
      if (what === "the engine ends") engine.dispose();
      else datas[1].stop("crash", "trap");
      expect(next.isTerminated).toBe(true);
      next.say({ kind: "closed", memory: MIB });
      await settle();
      expect(renders.flatMap((renderer) => renderer.all("reader"))).toEqual([]);
    },
  );
});

describe("a renderer that takes the place of another", () => {
  // One of these programs may have been the reason why the first one has stopped.
  it("compiles nothing that nobody needs yet, however much later that is", async () => {
    const world = build();
    await settle();
    const clock = vi.spyOn(performance, "now");
    const may = () => world.latest().all("init")[0].mayCompileAhead;
    expect(may()).toBe(true);
    for (const now of [0, 600_000]) {
      clock.mockReturnValue(now);
      world.latest().say(lost);
      await settle();
      expect(may()).toBe(false);
    }
  });

  it("goes on compiling ahead if a data worker is what has stopped", async () => {
    const world = build();
    await settle();
    world.datas[0].stop("crash", "trap");
    await settle();
    expect(world.renders).toHaveLength(2);
    expect(world.latest().all("init")[0].mayCompileAhead).toBe(true);
  });
});
