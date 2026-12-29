/**
 * What a hand means on the stage: a mouse, a pen, one finger or two, and the wheel.
 *
 * It is told what a pointer does and at which pixel of the stage, and turns that into what can
 * be done with a picture. It knows nothing of the page.
 */
import type { Vec2 } from "../../engine/protocol";
import { isPinch, isUpright, WheelSteps, wheelZoom, type WheelLike } from "../../model/input";
import { axisOf, tileAt, VOLUME, type Tile } from "../../model/layout";
import { isInside, isNear, REACH, viewportOf } from "../../model/overlay";
import { all, chooseDirection, chooseView, moveEnd, type LensState } from "../../model/state";
import { actAt, fit, stepSlices, zoomBy, type Outcome } from "../../session/commands";
import type { LensSession } from "../../session/session";
import { createStore, type Store } from "../../store";
import {
  holding,
  measuring,
  moving,
  movingPoint,
  pinching,
  settingContrast,
  throughSlices,
  type Drag,
} from "./drags";

/** What matters of a pointer. An event of the browser has all of it. */
export interface PointerLike {
  pointerId: number;
  pointerType: string;
  /** 0 is the left button, a finger, or the tip of a pen. */
  button: number;
  shiftKey: boolean;
  /** Milliseconds. */
  timeStamp: number;
}

/** What the pointer is on: a slice, the middle of the crosshair in it, or the volume. `held` is
 * a picture that moves with it. */
export type Under = "slice" | "middle" | "volume" | "held" | null;

/** A hand that has moved less than this has not moved. In CSS pixels. */
const STILL = { mouse: 4, touch: 8 };
/** Two clicks at one place within this time are a double click. */
const DOUBLE_CLICK_MS = 500;

const kindOf = ({ pointerType }: PointerLike): keyof typeof REACH =>
  pointerType === "touch" ? "touch" : "mouse";

interface Click {
  at: Vec2;
  time: number;
  /** What it may have changed, as it was before. */
  before: Pick<LensState, "point" | "isPointSet" | "line">;
}

export class Hand {
  readonly under: Store<Under> = createStore<Under>(null);

  /** Where the pointers are that are down: one, or two fingers. */
  private readonly down = new Map<number, Vec2>();
  private isFinger = false;
  /** The tile that was pressed first. */
  private tile: Tile | null = null;
  /** Where a press began that is a click if the hand does not move. */
  private press: Vec2 | null = null;
  private drag: Drag | null = null;
  private lastClick: Click | null = null;
  private readonly wheel = new WheelSteps();
  private isContrastHeld = false;

  constructor(
    private readonly session: LensSession,
    private readonly say: (text: string) => void,
  ) {}

  /** A button or a finger goes down. Whichever it is, the keys act on that tile from now on. */
  goDown(pointer: PointerLike, at: Vec2): void {
    const { session, down } = this;
    const tile = tileAt(session.tiles.get(), ...at) ?? null;
    if (tile && down.size === 0) session.setFocus(tile.id);
    if (pointer.button !== 0 || down.size === 2) return;
    down.set(pointer.pointerId, at);
    if (down.size === 1) {
      this.isFinger = pointer.pointerType !== "mouse";
      this.tile = tile;
      this.press = at;
      return;
    }
    this.tile ??= tile;
    this.drag?.drop();
    this.drag = this.tile && pinching(session, this.tile, [...down.values()]);
  }

  move(pointer: PointerLike, at: Vec2): void {
    const { session, down, tile, press } = this;
    const kind = kindOf(pointer);
    if (down.has(pointer.pointerId)) {
      down.set(pointer.pointerId, at);
      if (tile && press && !this.drag && !isNear(press, at, STILL[kind])) {
        this.drag = this.begin(tile, press, pointer);
      }
      this.drag?.move([...down.values()]);
    } else if (kind === "mouse") {
      this.hover(at);
    }
    // A finger hides what it is on, so the reading stays at the point. A picture that is held
    // takes its reading along.
    if (kind === "mouse" && this.under.get() !== "held") session.setPointer(at);
  }

  /** A button or a finger is let go. */
  goUp(pointer: PointerLike, at: Vec2): void {
    const { session, down, tile, press, drag } = this;
    if (!down.delete(pointer.pointerId)) return;
    const [other] = down.values();
    this.drag = null;
    if (other && tile) {
      // The finger that stays goes on from where it is.
      this.drag = moving(session, tile, tile.id === VOLUME ? "orbit" : "pan", other);
      return;
    }
    const said = drag ? drag.end() : tile && press ? this.click(tile, at, pointer) : null;
    if (said) this.say(said);
    if (kindOf(pointer) === "touch") return;
    session.setPointer(at);
    this.under.set(this.whatIsAt(at));
  }

  /** Whatever a hand is doing is over: a menu has opened. */
  letGo(): void {
    this.drag?.drop();
    this.drag = null;
    this.down.clear();
  }

  /** The browser has taken a pointer away. */
  lose({ pointerId }: PointerLike): void {
    if (this.down.has(pointerId)) this.letGo();
  }

  /** Whether a finger rests to measure, and not to ask for the menu. */
  get isMeasuringByFinger(): boolean {
    const { down, isFinger, tile, session } = this;
    const isOnSlice = tile !== null && tile.id !== VOLUME;
    return down.size > 0 && isFinger && isOnSlice && session.state.get().isMeasuring;
  }

  /** While the key is held, a drag sets the contrast. */
  holdContrast(isHeld: boolean): void {
    this.isContrastHeld = isHeld;
  }

  turnWheel(event: WheelLike & { buttons: number; timeStamp: number }, at: Vec2): void {
    const { session } = this;
    const tile = tileAt(session.tiles.get(), ...at);
    // Safari does not tell which buttons are held while the wheel turns.
    const isHeld = event.buttons !== 0 || this.down.size > 0;
    if (!tile || isHeld) return;
    const axis = axisOf(tile);
    if (isPinch(event) || axis === null || session.file.size[axis] < 2) {
      if (isUpright(event)) zoomBy(session, wheelZoom(event), at);
      return;
    }
    const step = this.wheel.take(event, event.timeStamp);
    if (step !== 0) stepSlices(session, tile, step);
  }

  /** A pinch on the trackpad in Safari, which on a touch screen tells of the fingers twice. */
  squeeze(factor: number, at: Vec2): void {
    if (this.down.size === 0) zoomBy(this.session, factor, at);
  }

  /** What a drag means that starts here. */
  private begin(tile: Tile, from: Vec2, pointer: PointerLike): Drag {
    const { session } = this;
    const axis = axisOf(tile);
    const contrast = this.isContrastHeld ? settingContrast(session, from) : null;
    if (contrast) return contrast;
    if (axis !== null && !pointer.shiftKey) {
      if (session.state.get().isMeasuring) return measuring(session, tile, from);
      const kind = kindOf(pointer);
      const middle = this.middleAt(tile, from, REACH[kind]);
      if (middle) return movingPoint(session, tile, from, middle);
      const isFitted = viewportOf(session.report.get(), tile.id)?.fitted;
      if (kind === "touch" && isFitted && session.file.size[axis] > 1) {
        return throughSlices(session, tile, from);
      }
    }
    if (kindOf(pointer) === "mouse") {
      this.under.set("held");
      if (axis !== null) return holding(session, tile, from);
    }
    return moving(session, tile, axis === null && !pointer.shiftKey ? "orbit" : "pan", from);
  }

  private click(tile: Tile, at: Vec2, pointer: PointerLike): Outcome {
    const { session, lastClick } = this;
    const reach = REACH[kindOf(pointer)];
    const time = pointer.timeStamp;
    const isSecond =
      lastClick !== null &&
      time - lastClick.time <= DOUBLE_CLICK_MS &&
      isNear(lastClick.at, at, reach);
    if (!isSecond) {
      const { point, isPointSet, line } = session.state.get();
      this.lastClick = { at, time, before: { point, isPointSet, line } };
      return actAt(session, at, reach);
    }
    this.lastClick = null;
    // Nobody measures from a place to itself.
    if (session.state.get().isMeasuring && tile.id !== VOLUME) return null;
    session.apply((state) => ({ ...state, ...lastClick.before }));
    this.lookCloser(tile, at);
    return null;
  }

  /** What a double click does. */
  private lookCloser(tile: Tile, at: Vec2): void {
    const { session } = this;
    const axis = axisOf(tile);
    if (session.state.get().view === "slices") {
      const slice = axis !== null && all(chooseDirection(axis), chooseView("2d"));
      session.apply(slice || chooseView("volume"));
      return;
    }
    const viewport = viewportOf(session.report.get(), tile.id);
    if (axis !== null && viewport?.fitted) zoomBy(session, Math.max(2, 1 / viewport.zoom), at);
    else fit(session, tile);
  }

  /** The pointer moves with no button down. The open end of a line goes along. */
  private hover(at: Vec2): void {
    const { session } = this;
    const spot = session.state.get().isMeasuring ? session.spotAt(at) : null;
    if (spot && isInside(session.file, spot.place)) session.apply(moveEnd(spot));
    this.under.set(this.whatIsAt(at));
  }

  private whatIsAt(at: Vec2): Under {
    const tile = tileAt(this.session.tiles.get(), ...at);
    if (!tile) return null;
    if (tile.id === VOLUME) return "volume";
    return this.middleAt(tile, at, REACH.mouse) ? "middle" : "slice";
  }

  /** The middle of the crosshair, if a hand takes hold of it here. */
  private middleAt(tile: Tile, at: Vec2, reach: number): Vec2 | null {
    const { view, hasCrosshair } = this.session.state.get();
    const middle = view === "slices" && hasCrosshair ? this.session.pointIn(tile) : null;
    return middle && isNear(middle, at, reach) ? middle : null;
  }
}
