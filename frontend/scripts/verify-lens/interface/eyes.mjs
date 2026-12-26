/** Whether something on the page can be seen and pressed where it is. */

const ROLES = ["tab", "radio", "checkbox", "switch", "slider", "combobox", "application"];
const CONTROLS = ["button", "a[href]", "input", ...ROLES.map((role) => `[role="${role}"]`)].join();

/** Runs in the page before the app, and leaves there what the checks ask with. */
const openEyes = (controls) => {
  const partsAbove = (element) => {
    const parts = [];
    for (let part = element; part; part = part.parentElement) parts.push(part);
    return parts;
  };

  /** The part of the window in which an element or a text is seen. */
  const roomOf = (node) => {
    const room = { left: 0, top: 0, right: window.innerWidth, bottom: window.innerHeight };
    for (const part of partsAbove(node.parentElement)) {
      const { overflowX, overflowY, position } = getComputedStyle(part);
      const { left, top, right, bottom } = part.getBoundingClientRect();
      if (overflowX !== "visible") {
        room.left = Math.max(room.left, left);
        room.right = Math.min(room.right, right);
      }
      if (overflowY !== "visible") {
        room.top = Math.max(room.top, top);
        room.bottom = Math.min(room.bottom, bottom);
      }
      // Full screen lies in the window, whatever is around it.
      if (position === "fixed") break;
    }
    return room;
  };

  /** Whether a box lies in the room of an element or a text. */
  const hasRoom = (node, box) => {
    const room = roomOf(node);
    const [isLeft, isTop] = [box.left < room.left - 1, box.top < room.top - 1];
    return !isLeft && !isTop && box.right <= room.right + 1 && box.bottom <= room.bottom + 1;
  };

  /** Scrolls to an element, but only what somebody could scroll. */
  const show = (element) => {
    element.scrollIntoView({ block: "center", behavior: "instant" });
    for (const part of partsAbove(element)) {
      const isFixed = getComputedStyle(part).overflowY === "hidden";
      if (isFixed && (part.scrollTop || part.scrollLeft)) part.scrollTo(0, 0);
    }
  };

  /** What lies behind the viewer in full screen can neither be seen nor used. */
  const isSeen = (element) =>
    element.checkVisibility({ opacityProperty: true, visibilityProperty: true }) &&
    !element.closest("[inert]") &&
    // Words that are only spoken lie in one pixel.
    partsAbove(element).every((part) => part.clientWidth !== 1 || part.clientHeight !== 1);

  const nameOf = (control) => {
    const words = control.ariaLabel || control.labels?.[0]?.innerText || control.innerText;
    return words?.trim().split("\n")[0] || control.role || control.tagName;
  };

  /** Whether a press at a point arrives at a control. All of a slider can be pressed. */
  const isHit = (control, x, y) => {
    const target = control.closest('[data-slot="slider"]') ?? control;
    const hit = document.elementFromPoint(x, y);
    return target.contains(hit) || (hit !== null && hit.closest("label")?.control === control);
  };

  /** Whether the handle of a slider is where its number is on the line. */
  const isInPlace = (handle) => {
    const slider = handle.closest('[data-slot="slider"]');
    const line = slider.querySelector('[data-slot="slider-track"]').getBoundingClientRect();
    const { left, width } = handle.getBoundingClientRect();
    const { ariaValueMin: low, ariaValueMax: high, ariaValueNow: now } = handle;
    const way = ((now - low) / (high - low)) * (line.width - width);
    return Math.abs(left - line.left - way) < 1;
  };

  /** What is wrong with the place of a control. */
  const faultsOf = (control) => {
    const [name, box] = [nameOf(control), control.getBoundingClientRect()];
    const faults = hasRoom(control, box) ? [] : [`${name} is cut off`];
    if (control.role === "slider" && !isInPlace(control)) {
      faults.push(`the handle of ${name} is beside its number`);
    }
    if (control.matches("input") && control.scrollWidth > control.clientWidth) {
      faults.push(`${control.value} is cut off in ${name}`);
    }
    // What is switched off is never hit.
    if (getComputedStyle(control).pointerEvents === "none") return faults;
    const [x, y] = [box.left + box.width / 2, box.top + box.height / 2];
    // Its corners may be round, and other controls lie on a picture.
    const parts = control.role === "application" ? [0] : [-0.4, -0.2, 0, 0.2, 0.4];
    const isFree = (part) =>
      isHit(control, x + part * box.width, y) && isHit(control, x, y + part * box.height);
    if (!parts.every(isFree)) {
      const over = document.elementFromPoint(x, y);
      const by = isHit(control, x, y) ? "" : ` by ${over?.className || over?.tagName}`;
      faults.push(`${name} is covered${by}`);
    }
    return faults;
  };

  const controlsIn = (part) => [...part.querySelectorAll(controls)].filter(isSeen);
  window.eyes = { controlsIn, faultsOf, hasRoom, isHit, isSeen, nameOf, partsAbove, roomOf, show };
};

/** For `addInitScript`. */
export const EYES = [openEyes, CONTROLS];
