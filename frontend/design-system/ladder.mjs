// The Meridian contrast solver. Inks are solved, not picked: each rung of the
// magnitude ladder is the neutral grey that sits at a target WCAG contrast on
// the ground it is read on. Imported by the token tests (design-system tests
// in src/features) and runnable as a report:
//
//   node design-system/ladder.mjs
//
// prints the current ladders, every text-on-ground pair the product depends
// on, and the solve a changed ground would need.

const hexToRgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
const rgbToHex = (rgb) =>
  `#${rgb
    .map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, "0"))
    .join("")}`;
const linear = (channel) => {
  const c = channel / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
};
const encode = (value) => (value <= 0.0031308 ? value * 12.92 : 1.055 * value ** (1 / 2.4) - 0.055) * 255;
const luminanceOfRgb = ([r, g, b]) => 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b);

/** WCAG relative luminance of a #rrggbb colour. */
export const luminance = (hex) => luminanceOfRgb(hexToRgb(hex));

/** WCAG contrast ratio between two #rrggbb colours. */
export const contrast = (a, b) => {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
};

/** An `rgba(r, g, b, a)` or #rrggbb colour composited over a #rrggbb ground. */
export const over = (color, ground) => {
  const match = color.match(/^rgba?\(([^)]+)\)$/);
  if (!match) {
    return color;
  }
  const [r, g, b, a = 1] = match[1].split(",").map((part) => Number(part.trim()));
  const base = hexToRgb(ground);
  return rgbToHex([r, g, b].map((v, i) => v * a + base[i] * (1 - a)));
};

/** The grey (with an optional per-channel tint) whose luminance is `target`. */
const tintedGrey = (target, tint) => {
  let rgb = tint.map((t) => encode(target) + t);
  for (let i = 0; i < 60; i += 1) {
    const error = target - luminanceOfRgb(rgb);
    if (Math.abs(error) < 1e-7) {
      break;
    }
    const slope = (luminanceOfRgb(rgb.map((v) => v + 0.5)) - luminanceOfRgb(rgb)) / 0.5;
    rgb = rgb.map((v) => v + Math.max(-40, Math.min(40, error / slope)));
  }
  return rgbToHex(rgb);
};

/** The ink that sits at `ratio` on `ground`: lighter than it on a dark ground. */
export const solveInk = (ground, ratio, { tint = [0, 0, 0] } = {}) => {
  const L = luminance(ground);
  const dark = L < 0.18;
  const target = dark ? ratio * (L + 0.05) - 0.05 : (L + 0.05) / ratio - 0.05;
  return tintedGrey(Math.max(0, Math.min(1, target)), tint);
};

/** Five rungs, m0..m4, as a geometric series in contrast around the m2 anchor. */
export const ladder = (ground, { anchor, step, tint = [0, 0, 0] }) =>
  [anchor * step * step, anchor * step, anchor, anchor / step, anchor / step / step].map(
    (ratio, index) => {
      const hex = solveInk(ground, ratio, { tint });
      return { rung: `m${index}`, target: ratio, hex, measured: contrast(hex, ground) };
    }
  );

const isMain = process.argv[1] && new URL(import.meta.url).pathname === process.argv[1];
if (isMain) {
  const { DAY, NIGHT, TEXT_GROUNDS } = await import("./tokens.mjs");
  for (const theme of [DAY, NIGHT]) {
    console.log(`\n== ${theme.name}`);
    console.table(
      ["ink0", "ink1", "ink2", "ink3", "ink4"].map((rung) => ({
        rung,
        hex: theme[rung],
        ...Object.fromEntries(
          TEXT_GROUNDS.map((ground) => [ground, contrast(theme[rung], theme[ground]).toFixed(2)])
        ),
      }))
    );
    console.table(
      ["danger", "warn", "success", "live"].map((pigment) => ({
        pigment,
        hex: theme[pigment],
        ...Object.fromEntries(
          TEXT_GROUNDS.map((ground) => [ground, contrast(theme[pigment], theme[ground]).toFixed(2)])
        ),
      }))
    );
  }
}
