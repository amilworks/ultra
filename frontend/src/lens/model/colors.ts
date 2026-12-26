/** The colours on offer for a channel. */
import type { ChannelView, ColorMapName } from "../engine/protocol";

/** The first eight are those that the engine gives to channels without a colour of their own.
 * `CHANNEL_COLORS` in `engine/crates/lens-core/src/color/mod.rs` */
export const CHANNEL_COLORS = [
  { name: "Blue", color: "#1e90ff" },
  { name: "Green", color: "#00ff66" },
  { name: "Red", color: "#ff3b3b" },
  { name: "Magenta", color: "#ff00ff" },
  { name: "Yellow", color: "#ffd400" },
  { name: "Cyan", color: "#00e5ff" },
  { name: "Orange", color: "#ff8c1a" },
  { name: "Violet", color: "#b07cff" },
  { name: "White", color: "#ffffff" },
] as const;

/** What a slice shows instead of a value below the window of its channel, and above it, if it is
 * asked for marks. `MARKS` in `engine/crates/lens-core/src/color/mod.rs` */
export const MARK_COLORS = { below: "#55bbff", above: "#ff4488" } as const;

/** From the darkest to the brightest value through several colours. For a single channel. */
export const COLOR_MAPS: Record<ColorMapName, string> = {
  gray: "Gray",
  viridis: "Viridis",
  magma: "Magma",
  inferno: "Inferno",
  plasma: "Plasma",
  cividis: "Cividis",
  coolwarm: "Cool to warm",
};

/** The one colour that stands for a channel. Gray runs up to white. */
export const solidOf = (color: ChannelView["color"]): string =>
  "solid" in color ? color.solid : "#ffffff";
