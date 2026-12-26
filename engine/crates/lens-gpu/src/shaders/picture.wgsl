// What all programs share: the channels, the table of bricks, and the way from a code to a
// colour. `docs/picture.md` defines every step.
//
// A program is this file and some of the others. In front of them stand constants that
// `programs/source.rs` writes:
//
//   EDGE                     added to a number before it is compared with an edge
//   NEEDED                   an average on samples of which less than this part has a value
//                            has none
//   HOLES                    whether samples can be missing
//   FLOATS                   whether codes are floats, which carry their own mark for that
//   WIDE_LABELS              whether labels have 32 bits
//   CODE, LOWEST             what turns a texel into a code
//   OUTSIDE                  how far from a window a value is outside of it, by its width
//   MARK_BELOW, MARK_ABOVE   the colours of such values, if they are marked

struct Channel {
  // The code drawn as 0, as the sum of two numbers. The first is the nearest `f32`.
  @align(16) zero: vec2f,
  // `(code - zero) * gain` is the place in the window. Negative if a higher code is darker.
  gain: f32,
  exponent: f32,
  // The colour of brightness 1, if the channel has no table.
  color: vec3f,
  has_table: u32,
  // 1 to swap dark and bright, or 0.
  invert: f32,
  // 1 if larger values count more in the mode or projection, -1 if smaller ones do. A value
  // times this is a turned one.
  turn: f32,
  // Only turned values above it can be seen.
  gate: f32,
  // `dot(ends, reach) + base` is the turned value that counts most in a cell, `ends` being the
  // two ends of its range.
  base: f32,
  reach: vec4f,
}

// The bricks of one level that are listed in the page table.
struct Window {
  // The first brick, per axis.
  first: vec3i,
  // Its entry for the first channel.
  entry: i32,
  // Bricks per axis.
  bricks: vec3i,
  // Entries for one channel.
  stride: i32,
  // From an entry to the next one along each axis.
  steps: vec3i,
}

struct Picture {
  // Shown where every channel is missing, and behind volumes.
  background: vec3f,
  channel_count: u32,
  // Shown in a slice where nothing has arrived.
  pending: vec3f,
  level_count: u32,
  // The code of a missing sample, as a number and as a label.
  no_data: f32,
  no_label: u32,
  // 1 if the largest of the channels' colours is shown, 0 for their sum.
  keeps_largest: u32,
  // Rays along an edge of a pixel, or parts of its slab. If there are several, each is drawn as
  // a pixel of a tile, whose corner has the first ray of the pixel `corner`.
  rays: i32,
  corner: vec2i,
  // Bit `i` says whether values outside of the window of channel `i` are marked.
  marks: u32,
  // Bit `i` says whether samples of channel `i` are compared before they are averaged. Its window
  // has no width then.
  thresholds: u32,
  channels: array<Channel, 8>,
  windows: array<Window, 16>,
}

// All textures are of one type. Every further type costs the compiler of a Mac 0.1 to 0.2 s for
// every program, more than all the rest together (ADR 17).
@group(0) @binding(0) var<uniform> picture: Picture;
@group(0) @binding(2) var samples: texture_3d<f32>;
@group(0) @binding(3) var ranges: texture_3d<f32>;
@group(0) @binding(4) var pages: texture_3d<f32>;
@group(0) @binding(5) var tables: texture_3d<f32>;
@group(0) @binding(6) var linear_sampler: sampler;

// ------------------------------------------------------------------------------- values
//
// A value is the distance of a code from the nearest `f32` to the window's zero. Everything
// up to the window is linear, so nothing is lost, and narrow windows on large codes stay
// exact.
//
// Where samples are compared first, the value of one is 1 above the threshold and 0 otherwise. That
// is the place in the window already.

// Stands for a sample or an average without a value.
const NOTHING: f32 = 3.4028234e38;
// Stands for a sample that is not in memory.
const ABSENT: f32 = -3.4028234e38;
// Everything at or beyond it is one of the two. Floats mark missing samples the same way.
const LIMIT: f32 = 3.4e38;

fn is_value(value: f32) -> bool {
  return abs(value) < LIMIT;
}

// ------------------------------------------------------------------------ samples and codes

// The states of a page.
const UNMAPPED: u32 = 0u;
const RESIDENT: u32 = 1u;
const CONSTANT: u32 = 2u;
const MISSING: u32 = 3u;

// The entry of a brick: its state and peak, and where it is. A brick that is not listed is
// not in memory.
fn page_of(channel: u32, level: u32, brick: vec3i) -> vec2u {
  let window = picture.windows[level];
  let at = brick - window.first;
  if (any(at < vec3i(0)) || any(at >= window.bricks)) {
    return vec2u(UNMAPPED, 0u);
  }
  let steps = at * window.steps;
  let entry = u32(window.entry + i32(channel) * window.stride + steps.x + steps.y + steps.z);
  let place = (vec3u(entry) >> vec3u(0u, 8u, 16u)) & vec3u(255u);
  // Two whole numbers. The first one also holds the highest bits of the second (`inputs.rs`).
  let stored = vec2u(textureLoad(pages, place, 0).rg);
  return vec2u(stored.x, stored.y | ((stored.x << 8u) & 0xff000000u));
}

fn state_of(page: vec2u) -> u32 {
  return page.x & 3u;
}

// What no sample of the brick exceeds, from 0 to 1. What it is depends on the mode.
fn peak_of(page: vec2u) -> f32 {
  return f32((page.x >> 8u) & 255u) / 255.0;
}

// The first sample of a resident brick in the texture.
fn origin_of(page: vec2u) -> vec3i {
  let place = page.y;
  return vec3i(vec3u((place & 1023u) << 2u, ((place >> 10u) & 1023u) << 2u, place >> 20u));
}

// The GPU hands whole numbers over as fractions of 255, which rounding makes exact again.
fn exactly(number: f32) -> f32 {
  if (FLOATS) {
    return number;
  }
  return round(number);
}

// The code of a texel, or `NOTHING`. Missing floats have been marked with a number beyond
// the limit.
//
// A program can contain this forty times. With a branch in it, a compiler was busy for minutes.
fn decode(texel: vec4f) -> f32 {
  let code = exactly(dot(texel.rg, CODE)) + LOWEST;
  return select(code, NOTHING, HOLES && !FLOATS && code == picture.no_data);
}

// The code that all samples have in a page that takes no memory, or `NOTHING`.
fn lone_code(page: vec2u) -> f32 {
  return select(NOTHING, bitcast<f32>(page.y), state_of(page) == CONSTANT);
}

struct Label {
  number: u32,
  is_missing: bool,
}

fn decode_label(texel: vec4f) -> Label {
  if (WIDE_LABELS) {
    let bytes = vec4u(round(texel * 255.0));
    let number = bytes.x | (bytes.y << 8u) | (bytes.z << 16u) | (bytes.w << 24u);
    return Label(number, HOLES && number == picture.no_label);
  }
  // A negative one keeps its 32 bits.
  let code = decode(texel);
  return Label(bitcast<u32>(i32(code)), !is_value(code));
}

// ------------------------------------------------------------------------ from value to colour

fn compares(channel: u32) -> bool {
  return ((picture.thresholds >> channel) & 1u) != 0u;
}

// The place of a value in the window. 0 and 1 are its ends.
fn place_in_window(channel: u32, value: f32) -> f32 {
  if (compares(channel)) {
    return value;
  }
  return (value - picture.channels[channel].zero.y) * picture.channels[channel].gain;
}

// The brightness of a place in the window, before it is inverted.
fn bend(channel: u32, place: f32) -> f32 {
  let n = clamp(place, 0.0, 1.0);
  let exponent = picture.channels[channel].exponent;
  // The power of 0 is not reliable on every GPU.
  if (exponent != 1.0 && n > 0.0) {
    return pow(n, exponent);
  }
  return n;
}

fn inverted(channel: u32, n: f32) -> f32 {
  return mix(n, 1.0 - n, picture.channels[channel].invert);
}

fn brightness(channel: u32, value: f32) -> f32 {
  return inverted(channel, bend(channel, place_in_window(channel, value)));
}

// The colour of a brightness: a part of the channel's own one, or linear between the entries of
// its table. Neighbouring entries differ so little that the GPU's filter is exact enough.
fn color_of(channel: u32, n: f32) -> vec3f {
  if (picture.channels[channel].has_table == 0u) {
    return n * picture.channels[channel].color;
  }
  let at = vec2f(n * 255.0 + 0.5, f32(channel) + 0.5) / vec2f(256.0, 8.0);
  return textureSampleLevel(tables, linear_sampler, vec3f(at, 0.5), 0.0).rgb;
}

// The same function as `lens_core::color::label_color`: the table begins with the black of label 0.
fn color_of_label(label: u32) -> vec3f {
  let place = select((label - 1u) % 511u + 1u, 0u, label == 0u);
  return textureLoad(tables, vec3u(place % 256u, place / 256u, 0u), 0).rgb;
}

// The sides of a window on which a value can lie. The larger one counts.
const INSIDE: u32 = 0u;
const BELOW: u32 = 1u;
const ABOVE: u32 = 2u;

// Where a value lies, if its channel is marked.
fn side_of(channel: u32, value: f32) -> u32 {
  let place = place_in_window(channel, value);
  let side = select(select(INSIDE, BELOW, place < -OUTSIDE), ABOVE, place > 1.0 + OUTSIDE);
  return select(INSIDE, side, ((picture.marks >> channel) & 1u) != 0u);
}

// The colour of a pixel, or that of the mark in its place.
fn marked(color: vec3f, side: u32) -> vec3f {
  return select(select(color, MARK_BELOW, side == BELOW), MARK_ABOVE, side == ABOVE);
}

// Adds the colour of a channel to those before it. The sum is limited when it is complete.
fn add_channel(sum: vec3f, color: vec3f) -> vec3f {
  if (picture.keeps_largest != 0u) {
    return max(sum, color);
  }
  return sum + color;
}

// Rounds halves up, as `lens_core::tone::quantise` does, and hands over exactly `k / 255`. The
// picture has more than 8 bits, so nothing is rounded a second time.
fn rounded(color: vec3f) -> vec4f {
  let limited = clamp(color, vec3f(0.0), vec3f(1.0));
  return vec4f(floor(limited * 255.0 + 0.5 + EDGE) / 255.0, 1.0);
}

// The colour of a pixel, or of one of its rays, which are rounded when they are together.
fn finished(color: vec3f) -> vec4f {
  if (picture.rays > 1) {
    return vec4f(clamp(color, vec3f(0.0), vec3f(1.0)), 1.0);
  }
  return rounded(color);
}

// The first of the rays of a pixel on their tile.
fn first_ray(pixel: vec2f) -> vec2i {
  return (vec2i(floor(pixel)) - picture.corner) * picture.rays;
}

// One triangle that covers everything. The scissor cuts it to the pixels that are drawn.
fn corner_of_all(i: u32) -> vec4f {
  return vec4f(f32(i32(i & 1u) * 4 - 1), f32(i32(i >> 1u) * 4 - 1), 0.0, 1.0);
}

@vertex fn everywhere(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return corner_of_all(i);
}

// The triangle that covers everything, once for each channel.
struct Corner {
  @builtin(position) place: vec4f,
  @location(0) @interpolate(flat) channel: u32,
}

@vertex fn everywhere_in_channel(@builtin(vertex_index) i: u32) -> Corner {
  return Corner(corner_of_all(i % 3u), i / 3u);
}
