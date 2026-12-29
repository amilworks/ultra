// Slices and slabs. Every sample that a pixel covers is read and weighted with the part of the
// pixel that it covers.
//
// Coordinates count samples to the right, down, and along the normal.

struct SliceLevel {
  // The coordinate of the first pixel's centre, and from there to the next one: whole parts,
  // and the rest in multiples of 2^-32. See `lens_plan::fixed`.
  start: vec2i,
  start_rest: vec2u,
  step: vec2i,
  step_rest: vec2u,
  // Samples on both axes.
  size: vec2i,
  // The box that a pixel averages, in samples. 0 stands for the nearest sample.
  width: vec2f,
  // Samples along the normal, and the weights of the first and the last one in a mean.
  first: i32,
  count: i32,
  ends: vec2f,
}

struct Slice {
  // One sample to the right, down, and along the normal, in the texture.
  right: vec3i,
  // What becomes of several slices: MEAN, or 0 for the value that counts most.
  projection: u32,
  down: vec3i,
  // Every how-manieth slice of a slab is read. 1 in the exact picture.
  every: i32,
  across: vec3i,
  // The exponents of a brick's edges.
  brick: vec3u,
  levels: array<SliceLevel, 16>,
}

@group(0) @binding(1) var<uniform> slice: Slice;

const MEAN: u32 = 1u;

// The samples under a pixel.
struct Area {
  first: vec2i,
  last: vec2i,
  // The box to average, measured from the lower edge of the sample `whole`.
  whole: vec2i,
  low: vec2f,
  high: vec2f,
}

fn area_of(level: u32, pixel: vec2u) -> Area {
  let shape = slice.levels[level];
  // `start + step * pixel`. Products of 16-bit halves cannot overflow.
  let bits = vec2u(16u);
  let mask = vec2u(0xffffu);
  let lower = (shape.step_rest & mask) * pixel + (shape.start_rest & mask);
  let upper = (shape.step_rest >> bits) * pixel + (shape.start_rest >> bits) + (lower >> bits);
  let rest = ((upper & mask) << bits) | (lower & mask);
  var whole = shape.start + shape.step * vec2i(pixel) + vec2i(upper >> bits);
  var part = vec2f(rest) / 4294967296.0;

  // A coarser level can end before level 0 does. Its last samples stand for the rest.
  let is_before = vec2f(whole + 1) + part < vec2f(0.5);
  let is_behind = vec2f(whole - shape.size) + part > vec2f(-0.5);
  whole = select(select(whole, shape.size - 1, is_behind), vec2i(-1), is_before);
  part = select(part, vec2f(0.5), is_before | is_behind);

  // Without a width it is the nearest sample, and all of it.
  let last = shape.size - 1;
  let is_single = shape.width == vec2f(0.0);
  let nearest = clamp(whole + vec2i(floor(part + 0.5 + EDGE)), vec2i(0), last);
  let low = part + 0.5 - shape.width / 2.0;
  let high = low + shape.width;
  var area: Area;
  area.whole = select(whole, nearest, is_single);
  area.low = select(low, vec2f(0.0), is_single);
  area.high = select(high, vec2f(1.0), is_single);
  area.first = max(area.whole + vec2i(floor(area.low)), vec2i(0));
  area.last = min(area.whole + vec2i(ceil(area.high)) - 1, last);
  return area;
}

// The part of the box that lies in a sample, on each axis.
fn share(area: Area, sample: vec2i) -> vec2f {
  let edge = vec2f(sample - area.whole);
  return min(edge + 1.0, area.high) - max(edge, area.low);
}

fn texel_of(page: vec2u, sample: vec3i) -> vec4f {
  let local = sample & ((vec3i(1) << slice.brick) - 1);
  let at = origin_of(page) + local.x * slice.right + local.y * slice.down + local.z * slice.across;
  return textureLoad(samples, at, 0);
}

// The value of one sample.
fn value_of_code(channel: u32, code: f32) -> f32 {
  let value = code - picture.channels[channel].zero.x;
  if (!compares(channel)) {
    return value;
  }
  let above = (value - picture.channels[channel].zero.y) * picture.channels[channel].gain;
  return select(0.0, 1.0, above > 0.0);
}

// The average of one slice under a pixel.
fn average(channel: u32, level: u32, area: Area, across: i32) -> f32 {
  var brick = vec3i(-1);
  var page = vec2u(UNMAPPED, 0u);
  var sum = 0.0;
  var known = 0.0;
  var total = 0.0;
  for (var y = area.first.y; y <= area.last.y; y += 1) {
    for (var x = area.first.x; x <= area.last.x; x += 1) {
      let sample = vec3i(x, y, across);
      let sides = share(area, sample.xy);
      let its_brick = sample >> slice.brick;
      if (any(its_brick != brick)) {
        brick = its_brick;
        page = page_of(channel, level, brick);
      }
      let state = state_of(page);
      if (state == UNMAPPED && all(sides > vec2f(EDGE))) {
        return ABSENT;
      }
      // A brick that is only touched is not needed. If it is not there, its samples count as
      // missing.
      var code = lone_code(page);
      if (state == RESIDENT) {
        code = decode(texel_of(page, sample));
      }
      let weight = sides.x * sides.y;
      total += weight;
      if (is_value(code)) {
        sum += weight * value_of_code(channel, code);
        known += weight;
      }
    }
  }
  if (known <= 0.0 || known < total * NEEDED) {
    return NOTHING;
  }
  return sum / known;
}

// Slices of the slab that are read.
fn slices_of(level: u32) -> i32 {
  return (slice.levels[level].count + slice.every - 1) / slice.every;
}

// Some of the slices that are read as one value: their average, or the largest turned one. The
// second number says how much it counts: 0 if no slice has a value, -1 if one is not in memory.
fn project(channel: u32, level: u32, area: Area, begin: i32, end: i32) -> vec2f {
  let first = slice.levels[level].first;
  let last = slice.levels[level].count - 1;
  let ends = slice.levels[level].ends;
  let turn = picture.channels[channel].turn;
  var largest = 0.0;
  var sum = 0.0;
  var weights = 0.0;
  for (var number = begin; number < end; number += 1) {
    let i = number * slice.every;
    let value = average(channel, level, area, first + i);
    if (value == ABSENT) {
      return vec2f(0.0, -1.0);
    }
    if (value != NOTHING) {
      if (weights == 0.0 || turn * value > largest) {
        largest = turn * value;
      }
      var weight = 1.0;
      if (i == 0) { weight = ends.x; }
      if (i == last) { weight = ends.y; }
      sum += weight * value;
      weights += weight;
    }
  }
  if (slice.projection == MEAN && weights > 0.0) {
    return vec2f(sum / weights, weights);
  }
  return vec2f(largest, weights);
}

// All slices of the slab as one value.
fn value_of(channel: u32, level: u32, area: Area) -> f32 {
  let count = slices_of(level);
  if (count == 1) {
    return average(channel, level, area, slice.levels[level].first);
  }
  let found = project(channel, level, area, 0, count);
  if (found.y <= 0.0) {
    return select(NOTHING, ABSENT, found.y < 0.0);
  }
  return select(picture.channels[channel].turn * found.x, found.x, slice.projection == MEAN);
}

// The value of a channel at the finest level that has all the bricks it needs here.
fn value_under(channel: u32, pixel: vec2u) -> f32 {
  for (var level = 0u; level < picture.level_count; level += 1u) {
    let value = value_of(channel, level, area_of(level, pixel));
    if (value != ABSENT) {
      return value;
    }
  }
  return ABSENT;
}

@fragment fn slice_of_values(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let pixel = vec2u(at.xy);
  var sum = vec3f(0.0);
  var side = INSIDE;
  var is_empty = true;
  for (var channel = 0u; channel < picture.channel_count; channel += 1u) {
    let value = value_under(channel, pixel);
    if (value == ABSENT) {
      return finished(picture.pending);
    }
    if (value != NOTHING) {
      sum = add_channel(sum, color_of(channel, brightness(channel, value)));
      side = max(side, side_of(channel, value));
      is_empty = false;
    }
  }
  if (is_empty) {
    return finished(picture.pending);
  }
  return finished(marked(sum, side));
}

// Whether a level has every brick that the slab needs under a pixel.
fn is_there(channel: u32, level: u32, area: Area) -> bool {
  let shape = slice.levels[level];
  // A brick that is only touched is not needed.
  let first = max(area.whole + vec2i(floor(area.low + EDGE)), vec2i(0));
  let last = min(area.whole + vec2i(ceil(area.high - EDGE)), shape.size) - 1;
  let low = vec3i(first, shape.first) >> slice.brick;
  let high = vec3i(last, shape.first + shape.count - 1) >> slice.brick;
  for (var z = low.z; z <= high.z; z += 1) {
    for (var y = low.y; y <= high.y; y += 1) {
      for (var x = low.x; x <= high.x; x += 1) {
        if (state_of(page_of(channel, level, vec3i(x, y, z))) == UNMAPPED) {
          return false;
        }
      }
    }
  }
  return true;
}

// What some of the slices hold in a channel. A pixel of a thick slab is divided into such parts,
// each a pixel of its own on a tile.
@fragment fn part_of_slab(corner: Corner) -> @location(0) vec2u {
  let place = vec2i(corner.place.xy);
  let pixel = vec2u(picture.corner + place / picture.rays);
  // All parts show the same level, although each reads only some of the bricks.
  var level = 0u;
  while (level + 1u < picture.level_count
    && !is_there(corner.channel, level, area_of(level, pixel))) {
    level += 1u;
  }
  let inside = place % picture.rays;
  let part = inside.y * picture.rays + inside.x;
  let parts = picture.rays * picture.rays;
  let count = slices_of(level);
  let begin = count * part / parts;
  let end = count * (part + 1) / parts;
  return bitcast<vec2u>(project(corner.channel, level, area_of(level, pixel), begin, end));
}

@fragment fn slice_of_labels(@builtin(position) at: vec4f) -> @location(0) vec4f {
  for (var level = 0u; level < picture.level_count; level += 1u) {
    let area = area_of(level, vec2u(at.xy));
    let sample = vec3i(area.first, slice.levels[level].first);
    let page = page_of(0u, level, sample >> slice.brick);
    let state = state_of(page);
    if (state != UNMAPPED) {
      var label = Label(page.y, state == MISSING);
      if (state == RESIDENT) {
        label = decode_label(texel_of(page, sample));
      }
      if (label.is_missing) {
        break;
      }
      return finished(color_of_label(label.number));
    }
  }
  return finished(picture.pending);
}
