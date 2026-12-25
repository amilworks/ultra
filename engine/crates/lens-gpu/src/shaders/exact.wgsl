// Interpolation and light as they are defined.
//
// Eight samples lie around a place: four on the layer before it along the main axis, and four on
// the one behind. On a layer, four are enough. That is every second plane, and all rays look at
// layers in the same turns, see `march`.
//
// Averages are kept as two sums until they are complete: of the values, each times its weight,
// and of the weights of the samples that have a value.

// -------------------------------------------------------------------------------- one layer

// The average of four codes, in the order (0, 0), (1, 0), (0, 1), (1, 1) along the two axes
// across the main one.
fn flat(channel: u32, codes: vec4f, part: vec2f) -> vec2f {
  let values = codes - picture.channels[channel].zero.x;
  if (HOLES) {
    let is_known = codes < vec4f(LIMIT);
    let rest = 1.0 - part;
    let weights = vec4f(is_known)
      * vec4f(rest.x * rest.y, part.x * rest.y, rest.x * part.y, part.x * part.y);
    return vec2f(dot(weights, select(vec4f(0.0), values, is_known)), dot(weights, vec4f(1.0)));
  }
  let rows = values.xz + (values.yw - values.xz) * part.x;
  return vec2f(rows.x + (rows.y - rows.x) * part.y, 1.0);
}

fn between(a: vec2f, b: vec2f, part: f32) -> vec2f {
  return a + (b - a) * part;
}

fn settled(sums: vec2f) -> f32 {
  if (!HOLES) {
    return sums.x;
  }
  return select(NOTHING, sums.x / max(sums.y, NEEDED), sums.y >= NEEDED);
}

// ---------------------------------------------------------------------------------- a value

// The value at a plane in the present box.
fn value_at(lane: u32, step: i32) -> f32 {
  let channel = first_channel + lane;
  let place = place_at(f32(step));
  if (stand_in == 0u) {
    if (NEAREST && state_of(own[lane]) == RESIDENT) {
      return value_of(channel, code_of(sample_at(place) + own_shift[lane]));
    }
    if (splits == 0 && state_of(own[lane]) != RESIDENT) {
      return value_of(channel, lone_code(own[lane]));
    }
    if (!NEAREST && state_of(own[lane]) == RESIDENT
        && (splits == 0 || (splits == 1 && state_of(next[lane]) == RESIDENT))) {
      return value_inside(lane, held(0u, place), is_between(step));
    }
  }
  return value_anywhere(channel, stand_in, place);
}

// The value at any place near the present box.
fn value_near(channel: u32, place: vec3f) -> f32 {
  return value_anywhere(channel, stand_in, place);
}

// The value at a visible place of the box, whose bricks take memory. A sample beyond the visible
// ones may be read, but has no weight.
fn value_inside(lane: u32, place: vec3f, is_between: bool) -> f32 {
  let corner = floor(place);
  let part = place - corner;
  let across = vec2f(dot(part, vec3f(axis_u)), dot(part, vec3f(axis_v)));
  let channel = first_channel + lane;
  let at = vec3i(corner);
  var sums = flat(channel, codes_around(lane, at, own_shift[lane]), across);
  if (is_between) {
    // Samples behind the last layer lie in the next brick.
    let shift = select(own_shift[lane], next_shift[lane], any(split & (axis_main == vec3i(1))));
    let behind = flat(channel, codes_around(lane, at + axis_main, shift), across);
    sums = between(sums, behind, dot(part, vec3f(axis_main)));
  }
  return settled(sums);
}

// The codes of a sample and of its neighbours on the same layer.
fn codes_around(lane: u32, sample: vec3i, shift: vec3i) -> vec4f {
  var u = shift;
  var v = shift;
  var both = shift;
  if (splits != 0) {
    let is_u = any(split & (axis_u == vec3i(1)));
    let is_v = any(split & (axis_v == vec3i(1)));
    u = select(shift, next_shift[lane], is_u);
    v = select(shift, next_shift[lane], is_v);
    both = select(shift, next_shift[lane], is_u || is_v);
  }
  return vec4f(
    code_of(sample + shift),
    code_of(sample + u + axis_u),
    code_of(sample + v + axis_v),
    code_of(sample + both + axis_u + axis_v));
}

// ---------------------------------------------------------------------------------- a slope

// How much the value changes per sample of the first level, along each axis: half the
// difference of the values one sample to each side. Where there is no value, it is as if nothing
// were there: as if the brightness were 0.
//
// `page` is that of the present brick, and `value` the one at the place, which is not needed.
fn slope_at(channel: u32, page: vec2u, value: f32, place: vec3f, is_between: bool) -> vec3f {
  if (!NEAREST && stand_in == 0u && state_of(page) == RESIDENT) {
    let around = samples_around(place, is_between);
    let first = brick << BRICK;
    let last = first + BRICK_LAST;
    // The ones around the place have to be in this brick, except behind a layer.
    let is_layer = (axis_main == vec3i(1)) & vec3<bool>(!is_between);
    let needed = select(around.b, around.a, is_layer);
    if (all(around.a >= first) && all(needed <= last)) {
      let along = beside(channel, page, around, axis_main);
      let u = beside(channel, page, around, axis_u);
      let v = beside(channel, page, around, axis_v);
      if (along.is_there && u.is_there && v.is_there) {
        return slope_inside(channel, page, around, along, u, v, is_between);
      }
    }
  }
  // One sample of the level that is read, to each side.
  let size = 1.0 / volume.levels[stand_in].scale;
  var change = vec3f(0.0);
  for (var i = 0u; i < 6u; i += 1u) {
    let axis = select(vec3f(0.0), vec3f(1.0), vec3u(0u, 1u, 2u) == vec3u(i >> 1u));
    let side = f32(i & 1u) * 2.0 - 1.0;
    let there = value_anywhere(channel, stand_in, place + side * axis * size);
    change += side * axis * value_or_none(channel, there);
  }
  return change / (2.0 * size);
}

fn value_or_none(channel: u32, value: f32) -> f32 {
  let its = picture.channels[channel];
  return select(its.zero.y + its.invert / its.gain, value, is_value(value));
}

// The samples around a place, limited to the visible ones: from `a` to `b` on each axis, and the
// next ones on both sides. On a layer, `b` is also the next one along the main axis.
struct Around {
  before: vec3i,
  a: vec3i,
  b: vec3i,
  after: vec3i,
  part: vec3f,
}

fn samples_around(place: vec3f, is_between: bool) -> Around {
  let corner = floor(place);
  let is_layer = (axis_main == vec3i(1)) & vec3<bool>(!is_between);
  let after = select(vec3f(2.0), vec3f(1.0), is_layer);
  return Around(
    vec3i(held(0u, corner - 1.0)), vec3i(held(0u, corner)), vec3i(held(0u, corner + 1.0)),
    vec3i(held(0u, corner + after)), place - corner);
}

// The way from the texel of `a` to those before and after, along one axis. One of them can lie
// in the brick beside the present one.
struct Beside {
  before: vec3i,
  after: vec3i,
  is_there: bool,
}

fn beside(channel: u32, page: vec2u, around: Around, axis: vec3i) -> Beside {
  var way = Beside((around.before - around.a) * axis, (around.after - around.a) * axis, true);
  let first = brick << BRICK;
  let is_before = any(around.before * axis < first * axis);
  let is_after = any(around.after * axis > (first + BRICK_LAST) * axis);
  if (is_before || is_after) {
    let there = brick + select(-axis, axis, is_after);
    let other = page_of(channel, 0u, there);
    let shift = shift_of(other, there) - shift_of(page, brick);
    way.is_there = state_of(other) == RESIDENT;
    way.before += select(vec3i(0), shift, is_before);
    way.after += select(vec3i(0), shift, is_after);
  }
  return way;
}

// The averages on one layer at a place, and one sample to each side of it along `u` and `v`.
// They share most of their twelve samples.
struct Cross {
  middle: vec2f,
  u_before: vec2f,
  u_after: vec2f,
  v_before: vec2f,
  v_after: vec2f,
}

fn cross_at(channel: u32, at: vec3i, size: vec3i, u: Beside, v: Beside, part: vec2f) -> Cross {
  let to_u = axis_u * size;
  let to_v = axis_v * size;
  let c = four(at, to_u, to_v);
  let left = vec2f(code_of(at + u.before), code_of(at + u.before + to_v));
  let right = vec2f(code_of(at + u.after), code_of(at + u.after + to_v));
  let above = vec2f(code_of(at + v.before), code_of(at + v.before + to_u));
  let below = vec2f(code_of(at + v.after), code_of(at + v.after + to_u));
  return Cross(
    flat(channel, c, part),
    flat(channel, vec4f(left.x, c.x, left.y, c.z), part),
    flat(channel, vec4f(c.y, right.x, c.w, right.y), part),
    flat(channel, vec4f(above, c.xy), part),
    flat(channel, vec4f(c.zw, below), part));
}

// Four samples from a texel on, in the order of `flat`.
fn four(at: vec3i, to_u: vec3i, to_v: vec3i) -> vec4f {
  return vec4f(code_of(at), code_of(at + to_u), code_of(at + to_v), code_of(at + to_u + to_v));
}

// 20 samples do on a layer, and 32 between two, instead of 48.
fn slope_inside(
  channel: u32, page: vec2u, around: Around, along: Beside, u: Beside, v: Beside,
  is_between: bool,
) -> vec3f {
  let at = around.a + shift_of(page, brick);
  let size = around.b - around.a;
  let part = vec2f(dot(around.part, vec3f(axis_u)), dot(around.part, vec3f(axis_v)));
  let to_u = axis_u * size;
  let to_v = axis_v * size;
  var here = cross_at(channel, at, size, u, v, part);
  var before = flat(channel, four(at + along.before, to_u, to_v), part);
  var after = flat(channel, four(at + along.after, to_u, to_v), part);
  if (is_between) {
    let t = dot(around.part, vec3f(axis_main));
    let behind = cross_at(channel, at + axis_main * size, size, u, v, part);
    before = between(before, here.middle, t);
    after = between(behind.middle, after, t);
    here.u_before = between(here.u_before, behind.u_before, t);
    here.u_after = between(here.u_after, behind.u_after, t);
    here.v_before = between(here.v_before, behind.v_before, t);
    here.v_after = between(here.v_after, behind.v_after, t);
  }
  return (difference(channel, before, after) * vec3f(axis_main)
    + difference(channel, here.u_before, here.u_after) * vec3f(axis_u)
    + difference(channel, here.v_before, here.v_after) * vec3f(axis_v)) / 2.0;
}

fn difference(channel: u32, before: vec2f, after: vec2f) -> f32 {
  return value_or_none(channel, settled(after)) - value_or_none(channel, settled(before));
}
