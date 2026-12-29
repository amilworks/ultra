// Interpolation by the GPU's own filter, for previews. Its weights have 8 bits. Bricks have no
// border, so where the eight samples lie in two bricks, both are read and blended. Where they lie
// in more, the present brick has to do.

fn filtered(shift: vec3i, place: vec3f) -> f32 {
  let at = (place + vec3f(shift) + 0.5) * volume.texel;
  return dot(textureSampleLevel(samples, linear_sampler, at, 0.0).rg, CODE) + LOWEST;
}

fn code_in(page: vec2u, shift: vec3i, place: vec3f) -> f32 {
  if (state_of(page) == RESIDENT) {
    return filtered(shift, place);
  }
  return lone_code(page);
}

// The value at a plane in the present box.
fn value_at(lane: u32, step: i32) -> f32 {
  let channel = first_channel + lane;
  if (stand_in != 0u) {
    return value_near(channel, place_at(f32(step)));
  }
  let place = held(0u, place_at(f32(step)));
  // Up to the last layer of the one brick, and on from the first layer of the other.
  let last = vec3f((brick << BRICK) + BRICK_LAST);
  var code = code_in(own[lane], own_shift[lane], min(place, last));
  if (splits == 1) {
    let behind = code_in(next[lane], next_shift[lane], select(place, last + 1.0, split));
    let part = dot(select(vec3f(0.0), place - last, split), vec3f(1.0));
    if (behind < LIMIT && code < LIMIT) {
      code += (behind - code) * part;
    } else if (part > 0.5) {
      code = behind;
    }
  }
  return value_of(channel, code);
}

// The value at any place near the present box, from a single brick.
fn value_near(channel: u32, place: vec3f) -> f32 {
  let inside = held(stand_in, in_level(stand_in, place));
  let there = vec3i(inside) >> BRICK;
  let page = page_of(channel, stand_in, there);
  let last = vec3f((there << BRICK) + BRICK_LAST);
  return value_of(channel, code_in(page, shift_of(page, there), min(inside, last)));
}

// How much the value changes per sample: the difference to the next place on each axis, on
// whichever side that lies in the same brick. No other brick is read.
fn slope_at(channel: u32, page: vec2u, value: f32, place: vec3f, is_between: bool) -> vec3f {
  if (stand_in != 0u) {
    let size = 1.0 / volume.levels[stand_in].scale;
    let there = vec3f(
      value_near(channel, place + vec3f(size.x, 0.0, 0.0)),
      value_near(channel, place + vec3f(0.0, size.y, 0.0)),
      value_near(channel, place + vec3f(0.0, 0.0, size.z)));
    return select(vec3f(0.0), (there - value) / size, abs(there) < vec3f(LIMIT));
  }
  if (state_of(page) != RESIDENT) {
    return vec3f(0.0);
  }
  let shift = shift_of(page, brick);
  let first = vec3f(brick << BRICK);
  let low = max(first, volume.levels[0].first);
  let high = min(first + vec3f(BRICK_LAST), volume.levels[0].last);
  let middle = clamp(place, low, high);
  let side = select(vec3f(1.0), vec3f(-1.0), middle + 1.0 > high);
  var here = value + picture.channels[channel].zero.x;
  if (any(middle != place)) {
    here = filtered(shift, middle);
  }
  return side * vec3f(
    filtered(shift, middle + vec3f(side.x, 0.0, 0.0)) - here,
    filtered(shift, middle + vec3f(0.0, side.y, 0.0)) - here,
    filtered(shift, middle + vec3f(0.0, 0.0, side.z)) - here);
}
