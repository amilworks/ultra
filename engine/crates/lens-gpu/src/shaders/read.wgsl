// The value of a channel at a place of the ray.
//
// Nearly all places lie inside one brick of the first level. `exact.wgsl` and `fast.wgsl` read
// those, and those between two bricks. Everything else is rare and is read here.

fn value_of(channel: u32, code: f32) -> f32 {
  return select(NOTHING, code - picture.channels[channel].zero.x, code < LIMIT);
}

fn code_of(texel: vec3i) -> f32 {
  return decode(textureLoad(samples, texel, 0));
}

// The code of any sample, whichever brick it is in. One that is not in memory is missing.
fn code_at(channel: u32, level: u32, sample: vec3i) -> f32 {
  let there = sample >> BRICK;
  let page = page_of(channel, level, there);
  if (state_of(page) == RESIDENT) {
    return code_of(sample + shift_of(page, there));
  }
  return lone_code(page);
}

// The value at any place, given in samples of the first level but read from any other. Every
// sample is looked up on its own.
fn value_anywhere(channel: u32, level: u32, place: vec3f) -> f32 {
  let inside = held(level, in_level(level, place));
  if (NEAREST) {
    return value_of(channel, code_at(channel, level, vec3i(floor(inside + rounding()))));
  }
  let corner = floor(inside);
  let part = inside - corner;
  let last = vec3i(volume.levels[level].last);
  var sum = 0.0;
  var known = 0.0;
  for (var i = 0u; i < 8u; i += 1u) {
    let step = vec3u(i, i >> 1u, i >> 2u) & vec3u(1u);
    let sample = min(vec3i(corner) + vec3i(step), last);
    let value = value_of(channel, code_at(channel, level, sample));
    if (is_value(value)) {
      let weights = mix(1.0 - part, part, vec3f(step));
      let weight = weights.x * weights.y * weights.z;
      sum += weight * value;
      known += weight;
    }
  }
  if (known < NEEDED) {
    return NOTHING;
  }
  return sum / known;
}
