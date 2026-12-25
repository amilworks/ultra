// Label volumes: every sample with a label is a solid box. The ray goes from box to box, so
// that nothing is stepped over.
//
// `x` counts from the ray's origin in units of its direction. The present sample is kept as
// whole numbers and moves by whole boxes, so rounding can neither skip one nor stop the ray.
//
// Every loop has a single way out. When one loop inside another had several, Mesa's driver for
// processors drew some of the rays black that hit nothing.

var<private> x: f32;
var<private> sample: vec3i;
// The ray. The whole part of a coordinate is the sample there.
var<private> here_start: vec3f;
var<private> here_step: vec3f;
// The first and the last visible sample.
var<private> first_sample: vec3i;
var<private> last_sample: vec3i;

// More boxes than a ray can pass, in case a number is not one.
const MOST_TURNS: i32 = 50000;

// The label of a sample of the first level, from the finest level that is there.
fn label_at(fine: vec3i) -> u32 {
  var label = 0u;
  var l = 0u;
  loop {
    let shape = volume.levels[l];
    var at = fine;
    if (l > 0u) {
      let place = vec3f(fine) * shape.scale + shape.offset + rounding();
      at = vec3i(clamp(floor(place), shape.first, shape.last));
    }
    let brick = at >> BRICK;
    let page = page_of(0u, l, brick);
    let state = state_of(page);
    if (state == RESIDENT) {
      let stored = decode_label(textureLoad(samples, at + shift_of(page, brick), 0));
      label = select(stored.number, 0u, stored.is_missing);
    } else if (state == CONSTANT) {
      label = page.y;
    }
    l += 1u;
    if (state != UNMAPPED || l >= picture.level_count) { break; }
  }
  return label;
}

// Whether there is a label in the cell of a texel.
fn cell_has_label(texel: vec3i) -> bool {
  let ends = textureLoad(ranges, texel >> vec3u(3u), 0);
  return dot(ends, RANGE_LOW) + LOWEST < -0.5 || dot(ends, RANGE_HIGH) + LOWEST > 0.5;
}

// Where the ray passes the walls behind the samples `low..=high`, on each axis.
//
// The outermost samples have no wall on the outside: they stand for everything up to the edge
// of the data, which can be farther away on a coarser level.
fn ends_of(low: vec3i, high: vec3i) -> vec3f {
  let forward = here_step > vec3f(0.0);
  let walls = select(vec3f(low), vec3f(high + 1), forward);
  let is_open = select(low <= first_sample, high >= last_sample, forward);
  let never = is_open | (here_step == vec3f(0.0));
  return select((walls - here_start) / here_step, vec3f(1e30), never);
}

// Moves on to the first sample behind the samples `low..=high`.
fn leave(ends: vec3f, low: vec3i, high: vec3i) {
  let end = min(ends.x, min(ends.y, ends.z));
  x = max(x, end);
  let forward = vec3i(here_step > vec3f(0.0));
  let inside = clamp(vec3i(floor(here_start + x * here_step)), low, high);
  let beyond = low - 1 + forward * (high - low + 2);
  sample = inside + vec3i(ends <= vec3f(end)) * (beyond - inside);
}

// 1 where the label is, 0 elsewhere, and linear in between.
fn presence(label: u32, place: vec3f) -> f32 {
  let inside = clamp(place, vec3f(first_sample), vec3f(last_sample));
  let a = vec3i(floor(inside));
  let b = min(a + 1, last_sample);
  let part = inside - vec3f(a);
  var sum = 0.0;
  for (var corner = 0u; corner < 8u; corner += 1u) {
    let which = vec3i(vec3u(corner, corner >> 1u, corner >> 2u) & vec3u(1u));
    if (label_at(a + which * (b - a)) == label) {
      let weight = mix(1.0 - part, part, vec3f(which));
      sum += weight.x * weight.y * weight.z;
    }
  }
  return sum;
}

@fragment fn volume_of_labels(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let ray = ray_of(at.xy);
  if (!(ray.enter < ray.leave)) {
    return finished(picture.background);
  }
  first_sample = vec3i(volume.levels[0].first);
  last_sample = vec3i(volume.levels[0].last);
  here_start = ray.compared + 0.5;
  here_step = ray.direction;
  x = ray.enter;
  sample = clamp(vec3i(floor(here_start + x * here_step)), first_sample, last_sample);

  // The brick whose page is known, and its visible samples. None yet.
  var page = vec2u(UNMAPPED, 0u);
  var shift = vec3i(0);
  var brick_low = last_sample + 1;
  var brick_high = first_sample - 1;

  // Boxes that the ray stays in for less than this are only touched, and do not count. At
  // exactly 45 degrees it stays in some for `EDGE`, so that is no good limit.
  let touch = 0.5 * EDGE / dot(select(vec3f(0.0), abs(here_step), ray.main), vec3f(1.0));
  var starts_here = true;
  var label = 0u;
  var is_inside = true;
  for (var turn = 0; turn < MOST_TURNS && is_inside && label == 0u; turn += 1) {
    if (any(sample < brick_low) || any(sample > brick_high)) {
      let brick = sample >> BRICK;
      page = page_of(0u, 0u, brick);
      shift = shift_of(page, brick);
      brick_low = max(brick << BRICK, first_sample);
      brick_high = min((brick << BRICK) + BRICK_LAST, last_sample);
    }
    var low = sample;
    var high = sample;
    var here = 0u;
    if (state_of(page) != UNMAPPED && peak_of(page) <= 0.0) {
      low = brick_low;
      high = brick_high;
    } else if (state_of(page) == RESIDENT && !cell_has_label(sample + shift)) {
      low = max(sample & vec3i(-8), brick_low);
      high = min(sample | vec3i(7), brick_high);
    } else {
      here = label_at(sample);
    }
    let ends = ends_of(low, high);
    if (min(min(ends.x, ends.y), min(ends.z, ray.leave)) - x > touch) {
      label = here;
      starts_here = starts_here && here != 0u;
    }
    if (label == 0u) {
      leave(ends, low, high);
      is_inside = x < ray.leave && all(sample >= first_sample) && all(sample <= last_sample);
    }
  }
  if (label == 0u) {
    return finished(picture.background);
  }
  let color = color_of_label(label);
  // A box in which the ray starts has been cut open.
  if (starts_here || volume.lighting <= 0.0) {
    return finished(color);
  }
  view_direction = normalize(volume.to_world * ray.direction);
  let place = ray.origin + x * ray.direction;
  var slope = vec3f(0.0);
  for (var axis = 0u; axis < 3u; axis += 1u) {
    let step = vec3f(vec3u(0u, 1u, 2u) == vec3u(axis));
    slope += step * (presence(label, place + step) - presence(label, place - step)) / 2.0;
  }
  return finished(color * light_on(slope, 1.0));
}
