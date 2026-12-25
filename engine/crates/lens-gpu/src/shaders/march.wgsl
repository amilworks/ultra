// The way of a ray: from plane to plane, and at once over boxes in which nothing can be seen.
//
// A box is a part of a brick of which one look-up tells whether something in it can be seen:
//
//   - the whole brick, if its peak is too low;
//   - otherwise a cell, a cube of 8 samples whose range of codes is known.
//
// With interpolation, the last layer of a brick is a box of its own, because it needs the
// samples of the next brick too.
//
// `x` counts planes here. A mode supplies
//
//   take(step)               Looks at one plane. Returns whether the rest of the ray does not
//                            matter any more.
//   goes_again()             Called at the end of the ray. Returns whether to follow it again.
//   shows_peak(lane, peak)   Whether a brick with this peak can change anything.
//   shows_value(lane, most)  Whether turned values up to this one can.
//   SKIPS                    Whether there is anything that cannot.
//
// All of this is one loop with a single way back to its start, because browsers run that two to
// three times faster than loops in loops. What changes in the loop is kept as small as possible:
// even what is rarely used makes every turn slower.

// In front of `picture.wgsl` the program also writes:
//
//   MIDDLES    whether every second plane lies in the middle between two layers of samples. If
//              not, every plane is one of the layers.

// ------------------------------------------------------------------------------------ planes

// The first and the last plane.
var<private> first_step: i32;
var<private> last_step: i32;
// Steps from one sample to the next, on each axis.
var<private> ray_pace: vec3f;
// The axes on which the ray moves to higher coordinates.
var<private> forward: vec3<bool>;
// Steps of one sample along the main axis and across it.
var<private> axis_main: vec3i;
var<private> axis_u: vec3i;
var<private> axis_v: vec3i;
// World length of one step.
var<private> step_length: f32;
// The visible part of the ray, in steps.
var<private> visible_first: f32;
var<private> visible_last: f32;

// Divides a ray into steps from plane to plane of samples. Returns `false` if it meets none.
fn divide(ray: Ray) -> bool {
  if (!(ray.enter < ray.leave)) {
    return false;
  }
  let main = ray.main;
  let along = dot(select(vec3f(0.0), ray.direction, main), vec3f(1.0));
  let start = dot(select(vec3f(0.0), ray.origin, main), vec3f(1.0));
  let turn = sign(along);
  axis_main = select(vec3i(0), vec3i(1), main);
  axis_u = select(vec3i(1, 0, 0), vec3i(0, 1, 0), main.x);
  axis_v = select(vec3i(0, 0, 1), vec3i(0, 1, 0), main.z);

  // Step `x` is the plane `turn * x * plane_distance` on the main axis, exactly.
  let distance = volume.plane_distance;
  ray_step = select(ray.direction * (distance / abs(along)), vec3f(turn * distance), main);
  ray_start = select(ray.origin - ray.direction * (start / along), vec3f(0.0), main);
  ray_pace = 1.0 / ray_step;
  forward = ray_step > vec3f(0.0);
  step_length = length(volume.to_world * ray_step);
  visible_first = turn * (start + ray.enter * along) / distance;
  visible_last = turn * (start + ray.leave * along) / distance;

  // Planes whose cell overlaps the visible part.
  let edge = EDGE / distance;
  first_step = whole(floor(visible_first + 0.5 + edge));
  last_step = whole(ceil(visible_last + 0.5 - edge)) - 1;
  return visible_last - visible_first > edge;
}

// The place of a step, in samples.
fn place_at(x: f32) -> vec3f {
  return ray_start + x * ray_step;
}

// The sample at a place: the nearest one, or with interpolation the lowest of the eight around it.
fn sample_at(place: vec3f) -> vec3i {
  return vec3i(held(0u, floor(place + rounding())));
}

fn is_between(step: i32) -> bool {
  return MIDDLES && (step & 1) != 0;
}

// The part of the visible ray that a plane stands for, in world units.
fn length_at(step: i32) -> f32 {
  let x = f32(step);
  return step_length * (min(x + 0.5, visible_last) - max(x - 0.5, visible_first));
}

// More steps than any ray has.
const NEVER: i32 = 1000000;

// A whole number that can be counted with.
fn whole(x: f32) -> i32 {
  return i32(clamp(x, -f32(NEVER), f32(NEVER)));
}

// -------------------------------------------------------------------------------------- boxes

// The first channel that is looked at, and how many.
var<private> first_channel: u32;
var<private> lanes: u32;

// The first step behind the present box.
var<private> stop: i32;
// The brick of the box, and where its samples are.
var<private> brick: vec3i;
var<private> own: array<vec2u, LANES>;
var<private> own_shift: array<vec3i, LANES>;
// The same for the next brick, if the box reaches into exactly one more.
var<private> next: array<vec2u, LANES>;
var<private> next_shift: array<vec3i, LANES>;
// On which axes the box reaches into the next brick, and on how many.
var<private> split: vec3<bool>;
var<private> splits: i32;
// The level that stands in for the first one, which does not have the brick. Usually 0.
var<private> stand_in: u32;

fn is_used(lane: u32) -> bool {
  return LANES <= 2u || lane < lanes;
}

// Looks up the bricks around a sample. Returns `false` if one of them is not there.
fn look_up(sample: vec3i) -> bool {
  let here = sample >> BRICK;
  if (any(here != brick)) {
    brick = here;
    for (var lane = 0u; lane < LANES; lane += 1u) {
      own[lane] = page_of(first_channel + lane, 0u, here);
      own_shift[lane] = shift_of(own[lane], here);
    }
  }
  split = vec3<bool>(false);
  if (!NEAREST) {
    split = ((sample & BRICK_LAST) == BRICK_LAST) & (sample < vec3i(volume.levels[0].last));
  }
  let ones = select(vec3i(0), vec3i(1), split);
  splits = ones.x + ones.y + ones.z;
  var is_there = true;
  for (var lane = 0u; lane < LANES; lane += 1u) {
    if (is_used(lane)) {
      is_there = is_there && state_of(own[lane]) != UNMAPPED;
      if (splits == 1) {
        next[lane] = page_of(first_channel + lane, 0u, here + ones);
        next_shift[lane] = shift_of(next[lane], here + ones);
        is_there = is_there && state_of(next[lane]) != UNMAPPED;
      }
    }
  }
  return is_there;
}

// Whether something in the bricks of the box can be seen. Says no only if that is certain.
fn bricks_show() -> bool {
  var shows = splits > 1;
  for (var lane = 0u; lane < LANES; lane += 1u) {
    if (is_used(lane)) {
      shows = shows || shows_peak(lane, peak_of(own[lane]))
        || (splits == 1 && shows_peak(lane, peak_of(next[lane])));
    }
  }
  return shows;
}

// The same for the cells around a sample.
fn cells_show(sample: vec3i) -> bool {
  var shows = splits > 1;
  for (var lane = 0u; lane < LANES; lane += 1u) {
    if (is_used(lane)) {
      shows = shows || shows_value(lane, most_of(lane, own[lane], sample + own_shift[lane]));
      if (splits == 1) {
        let there = sample + select(vec3i(0), vec3i(1), split) + next_shift[lane];
        shows = shows || shows_value(lane, most_of(lane, next[lane], there));
      }
    }
  }
  return shows;
}

// The turned value that counts most in the cell of a texel. If the cell has no value at all, it
// is one that counts less than any.
fn most_of(lane: u32, page: vec2u, texel: vec3i) -> f32 {
  let its = picture.channels[first_channel + lane];
  let state = state_of(page);
  if (state == RESIDENT) {
    return exactly(dot(textureLoad(ranges, texel >> vec3u(3u), 0), its.reach)) + its.base;
  }
  return select(-LIMIT, its.turn * (bitcast<f32>(page.y) - its.zero.x), state == CONSTANT);
}

// Keeps rounding from holding a ray in a box too long. Leaving early costs one more turn.
const GUARD: f32 = 0.00390625;

// The first step behind the samples from `first` up to, but not including, `behind`.
fn stop_behind(first: vec3i, behind: vec3i) -> i32 {
  let wall = select(vec3f(first) + GUARD, vec3f(behind) - GUARD, forward);
  let x = (wall - rounding() - ray_start) * ray_pace;
  return whole(ceil(min(x.x, min(x.y, x.z))));
}

// Finds the box around a step, and `stop`. Returns whether its planes have to be looked at.
fn enter(step: i32) -> bool {
  let sample = sample_at(place_at(f32(step)));
  let is_there = look_up(sample);
  stand_in = 0u;
  var shows = is_there && bricks_show();
  var first = brick << BRICK;
  let last = first + BRICK_LAST;
  var behind = last + 1;
  if (SKIPS && shows) {
    first = sample & vec3i(-8);
    behind = first + 8;
    shows = cells_show(sample);
  }
  if (!NEAREST) {
    first = select(first, last, split);
    behind = select(min(behind, last), last + 1, split);
  }
  stop = max(stop_behind(first, behind), step + 1);
  if (!is_there) {
    shows = find_stand_in(step);
  }
  return shows;
}

// Looks for the next level that has the bricks at a step. The box is then the part of the missing
// brick that lies in the same brick there. Returns whether its planes have to be looked at.
fn find_stand_in(step: i32) -> bool {
  let place = place_at(f32(step));
  var is_there = false;
  var shows = false;
  for (var level = 1u; level < picture.level_count && !is_there; level += 1u) {
    stand_in = level;
    let shape = volume.levels[level];
    let there = vec3i(held(level, floor(in_level(level, place) + rounding()))) >> BRICK;
    is_there = true;
    shows = false;
    for (var lane = 0u; lane < LANES; lane += 1u) {
      if (is_used(lane)) {
        let page = page_of(first_channel + lane, level, there);
        is_there = is_there && state_of(page) != UNMAPPED;
        shows = shows || shows_peak(lane, peak_of(page));
      }
    }
    if (is_there) {
      let wall = select(vec3f(there << BRICK) + GUARD, vec3f((there + 1) << BRICK) - GUARD, forward);
      let x = ((wall - rounding() - shape.offset) / shape.scale - ray_start) * ray_pace;
      stop = clamp(whole(ceil(min(x.x, min(x.y, x.z)))), step + 1, stop);
    }
  }
  return is_there && shows;
}

// ---------------------------------------------------------------------------------------- way

// Follows the ray. Every turn moves on to the next box if the last one has been left, and then
// looks at one plane unless the new box shows nothing.
//
// A GPU follows many rays together. If one of them needs what is done on a layer and another
// what is done between two, it does both for all of them. So layers wait for even turns, and the
// middles for odd ones.
fn march() {
  var turn = 0;
  var step = first_step;
  stop = step;
  brick = NO_BRICK;
  loop {
    if (step > last_step) {
      if (!goes_again()) { break; }
      step = first_step;
      stop = step;
      brick = NO_BRICK;
    }
    if (step >= stop && !enter(step)) {
      step = stop;
    }
    turn += 1;
    let is_due = !MIDDLES || NEAREST || ((step ^ turn) & 1) == 0;
    if (is_due && step < stop && step <= last_step) {
      if (take(step)) {
        step = last_step;
      }
      step += 1;
    }
  }
}

const NO_BRICK: vec3i = vec3i(1 << 30u);
