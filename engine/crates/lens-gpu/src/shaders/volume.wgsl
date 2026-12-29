// Volumes: rays, and the levels of bricks that they pass through.
//
// The place on a ray is `ray_start + x * ray_step`, in samples of the pass's first level. What
// `x` counts is up to the program. All coordinates are counted from a brick nearby, so that
// `f32` is exact enough in volumes of any size.
//
// In front of `picture.wgsl` the program also writes:
//
//   LANES      how many channels are looked at together
//   BRICK      the exponents of a brick's edges
//   NEAREST    whether samples are read as they are, without interpolation
//   EXACT      whether values are found as they are defined. Otherwise by the GPU's own filter
//   IS_RAY     whether a pixel has several rays whose values are gathered before they get a
//              colour. The program then follows one ray in one channel

struct VolumeLevel {
  // The coordinate in this level is `scale * q + offset`, `q` being the one in the first.
  scale: vec3f,
  offset: vec3f,
  // The first and the last sample in the visible box. No others are ever read.
  first: vec3f,
  last: vec3f,
}

struct Volume {
  // The ray through the point `(u, v)` of what is drawn, in pixels.
  origin: vec3f,
  // Distance of the planes, in samples along the main axis.
  plane_distance: f32,
  origin_du: vec3f,
  // Optical depth of the brightest matter per world unit.
  extinction: f32,
  origin_dv: vec3f,
  // Brightness below which matter is invisible.
  floor: f32,
  direction: vec3f,
  // Brightness of the surface.
  threshold: f32,
  direction_du: vec3f,
  // Strength of the light.
  lighting: f32,
  direction_dv: vec3f,
  // The finest sample distance of level 0, in world units.
  finest: f32,
  // The visible box.
  low: vec3f,
  high: vec3f,
  // Where rays begin at the earliest: at the eye, or far in front of everything.
  eye: f32,
  // The samples that the cuts show, on the lower and the upper faces. `NO_CUT` where there is
  // no cut or none that is shown.
  low_cuts: vec3f,
  high_cuts: vec3f,
  // One over the size of the texture with the samples.
  texel: vec3f,
  // Carry a direction and a gradient from the first level to the world.
  to_world: mat3x3f,
  gradient_to_world: mat3x3f,
  levels: array<VolumeLevel, 16>,
}

@group(0) @binding(1) var<uniform> volume: Volume;

const NO_CUT: f32 = 1e9;

// -------------------------------------------------------------------------------- the ray

var<private> ray_start: vec3f;
var<private> ray_step: vec3f;

struct Ray {
  origin: vec3f,
  direction: vec3f,
  // The main axis, along which it crosses the most samples.
  main: vec3<bool>,
  // Its origin when it is compared with an edge.
  compared: vec3f,
  // Where it crosses the near face of each axis.
  near: vec3f,
  // Where it is inside the visible box.
  enter: f32,
  leave: f32,
}

// The ray of a pixel, which goes through its middle.
fn ray_of(pixel: vec2f) -> Ray {
  let point = floor(pixel) + 0.5;
  var ray: Ray;
  ray.origin = volume.origin + point.x * volume.origin_du + point.y * volume.origin_dv;
  let direction =
    volume.direction + point.x * volume.direction_du + point.y * volume.direction_dv;
  let size = abs(direction);
  ray.main = vec3<bool>(true, false, false);
  var most = size.x;
  if (size.y > 1.001 * most) { ray.main = vec3<bool>(false, true, false); most = size.y; }
  if (size.z > 1.001 * most) { ray.main = vec3<bool>(false, false, true); most = size.z; }
  // A ray can run along an edge across the other two axes, for its whole length. It belongs to
  // the sample above then.
  ray.compared = ray.origin + select(vec3f(EDGE), vec3f(0.0), ray.main);
  // A ray along an axis gets slopes on the others that do not matter, but can be divided by.
  let least = vec3f(1e-9 * most);
  ray.direction = select(direction, least, size < least);
  let a = (volume.low - ray.compared) / ray.direction;
  let b = (volume.high - ray.compared) / ray.direction;
  ray.near = min(a, b);
  let far = max(a, b);
  ray.enter = max(max(ray.near.x, max(ray.near.y, ray.near.z)), volume.eye);
  ray.leave = min(far.x, min(far.y, far.z));
  return ray;
}

// --------------------------------------------------------------------------- levels and bricks

// The place with the same value among the visible samples of a level. Beyond them, the last ones
// go on.
fn held(level: u32, place: vec3f) -> vec3f {
  return clamp(place, volume.levels[level].first, volume.levels[level].last);
}

// A place in samples of another level.
fn in_level(level: u32, place: vec3f) -> vec3f {
  return place * volume.levels[level].scale + volume.levels[level].offset;
}

// What is added to a coordinate so that its whole part is the nearest sample.
fn rounding() -> vec3f {
  return vec3f(select(0.0, 0.5 + EDGE, NEAREST));
}

const BRICK_SIZE: vec3i = vec3i(1) << BRICK;
// The last sample of a brick, counted from its first.
const BRICK_LAST: vec3i = BRICK_SIZE - 1;

// From the number of a sample to its texel in a brick that takes memory.
fn shift_of(page: vec2u, brick: vec3i) -> vec3i {
  return origin_of(page) - (brick << BRICK);
}
