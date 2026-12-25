// What the modes with matter share: the brightness of every channel at one place, and its light.

const SKIPS: bool = true;

// The brightness of each channel, or -1 where it has no value.
var<private> shades: array<f32, LANES>;
// The largest of them.
var<private> brightest: f32;

// The channel that is lit: the first, unless a later one is clearly brighter. Many channels can
// be saturated at once, and then rounding must not decide.
struct Lit {
  channel: u32,
  shade: f32,
  value: f32,
  page: vec2u,
}
var<private> lit: Lit;

fn look_at(step: i32) {
  brightest = -1.0;
  lit = Lit(0u, -1.0, 0.0, vec2u(UNMAPPED, 0u));
  for (var lane = 0u; lane < LANES; lane += 1u) {
    if (is_used(lane)) {
      let value = value_at(lane, step);
      var n = -1.0;
      if (is_value(value)) {
        n = brightness(lane, value);
      }
      shades[lane] = n;
      brightest = max(brightest, n);
      if (n > lit.shade + EDGE) {
        lit = Lit(lane, n, value, own[lane]);
      }
    }
  }
}

// What a slice shows there: all channels in their colours.
fn color_of_shades() -> vec3f {
  var sum = vec3f(0.0);
  for (var lane = 0u; lane < LANES; lane += 1u) {
    if (is_used(lane) && shades[lane] >= 0.0) {
      sum = add_channel(sum, color_of(lane, shades[lane]));
    }
  }
  return min(sum, vec3f(1.0));
}

// The light on `lit` at a place.
fn light_at(place: vec3f, is_between: bool) -> f32 {
  let slope = slope_at(lit.channel, lit.page, lit.value, place, is_between);
  return light_on(slope, abs(picture.channels[lit.channel].gain));
}
