// The value that counts most along the ray, for each channel: the largest physical one.

const SKIPS: bool = true;

// The largest turned value so far. It starts at the dark end of the window, because nothing below
// it can be told apart.
var<private> largest: f32;
// Whether there has been a value at all.
var<private> has_value: bool;

var<private> sum: vec3f;
var<private> is_empty: bool;

fn begin(channel: u32) {
  first_channel = channel;
  largest = picture.channels[channel].gate;
  has_value = false;
}

fn goes_again() -> bool {
  if (IS_RAY) {
    return false;
  }
  if (has_value) {
    let n = inverted(first_channel, bend(first_channel, place_of_largest()));
    sum = add_channel(sum, color_of(first_channel, n));
    is_empty = false;
  }
  if (first_channel + 1u >= picture.channel_count) {
    return false;
  }
  begin(first_channel + 1u);
  return true;
}

fn place_of_largest() -> f32 {
  return place_in_window(first_channel, picture.channels[first_channel].turn * largest);
}

fn shows_peak(lane: u32, peak: f32) -> bool {
  // Unless single samples can be missing, there is a value wherever the first level has its bricks.
  // Of a level that stands in, only one brick is looked up, and the next one may not be there.
  has_value = has_value || (!HOLES && stand_in == 0u);
  return !has_value || peak > place_of_largest();
}

fn shows_value(lane: u32, most: f32) -> bool {
  return !has_value || most > largest;
}

fn take(step: i32) -> bool {
  let value = value_at(0u, step);
  if (is_value(value)) {
    largest = max(largest, picture.channels[first_channel].turn * value);
    has_value = true;
  }
  // Nothing is brighter than the end of the window.
  return place_of_largest() >= 1.0;
}

// The colour of a pixel with one ray.
@fragment fn volume_maximum(@builtin(position) at: vec4f) -> @location(0) vec4f {
  lanes = 1u;
  is_empty = true;
  if (divide(ray_of(at.xy))) {
    begin(0u);
    march();
  }
  return rounded(select(sum, picture.background, is_empty));
}

// What one of several rays finds in a channel, and whether it finds anything.
@fragment fn largest_on_ray(corner: Corner) -> @location(0) vec2u {
  lanes = 1u;
  if (divide(ray_of(corner.place.xy))) {
    begin(corner.channel);
    march();
  }
  return bitcast<vec2u>(vec2f(largest, select(0.0, 1.0, has_value)));
}
