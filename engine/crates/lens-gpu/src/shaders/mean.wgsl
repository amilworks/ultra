// The average along the ray, for each channel.

// Everything counts.
const SKIPS: bool = false;

var<private> sum_of_values: f32;
var<private> sum_of_lengths: f32;

var<private> sum: vec3f;
var<private> is_empty: bool;

fn begin(channel: u32) {
  first_channel = channel;
  sum_of_values = 0.0;
  sum_of_lengths = 0.0;
}

fn mean() -> f32 {
  return select(0.0, sum_of_values / sum_of_lengths, sum_of_lengths > 0.0);
}

fn goes_again() -> bool {
  if (IS_RAY) {
    return false;
  }
  if (sum_of_lengths > 0.0) {
    sum = add_channel(sum, color_of(first_channel, brightness(first_channel, mean())));
    is_empty = false;
  }
  if (first_channel + 1u >= picture.channel_count) {
    return false;
  }
  begin(first_channel + 1u);
  return true;
}

fn shows_peak(lane: u32, peak: f32) -> bool {
  return true;
}

fn shows_value(lane: u32, most: f32) -> bool {
  return true;
}

fn take(step: i32) -> bool {
  let value = value_at(0u, step);
  if (is_value(value)) {
    let length = length_at(step);
    sum_of_values += length * value;
    sum_of_lengths += length;
  }
  return false;
}

// The colour of a pixel with one ray.
@fragment fn volume_mean(@builtin(position) at: vec4f) -> @location(0) vec4f {
  lanes = 1u;
  is_empty = true;
  if (divide(ray_of(at.xy))) {
    begin(0u);
    march();
  }
  return rounded(select(sum, picture.background, is_empty));
}

// The average on one of several rays in a channel, and the length that it stands for.
@fragment fn mean_on_ray(corner: Corner) -> @location(0) vec2u {
  lanes = 1u;
  if (divide(ray_of(corner.place.xy))) {
    begin(corner.channel);
    march();
  }
  return bitcast<vec2u>(vec2f(mean(), sum_of_lengths));
}
