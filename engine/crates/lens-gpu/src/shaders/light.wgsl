// The light: a lamp at the eye. Only the direction of a surface decides.

// The direction of the ray in the world, of length 1.
var<private> view_direction: vec3f;

// `slope` is how much the value changes per sample of the first level, and `gain` turns values into
// brightness.
fn light_on(slope: vec3f, gain: f32) -> f32 {
  // Codes can be so large or small that their squares are no numbers any more.
  let largest = max(abs(slope.x), max(abs(slope.y), abs(slope.z)));
  if (largest <= 0.0) {
    return 1.0;
  }
  let gradient = volume.gradient_to_world * (slope / largest);
  let steepness = length(gradient);
  // Where the data is flat, the gradient has the direction of the noise and does not count.
  let change = min(largest * gain * steepness * volume.finest, 1e6);
  let weight = change * change / (change * change + 1e-4);
  let facing = min(abs(dot(gradient / steepness, view_direction)), 1.0);
  return 1.0 - 0.7 * volume.lighting * weight * (1.0 - facing);
}
