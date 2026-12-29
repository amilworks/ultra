// Turns a tile of rays into pixels, for the modes that gather each channel over all rays of a
// pixel before it gets a colour. The parts of a slab are put together in the same way.
//
// In front of `picture.wgsl` the program also writes:
//
//   IS_MEAN    whether values are averaged. Otherwise the largest counts.

// What each ray found, one channel per layer: a value, and how much it counts. 0 is nothing, and
// less than that means that something is not in memory.
@group(1) @binding(0) var found: texture_2d_array<u32>;

@fragment fn gathered_rays(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let first = first_ray(at.xy);
  let count = picture.rays * picture.rays;
  var sum = vec3f(0.0);
  var side = INSIDE;
  var is_empty = true;
  for (var channel = 0u; channel < picture.channel_count; channel += 1u) {
    var value = 0.0;
    var weight = 0.0;
    for (var i = 0; i < count; i += 1) {
      let place = first + vec2i(i % picture.rays, i / picture.rays);
      let its = bitcast<vec2f>(textureLoad(found, place, channel, 0).rg);
      if (its.y < 0.0) {
        return rounded(picture.pending);
      }
      if (its.y > 0.0) {
        if (IS_MEAN) {
          value += its.x * its.y;
        } else if (weight == 0.0 || its.x > value) {
          value = its.x;
        }
        weight += its.y;
      }
    }
    if (weight > 0.0) {
      // Largest values are turned ones.
      value = select(picture.channels[channel].turn * value, value / weight, IS_MEAN);
      sum = add_channel(sum, color_of(channel, brightness(channel, value)));
      side = max(side, side_of(channel, value));
      is_empty = false;
    }
  }
  return rounded(select(marked(sum, side), picture.background, is_empty));
}
