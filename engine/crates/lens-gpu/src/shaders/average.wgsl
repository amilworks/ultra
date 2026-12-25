// Turns a tile of rays into pixels: each is the average of its rays.

@group(1) @binding(0) var rays: texture_2d<f32>;

@fragment fn average_of_rays(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let first = first_ray(at.xy);
  let count = picture.rays * picture.rays;
  var sum = vec3f(0.0);
  for (var i = 0; i < count; i += 1) {
    sum += textureLoad(rays, first + vec2i(i % picture.rays, i / picture.rays), 0).rgb;
  }
  return rounded(sum / f32(count));
}
