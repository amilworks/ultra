// Puts the pictures of all viewports on the canvas and draws lines over them.
//
// Colours are sRGB code values from the first shader to the screen. Nothing converts them,
// and lines are blended the way browsers blend.

struct Place {
  /// Left top corner of the viewport, in canvas pixels.
  corner: vec2f,
  /// Picture pixels per canvas pixel. Exactly 1 if the picture has the size of its viewport.
  scale: vec2f,
  /// The picture in pixels.
  size: vec2f,
  /// The canvas in pixels.
  canvas: vec2f,
}

@group(0) @binding(0) var<uniform> place: Place;
@group(1) @binding(0) var picture: texture_2d<f32>;
@group(1) @binding(1) var smooth_sampler: sampler;

/// One triangle that covers everything. The scissor cuts it to the viewport.
@vertex fn everywhere(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i32(i & 1u) * 4 - 1), f32(i32(i >> 1u) * 4 - 1), 0.0, 1.0);
}

/// A picture that has the size of its viewport is copied exactly. It holds multiples of 1/255
/// with 10 bits. A preview with fewer pixels is enlarged.
///
/// One program for both: a second one would make the first picture on a computer wait longer.
@fragment fn picture_pixel(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let p = (at.xy - place.corner) * place.scale;
  if (all(place.scale == vec2f(1.0))) {
    return vec4f(round(textureLoad(picture, vec2i(p), 0).rgb * 255.0) / 255.0, 1.0);
  }
  return vec4f(textureSampleLevel(picture, smooth_sampler, p / place.size, 0.0).rgb, 1.0);
}

struct Line {
  @location(0) ends: vec4f,
  @location(1) color: vec4f,
  @location(2) clip: vec4f,
  @location(3) width: f32,
}

struct LinePixel {
  @builtin(position) at: vec4f,
  /// Distance from the start, along the line, and from its middle, across.
  @location(0) place: vec2f,
  @location(1) @interpolate(flat) color: vec4f,
  @location(2) @interpolate(flat) clip: vec4f,
  /// Length and half the width.
  @location(3) @interpolate(flat) extent: vec2f,
}

@vertex fn line_corner(line: Line, @builtin(vertex_index) i: u32) -> LinePixel {
  let span = line.ends.zw - line.ends.xy;
  let len = length(span);
  let along = select(vec2f(1.0, 0.0), span / len, len > 0.0);
  let across = vec2f(-along.y, along.x);
  // A pixel more on every side, for the soft edge.
  let half = line.width / 2.0;
  let a = select(-1.0, len + 1.0, (i & 1u) == 1u);
  let c = select(-half - 1.0, half + 1.0, (i & 2u) == 2u);
  let p = (line.ends.xy + along * a + across * c) / place.canvas;
  var out: LinePixel;
  out.at = vec4f(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
  out.place = vec2f(a, c);
  out.color = line.color;
  out.clip = line.clip;
  out.extent = vec2f(len, half);
  return out;
}

@fragment fn line_pixel(in: LinePixel) -> @location(0) vec4f {
  if (any(in.at.xy < in.clip.xy) || any(in.at.xy >= in.clip.zw)) {
    discard;
  }
  let across = clamp(in.extent.y + 0.5 - abs(in.place.y), 0.0, 1.0);
  let along = clamp(min(in.place.x, in.extent.x - in.place.x) + 0.5, 0.0, 1.0);
  return vec4f(in.color.rgb, in.color.a * across * along);
}
