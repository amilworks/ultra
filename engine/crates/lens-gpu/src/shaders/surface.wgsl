// The first place at which a channel reaches the threshold.

// The colour there. Before, and if there is none, it is the background.
var<private> surface: vec3f;

fn goes_again() -> bool {
  return false;
}

fn shows_peak(lane: u32, peak: f32) -> bool {
  return peak >= volume.threshold;
}

fn shows_value(lane: u32, most: f32) -> bool {
  return most > picture.channels[lane].gate;
}

fn take(step: i32) -> bool {
  look_at(step);
  if (brightest < volume.threshold) {
    return false;
  }
  if (step == first_step) {
    // The ray starts inside, at a cut or at the edge of the data.
    surface = color_of_shades();
    return true;
  }
  var reached = array<bool, LANES>();
  for (var lane = 0u; lane < LANES; lane += 1u) {
    reached[lane] = is_used(lane) && shades[lane] >= volume.threshold;
  }
  // Closer to where it happens, between this plane and the one before.
  let x = f32(step - 1);
  var nearest = 2.0;
  for (var channel = 0u; channel < LANES; channel += 1u) {
    if (reached[channel]) {
      var low = 0.0;
      var high = 1.0;
      for (var i = 0; i < 5; i += 1) {
        let middle = (low + high) / 2.0;
        let value = value_near(channel, place_at(x + middle));
        if (is_value(value) && brightness(channel, value) >= volume.threshold) {
          high = middle;
        } else {
          low = middle;
        }
      }
      if (high < nearest) {
        nearest = high;
        lit.channel = channel;
      }
    }
  }
  let place = place_at(x + nearest);
  lit.page = page_of(lit.channel, 0u, brick);
  lit.value = value_near(lit.channel, place);
  surface = color_of(lit.channel, 1.0) * light_at(place, true);
  return true;
}

@fragment fn volume_surface(@builtin(position) at: vec4f) -> @location(0) vec4f {
  lanes = min(picture.channel_count, LANES);
  surface = picture.background;
  let ray = ray_of(at.xy);
  if (divide(ray)) {
    view_direction = normalize(volume.to_world * ray.direction);
    march();
  }
  return finished(surface);
}
