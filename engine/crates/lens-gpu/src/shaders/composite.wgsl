// Matter that shines and hides what is behind it.

// Colour and opacity from the eye to the present place.
var<private> gathered: vec4f;

fn goes_again() -> bool {
  return false;
}

fn shows_peak(lane: u32, peak: f32) -> bool {
  return peak > volume.floor;
}

fn shows_value(lane: u32, most: f32) -> bool {
  return most > picture.channels[lane].gate;
}

fn take(step: i32) -> bool {
  look_at(step);
  let matter = clamp((brightest - volume.floor) / (1.0 - volume.floor), 0.0, 1.0);
  if (matter <= 0.0) {
    return false;
  }
  let opacity = 1.0 - exp(-volume.extinction * matter * length_at(step));
  let weight = (1.0 - gathered.a) * opacity;
  gathered += vec4f(weight * light_on_plane(step, weight) * color_of_shades(), weight);
  return gathered.a > 0.995;
}

// The last light that was worked out.
var<private> light: f32;
// The last layer that is clearly matter and has it.
var<private> light_step: i32;
// The weight that has come together since.
var<private> light_age: f32;

// The light on a plane with matter. Light costs more than everything else, and it changes no
// faster than the samples do. So a plane between two layers has the light of the layer before it,
// if that one was clearly matter. In a preview, planes share one until they make a difference.
fn light_on_plane(step: i32, weight: f32) -> f32 {
  if (volume.lighting <= 0.0) {
    return 1.0;
  }
  let is_same = is_between(step) && light_step == step - 1;
  light_age += weight;
  if (select(light_age >= 1.0 / 64.0, !is_same, EXACT)) {
    light = light_at(place_at(f32(step)), is_between(step));
    light_step = select(light_step, step, brightest > volume.floor + EDGE);
    light_age = 0.0;
  }
  return light;
}

// The colour of the slice at the cut through which the ray enters. `false` if it does not enter
// through one that shows its slice, or if there is no value.
struct Face {
  color: vec3f,
  is_there: bool,
}

fn face_of(ray: Ray) -> Face {
  var face = Face(vec3f(0.0), false);
  let entry = max(ray.near.x, max(ray.near.y, ray.near.z));
  if (ray.enter > entry) {
    return face;
  }
  let cuts = select(volume.high_cuts, volume.low_cuts, ray.direction > vec3f(0.0));
  var place = ray.origin + ray.enter * ray.direction;
  var cut = cuts.z;
  if (ray.near.x == entry) {
    cut = cuts.x;
    place.x = cut;
  } else if (ray.near.y == entry) {
    cut = cuts.y;
    place.y = cut;
  } else {
    place.z = cut;
  }
  if (cut >= NO_CUT) {
    return face;
  }
  for (var channel = 0u; channel < picture.channel_count; channel += 1u) {
    // The finest level that is there.
    var value = NOTHING;
    for (var level = 0u; level < picture.level_count; level += 1u) {
      let there = vec3i(held(level, floor(in_level(level, place) + rounding()))) >> BRICK;
      if (state_of(page_of(channel, level, there)) != UNMAPPED) {
        stand_in = level;
        value = value_near(channel, place);
        break;
      }
    }
    if (is_value(value)) {
      face.color = add_channel(face.color, color_of(channel, brightness(channel, value)));
      face.is_there = true;
    }
  }
  return face;
}

@fragment fn volume_composite(@builtin(position) at: vec4f) -> @location(0) vec4f {
  lanes = min(picture.channel_count, LANES);
  let ray = ray_of(at.xy);
  if (divide(ray)) {
    let face = face_of(ray);
    if (face.is_there) {
      return finished(face.color);
    }
    view_direction = normalize(volume.to_world * ray.direction);
    // The first plane with matter gets a light of its own.
    light_step = first_step - 2;
    light_age = 1.0;
    march();
  }
  return finished(gathered.rgb + (1.0 - gathered.a) * picture.background);
}
