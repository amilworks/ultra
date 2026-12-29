//! Two volumes that ask for different things of a renderer.
//!
//! *Vessels*: thin bright branches in noise, mostly nothing to see, as light-sheet
//! microscopes deliver them. *Head*: skin, bone, brain and cavities, matter nearly everywhere,
//! as a CT scanner delivers them.

use lens_core::{
    BlockRequest, BrickKey, BrickShape, BrickStats, ChannelInfo, Level, LevelGeometry, Reduction,
    Semantics, SourceInfo, Space, VoxelType, cells,
    glam::{DVec3, UVec3, Vec3},
    source::{ChunkShape, Registration},
};
use lens_testkit::Dice;

/// Samples along every edge.
pub(crate) const EDGE: u32 = 512;

pub(crate) struct Volume {
    pub(crate) info: SourceInfo,
    /// The window in which it is looked at.
    pub(crate) window: [f64; 2],
    samples: Vec<u16>,
}

impl Volume {
    /// Computes every sample. `value` gets its place and some noise around 0.
    fn new(window: [f64; 2], value: impl Fn(Vec3, f32) -> f32 + Sync) -> Self {
        let plane = (EDGE * EDGE) as usize;
        let mut samples = vec![0; plane * EDGE as usize];
        std::thread::scope(|scope| {
            for (part, planes) in samples.chunks_mut(plane * 32).enumerate() {
                let value = &value;
                scope.spawn(move || {
                    let mut dice = Dice(part as u64 + 1);
                    let first = part * plane * 32;
                    for (i, sample) in planes.iter_mut().enumerate() {
                        let i = (first + i) as u32;
                        let at = UVec3::new(i % EDGE, i / EDGE % EDGE, i / (EDGE * EDGE));
                        // The sum of several evenly spread numbers is nearly normal.
                        let bits = dice.roll().to_le_bytes();
                        let sum: f32 = bits.iter().map(|&b| f32::from(b)).sum();
                        let noise = (sum / 8.0 - 127.5) / 26.1;
                        *sample = value(at.as_vec3(), noise).round() as u16;
                    }
                });
            }
        });
        let size = UVec3::splat(EDGE);
        let info = SourceInfo {
            voxel: VoxelType::U16,
            exact: true,
            semantics: Semantics::Intensity,
            levels: vec![Level {
                geometry: LevelGeometry::base(size),
                chunk: ChunkShape { x: 64, y: 64, z: 64, c: 1, t: 1 },
                container: None,
                across: [None; 3],
                reduction: Reduction::None,
                computed: false,
            }],
            registration: Registration::Declared,
            channels: vec![ChannelInfo::default()],
            times: 1,
            time_axis: None,
            is_film: false,
            space: Space::from_spacing(DVec3::ONE, None),
            no_data: None,
            initial_time: 0,
            initial_index: size / 2,
        };
        Self { info, window, samples }
    }

    pub(crate) fn vessels() -> Self {
        let branches = branches();
        // Which branches are near, in blocks of 16 samples.
        let blocks = (EDGE / 16) as usize;
        let mut near = vec![Vec::new(); blocks * blocks * blocks];
        for branch in &branches {
            let reach = branch.radius + 2.0;
            let low = (branch.from.min(branch.to) - reach).max(Vec3::ZERO).as_uvec3() / 16;
            let high = (branch.from.max(branch.to) + reach).as_uvec3() / 16;
            for z in low.z..=high.z.min(EDGE / 16 - 1) {
                for y in low.y..=high.y.min(EDGE / 16 - 1) {
                    for x in low.x..=high.x.min(EDGE / 16 - 1) {
                        near[((z * 32 + y) * 32 + x) as usize].push(*branch);
                    }
                }
            }
        }
        Self::new([2000.0, 40_000.0], |at, noise| {
            let block = at.as_uvec3() / 16;
            let branches = &near[((block.z * 32 + block.y) * 32 + block.x) as usize];
            let bright = branches.iter().map(|b| b.brightness(at)).fold(0.0, f32::max);
            let value = 450.0 + 90.0 * (at.x * 0.013).sin() * (at.y * 0.017).cos() + bright;
            (value + (45.0 + 0.55 * value.sqrt()) * noise).clamp(0.0, 65_535.0)
        })
    }

    pub(crate) fn head() -> Self {
        Self::new([11_584.0, 40_384.0], |at, noise| {
            let ball = |x, y, z, a, b, c| ((at - Vec3::new(x, y, z)) / Vec3::new(a, b, c)).length();
            let texture = (at.x * 0.21).sin() * (at.y * 0.19).sin() * (at.z * 0.23).sin();
            let depth = ball(256.0, 252.0, 236.0, 226.0, 246.0, 292.0);
            let nose = ball(256.0, 92.0, 120.0, 46.0, 62.0, 58.0);
            // In Hounsfield units.
            let matter = if depth >= 1.0 || nose < 1.0 {
                -1000.0
            } else if depth > 0.955 {
                40.0
            } else if depth > 0.875 {
                1100.0 + 300.0 * texture
            } else if nose < 1.09 || (at.z - 96.0).abs() < 9.0 {
                850.0 + 150.0 * texture
            } else {
                34.0 + 6.0 * (at.x * 0.11).sin() * (at.y * 0.095).cos()
            };
            ((matter + 11.0 * noise + 1024.0).clamp(0.0, 4095.0)).round() * 16.0
        })
    }

    /// All of them, x first.
    pub(crate) fn samples(&self) -> &[u16] {
        &self.samples
    }

    fn at(&self, index: UVec3) -> u16 {
        self.samples[((index.z * EDGE + index.y) * EDGE + index.x) as usize]
    }

    /// Answers as the reader does.
    pub(crate) fn block(&self, request: &BlockRequest) -> (Vec<(BrickKey, BrickStats)>, Vec<u8>) {
        let brick = request.brick;
        let grid = brick.grid(UVec3::splat(EDGE));
        let mut stats = Vec::new();
        let mut data = Vec::new();
        for key in request.shape.bricks_of(request.key, grid, 1, 1) {
            let first = UVec3::from(key.coord) * brick.size();
            let codes =
                codes(brick).map(|step| self.at((first + step).min(UVec3::splat(EDGE - 1))));
            let codes: Vec<u16> = codes.collect();
            let (low, high) = (codes.iter().min().unwrap(), codes.iter().max().unwrap());
            let samples: Vec<u8> = codes.iter().flat_map(|code| code.to_le_bytes()).collect();
            let range = Some((f64::from(*low), f64::from(*high)));
            let its = BrickStats { range, has_missing: false, absent: false, parts: 0 };
            stats.push((key, its));
            if its.is_stored() {
                let inside = brick.stored_size();
                let bytes = cells::bytes(brick, VoxelType::U16) as usize;
                let mut ranges = vec![0; bytes];
                assert!(cells::measure(brick, VoxelType::U16, inside, None, &samples, &mut ranges));
                data.extend(samples);
                data.extend(ranges);
            }
        }
        (stats, data)
    }
}

/// Places in a brick, in order of memory.
fn codes(brick: BrickShape) -> impl Iterator<Item = UVec3> {
    let stored = brick.stored_size();
    let order = brick.order();
    (0..brick.voxels() as u32).map(move |i| {
        let steps = [i % stored.x, i / stored.x % stored.y, i / (stored.x * stored.y)];
        let mut at = UVec3::ZERO;
        for (axis, step) in order.into_iter().zip(steps) {
            at[axis.index()] = step;
        }
        at
    })
}

/// A straight piece of a vessel.
#[derive(Clone, Copy)]
struct Branch {
    from: Vec3,
    to: Vec3,
    radius: f32,
    value: f32,
}

impl Branch {
    fn brightness(&self, at: Vec3) -> f32 {
        let (way, there) = (self.to - self.from, at - self.from);
        let part = (there.dot(way) / way.length_squared()).clamp(0.0, 1.0);
        let distance = (there - way * part).length();
        let edge = ((self.radius - distance) / 1.8 + 0.5).clamp(0.0, 1.0);
        let core = 1.0 - 0.35 * (distance / self.radius).min(1.0).powi(2);
        self.value * edge * core
    }
}

fn branches() -> Vec<Branch> {
    let mut dice = Dice(3);
    let mut out = Vec::new();
    let edge = EDGE as f32;
    let roots = [
        (Vec3::new(90.0, 0.0, 130.0), Vec3::new(0.25, 1.0, 0.35), 29.0),
        (Vec3::new(0.0, 330.0, 100.0), Vec3::new(1.0, -0.15, 0.4), 26.0),
        (Vec3::new(edge, 180.0, 400.0), Vec3::new(-1.0, 0.2, -0.2), 28.0),
        (Vec3::new(260.0, edge, 330.0), Vec3::new(0.1, -1.0, -0.1), 22.0),
        (Vec3::new(400.0, 120.0, 0.0), Vec3::new(-0.2, 0.25, 1.0), 19.0),
    ];
    let mut open: Vec<(Vec3, Vec3, f32, f32)> = roots.map(|(p, d, r)| (p, d, r, 34_000.0)).into();
    let mut turn = |way: Vec3, much: f64| {
        let mut any = || dice.within(-much, much) as f32;
        (way + Vec3::new(any(), any(), any())).try_normalize().unwrap_or(Vec3::X)
    };
    while let Some((mut at, mut way, mut radius, value)) = open.pop() {
        let end = radius * 22.0;
        let mut gone = 0.0;
        while gone < end && radius >= 1.2 {
            way = turn(way, 0.22);
            let step = (radius * 1.2).max(3.0);
            let next = at + way * step;
            out.push(Branch { from: at, to: next, radius, value });
            (at, radius, gone) = (next, radius * 0.992, gone + step);
            if at.min_element() < -12.0 || at.max_element() > edge + 12.0 {
                radius = 0.0;
            }
        }
        if radius >= 1.5 {
            for shrink in [0.82, 0.7, 0.5] {
                open.push((at, turn(way, 0.8), radius * shrink, value * 0.95));
            }
        }
    }
    out
}
