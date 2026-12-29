//! What it takes to make the chunks of a picture.

#![expect(clippy::expect_used, reason = "this is a benchmark")]

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use lens_video::{Coding, Cutter, Facts, Layout, Level, Picture, Place};

const CODING: Coding = Coding { red: 0.2126, blue: 0.0722, is_full: false };

fn cut(c: &mut Criterion) {
    let mut group = c.benchmark_group("cut");
    let (width, height) = (3840_u32, 2160_u32);
    group.throughput(Throughput::Elements(u64::from(width) * u64::from(height)));
    let samples: Vec<u8> = (0..=250).cycle().take(Layout::Nv12.bytes(width, height)).collect();
    let picture = Picture::new(Layout::Nv12, width, height, samples).expect("a picture");
    for turned in [0, 1] {
        for factor in [1, 2, 8] {
            let (w, h) = if turned == 0 { (width, height) } else { (height, width) };
            let level = Level {
                width: w.div_ceil(factor),
                height: h.div_ceil(factor),
                chunk_width: 512,
                chunk_height: 512,
            };
            let facts = Facts { width, height, turned, coding: CODING, part_bytes: 1, bytes: 1 };
            let mut cutter = Cutter::new(&facts, &[level]).expect("a level");
            group.bench_function(format!("4K, 1 of {factor}, turned {turned}"), |b| {
                b.iter(|| {
                    let mut sum = 0;
                    for y in 0..level.height.div_ceil(512) {
                        for x in 0..level.width.div_ceil(512) {
                            let chunk = cutter.cut(&picture, Place { level: 0, time: 0, x, y });
                            sum += chunk.map_or(0, |chunk| usize::from(chunk[0]));
                        }
                    }
                    sum
                });
            });
        }
    }
    group.finish();
}

criterion_group!(benches, cut);
criterion_main!(benches);
