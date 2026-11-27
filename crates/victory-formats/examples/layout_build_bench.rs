use std::hint::black_box;
use std::time::Instant;
use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};

fn main() {
    let cases = [
        ("wide RGBA8 4KB", 8192, 64, 8, 4, 1, Swizzle::SW_4KB_D),
        ("wide RGBA8 64KB", 8192, 64, 8, 4, 1, Swizzle::SW_64KB_D),
        ("odd R8 64KB", 16383, 32, 8, 1, 1, Swizzle::SW_64KB_S),
        ("BC7 256x256", 256, 256, 9, 16, 4, Swizzle::SW_64KB_D),
        ("small RGBA8", 63, 39, 6, 4, 1, Swizzle::SW_4KB_S),
        ("linear control", 8192, 64, 8, 4, 1, Swizzle::LINEAR),
    ];
    for (name, width, height, mips, element_bytes, block, swizzle) in cases {
        let desc = Desc { dimension: Dimension::Tex2d, width, height, depth: 1,
            mips, element_bytes, block, samples: 1, swizzle };
        for _ in 0..128 {
            drop(black_box(Layout::new(black_box(&desc)).unwrap()));
        }
        let mut samples = [0.0_f64; 7];
        for sample in &mut samples {
            let start = Instant::now();
            for _ in 0..2000 {
                drop(black_box(Layout::new(black_box(&desc)).unwrap()));
            }
            *sample = start.elapsed().as_secs_f64() * 1e9 / 2000.0;
        }
        samples.sort_by(f64::total_cmp);
        println!("{name:20} {:10.1} ns/layout (median)", samples[3]);
    }
}
