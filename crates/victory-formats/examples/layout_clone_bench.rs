use std::hint::black_box;
use std::time::Instant;
use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};

fn main() {
    for (name, width, mode) in [
        ("wide tiled", 8192, Swizzle::SW_4KB_D),
        ("odd tiled", 16383, Swizzle::SW_64KB_S),
        ("small tiled", 63, Swizzle::SW_4KB_S),
        ("linear control", 8192, Swizzle::LINEAR),
    ] {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d, width, height: 39, depth: 1,
            mips: 6, element_bytes: 4, block: 1, samples: 1, swizzle: mode,
        }).unwrap();
        assert_eq!(layout, layout.clone());
        for _ in 0..128 {
            drop(black_box(black_box(&layout).clone()));
        }
        let mut times = [0.0_f64; 7];
        for time in &mut times {
            let start = Instant::now();
            for _ in 0..2000 {
                drop(black_box(black_box(&layout).clone()));
            }
            *time = start.elapsed().as_secs_f64() * 1e9 / 2000.0;
        }
        times.sort_by(f64::total_cmp);
        println!("{name:20} {:10.1} ns/clone+drop (median)", times[3]);
    }
}
