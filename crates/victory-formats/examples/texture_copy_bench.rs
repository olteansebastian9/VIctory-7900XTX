//! Game-free texture copy benchmark. Run with:
//! cargo run --release -p victory-formats --example texture_copy_bench

use std::hint::black_box;
use std::time::Instant;
use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};

fn main() {
    const CALLS: usize = 64;
    for (label, width, swizzle) in [
        ("packed linear", 1024, Swizzle::LINEAR),
        ("padded linear", 1023, Swizzle::LINEAR),
        ("tiled 64KB_D", 1024, Swizzle::SW_64KB_D),
    ] {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width,
            height: 1024,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle,
        }).unwrap();
        let row = width as usize * 4;
        let len = row * 1024;
        let src: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        let mut tiled = vec![0; layout.size as usize];
        let mut dst = vec![0; len];
        layout.tile(&mut tiled, 0, 0, &src, row, len).unwrap();
        layout.detile(&tiled, 0, 0, &mut dst, row, len).unwrap();
        assert_eq!(src, dst);
        for detile in [false, true] {
            let mut samples = [0.0; 7];
            for sample in &mut samples {
                let start = Instant::now();
                for _ in 0..CALLS {
                    if detile {
                        layout.detile(black_box(&tiled[..]), 0, 0, black_box(&mut dst[..]), row, len).unwrap();
                    } else {
                        layout.tile(black_box(&mut tiled[..]), 0, 0, black_box(&src[..]), row, len).unwrap();
                    }
                }
                *sample = start.elapsed().as_secs_f64() * 1e6 / CALLS as f64;
            }
            samples.sort_by(f64::total_cmp);
            let op = if detile { "detile" } else { "tile" };
            println!("{label:16} {op:6} {:9.2} us/copy (median)", samples[3]);
        }
        assert_eq!(src, dst);
    }
}
