//! Synthetic byte-copy regression tests; no device or external assets needed.
use victory_formats::texture::{Desc, Dimension, Error, Layout, Swizzle};

fn layout(width: u32, swizzle: Swizzle, dimension: Dimension) -> Layout {
    Layout::new(&Desc {
        dimension,
        width,
        height: 9,
        depth: 3,
        mips: 3,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle,
    })
    .unwrap()
}

#[test]
fn rejected_transfers_do_not_modify_destinations() {
    for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
        let l = layout(64, swizzle, Dimension::Tex3d);
        let row = 256;
        let plane = row * 9;
        let len = plane * 3;
        let source = vec![0x42; len];
        let tiled_source = vec![0x42; l.size as usize];
        let mut tiled = vec![0xcc; l.size as usize];
        let mut output = vec![0xcc; len];
        for (r, p, n) in [
            (row - 1, plane, len),
            (row, plane - 1, len),
            (row, plane, len - 1),
            (usize::MAX, plane, len),
            (row, usize::MAX, len),
        ] {
            assert_eq!(l.tile(&mut tiled, 0, 0, &source[..n], r, p), Err(Error::TooSmall));
            assert_eq!(l.detile(&tiled_source, 0, 0, &mut output[..n], r, p), Err(Error::TooSmall));
            assert!(tiled.iter().all(|&b| b == 0xcc));
            assert!(output.iter().all(|&b| b == 0xcc));
        }
    }
}

fn reuse_case(l: &Layout, seed: u8) {
    let mut tiled = vec![0xcc; l.size as usize];
    let mut expected = tiled.clone();
    let mut source = Vec::new();
    let mut output = Vec::new();
    let mut expected_output = Vec::new();
    for pass in 0..12 {
        let mip = (pass % 3) as u32;
        let slice = ((pass / 3) % 3) as u32;
        let m = l.mips[mip as usize];
        let row = m.width as usize * 4;
        let pitch = row + if pass % 2 == 0 { 0 } else { 7 };
        let len = (m.height as usize - 1) * pitch + row;
        source.resize(len, 0);
        for (i, b) in source.iter_mut().enumerate() {
            *b = (i.wrapping_mul(31) as u8).wrapping_add(seed).wrapping_add(pass as u8);
        }
        output.resize(len, 0xcc);
        output.fill(0xcc);
        expected_output.resize(len, 0xcc);
        expected_output.fill(0xcc);
        for y in 0..m.height {
            for x in 0..m.width {
                let at = l.offset(mip, x, y, slice).unwrap() as usize;
                let from = y as usize * pitch + x as usize * 4;
                expected[at..at + 4].copy_from_slice(&source[from..from + 4]);
                expected_output[from..from + 4].copy_from_slice(&source[from..from + 4]);
            }
        }
        l.tile(&mut tiled, mip, slice, &source, pitch, len).unwrap();
        assert_eq!(tiled, expected, "pass {pass}");
        l.detile(&tiled, mip, slice, &mut output, pitch, len).unwrap();
        assert_eq!(output, expected_output, "pass {pass}");
    }
}

#[test]
fn repeated_copies_preserve_unrelated_bytes() {
    for width in [63, 64, 65, 127, 128, 129] {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S, Swizzle::SW_64KB_D] {
            reuse_case(&layout(width, swizzle, Dimension::Tex2d), 17);
        }
    }
}

#[test]
fn concurrent_independent_copies_match_reference() {
    let l = layout(64, Swizzle::LINEAR, Dimension::Tex2d);
    std::thread::scope(|scope| {
        for worker in 0..4u8 {
            let shared = &l;
            scope.spawn(move || reuse_case(shared, worker.wrapping_mul(53)));
        }
    });
}
