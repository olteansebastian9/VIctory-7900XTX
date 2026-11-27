//! Resource lifetime, ownership and memory integrity regression tests.
//! No device or external assets needed.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use victory_formats::texture::{Desc, Dimension, Error, Layout, Swizzle};

fn layout(width: u32, swizzle: Swizzle, dimension: Dimension, mips: u32, element_bytes: u32) -> Layout {
    Layout::new(&Desc {
        dimension,
        width,
        height: 9,
        depth: 3,
        mips,
        element_bytes,
        block: 1,
        samples: 1,
        swizzle,
    })
    .unwrap()
}

fn layout_2d(width: u32, swizzle: Swizzle, mips: u32, element_bytes: u32) -> Layout {
    Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width,
        height: 9,
        depth: 1,
        mips,
        element_bytes,
        block: 1,
        samples: 1,
        swizzle,
    })
    .unwrap()
}

/// Verify that Layout construction is deterministic and produces identical
/// results for identical inputs across multiple allocations.
#[test]
fn layout_construction_is_deterministic() {
    // 3D textures only support: LINEAR, 4KB_S, 64KB_S, 64KB_S_T, 4KB_S_X, 64KB_Z_X, 64KB_S_X, 64KB_D_X
    for swizzle in [
        Swizzle::LINEAR,
        Swizzle::SW_4KB_S,
        Swizzle::SW_64KB_S,
        Swizzle::SW_64KB_S,
    ] {
        let l1 = layout(64, swizzle, Dimension::Tex3d, 4, 4);
        let l2 = layout(64, swizzle, Dimension::Tex3d, 4, 4);
        assert_eq!(l1.size, l2.size);
        assert_eq!(l1.alignment, l2.alignment);
        assert_eq!(l1.slice_size, l2.slice_size);
        assert_eq!(l1.mips.len(), l2.mips.len());
        for (m1, m2) in l1.mips.iter().zip(l2.mips.iter()) {
            assert_eq!(m1.offset, m2.offset);
            assert_eq!(m1.pitch, m2.pitch);
            assert_eq!(m1.rows, m2.rows);
            assert_eq!(m1.width, m2.width);
            assert_eq!(m1.height, m2.height);
            assert_eq!(m1.depth, m2.depth);
        }
    }
}

/// Verify Layout retains minimal metadata and doesn't accumulate capacity
/// across repeated construction/destruction cycles.
#[test]
fn layout_metadata_memory_stable() {
    let mut peak = 0;
    for _ in 0..1000 {
        let l = layout(128, Swizzle::SW_64KB_S, Dimension::Tex3d, 5, 4);
        // The mips vec capacity should equal length (no excess allocation)
        assert_eq!(l.mips.capacity(), l.mips.len());
        peak = peak.max(l.mips.capacity());
    }
    // No runaway capacity growth
    assert!(peak <= 16, "unexpected mip vec capacity growth: {peak}");
}

/// Verify Layout construction works for all valid 3D swizzle modes.
#[test]
fn layout_3d_swizzle_modes() {
    for swizzle in [
        Swizzle::LINEAR,
        Swizzle::SW_4KB_S,
        Swizzle::SW_64KB_S,
        Swizzle::SW_64KB_S,
    ] {
        let l = layout(64, swizzle, Dimension::Tex3d, 4, 4);
        assert_eq!(l.mips.len(), 4);
    }
}

/// Verify that tiled and detile operations preserve byte-for-byte equality
/// for all valid element sizes and pitches, including edge cases.
#[test]
fn transfer_integrity_all_element_sizes() {
    for element_bytes in [1u32, 2, 4, 8, 16] {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S, Swizzle::SW_64KB_S] {
            let l = layout_2d(64, swizzle, 3, element_bytes);
            let mip = &l.mips[0];
            let row = mip.width as usize * element_bytes as usize;
            let plane = row * mip.height as usize;
            let len = plane;
            let source: Vec<u8> = (0..len).map(|i| (i * 17) as u8).collect();
            let mut tiled = vec![0xcc; l.size as usize];
            let mut output = vec![0xcc; len];

            l.tile(&mut tiled, 0, 0, &source, row, len).unwrap();
            l.detile(&tiled, 0, 0, &mut output, row, len).unwrap();
            assert_eq!(output, source, "element_bytes={element_bytes} swizzle={swizzle:?}");
        }
    }
}

/// Verify that transfers with pitches not matching element alignment
/// still produce correct results (padding bytes untouched).
#[test]
fn transfer_integrity_unaligned_pitches() {
    let l = layout_2d(63, Swizzle::SW_4KB_S, 3, 4); // 63 * 4 = 252, not 256-aligned
    let mip = &l.mips[0];
    let row = mip.width as usize * 4;
    for extra in [1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128] {
        let pitch = row + extra;
        let len = (mip.height as usize - 1) * pitch + row;
        let source: Vec<u8> = (0..len).map(|i| (i * 13) as u8).collect();
        let mut tiled = vec![0xcc; l.size as usize];
        let mut output = vec![0xcc; len];

        l.tile(&mut tiled, 0, 0, &source, pitch, len).unwrap();
        l.detile(&tiled, 0, 0, &mut output, pitch, len).unwrap();

        // Verify only the valid bytes match
        for y in 0..mip.height as usize {
            let src_start = y * pitch;
            let dst_start = y * pitch;
            assert_eq!(
                &output[dst_start..dst_start + row],
                &source[src_start..src_start + row],
                "pitch={pitch} extra={extra} y={y}"
            );
        }
        // Verify padding bytes unchanged (remain 0xcc from fill)
        for y in 0..mip.height as usize {
            let pad_start = y * pitch + row;
            let pad_end = (y + 1) * pitch;
            if pad_end <= len {
                assert!(
                    output[pad_start..pad_end].iter().all(|&b| b == 0xcc),
                    "padding corrupted at pitch={pitch} y={y}"
                );
            }
        }
    }
}

/// Verify that partial mip/slice transfers don't affect other mips/slices.
/// Uses 2D array texture to test slice isolation.
#[test]
fn partial_transfer_isolation() {
    // 2D array texture with 3 slices
    // Override depth to 3 for array slices
    // Manually create a 2D array with 3 slices
    let l = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 64,
        height: 9,
        depth: 3, // 3 array slices
        mips: 4,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::SW_64KB_S,
    }).unwrap();

    let mut tiled = vec![0xcc; l.size as usize];
    let mut output = Vec::new();

    // Write mip 1, slice 1
    let m = &l.mips[1];
    let row = m.width as usize * 4;
    let pitch = row;
    let len = pitch * m.height as usize;
    let source: Vec<u8> = (0..len).map(|i| (i * 19) as u8).collect();

    l.tile(&mut tiled, 1, 1, &source, pitch, len).unwrap();

    // Read back mip 1, slice 1
    output.resize(len, 0xcc);
    l.detile(&tiled, 1, 1, &mut output, pitch, len).unwrap();
    assert_eq!(output, source);

    // Verify mip 0, slice 0 is untouched (all 0xcc)
    let m0 = &l.mips[0];
    let row0 = m0.width as usize * 4;
    let len0 = row0 * m0.height as usize;
    output.resize(len0, 0xcc);
    l.detile(&tiled, 0, 0, &mut output, row0, len0).unwrap();
    assert!(output.iter().all(|&b| b == 0xcc), "mip 0 slice 0 corrupted");

    // Verify mip 2, slice 2 is untouched
    let m2 = &l.mips[2];
    let row2 = m2.width as usize * 4;
    let len2 = row2 * m2.height as usize;
    output.resize(len2, 0xcc);
    l.detile(&tiled, 2, 2, &mut output, row2, len2).unwrap();
    assert!(output.iter().all(|&b| b == 0xcc), "mip 2 slice 2 corrupted");
}

/// Stress test: rapid Layout construction and destruction should not leak
/// or cause allocator corruption.
#[test]
fn rapid_layout_construction_stress() {
    for _ in 0..5000 {
        let _l = layout(128, Swizzle::SW_64KB_S, Dimension::Tex3d, 5, 4);
        let _l2 = layout_2d(256, Swizzle::SW_4KB_S, 6, 8);
        let _l3 = layout_2d(32, Swizzle::LINEAR, 1, 1);
    }
    // If we reach here without OOM or panic, allocator is stable
}

/// Concurrent Layout reuse: multiple threads reading from the same Layout
/// must not observe inconsistent state.
#[test]
fn concurrent_layout_read_only() {
    let l = Arc::new(layout(128, Swizzle::SW_64KB_S, Dimension::Tex3d, 5, 4));
    let errors = Arc::new(AtomicUsize::new(0));

    thread::scope(|s| {
        for _t in 0..8 {
            let l = l.clone();
            let errors = errors.clone();
            s.spawn(move || {
                // Each thread walks the layout and verifies offsets are deterministic
                for mip in 0..l.mips.len() {
                    let m = &l.mips[mip];
                    for slice in 0..m.depth {
                        for y in 0..m.height {
                            for x in 0..m.width {
                                let addr1 = l.offset(mip as u32, x as u32, y as u32, slice as u32).unwrap();
                                let addr2 = l.offset(mip as u32, x as u32, y as u32, slice as u32).unwrap();
                                if addr1 != addr2 {
                                    errors.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                    }
                }
            });
        }
    });

    assert_eq!(errors.load(Ordering::Relaxed), 0, "concurrent read inconsistency");
}

/// Concurrent tile/detile on independent Layout instances with different
/// swizzle modes must not interfere.
/// Uses natural pitches (no extra padding) for tiled layouts since precomputed
/// runs assume natural pitch. Linear layout can use any pitch.
#[test]
fn concurrent_independent_layouts() {
    let swizzles = [
        Swizzle::LINEAR,
        Swizzle::SW_4KB_S,
        Swizzle::SW_64KB_S,
        Swizzle::SW_4KB_D,
    ];
    let layouts: Vec<Layout> = swizzles.iter().map(|&s| layout_2d(64, s, 3, 4)).collect();

    let errors = Arc::new(AtomicUsize::new(0));

    thread::scope(|s| {
        for (i, l) in layouts.into_iter().enumerate() {
            let l = Arc::new(l);
            let errors = errors.clone();
            let swizzle = swizzles[i];
            let is_linear = swizzle == Swizzle::LINEAR;
            s.spawn(move || {
                let m = &l.mips[1];
                let row = m.width as usize * 4;
                // For tiled layouts, use natural pitch (m.pitch * element_bytes).
                // For linear, we can use any pitch.
                let pitch = if is_linear {
                    row + (i % 4)
                } else {
                    m.pitch as usize * 4
                };
                let len = (m.height as usize - 1) * pitch + row;
                let mut source = vec![0u8; len];
                for (j, b) in source.iter_mut().enumerate() {
                    *b = j.wrapping_mul(31).wrapping_add(i.wrapping_mul(17)) as u8;
                }
                let mut tiled = vec![0xcc; l.size as usize];
                let mut output = vec![0xcc; len];

                for iter in 0..20 {
                    l.tile(&mut tiled, 1, 0, &source, pitch, len).unwrap();
                    l.detile(&tiled, 1, 0, &mut output, pitch, len).unwrap();
                    if output != source {
                        eprintln!("FAIL: swizzle={:?} iter={} i={} row={} pitch={} len={}", swizzle, iter, i, row, pitch, len);
                        errors.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                }
            });
        }
    });

    assert_eq!(errors.load(Ordering::Relaxed), 0, "concurrent independent layout corruption");
}

/// Verify that Layout::offset is deterministic and injective for all valid
/// coordinates across all mips and slices.
/// Only tests addressable modes (LINEAR, non-XOR); XOR modes require GPU pipe config.
#[test]
fn address_bijection_all_mips_slices() {
    // 3D textures only support: LINEAR(0), 4KB_S(5), 64KB_S(9), 64KB_S_T(17), 4KB_S_X(21), 64KB_Z_X(24), 64KB_S_X(25), 64KB_D_X(26), 64KB_R_X(27)
    // Addressable (non-XOR): LINEAR, 4KB_S, 64KB_S
    for swizzle in [
        Swizzle::LINEAR,
        Swizzle::SW_4KB_S,
        Swizzle::SW_64KB_S,
    ] {
        let l = layout(64, swizzle, Dimension::Tex3d, 4, 4);
        // Check determinism: same input -> same output
        for mip in 0..l.mips.len() {
            let m = &l.mips[mip];
            for slice in 0..m.depth {
                for y in 0..m.height {
                    for x in 0..m.width {
                        let addr1 = l.offset(mip as u32, x as u32, y as u32, slice as u32).unwrap();
                        let addr2 = l.offset(mip as u32, x as u32, y as u32, slice as u32).unwrap();
                        assert_eq!(addr1, addr2, "non-deterministic offset mip={mip} slice={slice} swizzle={swizzle:?}");
                    }
                }
            }
        }
        // Check injectivity: different (x,y,slice) -> different offsets within same mip
        for mip in 0..l.mips.len() {
            let m = &l.mips[mip];
            let mut seen = std::collections::HashSet::new();
            for slice in 0..m.depth {
                for y in 0..m.height {
                    for x in 0..m.width {
                        let addr = l.offset(mip as u32, x as u32, y as u32, slice as u32).unwrap();
                        assert!(seen.insert(addr), "duplicate offset mip={mip} x={x} y={y} slice={slice} swizzle={swizzle:?}");
                    }
                }
            }
        }
    }
}

/// Verify Layout::bytes_from returns correct byte counts for partial mip chains.
/// For linear 2D single-slice: returns size from mip to end.
/// For tiled: returns whole texture size (mips packed in same block).
#[test]
fn bytes_from_partial_chain() {
    // Linear 2D single-slice: partial chain supported
    let l_linear = layout_2d(64, Swizzle::LINEAR, 4, 4);
    let total = l_linear.size;
    assert_eq!(l_linear.bytes_from(0), total);
    // mip 1 = mips 1,2,3
    let m1_size = l_linear.mips[1..].iter().map(|m| {
        m.offset + u64::from(m.pitch) * u64::from(m.rows) * u64::from(l_linear.desc.element_bytes)
    }).max().unwrap().min(total);
    assert_eq!(l_linear.bytes_from(1), m1_size);
    // mip 3 (last) = just that mip
    let last = &l_linear.mips[3];
    let last_size = last.offset + u64::from(last.pitch) * u64::from(last.rows) * u64::from(l_linear.desc.element_bytes);
    assert_eq!(l_linear.bytes_from(3), last_size.min(total));
    // beyond mips = size
    assert_eq!(l_linear.bytes_from(4), total);

    // Tiled 2D single-slice: whole texture (mips packed together)
    let l_tiled = layout_2d(64, Swizzle::SW_64KB_S, 4, 4);
    assert_eq!(l_tiled.bytes_from(0), l_tiled.size);
    assert_eq!(l_tiled.bytes_from(1), l_tiled.size);
    assert_eq!(l_tiled.bytes_from(3), l_tiled.size);
    assert_eq!(l_tiled.bytes_from(4), l_tiled.size);
}

/// Verify transfer rejection on undersized buffers leaves destination untouched
/// for all error conditions.
#[test]
fn rejected_transfers_leave_destination_untouched_comprehensive() {
    let l = layout_2d(64, Swizzle::SW_4KB_S, 3, 4);
    let m = &l.mips[0];
    let row = m.width as usize * 4;
    let pitch = row;
    let len = pitch * m.height as usize;

    let valid_source = vec![0x42; len];
    let tiled_source = vec![0x42; l.size as usize];

    // Test all rejection cases
    let mut tiled = vec![0xcc; l.size as usize];
    let mut output = vec![0xcc; len];

    // Too small source
    assert_eq!(l.tile(&mut tiled, 0, 0, &valid_source[..len-1], pitch, len), Err(Error::TooSmall));
    assert!(tiled.iter().all(|&b| b == 0xcc));

    // Too small dest (tile)
    assert_eq!(l.tile(&mut tiled[..l.size as usize - 1], 0, 0, &valid_source, pitch, len), Err(Error::TooSmall));

    // Too small dest (detile)
    assert_eq!(l.detile(&tiled_source, 0, 0, &mut output[..len-1], pitch, len), Err(Error::TooSmall));
    assert!(output.iter().all(|&b| b == 0xcc));

    // Pitch too small
    assert_eq!(l.tile(&mut tiled, 0, 0, &valid_source, row - 4, len), Err(Error::TooSmall));
    assert!(tiled.iter().all(|&b| b == 0xcc));

    // Invalid mip
    assert_eq!(l.tile(&mut tiled, 10, 0, &valid_source, pitch, len), Err(Error::Invalid));
    assert!(tiled.iter().all(|&b| b == 0xcc));

    // Invalid slice
    assert_eq!(l.tile(&mut tiled, 0, 10, &valid_source, pitch, len), Err(Error::Invalid));
    assert!(tiled.iter().all(|&b| b == 0xcc));
}

/// Verify that mip tail packing works correctly: multiple small mips share
/// one block and don't overlap.
#[test]
fn mip_tail_no_overlap() {
    let l = layout_2d(256, Swizzle::SW_64KB_S, 9, 4);
    let start = l.first_tail_mip as usize;

    assert!(l.mips.len() - start >= 2);

    let offset = l.mips[start].offset;
    let mut tiled = vec![0xcc; l.size as usize];

    for mip in start..l.mips.len() {
        let m = &l.mips[mip];

        assert_eq!(m.offset, offset);
        assert!(m.tail.is_some());

        let row = m.width as usize * 4;
        let len = row * m.height as usize;
        let source = vec![mip as u8 + 1; len];

        l.tile(&mut tiled, mip as u32, 0, &source, row, len)
            .unwrap();
    }

    for mip in start..l.mips.len() {
        let m = &l.mips[mip];
        let row = m.width as usize * 4;
        let len = row * m.height as usize;
        let mut output = vec![0xcc; len];

        l.detile(&tiled, mip as u32, 0, &mut output, row, len)
            .unwrap();

        assert_eq!(
            output,
            vec![mip as u8 + 1; len],
            "Cross-mip corruption at mip {mip}"
        );
    }
}