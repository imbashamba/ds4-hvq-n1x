//! Scalar oracle for the two 1214 STC-1.5 Gibbs-rANS rates and fixed STC2 Engram.
//! See OhRats-Technologies/stcquant d9540ab, ball_codec.py and trellis.py.
use std::slice;

const DIM: usize = 256;
// CUDA Rademacher draws, make_rht_signs(D, 42). D=128 uses each prefix.
const MASKS: [[u64; 4]; 2] = [
    [
        0x093ab58910651941,
        0x4edf3c2b6d1d74d0,
        0x74e0df5b59dc3a05,
        0x7d3a47d06ba1217b,
    ],
    [
        0x6f03527783ad5ffd,
        0x84ac833112ecdb76,
        0x4e68d49e04861f85,
        0xaf3cfe492fbe5fad,
    ],
];

fn table(slot: usize) -> Option<[u32; DIM]> {
    // Quantized frequencies for K=196 and K=952, Q=256. Tail masses are one.
    let counts: &[u32] = match slot {
        57 => &[133, 76, 25, 6],
        95 => &[61, 54, 42, 28, 17, 9, 5, 3, 2],
        _ => return None,
    };
    let mut lut = [0; DIM];
    let mut pos = 0;
    for (sym, f) in counts
        .iter()
        .copied()
        .chain(std::iter::repeat(1))
        .enumerate()
    {
        let end = pos + f as usize;
        lut[pos..end].fill((sym as u32) << 16 | f << 8 | pos as u32);
        pos = end;
        if pos == DIM {
            break;
        }
    }
    Some(lut)
}

fn advance(s: u8, m: u8) -> u8 {
    let low = s & 1;
    let input = low ^ ((m ^ (m >> 1)) & 1);
    (s >> 1) ^ (low * 11) ^ (input * 7)
}

fn inverse(row: &mut [f32]) {
    for mask in MASKS.iter().rev() {
        let mut stride = 1;
        while stride < row.len() {
            for block in row.chunks_exact_mut(2 * stride) {
                let (lo, hi) = block.split_at_mut(stride);
                for (a, b) in lo.iter_mut().zip(hi) {
                    (*a, *b) = (*a + *b, *a - *b);
                }
            }
            stride *= 2;
        }
        for (i, x) in row.iter_mut().enumerate() {
            if mask[i / 64] >> (i % 64) & 1 == 0 {
                *x = -*x;
            }
        }
    }
    let dim = row.len() as f32;
    for x in row {
        *x /= dim
    }
}

fn rans(slot: &[u8], lut: &[u32; DIM], scale: f32, out: &mut [f32]) -> Option<()> {
    let mut x = u32::from_le_bytes(slot[..4].try_into().ok()?);
    let mut src = slot.get(5..5 + slot[4] as usize)?;
    if !(65536..1 << 24).contains(&x) {
        return None;
    }
    let mut mags = [0u8; DIM];
    for m in &mut mags {
        let v = lut[(x & 255) as usize];
        *m = (v >> 16) as u8;
        x = ((v >> 8) & 255) * (x >> 8) + (x & 255) - (v & 255);
        if x < 65536 {
            let (&byte, rest) = src.split_last()?;
            src = rest;
            x = (x << 8) | byte as u32;
        }
    }
    if !src.is_empty() || x != 65536 {
        return None;
    }
    // Independently solve the closing state by enumeration for the scalar oracle.
    let mut s = (0..16).find(|&s| mags.iter().copied().fold(s, advance) == s)?;
    for (m, y) in mags.into_iter().zip(out.iter_mut()) {
        let val = (m as f32 + 0.5) * scale;
        *y = if (s ^ m) & 1 == 0 { val } else { -val };
        s = advance(s, m);
    }
    inverse(out);
    Some(())
}

fn engram(bytes: &[u8], mut s: u8, scale: f32, out: &mut [f32]) -> Option<()> {
    let init = s;
    if s >= 16 {
        return None;
    }
    for (i, y) in out.iter_mut().enumerate() {
        let m = (bytes[i / 4] >> (2 * (i % 4))) & 3;
        let val = [0.1767, 0.6035, 1.0558, 1.8525][m as usize] * scale;
        *y = if (s ^ m) & 1 == 0 { val } else { -val };
        s = advance(s, m);
    }
    if s != init {
        return None;
    }
    inverse(out);
    Some(())
}

// The CUDA kernel consumes the same packed frequency tables and signs.
#[no_mangle]
unsafe extern "C" fn stc_tables(tables: *mut u32, signs: *mut f32) {
    for (i, w) in [57, 95].into_iter().enumerate() {
        std::ptr::copy_nonoverlapping(table(w).unwrap().as_ptr(), tables.add(i * DIM), DIM);
        for j in 0..DIM {
            *signs.add(i * DIM + j) = if MASKS[i][j / 64] >> (j % 64) & 1 == 1 {
                1.
            } else {
                -1.
            };
        }
    }
}

// Caller supplies n contiguous records and n floating scales. STC2 also has n states.
#[no_mangle]
unsafe extern "C" fn stc_rows(
    n: usize,
    width: usize,
    data: *const u8,
    sc: *const f32,
    state: *const u8,
    y: *mut f32,
) -> i32 {
    let dim = if width == 32 { 128 } else { DIM };
    let lut = table(width);
    if data.is_null()
        || sc.is_null()
        || y.is_null()
        || (width != 32 && lut.is_none())
        || (width == 32 && state.is_null())
        || n > 1 << 20
    {
        return -1;
    }
    for i in 0..n {
        let bytes = slice::from_raw_parts(data.add(i * width), width);
        let out = slice::from_raw_parts_mut(y.add(i * dim), dim);
        let scale = *sc.add(i);
        let ok = match &lut {
            Some(t) => rans(bytes, t, scale, out),
            None => engram(bytes, *state.add(i), scale, out),
        };
        if !scale.is_finite() || ok.is_none() {
            return i as i32 + 1;
        }
    }
    0
}

#[test]
fn reject_invalid_slots() {
    let lut = table(57).unwrap();
    let mut output = [0.; DIM];
    let mut bad = [0; 57];
    bad[4] = 53;
    assert_eq!(rans(&bad, &lut, 1., &mut output), None);
    bad[4] = 0;
    assert_eq!(rans(&bad, &lut, 1., &mut output), None);
    assert!(table(28).is_none());
}

mod read;
