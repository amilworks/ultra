//! The vector instructions of WebAssembly that the shuffles use, in plain Rust.
//!
//! They have the names and the meaning of those in `std::arch::wasm32`, and take their place
//! wherever there is no WebAssembly.

use std::array::from_fn;

#[derive(Clone, Copy)]
#[expect(non_camel_case_types, reason = "this is its name in `std::arch::wasm32`")]
pub(super) struct v128([u8; 16]);

pub(super) fn u64x2(a: u64, b: u64) -> v128 {
    let halves = [a.to_le_bytes(), b.to_le_bytes()];
    v128(from_fn(|i| halves[i / 8][i % 8]))
}

pub(super) fn u64x2_extract_lane<const LANE: usize>(a: v128) -> u64 {
    u64::from_le_bytes(from_fn(|i| a.0[8 * LANE + i]))
}

pub(super) fn u8x16_splat(byte: u8) -> v128 {
    v128([byte; 16])
}

pub(super) fn u8x16_shl(a: v128, bits: u32) -> v128 {
    v128(a.0.map(|byte| byte << (bits % 8)))
}

pub(super) fn u8x16_shr(a: v128, bits: u32) -> v128 {
    v128(a.0.map(|byte| byte >> (bits % 8)))
}

pub(super) fn v128_and(a: v128, b: v128) -> v128 {
    v128(from_fn(|i| a.0[i] & b.0[i]))
}

pub(super) fn v128_xor(a: v128, b: v128) -> v128 {
    v128(from_fn(|i| a.0[i] ^ b.0[i]))
}

/// Picks lanes of `N` bytes by their numbers. The lanes of `b` are counted after those of `a`.
fn pick<const N: usize, const LANES: usize>(a: v128, b: v128, lanes: [usize; LANES]) -> v128 {
    v128(from_fn(|i| {
        let place = N * lanes[i / N] + i % N;
        if place < 16 { a.0[place] } else { b.0[place - 16] }
    }))
}

pub(super) fn i8x16_shuffle<
    const A: usize,
    const B: usize,
    const C: usize,
    const D: usize,
    const E: usize,
    const F: usize,
    const G: usize,
    const H: usize,
    const I: usize,
    const J: usize,
    const K: usize,
    const L: usize,
    const M: usize,
    const N: usize,
    const O: usize,
    const P: usize,
>(
    a: v128,
    b: v128,
) -> v128 {
    pick::<1, 16>(a, b, [A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P])
}

pub(super) fn i16x8_shuffle<
    const A: usize,
    const B: usize,
    const C: usize,
    const D: usize,
    const E: usize,
    const F: usize,
    const G: usize,
    const H: usize,
>(
    a: v128,
    b: v128,
) -> v128 {
    pick::<2, 8>(a, b, [A, B, C, D, E, F, G, H])
}

pub(super) fn i32x4_shuffle<const A: usize, const B: usize, const C: usize, const D: usize>(
    a: v128,
    b: v128,
) -> v128 {
    pick::<4, 4>(a, b, [A, B, C, D])
}
