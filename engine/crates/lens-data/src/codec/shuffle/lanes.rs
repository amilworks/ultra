//! The shuffles with vector instructions, sixteen bytes at a time.
//!
//! They are written for browsers. Elsewhere `instructions.rs` stands in for the instructions
//! of WebAssembly, so that tests on any machine run the same code. The compiler makes nothing
//! good of that, therefore only browsers use this module in earnest.

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use std::arch::wasm32 as instructions;
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
mod instructions;

use instructions::{
    i8x16_shuffle, i16x8_shuffle, i32x4_shuffle, u8x16_shl, u8x16_shr, u8x16_splat, u64x2,
    u64x2_extract_lane, v128, v128_and, v128_xor,
};

/// Whether the instructions are real, which makes this module faster than plain loops.
pub(super) const FAST: bool = cfg!(all(target_arch = "wasm32", target_feature = "simd128"));

/// Puts as many samples together as fill whole lanes, and says how many.
///
/// `weave` takes sixteen bytes of every part and returns sixteen samples.
#[inline(always)]
pub(super) fn join<const N: usize>(
    parts: [&[u8]; N],
    weave: impl Fn([Lane; N]) -> [Lane; N],
    out: &mut [u8],
) -> usize {
    let (blocks, _) = out.as_chunks_mut::<16>().0.as_chunks_mut::<N>();
    let parts = parts.map(|part| part.as_chunks::<16>().0);
    let count = parts.iter().fold(blocks.len(), |count, part| count.min(part.len()));
    let parts = parts.map(|part| &part[..count]);
    for (i, block) in blocks[..count].iter_mut().enumerate() {
        let woven = weave(parts.map(|part| Lane::load(&part[i])));
        for (out, lane) in block.iter_mut().zip(woven) {
            lane.store(out);
        }
    }
    count * 16
}

/// Turns bits into bytes for as many samples as fill whole lanes, and says how many. Plane
/// `k` holds bit `k` of every sample.
pub(super) fn straighten(planes: [&[u8]; 8], out: &mut [u8]) -> usize {
    // The bytes that come out lie like those of samples with eight bytes.
    8 * join(planes, |lanes| weave8(turn(lanes)), out)
}

/// Turns squares of eight by eight bits. Lane `k` holds bit `k` of samples 0 to 127, then
/// lane `k` holds samples `k`, `k + 8`, `k + 16` and so on.
#[inline(always)]
fn turn([a, b, c, d, e, f, g, h]: [Lane; 8]) -> [Lane; 8] {
    let (a, e) = a.exchange::<4>(e, 0x0f);
    let (b, f) = b.exchange::<4>(f, 0x0f);
    let (c, g) = c.exchange::<4>(g, 0x0f);
    let (d, h) = d.exchange::<4>(h, 0x0f);
    let (a, c) = a.exchange::<2>(c, 0x33);
    let (b, d) = b.exchange::<2>(d, 0x33);
    let (e, g) = e.exchange::<2>(g, 0x33);
    let (f, h) = f.exchange::<2>(h, 0x33);
    let (a, b) = a.exchange::<1>(b, 0x55);
    let (c, d) = c.exchange::<1>(d, 0x55);
    let (e, f) = e.exchange::<1>(f, 0x55);
    let (g, h) = g.exchange::<1>(h, 0x55);
    [a, b, c, d, e, f, g, h]
}

/// Sixteen samples of four bytes, from a lane for each byte.
#[inline(always)]
pub(super) fn weave4([a, b, c, d]: [Lane; 4]) -> [Lane; 4] {
    let (ab0, ab1) = a.zip8(b);
    let (cd0, cd1) = c.zip8(d);
    let (s0, s1) = ab0.zip16(cd0);
    let (s2, s3) = ab1.zip16(cd1);
    [s0, s1, s2, s3]
}

/// Sixteen samples of eight bytes, from a lane for each byte.
#[inline(always)]
pub(super) fn weave8([a, b, c, d, e, f, g, h]: [Lane; 8]) -> [Lane; 8] {
    let [abcd0, abcd1, abcd2, abcd3] = weave4([a, b, c, d]);
    let [efgh0, efgh1, efgh2, efgh3] = weave4([e, f, g, h]);
    let (s0, s1) = abcd0.zip32(efgh0);
    let (s2, s3) = abcd1.zip32(efgh1);
    let (s4, s5) = abcd2.zip32(efgh2);
    let (s6, s7) = abcd3.zip32(efgh3);
    [s0, s1, s2, s3, s4, s5, s6, s7]
}

/// Sixteen bytes.
#[derive(Clone, Copy)]
pub(super) struct Lane(v128);

impl Lane {
    // `v128_load` and `v128_store` take pointers and are `unsafe`. Two halves are almost as
    // fast.
    #[inline(always)]
    fn load(bytes: &[u8; 16]) -> Self {
        let (halves, _) = bytes.as_chunks::<8>();
        Self(u64x2(u64::from_le_bytes(halves[0]), u64::from_le_bytes(halves[1])))
    }

    #[inline(always)]
    fn store(self, out: &mut [u8; 16]) {
        let (halves, _) = out.as_chunks_mut::<8>();
        halves[0] = u64x2_extract_lane::<0>(self.0).to_le_bytes();
        halves[1] = u64x2_extract_lane::<1>(self.0).to_le_bytes();
    }

    /// The bytes of two lanes in turn.
    #[inline(always)]
    fn zip8(self, other: Self) -> (Self, Self) {
        let (a, b) = (self.0, other.0);
        (
            Self(i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(a, b)),
            Self(i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                a, b,
            )),
        )
    }

    /// Pairs of bytes in turn.
    #[inline(always)]
    fn zip16(self, other: Self) -> (Self, Self) {
        let (a, b) = (self.0, other.0);
        (
            Self(i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(a, b)),
            Self(i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(a, b)),
        )
    }

    /// Groups of four bytes in turn.
    #[inline(always)]
    fn zip32(self, other: Self) -> (Self, Self) {
        let (a, b) = (self.0, other.0);
        (Self(i32x4_shuffle::<0, 4, 1, 5>(a, b)), Self(i32x4_shuffle::<2, 6, 3, 7>(a, b)))
    }

    /// Exchanges the high bits of `self` with the low bits of `other`, in every byte. `low`
    /// marks the low bits.
    #[inline(always)]
    fn exchange<const BITS: u32>(self, other: Self, low: u8) -> (Self, Self) {
        let differ = v128_and(v128_xor(u8x16_shr(self.0, BITS), other.0), u8x16_splat(low));
        (Self(v128_xor(self.0, u8x16_shl(differ, BITS))), Self(v128_xor(other.0, differ)))
    }
}
