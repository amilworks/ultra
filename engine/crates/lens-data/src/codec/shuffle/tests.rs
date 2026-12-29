use lens_testkit::Dice;

use super::*;

/// What the writer does, bit by bit as Blosc defines it.
fn shuffled(plain: &[u8], size: usize, bits: bool) -> Vec<u8> {
    let samples = plain.len() / size;
    let mut shuffled = vec![0; plain.len()];
    for (i, sample) in plain.chunks_exact(size).enumerate() {
        for (j, byte) in sample.iter().enumerate() {
            if bits {
                for bit in 0..8 {
                    let place = (j * 8 + bit) * samples / 8 + i / 8;
                    shuffled[place] |= (byte >> bit & 1) << (i % 8);
                }
            } else {
                shuffled[j * samples + i] = *byte;
            }
        }
    }
    shuffled
}

fn noise(length: usize) -> Vec<u8> {
    let mut dice = Dice(7);
    (0..length).map(|_| dice.roll().to_le_bytes()[0]).collect()
}

type Join = fn(&[&[u8]], &mut [u8]);

/// As here, and as in browsers.
const JOIN_BYTES: [Join; 2] = [join_bytes_with::<false>, join_bytes_with::<true>];
const JOIN_BITS: [Join; 2] = [join_bits_with::<false>, join_bits_with::<true>];

#[test]
fn samples_come_back_from_any_shuffle() {
    // Around everything that is done in one go: 8 and 128 samples, and a run.
    for samples in [8, 16, 120, 128, 136, 504, 512, 520, 1024, 1536 + 128 + 8] {
        for size in (1..=17).chain([24, 255]) {
            let plain = noise(samples * size);
            for (bits, join) in [(false, JOIN_BYTES), (true, JOIN_BITS)] {
                let stored = shuffled(&plain, size, bits);
                let parts: Vec<&[u8]> = stored.chunks_exact(samples).collect();
                for (vectors, join) in [false, true].into_iter().zip(join) {
                    let mut found = vec![0; plain.len()];
                    join(&parts, &mut found);
                    let what = format!("{samples} samples of {size}");
                    assert!(found == plain, "{what}, bits {bits}, vectors {vectors}");
                }
            }
        }
    }
}

#[test]
fn bytes_need_no_groups_of_eight() {
    for samples in [1, 7, 15, 17, 129] {
        for size in [2, 3, 4, 8] {
            let plain = noise(samples * size);
            let stored = shuffled(&plain, size, false);
            for join in JOIN_BYTES {
                let mut found = vec![0; plain.len()];
                join(&stored.chunks_exact(samples).collect::<Vec<_>>(), &mut found);
                assert!(found == plain, "{samples} samples of {size}");
            }
        }
    }
}

/// The code for browsers alone. Above, the loops could hide that it does nothing.
#[test]
fn vectors_do_the_same_as_plain_loops() {
    fn parts<const N: usize>(stored: &[u8]) -> [&[u8]; N] {
        array::from_fn(|j| &stored[j * stored.len() / N..][..stored.len() / N])
    }
    for samples in [16, 48, 128, 384] {
        let plain = noise(samples * 8);
        let mut found = vec![0; samples * 8];
        let done = lanes::join(parts(&shuffled(&plain, 8, false)), lanes::weave8, &mut found);
        assert_eq!(done, samples);
        assert!(found == plain, "{samples} samples of eight bytes");

        let mut found = vec![0; samples * 4];
        let stored = shuffled(&plain[..samples * 4], 4, false);
        assert_eq!(lanes::join(parts(&stored), lanes::weave4, &mut found), samples);
        assert!(found == plain[..samples * 4], "{samples} samples of four bytes");

        let mut found = vec![0; samples * 8];
        let bits = shuffled(&plain, 1, true);
        assert_eq!(lanes::straighten(parts(&bits), &mut found), samples * 8);
        assert!(found == plain, "{samples} groups of bits");
    }
}

#[test]
fn what_does_not_fill_a_vector_is_left_to_the_loops() {
    let stored = noise(8 * 40);
    let parts: [&[u8]; 8] = array::from_fn(|j| &stored[j * 40..][..40]);
    let mut found = vec![0; 8 * 40];
    assert_eq!(lanes::join(parts, lanes::weave8, &mut found), 32);
    assert_eq!(found[8 * 32..], [0; 8 * 8]);
}
