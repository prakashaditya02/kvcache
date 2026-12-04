use crate::TokenId;

/// Parent hash used for the first block of a sequence.
pub const NONE_HASH: u64 = 0;

/// Small deterministic PRNG used for hashing and weight generation.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix64(self.state)
    }

    /// Uniform in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in [-1, 1).
    pub fn next_f32(&mut self) -> f32 {
        let x = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        x * 2.0 - 1.0
    }
}

pub fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Content hash of one block's tokens (parent-independent).
pub fn tokens_hash(tokens: &[TokenId]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
        h = mix64(h);
    }
    h
}

/// Chained hash: identical token blocks under different parents differ.
pub fn chained_block_hash(salt: u64, parent: u64, tokens: &[TokenId]) -> u64 {
    mix64(salt ^ tokens_hash(tokens).rotate_left(17) ^ parent.rotate_left(41))
}
