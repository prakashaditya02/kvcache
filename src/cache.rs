use std::fmt;

use crate::block::BlockPool;
use crate::kv::KvForTokens;
use crate::sequence::Sequence;
use crate::TokenId;

/// Shape of the KV tensors stored in each block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvConfig {
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
}

impl KvConfig {
    pub fn new(num_layers: usize, num_heads: usize, head_dim: usize) -> Self {
        assert!(num_layers > 0 && num_heads > 0 && head_dim > 0);
        Self {
            num_layers,
            num_heads,
            head_dim,
        }
    }

    pub fn head_elems(&self) -> usize {
        self.num_heads * self.head_dim
    }

    /// Floats per token for both K and V across all layers.
    pub fn floats_per_token(&self) -> usize {
        2 * self.num_layers * self.head_elems()
    }
}

impl Default for KvConfig {
    fn default() -> Self {
        Self::new(2, 2, 16)
    }
}

/// Fixed arena budget plus KV geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheConfig {
    pub block_size: usize,
    pub num_blocks: usize,
    pub kv: KvConfig,
}

impl CacheConfig {
    pub fn new(block_size: usize, num_blocks: usize, kv: KvConfig) -> Self {
        assert!(block_size > 0, "block_size must be positive");
        assert!(num_blocks > 0, "num_blocks must be positive");
        Self {
            block_size,
            num_blocks,
            kv,
        }
    }

    pub fn head_elems(&self) -> usize {
        self.kv.head_elems()
    }

    pub fn floats_per_block(&self) -> usize {
        self.block_size * self.kv.floats_per_token()
    }
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self::new(16, 256, KvConfig::default())
    }
}

/// Counters collected by a backend. Dynamic occupancy fields are filled in
/// when the snapshot is taken.
#[derive(Clone, Debug, Default)]
pub struct CacheStats {
    pub requests: u64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub prefilled_tokens: u64,
    pub evictions: u64,
    pub partial_copies: u64,
    pub blocks_in_use: usize,
    pub cached_blocks: usize,
    pub free_blocks: usize,
    pub total_blocks: usize,
    pub peak_in_use: usize,
}

impl CacheStats {
    pub fn hit_rate(&self) -> f64 {
        if self.prompt_tokens == 0 {
            0.0
        } else {
            self.cached_tokens as f64 / self.prompt_tokens as f64
        }
    }

    pub fn prefilled_ratio(&self) -> f64 {
        if self.prompt_tokens == 0 {
            0.0
        } else {
            self.prefilled_tokens as f64 / self.prompt_tokens as f64
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheError {
    OutOfMemory { needed: usize, free: usize },
    InvalidAppend(&'static str),
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CacheError::OutOfMemory { needed, free } => {
                write!(
                    f,
                    "out of KV cache memory: need {needed} blocks, only {free} free"
                )
            }
            CacheError::InvalidAppend(msg) => write!(f, "invalid append: {msg}"),
        }
    }
}

impl std::error::Error for CacheError {}

/// Shared interface for prefix-cache backends.
///
/// A request is modelled as: `start_sequence(prompt)` → `append` the uncached
/// suffix → use the sequence → `release`. Full blocks whose tokens complete
/// are registered for reuse as they fill up.
pub trait PrefixCache {
    fn config(&self) -> &CacheConfig;

    /// Look up the longest cached full-block prefix of `prompt`, attach those
    /// blocks to a fresh sequence, and return it with the matched token count.
    fn start_sequence(&mut self, prompt: &[TokenId]) -> (Sequence, usize);

    /// Append tokens (and their KV) after the sequence's current end.
    fn append(
        &mut self,
        seq: &mut Sequence,
        tokens: &[TokenId],
        kv: &KvForTokens,
    ) -> Result<(), CacheError>;

    /// Copy a sequence. Full blocks are shared; a trailing partial block is
    /// copied so the two branches can diverge safely.
    fn fork(&mut self, seq: &Sequence) -> Result<Sequence, CacheError>;

    /// Drop a sequence's references. Full blocks remain cached; a partial
    /// block is freed immediately.
    fn release(&mut self, seq: Sequence);

    /// Evict every cached block. All sequences must have been released.
    fn clear(&mut self);

    fn stats(&self) -> CacheStats;

    fn pool(&self) -> &BlockPool;

    /// Debug assertion that backend bookkeeping is internally consistent.
    fn assert_consistent(&self);

    /// Print debug information: recent operations, block frequencies, eviction stats.
    fn debug_log(&self);
}
