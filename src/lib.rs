//! Block-based key/value prefix cache for transformer inference.
//!
//! The cache owns a fixed arena of KV blocks. Two interchangeable backends
//! implement the same [`PrefixCache`] trait:
//!
//! * [`HashChainCache`] — chained content hashes, O(1) block lookup, global LRU.
//! * [`RadixCache`] — compressed block trie, leaf LRU.
//!
//! Full blocks are immutable and shared by reference count. The trailing
//! partial block of a sequence is private, so appending never mutates shared
//! data; forking copies just that partial block.

pub mod block;
pub mod cache;
pub mod cost_aware;
pub mod hash;
pub mod hash_chain;
pub mod hybrid;
pub mod kv;
pub mod radix;
pub mod sequence;
pub mod sim;

pub type TokenId = u32;
pub type SeqId = u64;

pub use block::{BlockId, BlockPool};
pub use cache::{CacheConfig, CacheError, CacheStats, KvConfig, PrefixCache};
pub use cost_aware::CostAwareCache;
pub use hash_chain::HashChainCache;
pub use hybrid::HybridCache;
pub use kv::{KvForTokens, ToyModel};
pub use radix::RadixCache;
pub use sequence::Sequence;
