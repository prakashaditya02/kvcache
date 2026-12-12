use std::collections::{HashMap, VecDeque};

use crate::block::{BlockId, BlockPool};
use crate::cache::{CacheConfig, CacheError, CacheStats, PrefixCache};
use crate::hash::{chained_block_hash, NONE_HASH};
use crate::kv::KvForTokens;
use crate::sequence::Sequence;
use crate::{SeqId, TokenId};

/// Hybrid prefix cache: hash-chain lookup meets radix-style protection.
///
/// Lookup is identical to [`crate::HashChainCache`]: each full block is keyed
/// by a chained content hash, giving O(1) probes with no tree walk.
///
/// Eviction borrows the radix insight that *being a prefix has value*: every
/// indexed block tracks how many other cached blocks list it as their parent
/// (`children`). When space is needed, the global LRU queue is scanned and
/// blocks that still have cached dependents are **skipped** (left cached)
/// in favour of dependent-free blocks (usually dead unique tails). Only if a
/// full scan finds nothing evictable does it fall back to plain oldest-first,
/// so `ensure_free` can always make progress.
pub struct HybridCache {
    pool: BlockPool,
    cfg: CacheConfig,
    salt: u64,
    map: HashMap<u64, Vec<BlockId>>,
    block_tokens: Vec<Vec<TokenId>>,
    block_parent: Vec<u64>,
    /// Actual parent block id for structural (children) accounting.
    parent_block: Vec<Option<BlockId>>,
    /// Number of indexed blocks that list this block as their parent.
    children: Vec<usize>,
    block_hash: Vec<Option<u64>>,
    indexed: Vec<bool>,
    evictable: VecDeque<BlockId>,
    evict_flag: Vec<bool>,
    seq_counter: u64,
    stats: CacheStats,
}

impl HybridCache {
    pub fn new(cfg: CacheConfig) -> Self {
        Self::with_salt(cfg, 0x51A7_0000_0000_0001)
    }

    pub fn with_salt(cfg: CacheConfig, salt: u64) -> Self {
        let n = cfg.num_blocks;
        Self {
            pool: BlockPool::new(cfg.clone()),
            cfg,
            salt,
            map: HashMap::new(),
            block_tokens: vec![Vec::new(); n],
            block_parent: vec![NONE_HASH; n],
            parent_block: vec![None; n],
            children: vec![0; n],
            block_hash: vec![None; n],
            indexed: vec![false; n],
            evictable: VecDeque::new(),
            evict_flag: vec![false; n],
            seq_counter: 0,
            stats: CacheStats::default(),
        }
    }

    fn next_id(&mut self) -> SeqId {
        self.seq_counter += 1;
        self.seq_counter
    }

    fn match_prefix(&mut self, prompt: &[TokenId]) -> (Vec<BlockId>, usize) {
        let bs = self.cfg.block_size;
        let mut parent = NONE_HASH;
        let mut blocks = Vec::new();
        let mut pos = 0;
        while pos + bs <= prompt.len() {
            let chunk = &prompt[pos..pos + bs];
            let h = chained_block_hash(self.salt, parent, chunk);
            let chosen = self.map.get(&h).and_then(|ids| {
                ids.iter().copied().find(|&id| {
                    let i = id as usize;
                    self.indexed[i]
                        && self.block_parent[i] == parent
                        && self.block_tokens[i].as_slice() == chunk
                })
            });
            let Some(id) = chosen else { break };
            self.pool.retain(id);
            if self.evict_flag[id as usize] {
                self.evict_flag[id as usize] = false;
            }
            blocks.push(id);
            parent = h;
            pos += bs;
        }
        (blocks, pos)
    }

    fn ensure_free(&mut self, needed: usize) -> Result<(), CacheError> {
        while self.pool.free_count() < needed {
            if !self.evict_one() {
                return Err(CacheError::OutOfMemory {
                    needed,
                    free: self.pool.free_count(),
                });
            }
        }
        Ok(())
    }

    /// Evict one block. Protected blocks (with cached dependents) are skipped
    /// in favour of dependent-free ones; if a full scan finds no unprotected
    /// candidate, the oldest protected-but-unreferenced block is taken so
    /// eviction always makes progress.
    fn evict_one(&mut self) -> bool {
        let mut deferred: Vec<BlockId> = Vec::new();
        let mut fallback: Option<BlockId> = None;
        loop {
            let Some(id) = self.evictable.pop_front() else {
                break;
            };
            let i = id as usize;
            if !self.evict_flag[i] {
                continue;
            }
            if self.pool.refcount(id) != 0 {
                self.evict_flag[i] = false;
                continue;
            }
            if self.children[i] > 0 {
                // Shared prefix: shield it while anything depends on it.
                if fallback.is_none() {
                    fallback = Some(id);
                }
                deferred.push(id);
                continue;
            }
            self.evict_flag[i] = false;
            self.evict_block(id);
            // Deferred entries stay flagged; re-queue them for next time.
            self.evictable.extend(deferred.into_iter().filter(|&d| {
                let j = d as usize;
                self.evict_flag[j]
            }));
            return true;
        }
        // Nothing unprotected found: fall back to the oldest shielded block.
        if let Some(id) = fallback {
            let i = id as usize;
            self.evict_flag[i] = false;
            self.evict_block(id);
            self.evictable.extend(deferred.into_iter().filter(|&d| {
                if d == id {
                    return false;
                }
                let j = d as usize;
                self.evict_flag[j]
            }));
            return true;
        }
        false
    }

    fn evict_block(&mut self, id: BlockId) {
        let i = id as usize;
        let h = self.block_hash[i].take().expect("evicting unindexed block");
        let mut empty = false;
        if let Some(ids) = self.map.get_mut(&h) {
            ids.retain(|&x| x != id);
            empty = ids.is_empty();
        }
        if empty {
            self.map.remove(&h);
        }
        if let Some(p) = self.parent_block[i].take() {
            let j = p as usize;
            debug_assert!(self.children[j] > 0);
            self.children[j] -= 1;
        }
        self.indexed[i] = false;
        self.block_tokens[i].clear();
        self.block_parent[i] = NONE_HASH;
        self.pool.free(id);
        self.stats.evictions += 1;
    }

    fn register_completed_block(&mut self, seq: &Sequence) {
        let bs = self.cfg.block_size;
        let bi = seq.blocks.len() - 1;
        let block = seq.blocks[bi];
        let end = seq.tokens.len();
        let chunk = seq.tokens[end - bs..end].to_vec();
        let (parent, parent_id) = if bi == 0 {
            (NONE_HASH, None)
        } else {
            let prev = seq.blocks[bi - 1];
            let h = self.block_hash[prev as usize]
                .expect("previous full block must already be registered");
            (h, Some(prev))
        };
        let h = chained_block_hash(self.salt, parent, &chunk);
        let i = block as usize;
        self.block_tokens[i] = chunk;
        self.block_parent[i] = parent;
        self.parent_block[i] = parent_id;
        self.block_hash[i] = Some(h);
        self.indexed[i] = true;
        if let Some(prev) = parent_id {
            self.children[prev as usize] += 1;
        }
        self.map.entry(h).or_default().push(block);
    }

    fn push_evictable(&mut self, block: BlockId) {
        let i = block as usize;
        if !self.evict_flag[i] {
            self.evict_flag[i] = true;
            self.evictable.push_back(block);
        }
    }
}

impl PrefixCache for HybridCache {
    fn config(&self) -> &CacheConfig {
        &self.cfg
    }

    fn start_sequence(&mut self, prompt: &[TokenId]) -> (Sequence, usize) {
        let id = self.next_id();
        let (blocks, matched) = self.match_prefix(prompt);
        self.stats.requests += 1;
        self.stats.prompt_tokens += prompt.len() as u64;
        self.stats.cached_tokens += matched as u64;
        let mut seq = Sequence::new(id);
        seq.tokens.extend_from_slice(&prompt[..matched]);
        seq.blocks = blocks;
        (seq, matched)
    }

    fn append(
        &mut self,
        seq: &mut Sequence,
        tokens: &[TokenId],
        kv: &KvForTokens,
    ) -> Result<(), CacheError> {
        let bs = self.cfg.block_size;
        if kv.num_tokens != tokens.len() {
            return Err(CacheError::InvalidAppend(
                "KV batch length does not match tokens",
            ));
        }
        if kv.kv != self.cfg.kv {
            return Err(CacheError::InvalidAppend(
                "KV geometry does not match cache",
            ));
        }
        let expected = seq.tokens.len().div_ceil(bs);
        if seq.blocks.len() != expected {
            return Err(CacheError::InvalidAppend(
                "sequence block table is out of sync",
            ));
        }

        let needed = seq.blocks_needed(tokens.len(), bs);
        self.ensure_free(needed)?;

        let mut pos = seq.tokens.len();
        for (i, &token) in tokens.iter().enumerate() {
            if pos.is_multiple_of(bs) {
                let block = self.pool.allocate().expect("free space was reserved");
                let bi = block as usize;
                self.indexed[bi] = false;
                self.block_hash[bi] = None;
                self.block_tokens[bi].clear();
                self.parent_block[bi] = None;
                self.evict_flag[bi] = false;
                seq.blocks.push(block);
            }
            let block = *seq.blocks.last().expect("sequence has a block");
            let slot = pos % bs;
            for layer in 0..self.cfg.kv.num_layers {
                self.pool.write_token(
                    block,
                    slot,
                    layer,
                    kv.k_slice(i, layer),
                    kv.v_slice(i, layer),
                );
            }
            seq.tokens.push(token);
            pos += 1;
            if pos.is_multiple_of(bs) {
                self.register_completed_block(seq);
            }
        }
        self.stats.prefilled_tokens += tokens.len() as u64;
        Ok(())
    }

    fn fork(&mut self, seq: &Sequence) -> Result<Sequence, CacheError> {
        let bs = self.cfg.block_size;
        let full = seq.tokens.len() / bs;
        let partial = seq.tokens.len() % bs;
        let needed = usize::from(partial > 0);
        self.ensure_free(needed)?;

        let mut out = Sequence::new(self.next_id());
        out.tokens = seq.tokens.clone();
        for i in 0..full {
            let block = seq.blocks[i];
            self.pool.retain(block);
            out.blocks.push(block);
        }
        if partial > 0 {
            let old = seq.blocks[full];
            let new = self.pool.allocate().expect("free space was reserved");
            self.pool.copy_slots(old, new, partial);
            out.blocks.push(new);
            self.stats.partial_copies += 1;
        }
        Ok(out)
    }

    fn release(&mut self, seq: Sequence) {
        let bs = self.cfg.block_size;
        for (i, &block) in seq.blocks.iter().enumerate() {
            let is_full = (i + 1) * bs <= seq.tokens.len();
            let rc = self.pool.release(block);
            if rc == 0 {
                if is_full && self.indexed[block as usize] {
                    self.push_evictable(block);
                } else {
                    self.pool.free(block);
                }
            }
        }
    }

    fn clear(&mut self) {
        for id in 0..self.cfg.num_blocks {
            let block = id as BlockId;
            if !self.pool.is_free(block) {
                assert_eq!(
                    self.pool.refcount(block),
                    0,
                    "clear called while sequence still holds a block"
                );
                self.pool.free(block);
            }
            self.indexed[id] = false;
            self.block_hash[id] = None;
            self.block_tokens[id].clear();
            self.block_parent[id] = NONE_HASH;
            self.parent_block[id] = None;
            self.children[id] = 0;
            self.evict_flag[id] = false;
        }
        self.map.clear();
        self.evictable.clear();
    }

    fn stats(&self) -> CacheStats {
        let mut s = self.stats.clone();
        s.blocks_in_use = self.pool.used_count();
        s.cached_blocks = self.pool.cached_count();
        s.free_blocks = self.pool.free_count();
        s.total_blocks = self.pool.total_blocks();
        s.peak_in_use = self.pool.peak_in_use();
        s
    }

    fn pool(&self) -> &BlockPool {
        &self.pool
    }

    fn assert_consistent(&self) {
        let bs = self.cfg.block_size;
        let mut counted = vec![0usize; self.cfg.num_blocks];
        for id in 0..self.cfg.num_blocks {
            let block = id as BlockId;
            if self.indexed[id] {
                assert!(!self.pool.is_free(block), "indexed block is free");
                assert_eq!(self.block_tokens[id].len(), bs, "indexed block metadata");
                let h = self.block_hash[id].expect("indexed block needs a hash");
                let listed = self
                    .map
                    .get(&h)
                    .map(|ids| ids.contains(&block))
                    .unwrap_or(false);
                assert!(listed, "indexed block missing from hash map");
                assert!(!self.evict_flag[id] || self.pool.refcount(block) == 0);
                if let Some(p) = self.parent_block[id] {
                    counted[p as usize] += 1;
                }
            } else {
                assert!(self.block_hash[id].is_none(), "unindexed block has hash");
                assert!(
                    self.parent_block[id].is_none(),
                    "unindexed block has parent"
                );
            }
        }
        assert_eq!(
            counted, self.children,
            "children counts out of sync with parent links"
        );
        for ids in self.map.values() {
            for &block in ids {
                assert!(
                    self.indexed[block as usize],
                    "hash map points at unindexed block"
                );
            }
        }
        assert_eq!(
            self.pool.free_count() + self.pool.used_count() + self.pool.cached_count(),
            self.pool.total_blocks()
        );
    }

    fn debug_log(&self) {
        let pool = self.pool();
        eprintln!("=== HybridCache debug log ===");
        eprintln!("  requests:       {}", self.stats.requests);
        eprintln!("  prompt_tokens:  {}", self.stats.prompt_tokens);
        eprintln!("  cached_tokens:  {}", self.stats.cached_tokens);
        eprintln!("  prefilled_tokens: {}", self.stats.prefilled_tokens);
        eprintln!("  evictions:      {}", self.stats.evictions);
        eprintln!("  partial_copies: {}", self.stats.partial_copies);
        eprintln!("  blocks_in_use:  {}", pool.used_count());
        eprintln!("  cached_blocks:  {}", pool.cached_count());
        eprintln!("  free_blocks:    {}", pool.free_count());
        eprintln!("  total_blocks:   {}", pool.total_blocks());
        eprintln!("  peak_in_use:    {}", pool.peak_in_use());
        let protected = (0..self.cfg.num_blocks)
            .filter(|&id| self.indexed[id] && self.children[id] > 0)
            .count();
        eprintln!("  shielded blocks (have cached dependents): {}", protected);
        let top5 = pool.most_accessed(5);
        eprintln!("  top-5 accessed blocks:");
        for (block, count) in &top5 {
            let rc = pool.refcount(*block);
            eprintln!(
                "    block {}: access_count={}, refcount={}",
                block, count, rc
            );
        }
        eprintln!("===============================");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::KvConfig;

    fn cfg(blocks: usize) -> CacheConfig {
        CacheConfig::new(4, blocks, KvConfig::new(1, 1, 4))
    }

    fn tokens(range: std::ops::Range<u32>) -> Vec<TokenId> {
        range.collect()
    }

    fn append_all(cache: &mut HybridCache, seq: &mut Sequence, toks: &[TokenId], start: usize) {
        let kv = crate::kv::synthetic_kv(toks, start, cache.cfg.kv);
        cache.append(seq, &toks[start..], &kv).unwrap();
    }

    #[test]
    fn matches_full_prefix_and_shares_blocks() {
        let mut cache = HybridCache::new(cfg(16));
        let prompt = tokens(0..12);
        let (mut a, matched) = cache.start_sequence(&prompt);
        assert_eq!(matched, 0);
        append_all(&mut cache, &mut a, &prompt, 0);
        cache.release(a);

        let (b, matched) = cache.start_sequence(&prompt);
        assert_eq!(matched, 12);
        assert_eq!(b.blocks.len(), 3);
        cache.release(b);
        cache.clear();
        cache.pool().assert_all_free();
    }

    #[test]
    fn shields_shared_prefix_under_pressure() {
        // Shared 16-token prefix (4 blocks) plus a unique 8-token tail.
        // Under pressure the hybrid must evict the dead tail, never the
        // shared prefix a plain global-LRU queue would sacrifice first.
        let mut cache = HybridCache::new(cfg(8));
        let shared = tokens(0..16);
        let (mut base, _) = cache.start_sequence(&shared);
        append_all(&mut cache, &mut base, &shared, 0);
        cache.release(base);

        let branch: Vec<TokenId> = shared.iter().copied().chain(tokens(100..108)).collect();
        let (mut seq, matched) = cache.start_sequence(&branch);
        assert_eq!(matched, 16);
        append_all(&mut cache, &mut seq, &branch, 16);
        cache.release(seq);
        // 4 shared + 2 tail blocks cached, 2 free.
        assert_eq!(cache.pool().cached_count(), 6);

        // Unrelated prompt needs 4 blocks with only 2 free: must evict 2.
        let other = tokens(200..216);
        let (mut seq, matched) = cache.start_sequence(&other);
        assert_eq!(matched, 0);
        append_all(&mut cache, &mut seq, &other, 0);
        cache.release(seq);

        // The shared prefix must have survived: the tail had no dependents.
        let (probe, matched) = cache.start_sequence(&shared);
        assert_eq!(matched, 16, "shared prefix was evicted despite shielding");
        cache.release(probe);
        cache.assert_consistent();
        cache.clear();
        cache.pool().assert_all_free();
    }

    #[test]
    fn eviction_falls_back_when_everything_is_shared() {
        // Chain of requests where every cached block has a dependent:
        // fallback must still free space instead of erroring.
        let mut cache = HybridCache::new(cfg(6));
        let a = tokens(0..16);
        let (mut seq, _) = cache.start_sequence(&a);
        append_all(&mut cache, &mut seq, &a, 0);
        cache.release(seq);
        // 4 blocks cached, 2 free. Longer prompt sharing the prefix needs 6.
        let b: Vec<TokenId> = a.iter().copied().chain(tokens(50..58)).collect();
        let (mut seq, matched) = cache.start_sequence(&b);
        assert_eq!(matched, 16);
        append_all(&mut cache, &mut seq, &b, 16);
        cache.release(seq);
        cache.assert_consistent();
        cache.clear();
        cache.pool().assert_all_free();
    }

    #[test]
    fn oversized_request_reports_out_of_memory() {
        let mut cache = HybridCache::new(cfg(1));
        let prompt = tokens(0..5);
        let (mut seq, matched) = cache.start_sequence(&prompt);
        assert_eq!(matched, 0);
        let kv = crate::kv::synthetic_kv(&prompt, 0, cache.cfg.kv);
        let err = cache.append(&mut seq, &prompt, &kv).unwrap_err();
        assert!(matches!(err, CacheError::OutOfMemory { .. }));
        cache.release(seq);
        cache.assert_consistent();
        assert!(cache.pool().all_free());
    }
}
