use std::collections::HashMap;

use crate::block::{BlockId, BlockPool};
use crate::cache::{CacheConfig, CacheError, CacheStats, PrefixCache};
use crate::hash::{chained_block_hash, NONE_HASH};
use crate::kv::KvForTokens;
use crate::sequence::Sequence;
use crate::{SeqId, TokenId};

/// Cost-aware prefix cache: hash-chain lookup with multi-factor scored eviction.
///
/// Lookup is the same O(1) chained-hash walk as [`crate::HashChainCache`].
/// Eviction replaces pure recency with a GDSF-style value score computed per
/// cached block from four factors:
///
/// * **Reuse frequency** — `freq`, the number of times the block was matched,
///   aged by the global inflation value `l` (old hits decay as `l` grows).
/// * **Prefix length** — `depth`, the block's position in its chain. Ties on
///   the score break in favour of deeper blocks: a deep hit reuses a longer
///   verified prefix, so each hit saves more work.
/// * **Recomputation cost** — `(1 + subtree) * block_size` tokens: evicting a
///   mid-chain block orphans every cached descendant behind it, so its true
///   replacement cost is the whole subtree, not one block.
/// * **Memory consumption** — the score is value *per byte* (`/ size`), so a
///   future variable-block design would automatically prefer dense blocks.
///   (All blocks are currently the same size; the term is real but constant.)
///
/// `score(b) = l + freq(b) * cost(b) / size`, evicting the minimum, with
/// `l` ratcheting to each evicted score (GDSF aging). Structural bookkeeping
/// (parent links, direct children, transitive subtree sizes, depths) is
/// maintained incrementally in O(chain depth) per register/evict.
pub struct CostAwareCache {
    pool: BlockPool,
    cfg: CacheConfig,
    salt: u64,
    map: HashMap<u64, Vec<BlockId>>,
    block_tokens: Vec<Vec<TokenId>>,
    block_parent: Vec<u64>,
    parent_block: Vec<Option<BlockId>>,
    /// Direct indexed children per block.
    children: Vec<usize>,
    /// Transitive indexed descendants per block (orphan cost).
    subtree: Vec<usize>,
    /// Chain depth: 0 for first block, parent depth + 1 otherwise.
    depth: Vec<usize>,
    /// Match count per block (reuse frequency).
    freq: Vec<u64>,
    /// Current GDSF score per block.
    hval: Vec<f64>,
    /// Inflation value baked into each block's score at its last refresh.
    hbase: Vec<f64>,
    indexed: Vec<bool>,
    block_hash: Vec<Option<u64>>,
    /// GDSF inflation: ratchets to each evicted score, aging old frequencies.
    inflation: f64,
    seq_counter: u64,
    stats: CacheStats,
}

impl CostAwareCache {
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
            subtree: vec![0; n],
            depth: vec![0; n],
            freq: vec![0; n],
            hval: vec![0.0; n],
            hbase: vec![0.0; n],
            indexed: vec![false; n],
            block_hash: vec![None; n],
            inflation: 0.0,
            seq_counter: 0,
            stats: CacheStats::default(),
        }
    }

    /// Memory footprint of one block in floats (the score's size term).
    fn block_size_units(&self) -> f64 {
        self.cfg.floats_per_block() as f64
    }

    /// Tokens that must be recomputed if this block is evicted: itself plus
    /// every cached descendant orphaned behind it.
    fn cost_tokens(&self, id: BlockId) -> f64 {
        ((1 + self.subtree[id as usize]) * self.cfg.block_size) as f64
    }

    /// Recompute one block's score from current factors, baking in the
    /// current inflation value (GDSF aging: entries updated longer ago
    /// carry a smaller base and thus look older).
    fn refresh(&mut self, id: BlockId) {
        let i = id as usize;
        let size = self.block_size_units();
        self.hbase[i] = self.inflation;
        self.hval[i] = self.inflation + self.freq[i] as f64 * self.cost_tokens(id) / size;
    }

    /// Walk up the parent chain applying `f` to each ancestor.
    fn for_each_ancestor(&self, mut id: BlockId, mut f: impl FnMut(BlockId)) {
        while let Some(p) = self.parent_block[id as usize] {
            f(p);
            id = p;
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
            // Reuse frequency factor: every match counts, then re-score.
            self.freq[id as usize] += 1;
            self.refresh(id);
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

    /// Evict the unreferenced indexed block with the lowest score, breaking
    /// ties towards shallower blocks (keep deeper prefixes). Returns false
    /// when nothing is evictable.
    fn evict_one(&mut self) -> bool {
        let mut best: Option<(f64, usize, BlockId)> = None; // (score, depth, id)
        for id in 0..self.cfg.num_blocks {
            let block = id as BlockId;
            if !self.indexed[id] || self.pool.refcount(block) != 0 {
                continue;
            }
            // Lower score evicts first; on ties the shallower block goes,
            // keeping the deeper (longer-prefix) one.
            let key = (self.hval[id], self.depth[id]);
            let is_better = match best {
                None => true,
                Some((bh, bd, _)) => key < (bh, bd),
            };
            if is_better {
                best = Some((self.hval[id], self.depth[id], block));
            }
        }
        let Some((h, _, id)) = best else {
            return false;
        };
        self.inflation = self.inflation.max(h);
        self.evict_block(id);
        true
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
            // Ancestor subtree sizes shrink; their costs (and scores) drop.
            let mut cur = p;
            loop {
                let k = cur as usize;
                debug_assert!(self.subtree[k] > 0);
                self.subtree[k] -= 1;
                self.refresh(cur);
                match self.parent_block[k] {
                    Some(next) => cur = next,
                    None => break,
                }
            }
        }
        self.indexed[i] = false;
        self.block_tokens[i].clear();
        self.block_parent[i] = NONE_HASH;
        self.depth[i] = 0;
        self.freq[i] = 0;
        self.hval[i] = 0.0;
        debug_assert_eq!(self.subtree[i], 0, "evicted block still has descendants");
        self.pool.free(id);
        self.stats.evictions += 1;
    }

    fn register_completed_block(&mut self, seq: &Sequence) {
        let bs = self.cfg.block_size;
        let bi = seq.blocks.len() - 1;
        let block = seq.blocks[bi];
        let end = seq.tokens.len();
        let chunk = seq.tokens[end - bs..end].to_vec();
        let (parent, parent_id, depth) = if bi == 0 {
            (NONE_HASH, None, 0)
        } else {
            let prev = seq.blocks[bi - 1];
            let h = self.block_hash[prev as usize]
                .expect("previous full block must already be registered");
            (h, Some(prev), self.depth[prev as usize] + 1)
        };
        let h = chained_block_hash(self.salt, parent, &chunk);
        let i = block as usize;
        self.block_tokens[i] = chunk;
        self.block_parent[i] = parent;
        self.parent_block[i] = parent_id;
        self.depth[i] = depth;
        self.freq[i] = 1;
        self.block_hash[i] = Some(h);
        self.indexed[i] = true;
        if let Some(prev) = parent_id {
            self.children[prev as usize] += 1;
            // Ancestor subtree sizes grow; re-score up the chain.
            let mut cur = prev;
            loop {
                let k = cur as usize;
                self.subtree[k] += 1;
                self.refresh(cur);
                match self.parent_block[k] {
                    Some(next) => cur = next,
                    None => break,
                }
            }
        }
        self.refresh(block);
        self.map.entry(h).or_default().push(block);
    }
}

impl PrefixCache for CostAwareCache {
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
            if rc == 0 && !(is_full && self.indexed[block as usize]) {
                self.pool.free(block);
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
            self.subtree[id] = 0;
            self.depth[id] = 0;
            self.freq[id] = 0;
            self.hval[id] = 0.0;
            self.hbase[id] = 0.0;
        }
        self.map.clear();
        self.inflation = 0.0;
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
        let mut counted_children = vec![0usize; self.cfg.num_blocks];
        let mut counted_subtree = vec![0usize; self.cfg.num_blocks];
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
                if let Some(p) = self.parent_block[id] {
                    counted_children[p as usize] += 1;
                    // Every ancestor must count this block in its subtree.
                    let mut cur = p;
                    loop {
                        counted_subtree[cur as usize] += 1;
                        match self.parent_block[cur as usize] {
                            Some(next) => cur = next,
                            None => break,
                        }
                    }
                }
                // Score matches the formula with the block's baked-in base.
                let size = self.block_size_units();
                let expected =
                    self.hbase[id] + self.freq[id] as f64 * self.cost_tokens(block) / size;
                assert!(
                    (self.hval[id] - expected).abs() < 1e-9,
                    "stale score on block {block}"
                );
            } else {
                assert!(self.block_hash[id].is_none(), "unindexed block has hash");
                assert!(
                    self.parent_block[id].is_none(),
                    "unindexed block has parent"
                );
                assert_eq!(self.freq[id], 0, "unindexed block has freq");
            }
        }
        assert_eq!(
            counted_children, self.children,
            "children counts out of sync"
        );
        assert_eq!(counted_subtree, self.subtree, "subtree counts out of sync");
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
        eprintln!("=== CostAwareCache debug log ===");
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
        eprintln!("  inflation (aging): {:.3}", self.inflation);
        let mut scored: Vec<(BlockId, f64, u64, usize)> = (0..self.cfg.num_blocks)
            .filter(|&id| self.indexed[id])
            .map(|id| {
                let b = id as BlockId;
                (b, self.hval[id], self.freq[id], self.depth[id])
            })
            .collect();
        scored.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        eprintln!("  lowest-score cached blocks (evict first):");
        for (block, h, freq, depth) in scored.iter().take(5) {
            eprintln!(
                "    block {}: score={:.3} freq={} depth={} subtree={}",
                block, h, freq, depth, self.subtree[*block as usize]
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

    fn append_all(cache: &mut CostAwareCache, seq: &mut Sequence, toks: &[TokenId], start: usize) {
        let kv = crate::kv::synthetic_kv(toks, start, cache.cfg.kv);
        cache.append(seq, &toks[start..], &kv).unwrap();
    }

    #[test]
    fn matches_full_prefix_and_shares_blocks() {
        let mut cache = CostAwareCache::new(cfg(16));
        let prompt = tokens(0..12);
        let (mut a, matched) = cache.start_sequence(&prompt);
        assert_eq!(matched, 0);
        append_all(&mut cache, &mut a, &prompt, 0);
        cache.release(a);

        let (b, matched) = cache.start_sequence(&prompt);
        assert_eq!(matched, 12);
        assert_eq!(b.blocks.len(), 3);
        cache.release(b);
        cache.assert_consistent();
        cache.clear();
        cache.pool().assert_all_free();
    }

    #[test]
    fn frequently_reused_blocks_survive_pressure() {
        // Hot 8-token prefix reused twice vs a cold 8-token block set:
        // frequency scoring must keep the hot prefix.
        let mut cache = CostAwareCache::new(cfg(6));
        let hot = tokens(0..8);
        for _ in 0..2 {
            let (mut seq, matched) = cache.start_sequence(&hot);
            append_all(&mut cache, &mut seq, &hot, matched);
            cache.release(seq);
        }
        let cold = tokens(100..108);
        let (mut seq, _) = cache.start_sequence(&cold);
        append_all(&mut cache, &mut seq, &cold, 0);
        cache.release(seq);
        // 2 hot + 2 cold blocks cached, 2 free. Unrelated prompt needs 3.
        let other = tokens(200..212);
        let (mut seq, matched) = cache.start_sequence(&other);
        assert_eq!(matched, 0);
        append_all(&mut cache, &mut seq, &other, 0);
        cache.release(seq);

        let (probe, matched) = cache.start_sequence(&hot);
        assert_eq!(matched, 8, "hot prefix evicted despite higher frequency");
        cache.release(probe);
        cache.assert_consistent();
        cache.clear();
        cache.pool().assert_all_free();
    }

    #[test]
    fn costly_subtree_roots_survive_pressure() {
        // A 12-token chain (3 blocks) vs 3 independent cold blocks in a
        // 6-block cache: evicting the chain root orphans 2 blocks, so the
        // cost factor must sacrifice cold leaves first.
        let mut cache = CostAwareCache::new(cfg(6));
        let chain = tokens(0..12);
        let (mut seq, _) = cache.start_sequence(&chain);
        append_all(&mut cache, &mut seq, &chain, 0);
        cache.release(seq);
        let cold = tokens(100..112);
        let (mut seq, _) = cache.start_sequence(&cold);
        append_all(&mut cache, &mut seq, &cold, 0);
        cache.release(seq);
        // Cache full. New 4-token prompt needs 1 block: a cold leaf must go.
        let other = tokens(200..204);
        let (mut seq, matched) = cache.start_sequence(&other);
        assert_eq!(matched, 0);
        append_all(&mut cache, &mut seq, &other, 0);
        cache.release(seq);

        let (probe, matched) = cache.start_sequence(&chain);
        // The costly root and middle must survive; at worst a cheap
        // dependent-free tail is sacrificed (pure recency would kill
        // the oldest block — the root — and lose all 12 tokens).
        assert!(
            matched >= 8,
            "chain root evicted despite orphan cost (matched {matched})"
        );
        cache.release(probe);
        cache.assert_consistent();
        cache.clear();
        cache.pool().assert_all_free();
    }

    #[test]
    fn oversized_request_reports_out_of_memory() {
        let mut cache = CostAwareCache::new(cfg(1));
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
