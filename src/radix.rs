use std::collections::HashMap;

use crate::block::{BlockId, BlockPool};
use crate::cache::{CacheConfig, CacheError, CacheStats, PrefixCache};
use crate::hash::tokens_hash;
use crate::kv::KvForTokens;
use crate::sequence::Sequence;
use crate::{SeqId, TokenId};

type NodeId = usize;

struct RadixNode {
    alive: bool,
    /// Blocks owned by this compressed segment. Segment length is
    /// `blocks.len() * block_size` tokens.
    blocks: Vec<BlockId>,
    /// Keyed by the content hash of the first block of each child node.
    children: HashMap<u64, Vec<NodeId>>,
    parent: Option<NodeId>,
    last_access: u64,
}

impl RadixNode {
    fn empty() -> Self {
        Self {
            alive: true,
            blocks: Vec::new(),
            children: HashMap::new(),
            parent: None,
            last_access: 0,
        }
    }
}

/// SGLang-style compressed radix tree over full KV blocks.
///
/// Edges are keyed at block granularity: a child node starts with a whole
/// block. Matching splits compressed segments at block boundaries. Eviction
/// removes refcount-zero leaves in LRU order.
pub struct RadixCache {
    pool: BlockPool,
    cfg: CacheConfig,
    nodes: Vec<RadixNode>,
    free_nodes: Vec<NodeId>,
    root: NodeId,
    block_tokens: Vec<Vec<TokenId>>,
    block_key: Vec<Option<u64>>,
    indexed: Vec<bool>,
    seq_counter: u64,
    clock: u64,
    stats: CacheStats,
}

impl RadixCache {
    pub fn new(cfg: CacheConfig) -> Self {
        let n = cfg.num_blocks;
        Self {
            pool: BlockPool::new(cfg.clone()),
            cfg,
            nodes: vec![RadixNode::empty()],
            free_nodes: Vec::new(),
            root: 0,
            block_tokens: vec![Vec::new(); n],
            block_key: vec![None; n],
            indexed: vec![false; n],
            seq_counter: 0,
            clock: 0,
            stats: CacheStats::default(),
        }
    }

    fn next_id(&mut self) -> SeqId {
        self.seq_counter += 1;
        self.seq_counter
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    fn alloc_node(&mut self) -> NodeId {
        if let Some(id) = self.free_nodes.pop() {
            let node = &mut self.nodes[id];
            node.alive = true;
            node.blocks.clear();
            node.children.clear();
            node.parent = None;
            node.last_access = 0;
            id
        } else {
            self.nodes.push(RadixNode::empty());
            self.nodes.len() - 1
        }
    }

    fn free_node(&mut self, id: NodeId) {
        let node = &mut self.nodes[id];
        node.alive = false;
        node.blocks.clear();
        node.children.clear();
        node.parent = None;
        self.free_nodes.push(id);
    }

    fn node_key(&self, node: NodeId) -> Option<u64> {
        let first = *self.nodes[node].blocks.first()?;
        self.block_key[first as usize]
    }

    /// Find a child of `parent` whose first block equals the block at
    /// `prefix[pos..pos+block_size]`; return it and how many of its blocks
    /// continue to match the prefix (limited by the blocks available).
    fn child_match(
        &self,
        parent: NodeId,
        prefix: &[TokenId],
        pos: usize,
    ) -> Option<(NodeId, usize)> {
        let bs = self.cfg.block_size;
        let key = tokens_hash(&prefix[pos..pos + bs]);
        let children = self.nodes[parent].children.get(&key)?;
        for &child in children {
            let child_blocks = &self.nodes[child].blocks;
            let first = child_blocks[0];
            if self.block_tokens[first as usize].as_slice() != &prefix[pos..pos + bs] {
                continue;
            }
            let available = (prefix.len() - pos) / bs;
            let mut matched = 1;
            let max = child_blocks.len().min(available);
            while matched < max {
                let block = child_blocks[matched];
                let start = pos + matched * bs;
                if self.block_tokens[block as usize].as_slice() != &prefix[start..start + bs] {
                    break;
                }
                matched += 1;
            }
            return Some((child, matched));
        }
        None
    }

    fn retain_node(&mut self, node: NodeId, tick: u64) {
        self.nodes[node].last_access = tick;
        let blocks = self.nodes[node].blocks.clone();
        for block in blocks {
            self.pool.retain(block);
        }
    }

    /// Split `node` after `k` blocks. `node` keeps the prefix; a new child
    /// holds the suffix and all of the old children.
    fn split_node(&mut self, node: NodeId, k: usize) -> NodeId {
        let suffix_blocks = self.nodes[node].blocks.split_off(k);
        assert!(!suffix_blocks.is_empty());
        let suffix_children = std::mem::take(&mut self.nodes[node].children);
        let last_access = self.nodes[node].last_access;

        let suffix = self.alloc_node();
        self.nodes[suffix].blocks = suffix_blocks;
        self.nodes[suffix].children = suffix_children;
        self.nodes[suffix].parent = Some(node);
        self.nodes[suffix].last_access = last_access;
        let grandchildren: Vec<NodeId> = self.nodes[suffix]
            .children
            .values()
            .flatten()
            .copied()
            .collect();
        for child in grandchildren {
            self.nodes[child].parent = Some(suffix);
        }

        let key = self.node_key(suffix).expect("suffix has blocks");
        self.nodes[node]
            .children
            .entry(key)
            .or_default()
            .push(suffix);
        suffix
    }

    fn match_prefix(&mut self, prompt: &[TokenId]) -> (Vec<BlockId>, usize) {
        let bs = self.cfg.block_size;
        let tick = self.tick();
        let mut blocks = Vec::new();
        let mut pos = 0;
        let mut node = self.root;
        while pos + bs <= prompt.len() {
            let Some((child, matched)) = self.child_match(node, prompt, pos) else {
                break;
            };
            let child_blocks = self.nodes[child].blocks.len();
            if matched < child_blocks {
                self.split_node(child, matched);
            }
            self.retain_node(child, tick);
            blocks.extend_from_slice(&self.nodes[child].blocks);
            pos += matched * bs;
            if matched < child_blocks {
                break;
            }
            node = child;
        }
        (blocks, pos)
    }

    /// Find the node ending exactly at a block-aligned prefix, splitting an
    /// edge if the prefix ends inside a compressed segment.
    fn find_prefix_node(&mut self, prefix: &[TokenId]) -> Option<NodeId> {
        if prefix.is_empty() {
            return Some(self.root);
        }
        let bs = self.cfg.block_size;
        if !prefix.len().is_multiple_of(bs) {
            return None;
        }
        let mut node = self.root;
        let mut pos = 0;
        while pos < prefix.len() {
            let (child, matched) = self.child_match(node, prefix, pos)?;
            let child_len = self.nodes[child].blocks.len();
            if matched == child_len {
                node = child;
                pos += matched * bs;
            } else if pos + matched * bs == prefix.len() {
                self.split_node(child, matched);
                return Some(child);
            } else {
                return None;
            }
        }
        Some(node)
    }

    fn find_child_exact(&self, parent: NodeId, chunk: &[TokenId], key: u64) -> Option<NodeId> {
        let children = self.nodes[parent].children.get(&key)?;
        children.iter().copied().find(|&child| {
            let first = self.nodes[child].blocks[0];
            self.block_tokens[first as usize].as_slice() == chunk
        })
    }

    fn register_completed_block(&mut self, seq: &mut Sequence) {
        let bs = self.cfg.block_size;
        let end = seq.tokens.len();
        let start = end - bs;
        let chunk = seq.tokens[start..end].to_vec();
        let Some(parent) = self.find_prefix_node(&seq.tokens[..start]) else {
            return;
        };
        let key = tokens_hash(&chunk);
        if let Some(child) = self.find_child_exact(parent, &chunk, key) {
            let shared = self.nodes[child].blocks[0];
            let private = *seq.blocks.last().expect("completed block exists");
            debug_assert_ne!(shared, private);
            self.pool.retain(shared);
            let rc = self.pool.release(private);
            if rc == 0 {
                self.pool.free(private);
            }
            self.indexed[private as usize] = false;
            self.block_key[private as usize] = None;
            self.block_tokens[private as usize].clear();
            seq.blocks.pop();
            seq.blocks.push(shared);
            return;
        }

        let node = self.alloc_node();
        let block = *seq.blocks.last().expect("completed block exists");
        self.nodes[node].blocks.push(block);
        self.nodes[node].parent = Some(parent);
        self.nodes[node].last_access = self.tick();
        self.nodes[parent]
            .children
            .entry(key)
            .or_default()
            .push(node);
        let i = block as usize;
        self.indexed[i] = true;
        self.block_key[i] = Some(key);
        self.block_tokens[i] = chunk;
    }

    fn ensure_free(&mut self, needed: usize) -> Result<(), CacheError> {
        while self.pool.free_count() < needed {
            if !self.evict_one_leaf() {
                return Err(CacheError::OutOfMemory {
                    needed,
                    free: self.pool.free_count(),
                });
            }
        }
        Ok(())
    }

    fn evict_one_leaf(&mut self) -> bool {
        let mut best: Option<(u64, NodeId)> = None;
        for id in 1..self.nodes.len() {
            let node = &self.nodes[id];
            if !node.alive || !node.children.is_empty() {
                continue;
            }
            if node.blocks.iter().any(|&b| self.pool.refcount(b) != 0) {
                continue;
            }
            if best.is_none_or(|(t, _)| node.last_access < t) {
                best = Some((node.last_access, id));
            }
        }
        let Some((_, id)) = best else {
            return false;
        };
        self.evict_node(id);
        true
    }

    fn evict_node(&mut self, id: NodeId) {
        let blocks = self.nodes[id].blocks.clone();
        let parent = self.nodes[id].parent;
        let key = self.node_key(id);
        if let (Some(parent), Some(key)) = (parent, key) {
            let mut empty = false;
            if let Some(children) = self.nodes[parent].children.get_mut(&key) {
                children.retain(|&child| child != id);
                empty = children.is_empty();
            }
            if empty {
                self.nodes[parent].children.remove(&key);
            }
        }
        for block in blocks {
            let i = block as usize;
            debug_assert_eq!(self.pool.refcount(block), 0);
            assert!(self.indexed[i]);
            self.pool.free(block);
            self.indexed[i] = false;
            self.block_key[i] = None;
            self.block_tokens[i].clear();
            self.stats.evictions += 1;
        }
        self.free_node(id);
    }
}

impl PrefixCache for RadixCache {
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
                self.block_key[bi] = None;
                self.block_tokens[bi].clear();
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
            self.block_key[id] = None;
            self.block_tokens[id].clear();
        }
        self.nodes.clear();
        self.nodes.push(RadixNode::empty());
        self.free_nodes.clear();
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
        let mut seen = vec![0usize; self.cfg.num_blocks];
        for id in 1..self.nodes.len() {
            let node = &self.nodes[id];
            if !node.alive {
                continue;
            }
            assert!(!node.blocks.is_empty(), "live radix node has no blocks");
            for &block in &node.blocks {
                let i = block as usize;
                assert!(self.indexed[i], "node points at unindexed block");
                assert_eq!(self.block_tokens[i].len(), bs, "block metadata size");
                assert!(self.block_key[i].is_some(), "indexed block has no key");
                seen[i] += 1;
            }
            let Some(parent) = node.parent else {
                panic!("non-root node without parent");
            };
            let key = self.node_key(id).expect("node has blocks");
            let listed = self.nodes[parent]
                .children
                .get(&key)
                .map(|kids| kids.contains(&id))
                .unwrap_or(false);
            assert!(listed, "node missing from parent's children");
            for (&key, kids) in &node.children {
                for &child in kids {
                    assert!(self.nodes[child].alive, "dead child");
                    assert_eq!(self.nodes[child].parent, Some(id));
                    assert_eq!(self.node_key(child), Some(key), "child key mismatch");
                }
            }
        }
        for (i, &count) in seen.iter().enumerate() {
            if self.indexed[i] {
                assert_eq!(count, 1, "indexed block {i} appears {count} times in tree");
            } else {
                assert_eq!(count, 0, "unindexed block {i} appears in tree");
            }
        }
        assert_eq!(
            self.pool.free_count() + self.pool.used_count() + self.pool.cached_count(),
            self.pool.total_blocks()
        );
    }

    fn debug_log(&self) {
        let pool = self.pool();
        eprintln!("=== RadixCache debug log ===");
        eprintln!("  requests:           {}", self.stats.requests);
        eprintln!("  prompt_tokens:      {}", self.stats.prompt_tokens);
        eprintln!("  cached_tokens:      {}", self.stats.cached_tokens);
        eprintln!("  prefilled_tokens:   {}", self.stats.prefilled_tokens);
        eprintln!("  evictions:          {}", self.stats.evictions);
        eprintln!("  partial_copies:     {}", self.stats.partial_copies);
        eprintln!("  blocks_in_use:      {}", pool.used_count());
        eprintln!("  cached_blocks:      {}", pool.cached_count());
        eprintln!("  free_blocks:        {}", pool.free_count());
        eprintln!("  total_blocks:       {}", pool.total_blocks());
        eprintln!("  peak_in_use:        {}", pool.peak_in_use());

        // Top 5 most-accessed blocks
        let top5 = pool.most_accessed(5);
        eprintln!("  top-5 accessed blocks:");
        for (block, count) in &top5 {
            let rc = pool.refcount(*block);
            eprintln!(
                "    block {}: access_count={}, refcount={}",
                block, count, rc
            );
        }

        // Node structure summary
        let alive_nodes: Vec<usize> = (1..self.nodes.len())
            .filter(|&id| self.nodes[id].alive)
            .collect();
        eprintln!("  alive radix nodes:  {}", alive_nodes.len());
        eprintln!("  indexed blocks:     {}", pool.cached_count());
        eprintln!("  free blocks:        {}", pool.free_count());
        eprintln!("==========================");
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

    fn append_all(cache: &mut RadixCache, seq: &mut Sequence, toks: &[TokenId], start: usize) {
        let kv = crate::kv::synthetic_kv(toks, start, cache.cfg.kv);
        cache.append(seq, &toks[start..], &kv).unwrap();
    }

    #[test]
    fn matches_and_shares_prefix() {
        let mut cache = RadixCache::new(cfg(16));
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
    fn splits_shared_segment_on_divergent_extension() {
        let mut cache = RadixCache::new(cfg(32));
        let long = tokens(0..16);
        let (mut a, _) = cache.start_sequence(&long);
        append_all(&mut cache, &mut a, &long, 0);
        cache.release(a);

        // Match 8 tokens, then diverge.
        let branch = tokens(0..8)
            .into_iter()
            .chain(tokens(100..108))
            .collect::<Vec<_>>();
        let (mut b, matched) = cache.start_sequence(&branch);
        assert_eq!(matched, 8);
        append_all(&mut cache, &mut b, &branch, 8);
        cache.release(b);
        cache.assert_consistent();

        let (c, matched) = cache.start_sequence(&long);
        assert_eq!(matched, 16);
        cache.release(c);
        cache.assert_consistent();
    }

    #[test]
    fn evicts_leaf_lru() {
        let mut cache = RadixCache::new(cfg(4));
        let a = tokens(0..8);
        let (mut seq, _) = cache.start_sequence(&a);
        append_all(&mut cache, &mut seq, &a, 0);
        cache.release(seq);
        let b = tokens(100..108);
        let (mut seq, _) = cache.start_sequence(&b);
        append_all(&mut cache, &mut seq, &b, 0);
        cache.release(seq);
        cache.assert_consistent();
        cache.clear();
        cache.pool().assert_all_free();
    }
}
