use crate::cache::CacheConfig;
use crate::TokenId;

pub type BlockId = u32;

/// Fixed-size arena of KV blocks plus reference counting and a free list.
///
/// The pool knows nothing about caching policy: it only knows which blocks are
/// free and how many sequences reference each block. A block is allocated with
/// refcount 1; sharing increments it; release decrements it. `free` asserts the
/// count is zero.
pub struct BlockPool {
    cfg: CacheConfig,
    data: Vec<f32>,
    refcounts: Vec<u32>,
    access_counts: Vec<u64>,
    free_list: Vec<BlockId>,
    in_free: Vec<bool>,
    in_use: usize,
    peak_in_use: usize,
}

impl BlockPool {
    pub fn new(cfg: CacheConfig) -> Self {
        let n = cfg.num_blocks;
        let floats = n * cfg.floats_per_block();
        Self {
            data: vec![0.0; floats],
            refcounts: vec![0; n],
            access_counts: vec![0; n],
            free_list: (0..n as BlockId).rev().collect(),
            in_free: vec![true; n],
            in_use: 0,
            peak_in_use: 0,
            cfg,
        }
    }

    pub fn config(&self) -> &CacheConfig {
        &self.cfg
    }

    pub fn total_blocks(&self) -> usize {
        self.cfg.num_blocks
    }

    pub fn free_count(&self) -> usize {
        self.free_list.len()
    }

    pub fn used_count(&self) -> usize {
        self.in_use
    }

    pub fn cached_count(&self) -> usize {
        self.cfg.num_blocks - self.free_list.len() - self.in_use
    }

    pub fn peak_in_use(&self) -> usize {
        self.peak_in_use
    }

    pub fn refcount(&self, block: BlockId) -> u32 {
        self.refcounts[block as usize]
    }

    pub fn is_free(&self, block: BlockId) -> bool {
        self.in_free[block as usize]
    }

    pub fn allocate(&mut self) -> Option<BlockId> {
        let block = self.free_list.pop()?;
        debug_assert!(self.in_free[block as usize]);
        self.in_free[block as usize] = false;
        debug_assert_eq!(self.refcounts[block as usize], 0);
        self.refcounts[block as usize] = 1;
        self.in_use += 1;
        self.peak_in_use = self.peak_in_use.max(self.in_use);
        Some(block)
    }

    pub fn retain(&mut self, block: BlockId) {
        let i = block as usize;
        assert!(!self.in_free[i], "retain on free block {block}");
        let rc = &mut self.refcounts[i];
        if *rc == 0 {
            // Cached block graduating back into active use.
            self.in_use += 1;
            self.peak_in_use = self.peak_in_use.max(self.in_use);
        }
        *rc += 1;
    }

    /// Decrements the refcount and returns the new value.
    pub fn release(&mut self, block: BlockId) -> u32 {
        let rc = &mut self.refcounts[block as usize];
        assert!(*rc > 0, "release on unreferenced block {block}");
        *rc -= 1;
        if *rc == 0 {
            self.in_use -= 1;
        }
        *rc
    }

    pub fn free(&mut self, block: BlockId) {
        let idx = block as usize;
        assert_eq!(self.refcounts[idx], 0, "free of referenced block {block}");
        assert!(!self.in_free[idx], "double free of block {block}");
        self.in_free[idx] = true;
        self.free_list.push(block);
    }

    fn k_base(&self, block: BlockId, layer: usize) -> usize {
        let b = self.cfg.block_size;
        let he = self.cfg.head_elems();
        block as usize * self.cfg.floats_per_block() + layer * 2 * b * he
    }

    fn v_base(&self, block: BlockId, layer: usize) -> usize {
        self.k_base(block, layer) + self.cfg.block_size * self.cfg.head_elems()
    }

    pub fn write_token(
        &mut self,
        block: BlockId,
        slot: usize,
        layer: usize,
        k: &[f32],
        v: &[f32],
    ) {
        assert!(slot < self.cfg.block_size);
        let he = self.cfg.head_elems();
        assert_eq!(k.len(), he);
        assert_eq!(v.len(), he);
        let off = slot * he;
        let kb = self.k_base(block, layer) + off;
        let vb = self.v_base(block, layer) + off;
        self.data[kb..kb + he].copy_from_slice(k);
        self.data[vb..vb + he].copy_from_slice(v);
    }

    pub fn k_slice(&self, block: BlockId, slot: usize, layer: usize) -> &[f32] {
        assert!(slot < self.cfg.block_size);
        let he = self.cfg.head_elems();
        let start = self.k_base(block, layer) + slot * he;
        &self.data[start..start + he]
    }

    pub fn v_slice(&self, block: BlockId, slot: usize, layer: usize) -> &[f32] {
        assert!(slot < self.cfg.block_size);
        let he = self.cfg.head_elems();
        let start = self.v_base(block, layer) + slot * he;
        &self.data[start..start + he]
    }

    /// Copy the first `slots` token slots of `src` to `dst` for all layers.
    pub fn copy_slots(&mut self, src: BlockId, dst: BlockId, slots: usize) {
        assert!(slots <= self.cfg.block_size);
        let he = self.cfg.head_elems();
        let len = slots * he;
        for layer in 0..self.cfg.kv.num_layers {
            let s = self.k_base(src, layer);
            let d = self.k_base(dst, layer);
            self.data.copy_within(s..s + len, d);
            let s = self.v_base(src, layer);
            let d = self.v_base(dst, layer);
            self.data.copy_within(s..s + len, d);
        }
    }

    /// Record that a block's K/V was accessed (for frequency profiling).
    /// Called by backends when a block is read for attention computation.
    /// Only valid to call when the pool is mutably borrowed.
    pub fn record_access(&mut self, block: BlockId) {
        let i = block as usize;
        if !self.in_free[i] {
            self.access_counts[i] = self.access_counts[i].wrapping_add(1);
        }
    }

    /// Get the access count for a specific block (immutable).
    pub fn access_count(&self, block: BlockId) -> u64 {
        self.access_counts[block as usize]
    }

    /// Return the top N most-accessed blocks, sorted by access count descending.
    pub fn most_accessed(&self, n: usize) -> Vec<(BlockId, u64)> {
        let mut counted: Vec<(BlockId, u64)> = (0..self.cfg.num_blocks)
            .map(|i| {
                let block = i as BlockId;
                (block, self.access_count(block))
            })
            .filter(|(_, count)| *count > 0)
            .collect();
        counted.sort_by(|a, b| b.1.cmp(&a.1));
        counted.into_iter().take(n).collect()
    }

    /// Return the top N least-accessed (candidate for eviction) blocks.
    pub fn least_accessed(&self, n: usize) -> Vec<(BlockId, u64)> {
        let mut counted: Vec<(BlockId, u64)> = (0..self.cfg.num_blocks)
            .map(|i| {
                let block = i as BlockId;
                (block, self.access_count(block))
            })
            .filter(|(_, count)| *count > 0)
            .collect();
        counted.sort_by(|a, b| a.1.cmp(&b.1));
        counted.into_iter().take(n).collect()
    }

    /// True when every block is free and unreferenced.
    pub fn all_free(&self) -> bool {
        self.free_count() == self.total_blocks() && self.in_use == 0
    }

    pub fn assert_all_free(&self) {
        assert_eq!(self.in_use, 0, "blocks still referenced at teardown");
        assert_eq!(
            self.free_count(),
            self.total_blocks(),
            "blocks leaked at teardown"
        );
    }

    /// Deterministic bytes-visible content check used by the oracle tests.
    pub fn matches_kv(
        &self,
        block: BlockId,
        slot: usize,
        layer: usize,
        k: &[f32],
        v: &[f32],
    ) -> bool {
        self.k_slice(block, slot, layer) == k && self.v_slice(block, slot, layer) == v
    }
}

// Keep TokenId imported so the module documents the token type it stores.
const _: Option<TokenId> = None;
